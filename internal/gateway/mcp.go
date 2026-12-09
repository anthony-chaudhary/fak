package gateway

import (
	"bufio"
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"reflect"
	"strings"
	"sync"
	"time"

	"github.com/anthony-chaudhary/fak/internal/abi"
	"github.com/anthony-chaudhary/fak/internal/agent"
	"github.com/anthony-chaudhary/fak/internal/archcheck"
	"github.com/anthony-chaudhary/fak/internal/ctxmmu"
	"github.com/anthony-chaudhary/fak/internal/gateway/mcpdesc"
	"github.com/anthony-chaudhary/fak/internal/hil"
	"github.com/anthony-chaudhary/fak/internal/numfmt"
	"github.com/anthony-chaudhary/fak/internal/toolplugin"
)

// JSON-RPC 2.0 error codes (the standard reserved set).
const (
	rpcParseError     = -32700
	rpcInvalidRequest = -32600
	rpcMethodNotFound = -32601
	rpcInvalidParams  = -32602
	rpcInternalError  = -32603
)

type rpcRequest struct {
	JSONRPC string          `json:"jsonrpc"`
	ID      json.RawMessage `json:"id"` // absent => notification (no response)
	Method  string          `json:"method"`
	Params  json.RawMessage `json:"params"`
}

type rpcResponse struct {
	JSONRPC string          `json:"jsonrpc"`
	ID      json.RawMessage `json:"id"` // echoed; null on a parse error
	Result  any             `json:"result,omitempty"`
	Error   *rpcError       `json:"error,omitempty"`
}

type rpcError struct {
	Code    int    `json:"code"`
	Message string `json:"message"`
	Data    any    `json:"data,omitempty"`
}

func (s *Server) ServeStdio(ctx context.Context, in io.Reader, out io.Writer) error {
	br := bufio.NewReader(in)
	var encMu sync.Mutex
	enc := json.NewEncoder(out)
	enc.SetEscapeHTML(false)

	peerID := fmt.Sprintf("stdio-%d", time.Now().UnixNano())
	unreg := s.RegisterMCPNotificationSink(peerID, func(method string, params any) {
		encMu.Lock()
		defer encMu.Unlock()
		_ = enc.Encode(map[string]any{
			"jsonrpc": "2.0",
			"method":  method,
			"params":  params,
		})
	})
	defer unreg()
	ctx = withMCPPeer(ctx, peerID)

	// The MCP-over-stdio loop is ready to serve frames; close the boot timeline.
	s.MarkReady()

	frames := make(chan readFrameResult, 1)
	go func() {
		for {
			l, tl, e := readFrame(br, maxBody)
			select {
			case frames <- readFrameResult{l, tl, e}:
			case <-ctx.Done():
				return
			}
			if e != nil {
				return
			}
		}
	}()

	for {
		// Fast path: a ctx already canceled before we block returns immediately.
		select {
		case <-ctx.Done():
			return ctx.Err()
		default:
		}
		var line []byte
		var tooLong bool
		var err error
		select {
		case <-ctx.Done():
			return ctx.Err()
		case r := <-frames:
			line, tooLong, err = r.line, r.tooLong, r.err
		}
		if err != nil {
			if err == io.EOF {
				return nil
			}
			return err
		}
		if tooLong {
			encMu.Lock()
			_ = enc.Encode(&rpcResponse{JSONRPC: "2.0",
				Error: &rpcError{Code: rpcInvalidRequest, Message: "frame exceeds maximum size"}})
			encMu.Unlock()
			continue
		}
		if len(bytes.TrimSpace(line)) == 0 {
			continue
		}
		if resp := s.dispatchRPC(ctx, line); resp != nil {
			encMu.Lock()
			err := enc.Encode(resp)
			encMu.Unlock()
			if err != nil {
				return err
			}
		}
	}
}

type readFrameResult struct {
	line    []byte
	tooLong bool
	err     error
}

func readFrame(br *bufio.Reader, max int) (line []byte, tooLong bool, err error) {
	var buf []byte
	over := false
	for {
		chunk, e := br.ReadSlice('\n')
		hasNewline := e == nil
		if hasNewline && len(chunk) > 0 && chunk[len(chunk)-1] == '\n' {
			chunk = chunk[:len(chunk)-1]
		}
		if len(chunk) > 0 {
			if rem := max - len(buf); rem > 0 {
				if len(chunk) <= rem {
					buf = append(buf, chunk...)
				} else {
					buf = append(buf, chunk[:rem]...)
					over = true
				}
			} else {
				over = true // stop growing; keep draining to the newline
			}
		}
		if hasNewline {
			return buf, over, nil
		}
		if e == bufio.ErrBufferFull {
			continue
		}
		if len(buf) > 0 && e == io.EOF {
			return buf, over, nil // final line with no trailing newline
		}
		return nil, false, e
	}
}

// handleMCPHTTP serves a single JSON-RPC request/response over POST /mcp.
func (s *Server) handleMCPHTTP(w http.ResponseWriter, r *http.Request) {
	if !requireMethod(w, r, http.MethodPost) {
		return
	}
	body, err := io.ReadAll(http.MaxBytesReader(w, r.Body, maxBody))
	if err != nil {
		writeErr(w, http.StatusBadRequest, "request too large or unreadable")
		return
	}
	ctx := WithPrincipal(r.Context(), principalFor(r, ""))
	if r.URL.Query().Get("strict") == "true" || r.Header.Get("X-Fak-Strict") == "true" {
		ctx = withMCPStrict(ctx, true)
	}
	resp := s.dispatchRPC(ctx, body)
	if resp == nil { // a notification
		w.WriteHeader(http.StatusAccepted)
		return
	}
	w.Header().Set("Content-Type", "application/json")
	enc := json.NewEncoder(w)
	enc.SetEscapeHTML(false)
	_ = enc.Encode(resp)
}

type mcpStrictReqKey struct{}

func withMCPStrict(ctx context.Context, strict bool) context.Context {
	return context.WithValue(ctx, mcpStrictReqKey{}, strict)
}

func isMCPStrictRequested(ctx context.Context) bool {
	if ctx == nil {
		return false
	}
	v, _ := ctx.Value(mcpStrictReqKey{}).(bool)
	return v
}

func (s *Server) dispatchRPC(ctx context.Context, raw []byte) *rpcResponse {
	var req rpcRequest
	if err := json.Unmarshal(raw, &req); err != nil {
		return &rpcResponse{JSONRPC: "2.0", Error: &rpcError{Code: rpcParseError, Message: "parse error"}}
	}
	if len(bytes.TrimSpace(req.ID)) == 0 {
		s.mcpToolprocNotify(req.Method, req.Params)
		return nil
	}
	if req.JSONRPC != "2.0" {
		return &rpcResponse{JSONRPC: "2.0", ID: req.ID,
			Error: &rpcError{Code: rpcInvalidRequest, Message: `jsonrpc must be "2.0"`}}
	}
	ctx = mcpWithRequestID(ctx, req.ID)
	result, rerr := s.handleMethod(ctx, req.Method, req.Params)
	if rerr != nil {
		return &rpcResponse{JSONRPC: "2.0", ID: req.ID, Error: rerr}
	}
	return &rpcResponse{JSONRPC: "2.0", ID: req.ID, Result: result}
}

func (s *Server) handleMethod(ctx context.Context, method string, params json.RawMessage) (any, *rpcError) {
	switch method {
	case "initialize":
		return s.initializeResult(params), nil
	case "ping":
		return map[string]any{}, nil
	case "tools/list":
		return s.handleMCPToolsList(ctx, params)
	case "tools/call":
		return s.callTool(ctx, params)
	case "resources/list":
		return mcpCacheHint(map[string]any{"resources": s.resourceDescriptors()}, mcpCatalogTTLMillis, mcpCacheScopePublic), nil
	case "resources/templates/list":
		return mcpCacheHint(map[string]any{"resourceTemplates": s.resourceTemplateDescriptors()}, mcpCatalogTTLMillis, mcpCacheScopePublic), nil
	case "resources/read":
		return s.readResource(params)
	case "resources/subscribe":
		return s.handleResourceSubscribe(ctx, params)
	case "resources/unsubscribe":
		return s.handleResourceUnsubscribe(ctx, params)
	case "prompts/list":
		return mcpCacheHint(map[string]any{"prompts": promptDescriptors()}, mcpCatalogTTLMillis, mcpCacheScopePublic), nil
	case "prompts/get":
		return s.getPrompt(params)
	default:
		return nil, &rpcError{Code: rpcMethodNotFound, Message: "method not found: " + method}
	}
}

type mcpToolsListParams struct {
	Cursor string `json:"cursor,omitempty"`
	Strict *bool  `json:"strict,omitempty"`
}

func (s *Server) handleMCPToolsList(ctx context.Context, params json.RawMessage) (any, *rpcError) {
	strict := envEnabled("FAK_STRICT_MCP_TOOLS") || isMCPStrictRequested(ctx)
	if len(params) > 0 {
		var p mcpToolsListParams
		if err := json.Unmarshal(params, &p); err == nil && p.Strict != nil {
			strict = *p.Strict
		}
	}
	tools, filter := s.toolsListView()
	if strict {
		tools = ToStrictToolDescriptors(tools)
	} else {
		tools = StripToolDescriptorSchemas(tools)
	}
	s.metrics.observeToolFilter(filter)
	return mcpCacheHint(map[string]any{
		"tools": tools,
		"_meta": map[string]any{"fak/tool_filter": filter},
	}, mcpCatalogTTLMillis, mcpCacheScopePublic), nil
}

var mcpProtocolVersions = []string{"2024-11-05", "2025-03-26", "2025-06-18"}

var defaultProtocol = mcpProtocolVersions[0]

var supportedProtocols = func() map[string]bool {
	m := make(map[string]bool, len(mcpProtocolVersions))
	for _, v := range mcpProtocolVersions {
		m[v] = true
	}
	return m
}()

func (s *Server) initializeResult(params json.RawMessage) map[string]any {
	proto := defaultProtocol
	if len(params) > 0 {
		var p struct {
			ProtocolVersion string `json:"protocolVersion"`
		}
		if err := json.Unmarshal(params, &p); err == nil && supportedProtocols[p.ProtocolVersion] {
			proto = p.ProtocolVersion
		}
	}
	return map[string]any{
		"protocolVersion": proto,
		"capabilities": map[string]any{
			"tools": map[string]any{},
			"resources": map[string]any{
				"subscribe":   true,
				"listChanged": true,
			},
			"prompts": map[string]any{},
		},
		"serverInfo": map[string]any{"name": "fak-gateway", "version": s.version},
	}
}

func mcpUnmarshalParams(params json.RawMessage, into any, method string) *rpcError {
	if err := json.Unmarshal(params, into); err != nil {
		return &rpcError{Code: rpcInvalidParams, Message: "invalid " + method + " params: " + err.Error()}
	}
	return nil
}

func mcpDecodeCall[Req any](raw json.RawMessage, tool string, fn func(Req) (any, error)) (any, *rpcError) {
	var req Req
	if err := json.Unmarshal(raw, &req); err != nil {
		return nil, &rpcError{Code: rpcInvalidParams, Message: "invalid " + tool + " arguments: " + err.Error()}
	}
	resp, err := fn(req)
	if err != nil {
		return nil, &rpcError{Code: rpcInvalidParams, Message: err.Error()}
	}
	return mcpToolResult(resp), nil
}

func (s *Server) callSyscallTool(ctx context.Context, rawArgsJSON json.RawMessage) (any, *rpcError) {
	req := decodeSyscallArgs(rawArgsJSON)
	if (req.Tool == "view_image" || req.Tool == "functions.view_image") && !s.supportsVision() {
		return nil, &rpcError{Code: rpcInvalidParams, Message: "view_image is not allowed because active model does not support image inputs"}
	}
	req.TraceID = s.traceFor(req.TraceID)
	principal := principalFromContext(ctx)
	if principal == "" {
		principal = req.Principal
	}
	s.bindTraceOwner(req.TraceID, principal)
	ctx = WithPrincipal(ctx, principal)
	tpID := mcpToolprocSpawn(ctx, req.TraceID, req.Tool)
	var trace []toolplugin.TraceEvent
	var pref *toolplugin.ResolvedPreference
	var wv WireVerdict
	var env *ResultEnvelope
	var err error
	if len(s.toolPlugins) == 0 && reflect.DeepEqual(s.toolPreferences, toolplugin.PreferenceLayers{}) && reflect.DeepEqual(req.Preferences, toolplugin.Preference{}) {
		wv, env, err = s.syscall(ctx, req.Tool, rawArgs(req.Arguments), req.ReadOnly, req.Witness, req.TraceID)
	} else {
		wv, env, trace, pref, err = s.syscallWithPlugins(ctx, req.Tool, rawArgs(req.Arguments), req.ReadOnly, req.Witness, req.TraceID, req.Preferences)
	}
	mcpToolprocExit(tpID, err)
	if err != nil {
		return nil, &rpcError{Code: rpcInvalidParams, Message: err.Error()}
	}
	env = s.enrichPagedResultEnvelope(env, req.TraceID)
	response := SyscallResponse{Verdict: wv, Result: env, TraceID: req.TraceID, PluginTrace: trace, EffectivePreferences: pref}
	isRemoteFailure := nativeToolName(req.Tool) == remoteMaintenanceTool && env != nil && env.Status == "ERROR"
	return mcpToolResultWithError(response, isRemoteFailure), nil
}

func (s *Server) callFakReadTool(ctx context.Context, rawArgsJSON json.RawMessage) (any, *rpcError) {
	var rr struct {
		FilePath    string   `json:"file_path"`
		FilePaths   []string `json:"file_paths"`
		Path        string   `json:"path"`
		Offset      int      `json:"offset"`
		Limit       int      `json:"limit"`
		LineNumbers bool     `json:"line_numbers"`
		TraceID     string   `json:"trace_id"`
		Witness     string   `json:"witness"`
	}
	_ = json.Unmarshal(rawArgsJSON, &rr)
	if rr.FilePaths != nil {
		if len(rr.FilePaths) == 0 {
			return nil, &rpcError{Code: rpcInvalidParams, Message: "fak_read requires a non-empty file_paths array"}
		}
		traceID := s.traceFor(rr.TraceID)
		return mcpToolResult(s.fakReadBatchWithOptions(ctx, rr.FilePaths, rr.Offset, rr.Limit, rr.LineNumbers, traceID, rr.Witness)), nil
	}
	path := rr.FilePath
	if path == "" {
		path = rr.Path
	}
	traceID := s.traceFor(rr.TraceID)
	wv, env, err := s.fakReadWithOptions(ctx, path, rr.Offset, rr.Limit, rr.LineNumbers, traceID, rr.Witness)
	if err != nil {
		return nil, &rpcError{Code: rpcInvalidParams, Message: err.Error()}
	}
	env = s.enrichPagedResultEnvelope(env, traceID)
	return mcpToolResult(SyscallResponse{Verdict: wv, Result: env, TraceID: traceID}), nil
}

func (s *Server) callFakAdmitTool(ctx context.Context, rawArgsJSON json.RawMessage) (any, *rpcError) {
	var req struct {
		AdmitRequest
		Items []AdmitRequest `json:"items"`
	}
	_ = json.Unmarshal(rawArgsJSON, &req)
	if req.Items != nil {
		if len(req.Items) == 0 {
			return nil, &rpcError{Code: rpcInvalidParams, Message: "fak_admit requires a non-empty items array"}
		}
		traceID := s.traceFor(req.TraceID)
		s.bindTraceOwner(traceID, principalFromContext(ctx))
		return mcpToolResult(s.fakAdmitBatch(ctx, req.Items, traceID, req.Witness)), nil
	}
	req.TraceID = s.traceFor(req.TraceID)
	s.bindTraceOwner(req.TraceID, principalFromContext(ctx))
	wv, env, err := s.admit(ctx, req.Tool, rawArgs(req.Result), req.Witness, req.TraceID)
	if err != nil {
		return nil, &rpcError{Code: rpcInvalidParams, Message: err.Error()}
	}
	env = s.enrichPagedResultEnvelope(env, req.TraceID)
	return mcpToolResult(SyscallResponse{Verdict: wv, Result: env, TraceID: req.TraceID}), nil
}

func (s *Server) callTool(ctx context.Context, params json.RawMessage) (any, *rpcError) {
	var p struct {
		Name      string          `json:"name"`
		Arguments json.RawMessage `json:"arguments"`
	}
	if e := mcpUnmarshalParams(params, &p, "tools/call"); e != nil {
		return nil, e
	}
	// Hidden tools return the same "unknown tool" error as missing ones to avoid existence leaks.
	if s.exposeAllow != nil && !s.exposeAllow(p.Name) {
		return nil, &rpcError{Code: rpcInvalidParams, Message: "unknown tool: " + p.Name}
	}
	s.metrics.observeFakVerbCall()
	switch p.Name {
	case remoteMaintenanceTool:
		response, err := s.callRemoteMaintenance(ctx, p.Arguments)
		if err != nil {
			return nil, &rpcError{Code: rpcInvalidParams, Message: err.Error()}
		}
		return mcpToolResultWithError(response, response.Result != nil && response.Result.Status == "ERROR"), nil
	case "fak_syscall":
		return s.callSyscallTool(ctx, p.Arguments)
	case "fak_read":
		return s.callFakReadTool(ctx, p.Arguments)
	case "fak_adjudicate":
		req := decodeSyscallArgs(p.Arguments)
		req.TraceID = s.traceFor(req.TraceID)
		started := time.Now()
		wv, repaired, err := s.adjudicate(ctx, req.Tool, rawArgs(req.Arguments), req.ReadOnly, req.Witness, req.TraceID)
		receipt := adjudicateReceipt(wv, err, time.Since(started))
		if err != nil {
			return nil, &rpcError{Code: rpcInvalidParams, Message: "fak_adjudicate failed", Data: receipt}
		}
		resp := SyscallResponse{Verdict: wv, TraceID: req.TraceID, Receipt: &receipt}
		if repaired != "" {
			resp.RepairedArguments = json.RawMessage(repaired)
		}
		return mcpToolResult(resp), nil
	case "fak_admit":
		return s.callFakAdmitTool(ctx, p.Arguments)
	case "fak_changes":
		var req ChangesRequest
		_ = json.Unmarshal(p.Arguments, &req)
		events, cursor := s.changes(req.Principal, req.Since)
		return mcpToolResult(ChangesResponse{Events: events, Cursor: cursor}), nil
	case "fak_revoke":
		var req RevokeRequest
		if err := json.Unmarshal(p.Arguments, &req); err != nil || req.Witness == "" {
			return nil, &rpcError{Code: rpcInvalidParams, Message: "fak_revoke requires a non-empty witness"}
		}
		evicted, te := s.revoke(req.Witness)
		return mcpToolResult(RevokeResponse{Witness: req.Witness, Evicted: evicted, TrustEpoch: te}), nil
	case "fak_session_reset":
		return mcpDecodeCall[SessionResetRequest](p.Arguments, "fak_session_reset", func(req SessionResetRequest) (any, error) {
			return s.sessionReset(ctx, req)
		})
	case "fak_context_change":
		return mcpDecodeCall[ContextChangeRequest](p.Arguments, "fak_context_change", func(_ ContextChangeRequest) (any, error) {
			return nil, errors.New(contextChangeActFenceRefusal)
		})
	case "fak_memory_drivers":
		return mcpToolResult(map[string]any{"drivers": s.memoryDrivers()}), nil
	case "fak_memory_explain":
		return mcpDecodeCall[MemoryRequest](p.Arguments, "fak_memory_explain", func(req MemoryRequest) (any, error) {
			return s.memoryExplain(req)
		})
	case "fak_memory_run":
		return mcpDecodeCall[MemoryRequest](p.Arguments, "fak_memory_run", func(req MemoryRequest) (any, error) {
			return s.memoryRun(ctx, req)
		})
	case "fak_tools_search":
		return mcpDecodeCall[ToolsSearchRequest](p.Arguments, "fak_tools_search", func(req ToolsSearchRequest) (any, error) {
			return s.toolsSearch(req)
		})
	case "fak_trajquery":
		return mcpDecodeCall[TrajQueryRequest](p.Arguments, "fak_trajquery", func(req TrajQueryRequest) (any, error) {
			return s.trajQuery(req)
		})
	case "fak_feature_query":
		return mcpDecodeCall[FeatureQueryRequest](p.Arguments, "fak_feature_query", func(req FeatureQueryRequest) (any, error) {
			return s.featureQuery(req)
		})
	case "fak_capabilities":
		return mcpDecodeCall[CapabilitiesRequest](p.Arguments, "fak_capabilities", func(req CapabilitiesRequest) (any, error) {
			return s.capabilities(req)
		})
	case "fak_context_value":
		return mcpDecodeCall[ContextValueRequest](p.Arguments, "fak_context_value", func(req ContextValueRequest) (any, error) {
			return s.CtxValueReportFor(s.traceFor(req.TraceID)), nil
		})
	case "fak_context_restore", "mcp__fak__fak_context_restore", "mcp__fak_guard__fak_context_restore":
		return mcpDecodeCall[ContextRestoreRequest](p.Arguments, "fak_context_restore", func(req ContextRestoreRequest) (any, error) {
			return s.restoreContext(principalFromContext(ctx), req)
		})
	case "fak_context_spans":
		return mcpDecodeCall[ContextSpansRequest](p.Arguments, "fak_context_spans", func(req ContextSpansRequest) (any, error) {
			return s.contextSpans(principalFromContext(ctx), req)
		})
	case "fak_resume_history":
		return mcpDecodeCall[ResumeHistoryRequest](p.Arguments, "fak_resume_history", func(req ResumeHistoryRequest) (any, error) {
			return s.ResumeHistoryFor(req), nil
		})
	case "fak_lease_view":
		return s.callLeaseViewTool(ctx, p.Arguments)
	case "fak_lease_acquire":
		return s.callLeaseWriteTool(ctx, leaseOpAcquire, p.Arguments)
	case "fak_lease_renew":
		return s.callLeaseWriteTool(ctx, leaseOpRenew, p.Arguments)
	case "fak_lease_release":
		return s.callLeaseWriteTool(ctx, leaseOpRelease, p.Arguments)
	case "fak_proc_triage":
		return mcpDecodeCall[ProcTriageRequest](p.Arguments, "fak_proc_triage", func(req ProcTriageRequest) (any, error) {
			return s.callProcTriage(req)
		})
	case "fak_proc_reap":
		return mcpDecodeCall[ProcReapRequest](p.Arguments, "fak_proc_reap", func(req ProcReapRequest) (any, error) {
			return s.callProcReap(req)
		})
	case "view_image", "functions.view_image":
		if !s.supportsVision() {
			return nil, &rpcError{Code: rpcInvalidParams, Message: "view_image is not allowed because active model does not support image inputs"}
		}
		var args struct {
			Path string `json:"path"`
		}
		_ = json.Unmarshal(p.Arguments, &args)
		return mcpToolResult(map[string]any{"status": "ok", "path": args.Path}), nil
	case "fak_arch_check":
		var args struct {
			Package string `json:"package"`
			Mine    bool   `json:"mine"`
		}
		_ = json.Unmarshal(p.Arguments, &args)
		root := "."
		var res *archcheck.CheckResult
		var err error
		if args.Package != "" {
			res, err = archcheck.CheckPackage(root, args.Package)
		} else if args.Mine {
			res, err = archcheck.CheckMine(root)
		} else {
			res, err = archcheck.CheckAll(root)
		}
		if err != nil {
			return nil, &rpcError{Code: rpcInternalError, Message: err.Error()}
		}
		return mcpToolResult(res), nil
	case "fak_hil_probe":
		return mcpToolResult(hil.ProbeHardware()), nil
	case "fak_hil_microdose":
		var args struct {
			Kinds []string `json:"kinds"`
		}
		if len(p.Arguments) > 0 && string(p.Arguments) != "null" {
			if err := json.Unmarshal(p.Arguments, &args); err != nil {
				return nil, &rpcError{Code: rpcInvalidParams, Message: "invalid fak_hil_microdose arguments: " + err.Error()}
			}
		}
		var kinds []hil.DoseKind
		for _, k := range args.Kinds {
			kinds = append(kinds, hil.DoseKind(k))
		}
		return mcpToolResult(hil.RunMicroDoses(ctx, kinds...)), nil
	case "fak_hil_audit_comparison":
		var args struct {
			Headline      string            `json:"headline"`
			Candidate     hil.ComparisonArm `json:"candidate"`
			Baseline      hil.ComparisonArm `json:"baseline"`
			LowerIsBetter bool              `json:"lower_is_better"`
		}
		if len(p.Arguments) > 0 && string(p.Arguments) != "null" {
			if err := json.Unmarshal(p.Arguments, &args); err != nil {
				return nil, &rpcError{Code: rpcInvalidParams, Message: "invalid fak_hil_audit_comparison arguments: " + err.Error()}
			}
		}
		return mcpToolResult(hil.AuditComparison(args.Headline, args.Candidate, args.Baseline, args.LowerIsBetter)), nil
	default:
		return nil, &rpcError{Code: rpcInvalidParams, Message: "unknown tool: " + p.Name}
	}
}

func (s *Server) sessionReset(ctx context.Context, req SessionResetRequest) (SessionResetResponse, error) {
	if req.ContextTokens < 0 {
		return SessionResetResponse{}, errors.New("fak_session_reset context_tokens must be non-negative")
	}
	trace := s.traceFor(req.TraceID)
	resp := SessionResetResponse{TraceID: trace, FromTraceID: trace}

	var st SessionState
	switch {
	case req.ContextTokens > 0:
		if s.debitSession == nil {
			resp.Note = "session debit hook unavailable; cannot apply reported context_tokens"
			return resp, nil
		}
		st = s.debitSession(ctx, trace, SessionUsage{ContextTokens: req.ContextTokens})
	case s.observeSession != nil:
		st = s.observeSession(ctx, trace)
	default:
		st = SessionState{TraceID: trace, Run: "running"}
	}
	if st.TraceID == "" {
		st.TraceID = trace
	}
	resp.Session = st
	resp.Reason = st.Reason

	if s.resetOnBudget == nil {
		resp.Note = "reset_on_budget hook unavailable; start fak with --reset-on-budget to build a carryover seed"
		return resp, nil
	}
	if !isBudgetResetReason(st) {
		resp.Note = "session is not budget-drained; reset refused"
		return resp, nil
	}
	newTrace, seed, ok := s.resetOnBudget(ctx, trace, req.Messages)
	if !ok || newTrace == "" {
		resp.Note = "reset_on_budget hook declined the reset"
		return resp, nil
	}
	resp.Reset = true
	resp.ToTraceID = newTrace
	resp.TraceID = newTrace
	resp.Seed = seed
	resp.Directive = &SessionResetDirective{
		Action:        "restart_fresh_session",
		FromTraceID:   trace,
		ToTraceID:     newTrace,
		Reason:        st.Reason,
		CacheAffinity: st.CacheAffinity,
		Required: []string{
			"dump_session_image",
			"start_fresh_process",
			"rehydrate_planned_view",
			"reuse_provider_cache_when_legal",
		},
		Note: "context budget exhausted; prepend seed_messages in a fresh model window",
	}
	if s.observeSession != nil {
		fresh := s.observeSession(ctx, newTrace)
		if fresh.TraceID == "" {
			fresh.TraceID = newTrace
		}
		resp.Session = fresh
	}
	return resp, nil
}

func decodeSyscallArgs(raw json.RawMessage) SyscallRequest {
	var req SyscallRequest
	_ = json.Unmarshal(raw, &req)
	return req
}

func (s *Server) fakRead(ctx context.Context, path, traceID, witness string) (WireVerdict, *ResultEnvelope, error) {
	return s.fakReadWithOptions(ctx, path, 0, 0, false, traceID, witness)
}

func (s *Server) fakReadWithOptions(ctx context.Context, path string, offset, limit int, lineNumbers bool, traceID, witness string) (WireVerdict, *ResultEnvelope, error) {
	argsMap := map[string]any{"file_path": path}
	if offset > 0 {
		argsMap["offset"] = offset
	}
	if limit > 0 {
		argsMap["limit"] = limit
	}
	if lineNumbers {
		argsMap["line_numbers"] = true
	}
	args, _ := json.Marshal(argsMap)
	tc, err := s.buildCall(ctx, "fak_read", string(args), true, witness, traceID)
	if err != nil {
		return WireVerdict{}, nil, err
	}
	tc.Engine = agent.FakReadEngineID
	started := time.Now()
	r, v := s.k.Syscall(ctx, tc)
	duration := time.Since(started)
	wv := renderVerdict(v, resultMeta(r))
	var env *ResultEnvelope
	if r != nil {
		payload := resolveBytes(ctx, r.Payload)
		payload = unpageFakReadPayload(ctx, payload)
		payload = fakReadReceipt(payload, r, duration)
		env = &ResultEnvelope{
			Status:  statusName(r.Status),
			Content: string(payload),
			Meta:    r.Meta,
		}
	}
	return wv, env, nil
}

func unpageFakReadPayload(ctx context.Context, payload []byte) []byte {
	if len(payload) == 0 || !bytes.Contains(payload, []byte(`"_paged"`)) {
		return payload
	}
	var m map[string]any
	if err := json.Unmarshal(payload, &m); err != nil {
		return payload
	}
	if paged, _ := m["_paged"].(bool); !paged {
		return payload
	}
	maxRead := numfmt.EnvPositiveInt("FAK_READ_OVERSIZE_BYTES", ctxmmu.ReadOversizeBytes)
	if size, ok := m["size"].(float64); ok && int(size) > maxRead {
		return payload
	}
	if l, ok := m["len"].(float64); ok && int(l) > maxRead {
		return payload
	}
	ref, _ := m["ref"].(string)
	if ref == "" {
		return payload
	}
	cleanRef := strings.TrimPrefix(ref, "sha256:")
	if b, ok := abi.PageOut("blob"); ok {
		handle := abi.Ref{Kind: abi.RefBlob, Digest: cleanRef}
		if res, err := b.PageIn(ctx, handle); err == nil && len(res.Inline) > 0 {
			return res.Inline
		}
	}
	if res := abi.ActiveResolver(); res != nil {
		handle := abi.Ref{Kind: abi.RefBlob, Digest: cleanRef}
		if raw, err := res.Resolve(ctx, handle); err == nil && len(raw) > 0 {
			return raw
		}
	}
	return payload
}

func (s *Server) enrichPagedResultEnvelope(env *ResultEnvelope, traceID string) *ResultEnvelope {
	if s == nil || env == nil || len(env.Content) == 0 || !strings.Contains(env.Content, `"_paged"`) {
		return env
	}
	var m map[string]any
	if err := json.Unmarshal([]byte(env.Content), &m); err != nil {
		return env
	}
	paged, _ := m["_paged"].(bool)
	if !paged {
		return env
	}
	ref, _ := m["ref"].(string)
	if ref == "" {
		return env
	}
	cleanRef := strings.TrimPrefix(ref, "sha256:")
	effectiveTrace := s.traceFor(traceID)
	owner, _ := s.traceOwnerOf(effectiveTrace)
	s.recordPagedRef(cleanRef, owner)

	tot := 0
	if l, ok := m["len"].(float64); ok {
		tot = int(l)
	}
	sliceLimit := (tot + 1) / 2
	if sliceLimit <= 0 {
		sliceLimit = 16384
	}
	retrievalArgs := map[string]any{
		"id":       ref,
		"trace_id": effectiveTrace,
		"offset":   0,
		"limit":    sliceLimit,
		"range":    fmt.Sprintf("0-%d", sliceLimit),
	}
	retrievalCall := map[string]any{
		"tool":      "fak_context_restore",
		"name":      "fak_context_restore",
		"arguments": retrievalArgs,
		"id":        ref,
		"trace_id":  effectiveTrace,
		"offset":    0,
		"limit":     sliceLimit,
		"range":     fmt.Sprintf("0-%d", sliceLimit),
	}
	m["retrieval"] = retrievalCall
	m["retrieval_call"] = retrievalCall

	if env.Meta == nil {
		env.Meta = make(map[string]string)
	}
	env.Meta["retrieval_tool"] = "fak_context_restore"
	env.Meta["retrieval_id"] = ref

	if enc, err := json.Marshal(m); err == nil {
		env.Content = string(enc)
	}
	return env
}

func fakReadReceipt(payload []byte, r *abi.Result, duration time.Duration) []byte {
	var body map[string]any
	if json.Unmarshal(payload, &body) != nil {
		return payload
	}
	outcome := "executed_cold_read"
	witness := "filesystem_read"
	if r != nil && r.Meta != nil && r.Meta["served_by"] == "vdso" {
		outcome = "verified_fresh_reuse"
		witness = "vdso"
	}
	byteCount := 0
	if encoded, ok := body["content_base64"].(string); ok {
		if decoded, err := base64.StdEncoding.DecodeString(encoded); err == nil {
			byteCount = len(decoded)
		}
	} else if content, ok := body["content"].(string); ok {
		byteCount = len([]byte(content))
	}
	receipt := map[string]any{
		"schema":             "fak-read-receipt/1",
		"outcome":            outcome,
		"bytes":              byteCount,
		"duration_ns":        duration.Nanoseconds(),
		"freshness_verified": true,
		"witness":            witness,
	}
	if code, ok := body["error_code"].(string); ok {
		receipt["freshness_verified"] = false
		receipt["witness"] = "filesystem_read_attempt"
		receipt["error"] = map[string]any{"code": code, "source": body["error_source"]}
	}
	body["receipt"] = receipt
	out, err := json.Marshal(body)
	if err != nil {
		return payload
	}
	return out
}

func mcpToolResult(v any) map[string]any {
	return mcpToolResultSpan(v, toonCacheResident(v))
}

func mcpToolResultWithError(v any, isError bool) map[string]any {
	result := mcpToolResult(v)
	result["isError"] = isError
	return result
}

func mcpToolResultSpan(v any, cacheResident bool) map[string]any {
	b, _ := json.Marshal(v)
	text := string(b)
	if enc, ok := toonWireText(b, cacheResident); ok {
		text = enc
	}
	return map[string]any{
		"content": []map[string]any{{"type": "text", "text": text}},
		"isError": false,
	}
}

// mcpToolAnnotations defines standard MCP tool annotations (e.g. MCP 2024-11-05+).
type mcpToolAnnotations struct {
	ReadOnly             *bool `json:"readOnly,omitempty"`
	Idempotent           *bool `json:"idempotent,omitempty"`
	Consequential        *bool `json:"consequential,omitempty"`
	Destructive          *bool `json:"destructive,omitempty"`
	ReadOnlyHint         bool  `json:"readOnlyHint,omitempty"`
	ReadOnlyHintSnake    bool  `json:"read_only_hint,omitempty"`
	IdempotentHint       bool  `json:"idempotentHint,omitempty"`
	IdempotentHintSnake  bool  `json:"idempotent_hint,omitempty"`
	DestructiveHint      bool  `json:"destructiveHint,omitempty"`
	DestructiveHintSnake bool  `json:"destructive_hint,omitempty"`
}

func (a *mcpToolAnnotations) toMap() map[string]any {
	if a == nil {
		return nil
	}
	m := make(map[string]any)
	if a.ReadOnly != nil {
		m["readOnly"] = *a.ReadOnly
	}
	if a.Idempotent != nil {
		m["idempotent"] = *a.Idempotent
	}
	if a.Consequential != nil {
		m["consequential"] = *a.Consequential
	}
	if a.ReadOnlyHint {
		m["readOnlyHint"] = true
	}
	if a.ReadOnlyHintSnake {
		m["read_only_hint"] = true
	}
	if a.IdempotentHint {
		m["idempotentHint"] = true
	}
	if a.IdempotentHintSnake {
		m["idempotent_hint"] = true
	}
	if a.Destructive != nil {
		m["destructive"] = *a.Destructive
	}
	if a.DestructiveHint {
		m["destructiveHint"] = true
	}
	if a.DestructiveHintSnake {
		m["destructive_hint"] = true
	}
	return m
}

func boolPtr(b bool) *bool {
	return &b
}

func readOnlyToolAnnotations() *mcpToolAnnotations {
	return &mcpToolAnnotations{
		ReadOnly:            boolPtr(true),
		Idempotent:          boolPtr(true),
		Consequential:       boolPtr(false),
		ReadOnlyHint:        true,
		ReadOnlyHintSnake:   true,
		IdempotentHint:      true,
		IdempotentHintSnake: true,
	}
}

func mutatingToolAnnotations() *mcpToolAnnotations {
	return &mcpToolAnnotations{
		ReadOnly:      boolPtr(false),
		Consequential: boolPtr(true),
	}
}

func destructiveToolAnnotations() *mcpToolAnnotations {
	return &mcpToolAnnotations{
		ReadOnly:             boolPtr(false),
		Consequential:        boolPtr(true),
		Destructive:          boolPtr(true),
		DestructiveHint:      true,
		DestructiveHintSnake: true,
	}
}

// mcpToolDescriptor represents an MCP tool descriptor with schema and annotations.
type mcpToolDescriptor struct {
	Name        string              `json:"name"`
	Description string              `json:"description,omitempty"`
	InputSchema json.RawMessage     `json:"inputSchema"`
	Annotations *mcpToolAnnotations `json:"annotations,omitempty"`
	Strict      bool                `json:"strict,omitempty"`
}

func (td mcpToolDescriptor) toMap() map[string]any {
	m := map[string]any{
		"name":        td.Name,
		"description": td.Description,
		"inputSchema": td.InputSchema,
	}
	if td.Annotations != nil {
		m["annotations"] = td.Annotations.toMap()
	}
	if td.Strict {
		m["strict"] = true
	}
	return m
}

func toolDescriptors() []map[string]any {
	tools := mcpdesc.StaticToolDescriptors()
	tj := trajqueryToolDescriptor()
	tj["annotations"] = readOnlyToolAnnotations().toMap()
	tools = append(tools, tj)
	tools = append(tools, leaseToolDescriptors()...)
	return append(tools, procToolDescriptors()...)
}

func contextIntrospectionToolDescriptors() []map[string]any {
	return mcpdesc.ContextIntrospectionToolDescriptors()
}

var memoryInputSchema = mcpdesc.MemoryInputSchema

// ToolsSearchRequest is the request shape for fak_tools_search.
type ToolsSearchRequest struct {
	Query       string `json:"query,omitempty"`        // optional filter string
	Tool        string `json:"tool,omitempty"`         // optional exact tool name lookup
	Name        string `json:"name,omitempty"`         // optional alias for tool
	DetailLevel string `json:"detail_level,omitempty"` // "name" | "description" | "compact" | "full"
	Limit       int    `json:"limit,omitempty"`        // optional limit on returned tools
}

// ToolsSearchResponse is the response shape for fak_tools_search.
type ToolsSearchResponse struct {
	Tools            []map[string]any `json:"tools"`                        // filtered tool descriptors at requested detail level
	CompactQueryPath string           `json:"compact_query_path,omitempty"` // canonical capability cards tool for task-scoped query
	QueryPath        string           `json:"query_path,omitempty"`         // alias for compact_query_path
}

func (s *Server) toolsSearch(req ToolsSearchRequest) (ToolsSearchResponse, error) {
	return SearchTools(s.exposedToolDescriptors(), req)
}

// SearchTools runs the fak_tools_search progressive-disclosure lookup over descriptors.
func SearchTools(descriptors []map[string]any, req ToolsSearchRequest) (ToolsSearchResponse, error) {
	level := req.DetailLevel
	if level == "" {
		level = "description" // default to middle ground
	}
	if level != "name" && level != "description" && level != "compact" && level != "full" {
		return ToolsSearchResponse{}, fmt.Errorf("invalid detail_level: %s (must be name, description, compact, or full)", level)
	}
	if req.Limit < 0 {
		return ToolsSearchResponse{}, fmt.Errorf("limit must be non-negative")
	}

	// Index the full registry by name so ranked names map back to descriptors.
	byName := make(map[string]map[string]any)
	for _, t := range descriptors {
		if n, _ := t["name"].(string); n != "" {
			byName[n] = t
		}
	}

	var compactPath string
	if _, ok := byName[CompactDiscoveryToolName]; ok {
		compactPath = CompactDiscoveryToolName
	}

	selected := strings.TrimSpace(req.Tool)
	if selected == "" {
		selected = strings.TrimSpace(req.Name)
	}

	if selected != "" {
		cleanSelected := strings.TrimPrefix(strings.TrimPrefix(strings.TrimPrefix(selected, "mcp__fak_guard__"), "mcp__fak__"), "functions.")
		t, ok := byName[selected]
		if !ok {
			t, ok = byName[cleanSelected]
			if ok {
				selected = cleanSelected
			}
		}
		if !ok {
			return ToolsSearchResponse{
				Tools:            nil,
				CompactQueryPath: compactPath,
				QueryPath:        compactPath,
			}, nil
		}
		tool := formatSearchToolEntry(selected, t, level, true)
		return ToolsSearchResponse{
			Tools:            []map[string]any{tool},
			CompactQueryPath: compactPath,
			QueryPath:        compactPath,
		}, nil
	}

	trimmedQuery := strings.TrimSpace(req.Query)
	if trimmedQuery != "" {
		cleanQuery := strings.TrimPrefix(strings.TrimPrefix(strings.TrimPrefix(trimmedQuery, "mcp__fak_guard__"), "mcp__fak__"), "functions.")
		target := ""
		if _, ok := byName[trimmedQuery]; ok && (req.Limit == 1 || !strings.Contains(trimmedQuery, " ")) {
			target = trimmedQuery
		} else if _, ok := byName[cleanQuery]; ok && (req.Limit == 1 || !strings.Contains(cleanQuery, " ")) {
			target = cleanQuery
		}
		if target != "" {
			t := byName[target]
			tool := formatSearchToolEntry(target, t, level, false)
			return ToolsSearchResponse{
				Tools:            []map[string]any{tool},
				CompactQueryPath: compactPath,
				QueryPath:        compactPath,
			}, nil
		}
	}

	ranked := rankToolNamesByIntentFromDescriptors(descriptors, req.Query)
	result := make([]map[string]any, 0, len(ranked))
	for _, name := range ranked {
		t, ok := byName[name]
		if !ok {
			continue
		}
		tool := formatSearchToolEntry(name, t, level, true)
		result = append(result, tool)
		if req.Limit > 0 && len(result) >= req.Limit {
			break
		}
	}

	return ToolsSearchResponse{
		Tools:            result,
		CompactQueryPath: compactPath,
		QueryPath:        compactPath,
	}, nil
}

func formatSearchToolEntry(name string, t map[string]any, level string, stripFull bool) map[string]any {
	tool := map[string]any{"name": name}
	if name == CompactDiscoveryToolName {
		tool["compact_query_path"] = CompactDiscoveryToolName
		tool["query_path"] = CompactDiscoveryToolName
	}
	if level == "description" || level == "full" {
		if desc, ok := t["description"].(string); ok {
			tool["description"] = desc
		}
	} else if level == "compact" {
		if desc, ok := t["description"].(string); ok {
			tool["description"] = compactSchemaText(desc, 80)
		}
	}
	switch level {
	case "full":
		if schema, ok := t["inputSchema"]; ok {
			if stripFull {
				tool["inputSchema"] = stripAnyInputSchema(schema)
			} else {
				tool["inputSchema"] = schema
			}
		}
		if ann, ok := t["annotations"]; ok {
			tool["annotations"] = ann
		}
	case "compact":
		if schema, ok := t["inputSchema"]; ok {
			tool["inputSchema"] = compactInputSchema(schema)
		}
	}
	return tool
}

func compactSchemaText(s string, maxLen int) string {
	s = strings.TrimSpace(s)
	if idx := strings.Index(s, ". "); idx > 0 && idx+1 <= maxLen {
		return s[:idx+1]
	}
	if len(s) <= maxLen {
		return s
	}
	if maxLen <= 3 {
		return s[:maxLen]
	}
	return strings.TrimSpace(s[:maxLen-3]) + "..."
}

func compactInputSchema(schema any) map[string]any {
	var raw map[string]any
	switch v := schema.(type) {
	case map[string]any:
		raw = v
	case json.RawMessage:
		_ = json.Unmarshal(v, &raw)
	case []byte:
		_ = json.Unmarshal(v, &raw)
	}
	if len(raw) == 0 {
		return map[string]any{"type": "object"}
	}
	out := map[string]any{}
	if typ, ok := raw["type"]; ok {
		out["type"] = typ
	}
	if req, ok := raw["required"]; ok {
		out["required"] = req
	}
	if props, ok := raw["properties"].(map[string]any); ok {
		compactProps := make(map[string]any, len(props))
		for k, pv := range props {
			pm, ok := pv.(map[string]any)
			if !ok {
				continue
			}
			cp := map[string]any{}
			if pt, ok := pm["type"]; ok {
				cp["type"] = pt
			}
			if en, ok := pm["enum"]; ok {
				cp["enum"] = en
			}
			if items, ok := pm["items"].(map[string]any); ok {
				if it, ok := items["type"]; ok {
					cp["items"] = map[string]any{"type": it}
				}
			}
			if pd, ok := pm["description"].(string); ok && pd != "" {
				cp["description"] = compactSchemaText(pd, 48)
			}
			compactProps[k] = cp
		}
		out["properties"] = compactProps
	}
	return out
}
