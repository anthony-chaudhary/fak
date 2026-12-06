package gateway

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"strings"
)

const fakControlMCPVersion = "2024-11-05"

type fakMCPRequest struct {
	JSONRPC string          `json:"jsonrpc"`
	ID      json.RawMessage `json:"id,omitempty"`
	Method  string          `json:"method"`
	Params  json.RawMessage `json:"params,omitempty"`
}

type fakMCPResponse struct {
	JSONRPC string          `json:"jsonrpc"`
	ID      json.RawMessage `json:"id"`
	Result  any             `json:"result,omitempty"`
	Error   *fakMCPRPCError `json:"error,omitempty"`
}

type fakMCPRPCError struct {
	Code    int    `json:"code"`
	Message string `json:"message"`
}

type fakMCPToolDef struct {
	Name        string         `json:"name"`
	Description string         `json:"description"`
	InputSchema map[string]any `json:"inputSchema"`
}

type fakMCPTextContent struct {
	Type string `json:"type"`
	Text string `json:"text"`
}

type fakMCPToolResult struct {
	Content           []fakMCPTextContent `json:"content"`
	StructuredContent any                 `json:"structuredContent,omitempty"`
	IsError           bool                `json:"isError"`
}

func (s *Server) handleFakControlMCP(w http.ResponseWriter, r *http.Request) {
	if !requireMethod(w, r, http.MethodPost) {
		return
	}
	body := http.MaxBytesReader(w, r.Body, 1<<20)
	defer body.Close()
	raw, err := io.ReadAll(body)
	if err != nil {
		writeJSON(w, http.StatusOK, fakMCPResponse{
			JSONRPC: "2.0",
			ID:      json.RawMessage("null"),
			Error:   &fakMCPRPCError{Code: -32700, Message: err.Error()},
		})
		return
	}
	var rpcReq fakMCPRequest
	if err := json.Unmarshal(raw, &rpcReq); err != nil {
		writeJSON(w, http.StatusOK, fakMCPResponse{
			JSONRPC: "2.0",
			ID:      json.RawMessage("null"),
			Error:   &fakMCPRPCError{Code: -32700, Message: err.Error()},
		})
		return
	}
	if rpcReq.JSONRPC != "2.0" || strings.TrimSpace(rpcReq.Method) == "" {
		id := rpcReq.ID
		if len(id) == 0 {
			id = json.RawMessage("null")
		}
		writeJSON(w, http.StatusOK, fakMCPResponse{
			JSONRPC: "2.0",
			ID:      id,
			Error:   &fakMCPRPCError{Code: -32600, Message: "invalid JSON-RPC 2.0 request"},
		})
		return
	}
	if len(rpcReq.ID) == 0 {
		w.WriteHeader(http.StatusAccepted)
		return
	}

	var (
		result any
		rpcErr *fakMCPRPCError
	)
	switch rpcReq.Method {
	case "initialize":
		result = map[string]any{
			"protocolVersion": fakControlMCPVersion,
			"capabilities":    map[string]any{"tools": map[string]any{}},
			"serverInfo":      map[string]any{"name": "fak-serve-control", "version": "1"},
		}
	case "ping":
		result = map[string]any{}
	case "tools/list":
		result = map[string]any{"tools": fakControlMCPToolDefs()}
	case "tools/call":
		result, rpcErr = s.handleFakControlMCPToolCall(r.Context(), rpcReq.Params)
	default:
		rpcErr = &fakMCPRPCError{Code: -32601, Message: fmt.Sprintf("method not found: %s", rpcReq.Method)}
	}
	writeJSON(w, http.StatusOK, fakMCPResponse{
		JSONRPC: "2.0",
		ID:      rpcReq.ID,
		Result:  result,
		Error:   rpcErr,
	})
}

func fakControlMCPToolDefs() []fakMCPToolDef {
	return []fakMCPToolDef{
		{
			Name:        "fak_events",
			Description: "Read recent structured watcher diagnostic events from the shared serve event ring.",
			InputSchema: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"since":     map[string]any{"type": "integer"},
					"subsystem": map[string]any{"type": "string"},
				},
			},
		},
		{
			Name:        "fak_watchers_status",
			Description: "Inspect installed serve watchers (route, kv, policy) and latest watcher event cursor.",
			InputSchema: map[string]any{"type": "object", "properties": map[string]any{}},
		},
		{
			Name:        "fak_route_reload",
			Description: "Force a route-manifest hot reload while preserving last-good serving state on rejection.",
			InputSchema: map[string]any{"type": "object", "properties": map[string]any{}},
		},
		{
			Name:        "fak_kv_reload",
			Description: "Trigger a KV prompt-set or session hot reload while preserving last-good serving state on rejection.",
			InputSchema: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"mode":            map[string]any{"type": "string"},
					"prompt_set_path": map[string]any{"type": "string"},
				},
			},
		},
		{
			Name:        "fak_policy_reload",
			Description: "Trigger a guard/policy hot reload while preserving last-good serving state on rejection.",
			InputSchema: map[string]any{"type": "object", "properties": map[string]any{}},
		},
	}
}

func (s *Server) handleFakControlMCPToolCall(ctx context.Context, rawParams json.RawMessage) (any, *fakMCPRPCError) {
	var params struct {
		Name      string          `json:"name"`
		Arguments json.RawMessage `json:"arguments,omitempty"`
	}
	if err := json.Unmarshal(rawParams, &params); err != nil {
		return nil, &fakMCPRPCError{Code: -32602, Message: "invalid tools/call params: " + err.Error()}
	}
	wrap := func(payload any, isErr bool) fakMCPToolResult {
		b, _ := json.Marshal(payload)
		return fakMCPToolResult{
			Content:           []fakMCPTextContent{{Type: "text", Text: string(b)}},
			StructuredContent: payload,
			IsError:           isErr,
		}
	}
	switch strings.TrimSpace(params.Name) {
	case "fak_events":
		var args struct {
			Since     uint64 `json:"since"`
			Subsystem string `json:"subsystem"`
		}
		if len(params.Arguments) > 0 {
			_ = json.Unmarshal(params.Arguments, &args)
		}
		events, cursor := s.WatcherEvents(args.Since, args.Subsystem)
		return wrap(map[string]any{"events": events, "cursor": cursor}, false), nil
	case "fak_watchers_status":
		_, cursor := s.WatcherEvents(0, "")
		kv := s.kvReloaderState()
		var kvStatus any
		if kv != nil {
			kvStatus = kv.Status()
		}
		return wrap(map[string]any{
			"route_watcher": s.routeWatcher.Load() != nil,
			"kv_reloader":   kv != nil,
			"kv_status":     kvStatus,
			"policy_reload": s.reloadPolicy != nil,
			"event_cursor":  cursor,
		}, false), nil
	case "fak_route_reload":
		rw := s.routeWatcher.Load()
		if rw == nil {
			return wrap(map[string]any{"error": "route watcher not configured"}, true), nil
		}
		ev := rw.Reload()
		payload := map[string]any{
			"path":                ev.Path,
			"changed":             ev.Changed,
			"reloaded":            ev.Reloaded,
			"reloads":             ev.Reloads,
			"rejects":             ev.Rejects,
			"last_good_preserved": true,
		}
		if ev.Err != nil {
			payload["error"] = ev.Err.Error()
			return wrap(payload, true), nil
		}
		return wrap(payload, false), nil
	case "fak_kv_reload":
		reloader := s.kvReloaderState()
		if reloader == nil {
			return wrap(map[string]any{"error": "kv reloader not configured"}, true), nil
		}
		var req KVReloadRequest
		if len(params.Arguments) > 0 {
			_ = json.Unmarshal(params.Arguments, &req)
		}
		status, err := reloader.Reload(ctx, req)
		payload := map[string]any{
			"status":              status,
			"last_good_preserved": true,
		}
		if err != nil {
			payload["error"] = err.Error()
			return wrap(payload, true), nil
		}
		return wrap(payload, false), nil
	case "fak_policy_reload":
		if s.reloadPolicy == nil {
			return wrap(map[string]any{"error": "policy reload not configured"}, true), nil
		}
		res, err := s.reloadPolicy(ctx)
		if err != nil {
			s.PublishWatcherEvent(WatcherEvent{
				Subsystem:         "guard",
				Status:            "rejected",
				Error:             err.Error(),
				LastGoodPreserved: true,
			})
			return wrap(map[string]any{"error": err.Error(), "last_good_preserved": true}, true), nil
		}
		s.PublishWatcherEvent(WatcherEvent{
			Subsystem:         "guard",
			Status:            "reloaded",
			Detail:            res.Summary,
			LastGoodPreserved: true,
		})
		return wrap(map[string]any{"result": res, "last_good_preserved": true}, false), nil
	default:
		return nil, &fakMCPRPCError{Code: -32602, Message: fmt.Sprintf("unknown tool: %s", params.Name)}
	}
}
