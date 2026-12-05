package gateway

import (
	"context"
	"errors"
	"fmt"
	"strings"
	"sync/atomic"
	"time"

	"github.com/anthony-chaudhary/fak/internal/abi"
	"github.com/anthony-chaudhary/fak/internal/agent"
	"github.com/anthony-chaudhary/fak/internal/cachemeta"
	"github.com/anthony-chaudhary/fak/internal/ctxmmu"
	"github.com/anthony-chaudhary/fak/internal/guardrsi"
	"github.com/anthony-chaudhary/fak/internal/vdso"
)

func (s *Server) admit(ctx context.Context, tool, rawResult, witness, traceID string) (wv WireVerdict, env *ResultEnvelope, err error) {
	wv, env, err = s.admitOp(ctx, "admit", tool, rawResult, witness, traceID)
	if err != nil {
		return wv, env, err
	}
	if wv.Kind == "QUARANTINE" {
		if rerr := s.resetEngineCacheAfterQuarantine(ctx, []ResultAdmission{{Verdict: wv}}); rerr != nil {
			return wv, env, fmt.Errorf("%w: %v", errEngineCacheReset, rerr)
		}
	}
	return wv, env, nil
}

var errEngineCacheReset = errors.New("engine cache reset failed")

func (s *Server) admitOp(ctx context.Context, operation, tool, rawResult, witness, traceID string) (wv WireVerdict, env *ResultEnvelope, err error) {
	return s.admitOpWithSeq(ctx, operation, tool, rawResult, witness, traceID, 0)
}

func (s *Server) admitOpWithSeq(ctx context.Context, operation, tool, rawResult, witness, traceID string, callSeq uint64) (wv WireVerdict, env *ResultEnvelope, err error) {
	start := time.Now()
	opTrace, opTool := traceID, tool
	defer func() {
		dur := time.Since(start)
		s.metrics.observeOperation(operation, wv, err, dur)
		s.logGatewayOperation(operation, opTrace, opTool, wv, err, dur)
	}()
	tc, err := s.buildCall(ctx, tool, "", false, witness, traceID)
	if err != nil {
		return WireVerdict{}, nil, err
	}
	if callSeq != 0 {
		tc.SeqNo = callSeq
	}
	opTrace, opTool = tc.TraceID, tc.Tool
	body := []byte(rawResult)
	if len(body) == 0 {
		body = []byte("{}")
	}
	ref, err := abi.ActiveResolver().Put(ctx, body)
	if err != nil {
		return WireVerdict{}, nil, fmt.Errorf("resolver: %w", err)
	}
	r := &abi.Result{Call: tc, Payload: ref, Status: abi.StatusOK, Meta: map[string]string{}}
	v := s.k.AdmitResult(ctx, tc, r)
	env = &ResultEnvelope{
		Status:  statusName(r.Status),
		Content: string(resolveBytes(ctx, r.Payload)),
		Meta:    r.Meta,
	}
	wv = renderVerdict(v, r.Meta)
	return wv, env, nil
}

func (s *Server) rememberOriginSeq(traceID, tool, rawArgs string, seq uint64) {
	if seq == 0 || traceID == "" || tool == "" {
		return
	}
	s.originSeqMu.Lock()
	if s.originSeq == nil {
		s.originSeq = map[string]uint64{}
	}
	if len(s.originSeq) >= maxResetHealthSessions {
		for k := range s.originSeq {
			delete(s.originSeq, k)
			break
		}
	}
	s.originSeq[originSeqKey(traceID, tool, rawArgs)] = seq
	s.originSeqMu.Unlock()
}

const gatewayOriginSeqBase uint64 = 1 << 63

func (s *Server) nextOriginSeq() uint64 {
	return gatewayOriginSeqBase | atomic.AddUint64(&s.originSeqNext, 1)
}

func (s *Server) rememberOriginSeqID(traceID, callID string, seq uint64) {
	if seq == 0 || traceID == "" || callID == "" {
		return
	}
	s.originSeqMu.Lock()
	if s.originSeqByID == nil {
		s.originSeqByID = map[string]uint64{}
	}
	if len(s.originSeqByID) >= maxResetHealthSessions {
		for k := range s.originSeqByID {
			delete(s.originSeqByID, k)
			break
		}
	}
	s.originSeqByID[originSeqIDKey(traceID, callID)] = seq
	s.originSeqMu.Unlock()
}

func (s *Server) originSeqFor(traceID string, call agent.ToolCall) uint64 {
	if traceID == "" {
		return 0
	}
	s.originSeqMu.Lock()
	if call.ID != "" {
		if seq := s.originSeqByID[originSeqIDKey(traceID, call.ID)]; seq != 0 {
			s.originSeqMu.Unlock()
			return seq
		}
	}
	seq := s.originSeq[originSeqKey(traceID, call.Function.Name, call.Function.Arguments)]
	s.originSeqMu.Unlock()
	return seq
}

func originSeqKey(traceID, tool, rawArgs string) string {
	if rawArgs == "" {
		rawArgs = "{}"
	}
	return traceID + "\x00" + tool + "\x00" + rawArgs
}

func originSeqIDKey(traceID, callID string) string {
	return traceID + "\x00id\x00" + callID
}

func (s *Server) admitInboundResults(ctx context.Context, messages []agent.Message, tools []agent.ToolDef, traceID string) ([]ResultAdmission, error) {
	s.metrics.recordInboundToolCallIDs(messages)
	if s.toolGuardOff {
		return nil, nil
	}
	var origContent []string
	for _, m := range messages {
		if m.Role == agent.RoleTool {
			origContent = make([]string, len(messages))
			for i := range messages {
				origContent[i] = messages[i].Content
			}
			break
		}
	}
	originByIdx := make([]agent.ToolCall, len(messages))
	hasOriginByIdx := make([]bool, len(messages))
	latestCall := make(map[string]agent.ToolCall)
	lastAssistant := -1
	for i, m := range messages {
		if m.Role == agent.RoleAssistant {
			lastAssistant = i
			for _, tcc := range m.ToolCalls {
				if tcc.ID == "" {
					continue
				}
				latestCall[tcc.ID] = tcc
			}
			continue
		}
		if m.Role == agent.RoleTool && m.ToolCallID != "" {
			originByIdx[i], hasOriginByIdx[i] = latestCall[m.ToolCallID]
		}
	}
	var admissions []ResultAdmission
	var observed []ObservedResult
	var quarantinedIdx []int
	for i := range messages {
		if messages[i].Role != agent.RoleTool {
			continue
		}
		tool := messages[i].Name
		origin, hasOrigin := originByIdx[i], hasOriginByIdx[i]
		if tool == "" && hasOrigin {
			tool = origin.Function.Name
		}
		if tool == "" {
			tool = "tool_result"
		}
		var originSeq uint64
		if hasOrigin {
			originSeq = s.originSeqFor(traceID, origin)
		}
		resultShape, shapeVerdict, shapeContent := resultContractAdmission(tool, tools, messages[i].Content)
		resultDigest := guardrsi.ArgsDigest(messages[i].Content)
		admitCtx := ctx
		if ctxmmu.OversizePagingSuppressedReason(ctx) == "" && i > lastAssistant {
			admitCtx = ctxmmu.WithOversizePagingSuppressed(ctx, ctxmmu.PagingSuppressedTrailingResult)
		}
		pagingOff := ctxmmu.OversizePagingSuppressedReason(admitCtx) != ""
		rec, fresh := s.admitLedger.admitPaging(traceID, messages[i].ToolCallID, resultDigest, pagingOff, func() (WireVerdict, string, bool) {
			if shapeVerdict != nil {
				return *shapeVerdict, shapeContent, true
			}
			wv, envlp, aerr := s.admitOpWithSeq(admitCtx, "proxy_admit", tool, messages[i].Content, "", traceID, originSeq)
			if aerr != nil {
				return WireVerdict{Kind: "QUARANTINE", Reason: "ADMIT_ERROR", Disposition: "TERMINAL"},
					`{"_quarantined":true,"boundary":"proxy","reason":"ADMIT_ERROR"}`, true
			}
			content, rewrote := messages[i].Content, false
			if envlp != nil && (wv.Kind == "QUARANTINE" || wv.Kind == "TRANSFORM") {
				content, rewrote = envlp.Content, true
			}
			if demoted, ok := subagentDoneVerdict(tool, messages[i].Content, wv); ok {
				wv = demoted
			}
			if messages[i].RefutesWitness != "" {
				s.revokeVDSOWitness(messages[i].RefutesWitness)
			}
			if s.vdsoProxyFill && isCleanResultAdmission(wv.Kind) {
				if hasOrigin {
					s.fillVDSOFromResult(ctx, origin, messages[i].Content, messages[i].Witness, traceID)
				}
			}
			if isCleanResultAdmission(wv.Kind) {
				if hasOrigin {
					s.reuseOffer(origin.Function.Name, origin.Function.Arguments, messages[i].Content)
				}
			}
			return wv, content, rewrote
		})
		wv := rec.verdict
		if rec.rewrote {
			messages[i].Content = rec.content
		}
		if wv.Kind == "QUARANTINE" && fresh {
			quarantinedIdx = append(quarantinedIdx, i)
		}
		adm := ResultAdmission{
			ToolCallID:   messages[i].ToolCallID,
			Tool:         tool,
			ResultDigest: resultDigest,
			Verdict:      wv,
			ResultShape:  resultShape,
			fresh:        fresh,
		}
		admissions = append(admissions, adm)
		observed = append(observed, ObservedResult{
			TraceID:      traceID,
			ToolCallID:   messages[i].ToolCallID,
			Tool:         tool,
			ResultDigest: resultDigest,
			Verdict:      wv.Kind,
			Content:      messages[i].Content,
		})
	}
	s.annotateResultLivelock(traceID, admissions)
	s.evictInKernelPoison(messages, origContent, quarantinedIdx, tools)
	if len(quarantinedIdx) > 0 {
		if err := s.resetEngineCacheAfterQuarantine(ctx, admissions); err != nil {
			return admissions, err
		}
	}
	s.observers.dispatch(ctx, observed)
	return admissions, nil
}

func (s *Server) fillVDSOFromResult(ctx context.Context, orig agent.ToolCall, result, witness, traceID string) {
	if strings.TrimSpace(witness) == "" {
		return
	}
	tool := orig.Function.Name
	if !readOnlyPrefix(tool) || vdso.IsWriteShaped(tool) {
		return
	}
	// A client fill must be principal-attributed (empty principal => shared global slice).
	if principalFromContext(ctx) == "" {
		return
	}
	args := orig.Function.Arguments
	if strings.TrimSpace(args) == "" {
		args = "{}"
	}
	c, err := s.buildCall(ctx, tool, args, true /*readOnly*/, witness, traceID)
	if err != nil {
		return
	}
	ref, err := abi.ActiveResolver().Put(ctx, []byte(result))
	if err != nil {
		return
	}
	r := &abi.Result{Call: c, Payload: ref, Status: abi.StatusOK, Meta: map[string]string{}}
	ev := abi.Event{Kind: abi.EvComplete, Call: c, Result: r}
	for _, em := range abi.EmittersFor(abi.EvComplete) {
		v, ok := em.(*vdso.VDSO)
		if !ok {
			continue
		}
		if v.Shareable(tool) {
			continue
		}
		v.Emit(ev)
	}
}

func (s *Server) evictInKernelPoison(messages []agent.Message, origContent []string, quarantinedIdx []int, tools []agent.ToolDef) {
	if len(quarantinedIdx) == 0 {
		return
	}
	prefixEv, hasPrefix := s.planner.(agent.PoisonEvictor)
	spanEv, hasSpan := s.planner.(agent.KVSpanEvictor)
	if !hasPrefix && !hasSpan {
		return
	}
	restored := make([]agent.Message, len(messages))
	copy(restored, messages)
	for i := range restored {
		if i < len(origContent) {
			restored[i].Content = origContent[i]
		}
	}
	for _, idx := range quarantinedIdx {
		if hasPrefix {
			if freed := prefixEv.EvictPoisoned(restored, idx, tools); freed > 0 {
				s.logf("gateway: in-kernel KV prefix evicted on tool-result quarantine msg=%d freed=%dtok", idx, freed)
			}
		}
		if hasSpan {
			if freed, exact := spanEv.EvictKVSpan(restored, idx, tools); freed > 0 {
				s.logf("gateway: in-kernel KV span evicted on tool-result quarantine msg=%d freed=%dpos reposition_exact=%v", idx, freed, exact)
			}
		}
	}
}

func (s *Server) resetEngineCacheAfterQuarantine(ctx context.Context, admissions []ResultAdmission) error {
	if s.engineCache == nil {
		return nil
	}
	for _, a := range admissions {
		if a.Verdict.Kind != "QUARANTINE" {
			continue
		}
		dirs := []cachemeta.ExternalInvalidationDirective{{
			Kind:      cachemeta.ExternalInvalidateKVSpan,
			Plane:     cachemeta.PlaneKVPrefix,
			Residency: cachemeta.Residency{Tier: cachemeta.TierRemote, Owner: string(s.engineCache.Engine)},
			Provider:  string(s.engineCache.Engine),
			Engine:    string(s.engineCache.Engine),
			Reason:    "proxy_tool_result_quarantine",
		}}
		res, err := s.engineCache.Invalidate(ctx, dirs)
		if err != nil {
			s.logf("gateway: engine cache reset failed after quarantined tool result: %v", err)
			return err
		}
		s.logf("gateway: engine cache reset engine=%s scope=%s directives=%d endpoint=%s",
			res.Engine, res.Scope, res.Directives, res.Endpoint)
		return nil
	}
	return nil
}

func (s *Server) revokeVDSOWitness(witness string) {
	witness = strings.TrimSpace(witness)
	if witness == "" {
		return
	}
	for _, em := range abi.EmittersFor(abi.EvComplete) {
		if v, ok := em.(*vdso.VDSO); ok {
			v.Revoke(witness)
		}
	}
}
