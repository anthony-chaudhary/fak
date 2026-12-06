package gateway

import (
	"context"
	"encoding/json"
	"fmt"
	"reflect"
	"sort"
	"strconv"
	"strings"
	"sync/atomic"
	"time"

	"github.com/anthony-chaudhary/fak/internal/abi"
	"github.com/anthony-chaudhary/fak/internal/agent"
	"github.com/anthony-chaudhary/fak/internal/ctxmmu"
	"github.com/anthony-chaudhary/fak/internal/guardrsi"
	"github.com/anthony-chaudhary/fak/internal/policy"
	"github.com/anthony-chaudhary/fak/internal/vdso"
)

func fastPathLookupReceipt(ctx context.Context, c *abi.ToolCall) (*abi.Result, bool, *vdso.LookupReceipt) {
	ctx, receipt := vdso.WithLookupReceipt(ctx)
	for _, fp := range abi.FastPaths() {
		if r, ok := fp.Lookup(ctx, c); ok {
			return r, true, receipt
		}
	}
	return nil, false, receipt
}

const ReasonLoopBodyUnwitnessed = "LOOP_DONE_UNWITNESSED"

func toolCallDropRefusal(comp *agent.Completion) (msg, code string, typed bool) {
	if comp == nil || comp.ToolCallsDroppedReason == abi.ReasonNone {
		return "", "", false
	}
	name := abi.ReasonName(comp.ToolCallsDroppedReason)
	if comp.ToolCallsDroppedReason == abi.ReasonOversize {
		detail := "the model's tool call was cut off by the output-token budget"
		if comp.Usage.CompletionTokens > 0 {
			detail += fmt.Sprintf("; reported usage: %d completion tokens", comp.Usage.CompletionTokens)
		}
		return "upstream tool-call format not recognized; refusing to skip adjudication (typed refusal: " + name + " — " + detail + "; raise max_tokens or split the call into smaller calls)", name, true
	}
	return "upstream tool-call format not recognized; refusing to skip adjudication (typed refusal: " + name + " — the model's tool call could not be formed into an adjudicable call)", name, true
}

func toolCallDropReasonName(comp *agent.Completion) string {
	if comp == nil {
		return abi.ReasonName(abi.ReasonNone)
	}
	return abi.ReasonName(comp.ToolCallsDroppedReason)
}

const ReasonLivelockFuse = "LIVELOCK_FUSE"

const ReasonSubagentDepthExceeded = "SUBAGENT_DEPTH_EXCEEDED"

const ReasonRestoreAffordanceUnadvertised = "RESTORE_AFFORDANCE_UNADVERTISED"

const ReasonRestoreAdjudicateError = "RESTORE_ADJUDICATE_ERROR"

func (s *Server) tryServeInlineRestore(ctx context.Context, tc, probeTC agent.ToolCall, idx int, argsDigest, reqTrace string, verdicts servedVerdicts) (servedLine string, adj *ToolAdjudication, hit, drop bool) {
	tool := tc.Function.Name
	if !isRestoreTool(tool) {
		return "", nil, false, false
	}
	var req ContextRestoreRequest
	if err := json.Unmarshal([]byte(tc.Function.Arguments), &req); err != nil || req.ID == "" {
		return "", nil, false, false
	}
	// Decline inline restore if client explicitly declared tools without a restore affordance (#2498).
	if advertised, wired := wireAdvertisesRestoreTool(ctx); wired && !advertised {
		return restoreAffordanceCorrection, &ToolAdjudication{
			ToolCallID: tc.ID,
			Tool:       tool,
			ArgsDigest: argsDigest,
			Admitted:   false,
			Verdict: WireVerdict{Kind: "DENY", Reason: ReasonRestoreAffordanceUnadvertised,
				By: "restore-affordance-gate", Disposition: "RETRYABLE"},
		}, false, false
	}
	if refusal := s.restoreExplicitDeny(ctx, probeTC, idx, argsDigest, reqTrace, verdicts); refusal != nil {
		return "", refusal, false, true
	}
	if req.TraceID == "" {
		req.TraceID = reqTrace
	}
	caller, _ := s.traceOwnerOf(reqTrace)
	res, err := s.restoreContext(caller, req)
	if err != nil {
		return "", nil, false, false
	}
	return fmt.Sprintf("[fak: restored context id=%s]\n%s", req.ID, res.Bytes), &ToolAdjudication{
		ToolCallID: tc.ID,
		Tool:       tool,
		ArgsDigest: argsDigest,
		Admitted:   true,
		Verdict:    WireVerdict{Kind: "ALLOW", Reason: "SERVED_INLINE", By: "restoreContext"},
	}, true, false
}

func (s *Server) tryServeInlineVDSO(ctx context.Context, tc, probeTC agent.ToolCall, idx int, argsDigest, reqTrace, probeArgs string, maxAgeMS int64, hasMaxAge bool, verdicts servedVerdicts) (servedLine string, adj *ToolAdjudication, hit, drop bool) {
	tool := tc.Function.Name
	if !readOnlyPrefix(tool) {
		return "", nil, false, false
	}
	c2, err := s.buildCall(ctx, tool, probeArgs, true, "", reqTrace)
	if err != nil {
		return "", nil, false, false
	}
	res, ok, proofReceipt := fastPathLookupReceipt(ctx, c2)
	proofSource := proofReceipt.Matches(res)
	if !ok || res == nil {
		return "", nil, false, false
	}
	if s.servedHitOverMaxAge(tool, res.Meta) || hitExceedsModelMaxAge(res.Meta, maxAgeMS, hasMaxAge) {
		return "", nil, false, false
	}
	body := resolveBytes(ctx, res.Payload)
	if _, held := ctxmmu.ScreenBytes(body); held {
		return "", nil, false, false
	}
	if serve, refusal := s.admitServedHit(ctx, probeTC, idx, argsDigest, reqTrace, verdicts); !serve {
		if refusal != nil {
			return "", refusal, false, true
		}
		return "", nil, false, false
	}
	if proofSource {
		FeatureActivationTrackerFromContext(ctx).RecordActivation(FeatureVDSO, FeatureOutcomeUsed)
		s.recordVDSOServeProof(ctx, c2, body, proofReceipt, res)
	}
	return servedToolLine(tool, body, res.Meta), &ToolAdjudication{
		ToolCallID: tc.ID,
		Tool:       tool,
		ArgsDigest: argsDigest,
		Admitted:   true,
		Verdict:    WireVerdict{Kind: "ALLOW", Reason: "SERVED_INLINE", By: "vdso"},
	}, true, false
}

func (s *Server) adjudicateProposedServed(ctx context.Context, calls []agent.ToolCall, reqTrace string) (kept []agent.ToolCall, adjs []ToolAdjudication, dropped int, servedText string, servedHits int) {
	if s.toolGuardOff {
		return calls, nil, 0, "", 0
	}
	if p := s.tracePrincipalOf(reqTrace); !p.IsHuman() {
		calls, _ = gateInboundAuthority(p, calls)
	}
	pass := make([]agent.ToolCall, 0, len(calls))
	passOrigin := make([]int, 0, len(calls))
	var served []string
	verdicts := servedVerdicts{}
	for i, tc := range calls {
		keep := func(c agent.ToolCall) {
			pass = append(pass, c)
			passOrigin = append(passOrigin, i)
		}
		tool := tc.Function.Name
		argsDigest := guardrsi.ArgsDigest(tc.Function.Arguments)
		if strings.EqualFold(tool, "read") && conflictingReadPathArguments(tc.Function.Arguments) {
			dropped++
			adjs = append(adjs, ToolAdjudication{ToolCallID: tc.ID, Tool: tool, ArgsDigest: argsDigest, Admitted: false,
				Verdict: WireVerdict{Kind: "DENY", Reason: "MALFORMED", Disposition: "RETRYABLE"}})
			continue
		}
		if ctx.Value(responsesRestoreContextKey{}) != nil && isRestoreTool(tool) {
			keep(tc)
			continue
		}
		forceFresh, maxAgeMS, hasMaxAge, reuseOnly, probeArgs := parseModelCacheControl(tc.Function.Arguments)
		if forceFresh {
			if probeArgs != tc.Function.Arguments {
				tc.Function.Arguments = probeArgs
			}
			keep(tc)
			continue
		}
		probeTC := tc
		probeTC.Function.Arguments = probeArgs
		missOrFallback := func() {
			if reuseOnly {
				served = append(served, fmt.Sprintf("[fak] %s (cache miss; _fak_reuse_only=true — skipped fresh execution; re-call without _fak_reuse_only to run fresh)", tool))
				adjs = append(adjs, ToolAdjudication{
					ToolCallID: tc.ID,
					Tool:       tool,
					ArgsDigest: argsDigest,
					Admitted:   true,
					Verdict:    WireVerdict{Kind: "ALLOW", Reason: "CACHE_MISS_SKIPPED", By: "model-cache-control"},
				})
				return
			}
			if probeArgs != tc.Function.Arguments {
				tc.Function.Arguments = probeArgs
			}
			keep(tc)
		}
		if s.subagentSpawnOperation(tool) {
			if probeArgs != tc.Function.Arguments {
				tc.Function.Arguments = probeArgs
			}
			keep(tc)
			continue
		}
		if body, meta, ok := s.reuseServe(ctx, tool, probeArgs); ok && !hitExceedsModelMaxAge(meta, maxAgeMS, hasMaxAge) {
			if serve, refusal := s.admitServedHit(ctx, probeTC, i, argsDigest, reqTrace, verdicts); !serve {
				if refusal != nil {
					dropped++
					adjs = append(adjs, *refusal)
				} else {
					missOrFallback()
				}
				continue
			}
			served = append(served, servedToolLine(tool, body, meta))
			servedHits++
			adjs = append(adjs, ToolAdjudication{ToolCallID: tc.ID, Tool: tool, ArgsDigest: argsDigest, Admitted: true,
				Verdict: WireVerdict{Kind: "ALLOW", Reason: "SERVED_INLINE", By: ReuseServedByVerdict}})
			continue
		}
		if line, adj, hit, drop := s.tryServeInlineRestore(ctx, tc, probeTC, i, argsDigest, reqTrace, verdicts); adj != nil {
			if drop {
				dropped++
			}
			if line != "" {
				served = append(served, line)
			}
			if hit {
				servedHits++
			}
			adjs = append(adjs, *adj)
			continue
		}
		if line, adj, hit, drop := s.tryServeInlineVDSO(ctx, tc, probeTC, i, argsDigest, reqTrace, probeArgs, maxAgeMS, hasMaxAge, verdicts); adj != nil {
			if drop {
				dropped++
			}
			if line != "" {
				served = append(served, line)
			}
			if hit {
				servedHits++
			}
			adjs = append(adjs, *adj)
			continue
		}
		missOrFallback()
	}
	kept, adjs2, passDropped := s.adjudicateProposedMemo(ctx, pass, passOrigin, reqTrace, verdicts)
	dropped += passDropped
	adjs = append(adjs, adjs2...)
	fusedIDs := s.annotateToolLivelock(reqTrace, adjs)
	if len(fusedIDs) > 0 {
		filtered := kept[:0]
		for _, tc := range kept {
			if _, fused := fusedIDs[tc.ID]; fused {
				dropped++
				continue
			}
			filtered = append(filtered, tc)
		}
		kept = filtered
	}
	if len(served) > 0 {
		servedText = strings.Join(served, "\n")
	}
	return kept, adjs, dropped, servedText, servedHits
}

func (s *Server) admitServedHit(ctx context.Context, tc agent.ToolCall, origin int, argsDigest, reqTrace string, verdicts servedVerdicts) (bool, *ToolAdjudication) {
	if s.k == nil {
		return false, nil
	}
	tool := advertisedClientToolName(ctx, tc.Function.Name)
	policyArgs := clientToolPolicyArguments(tool, tc.Function.Arguments)
	seq := s.nextOriginSeq()
	wv, repaired, from, gen, err := s.adjudicateWithSeqGen(ctx, tool, policyArgs, false, "", reqTrace, seq)
	if err != nil {
		return false, nil
	}
	verdicts.remember(origin, servedVerdict{tool: tool, policyArgs: policyArgs, wv: wv, repaired: repaired, seq: seq, from: from, gen: gen})
	switch wv.Kind {
	case "ALLOW":
		return true, nil
	case "TRANSFORM":
		if isDispatchRedirectTransform(wv) {
			return true, nil
		}
		return false, nil
	default:
		return false, &ToolAdjudication{ToolCallID: tc.ID, Tool: tool, ArgsDigest: argsDigest, Admitted: false, Verdict: wv}
	}
}

func (s *Server) restoreExplicitDeny(ctx context.Context, tc agent.ToolCall, origin int, argsDigest, reqTrace string, verdicts servedVerdicts) *ToolAdjudication {
	if s.k == nil {
		return nil
	}
	tool := advertisedClientToolName(ctx, tc.Function.Name)
	policyArgs := clientToolPolicyArguments(tool, tc.Function.Arguments)
	seq := s.nextOriginSeq()
	wv, repaired, from, gen, err := s.adjudicateWithSeqGen(ctx, tool, policyArgs, false, "", reqTrace, seq)
	if err != nil {
		if len(abi.Adjudicators()) > 0 {
			return &ToolAdjudication{ToolCallID: tc.ID, Tool: tool, ArgsDigest: argsDigest, Admitted: false,
				Verdict: WireVerdict{Kind: "DENY", Reason: ReasonRestoreAdjudicateError, By: "restore-explicit-deny"}}
		}
		return nil
	}
	verdicts.remember(origin, servedVerdict{tool: tool, policyArgs: policyArgs, wv: wv, repaired: repaired, seq: seq, from: from, gen: gen})
	if wv.Kind != "DENY" || wv.Reason != "POLICY_BLOCK" {
		return nil
	}
	return &ToolAdjudication{ToolCallID: tc.ID, Tool: tool, ArgsDigest: argsDigest, Admitted: false, Verdict: wv}
}

func isDispatchRedirectTransform(wv WireVerdict) bool {
	by := wv.By
	if kby := wv.Detail["kernel_by"]; kby != "" {
		by = kby
	}
	switch by {
	case "monitor/read_to_fak_read", "monitor/grep_to_fak_grep", "monitor/glob_to_fak_glob":
		return true
	}
	switch wv.Detail["autorepair"] {
	case "read_to_fak_read", "grep_to_fak_grep", "glob_to_fak_glob":
		return true
	default:
		return false
	}
}

const (
	fakFreshMarker     = "_fak_fresh"
	fakMaxAgeMSMarker  = "_fak_max_age_ms"
	fakReuseOnlyMarker = "_fak_reuse_only"
)

func servedToolLine(tool string, body []byte, meta map[string]string) string {
	suffix := "served from cache"
	if age, ok := cacheAgeLabel(meta); ok {
		suffix += ", ~" + age + " old; to force a fresh read, re-call with \"" + fakFreshMarker + "\": true"
	}
	return "[fak] " + tool + " (" + suffix + "): " + strings.TrimSpace(string(body))
}

func cacheAgeLabel(meta map[string]string) (string, bool) {
	if meta == nil {
		return "", false
	}
	ms, err := strconv.ParseInt(meta["age_ms"], 10, 64)
	if err != nil || ms < 0 {
		return "", false
	}
	d := time.Duration(ms) * time.Millisecond
	switch {
	case d < time.Minute:
		return strconv.Itoa(int(d.Seconds())) + "s", true
	case d < time.Hour:
		return strconv.Itoa(int(d.Minutes())) + "m", true
	default:
		return strconv.Itoa(int(d.Hours())) + "h", true
	}
}

func (s *Server) SetToolMaxAge(tool string, d time.Duration) {
	if s == nil || tool == "" {
		return
	}
	if d <= 0 {
		delete(s.maxAgeByTool, tool)
		return
	}
	if s.maxAgeByTool == nil {
		s.maxAgeByTool = map[string]time.Duration{}
	}
	s.maxAgeByTool[tool] = d
}

func (s *Server) servedHitOverMaxAge(tool string, meta map[string]string) bool {
	if s == nil || len(s.maxAgeByTool) == 0 {
		return false
	}
	max, ok := s.maxAgeByTool[tool]
	if !ok || max <= 0 {
		return false
	}
	ms, err := strconv.ParseInt(meta["age_ms"], 10, 64)
	if err != nil || ms < 0 {
		return false // no age surfaced (tier-1/3, or a non-vdso hit) ⇒ no ceiling applies
	}
	return time.Duration(ms)*time.Millisecond > max
}

func callRequestsFresh(args string) bool {
	if !strings.Contains(args, fakFreshMarker) {
		return false // fast reject: no substring, no parse
	}
	var m map[string]json.RawMessage
	if err := json.Unmarshal([]byte(args), &m); err != nil {
		return false
	}
	raw, ok := m[fakFreshMarker]
	if !ok {
		return false
	}
	var b bool
	return json.Unmarshal(raw, &b) == nil && b
}

func parseModelCacheControl(args string) (forceFresh bool, maxAgeMS int64, hasMaxAge bool, reuseOnly bool, strippedArgs string) {
	if !strings.Contains(args, fakFreshMarker) && !strings.Contains(args, fakMaxAgeMSMarker) && !strings.Contains(args, fakReuseOnlyMarker) {
		return false, 0, false, false, args
	}
	var m map[string]json.RawMessage
	if err := json.Unmarshal([]byte(args), &m); err != nil || m == nil {
		return false, 0, false, false, args
	}
	if raw, ok := m[fakFreshMarker]; ok {
		var b bool
		if json.Unmarshal(raw, &b) == nil && b {
			forceFresh = true
		}
	}
	rawMaxAge, hadMaxAgeKey := m[fakMaxAgeMSMarker]
	if hadMaxAgeKey && strings.TrimSpace(string(rawMaxAge)) != "null" {
		var v int64
		if json.Unmarshal(rawMaxAge, &v) == nil && v >= 0 {
			maxAgeMS = v
			hasMaxAge = true
			if v == 0 {
				forceFresh = true
			}
		}
	}
	rawReuseOnly, hadReuseOnlyKey := m[fakReuseOnlyMarker]
	if hadReuseOnlyKey {
		var b bool
		if json.Unmarshal(rawReuseOnly, &b) == nil && b {
			reuseOnly = true
		}
	}
	strippedArgs = args
	if hadMaxAgeKey || hadReuseOnlyKey {
		delete(m, fakMaxAgeMSMarker)
		delete(m, fakReuseOnlyMarker)
		if b, err := json.Marshal(m); err == nil {
			strippedArgs = string(b)
		}
	}
	return forceFresh, maxAgeMS, hasMaxAge, reuseOnly, strippedArgs
}

func hitExceedsModelMaxAge(meta map[string]string, maxAgeMS int64, hasMaxAge bool) bool {
	if !hasMaxAge || meta == nil {
		return false
	}
	ms, err := strconv.ParseInt(meta["age_ms"], 10, 64)
	if err != nil || ms < 0 {
		return false
	}
	return ms > maxAgeMS
}

func livelockObservationOf(trace string, a ToolAdjudication) guardrsi.LivelockObservation {
	return guardrsi.LivelockObservation{
		TraceID:     trace,
		Tool:        a.Tool,
		ArgsDigest:  a.ArgsDigest,
		Verdict:     a.Verdict.Kind,
		Reason:      a.Verdict.Reason,
		Disposition: a.Verdict.Disposition,
	}
}

func reusableCapabilityDiscovery(a ToolAdjudication) bool {
	if !a.Admitted || a.Verdict.Kind != "ALLOW" {
		return false
	}
	return a.Tool == "fak_capabilities" ||
		a.Tool == "mcp__fak__fak_capabilities" ||
		a.Tool == "mcp__fak_guard__fak_capabilities"
}

func (s *Server) annotateToolLivelock(trace string, adjs []ToolAdjudication) map[string]struct{} {
	if s == nil || trace == "" {
		return nil
	}
	s.livelockMu.Lock()
	if s.livelock == nil {
		s.livelock = guardrsi.NewLivelockDetector(guardrsi.DefaultLivelockThreshold)
	}
	type hit struct {
		idx int
		env guardrsi.LivelockEnvelope
	}
	var hits []hit
	sawObservation := false
	sawReusableDiscovery := false
	for i := range adjs {
		a := adjs[i]
		if reusableCapabilityDiscovery(a) {
			sawReusableDiscovery = true
			continue
		}
		switch {
		case a.Admitted && (a.Verdict.Kind == "ALLOW" || a.Verdict.Kind == "TRANSFORM") && a.Verdict.Reason != "SERVED_INLINE":
			sawObservation = true
			env, ok := s.livelock.ObserveAdmitted(livelockObservationOf(trace, a))
			if ok {
				hits = append(hits, hit{idx: i, env: env})
			}
			continue
		case a.Admitted || a.Verdict.Kind == "ALLOW" || a.Verdict.Kind == "TRANSFORM":
			continue
		}
		sawObservation = true
		env, ok := s.livelock.ObserveFailure(livelockObservationOf(trace, a))
		if ok {
			hits = append(hits, hit{idx: i, env: env})
		}
	}
	if !sawObservation && !sawReusableDiscovery {
		s.livelock.Clear(trace)
	}
	s.livelockMu.Unlock()

	var fused map[string]struct{}
	for _, h := range hits {
		env := h.env
		adjs[h.idx].Livelock = &env
		switch {
		case env.Fuse && adjs[h.idx].Admitted:
			disposition := "RETRYABLE"
			by := "livelock-fuse"
			if env.Escalate {
				disposition = "TERMINAL"
				by = "livelock-abort"
			}
			adjs[h.idx].Admitted = false
			adjs[h.idx].RepairedArguments = nil
			adjs[h.idx].Verdict = WireVerdict{
				Kind:        "DENY",
				Reason:      ReasonLivelockFuse,
				By:          by,
				Disposition: disposition,
			}
			if fused == nil {
				fused = map[string]struct{}{}
			}
			if id := adjs[h.idx].ToolCallID; id != "" {
				fused[id] = struct{}{}
			}
		case env.Escalate && !adjs[h.idx].Admitted:
			adjs[h.idx].Verdict.Disposition = "TERMINAL"
			adjs[h.idx].Verdict.By = "livelock-abort"
		}
	}
	return fused
}

func adjudicationOutcomeForTurn(adjs []ToolAdjudication, keptTools, servedTools int) adjudicationOutcomeSignal {
	if len(adjs) == 0 || keptTools > 0 || servedTools > 0 {
		return adjudicationOutcomeReset
	}
	sawRejected := false
	allRetryableFeedback := true
	for _, adj := range adjs {
		if adj.Admitted || adj.Verdict.Kind == "ALLOW" || adj.Verdict.Kind == "TRANSFORM" {
			return adjudicationOutcomeReset
		}
		sawRejected = true
		if !toolRejectionIsRetryableFeedback(adj.Verdict) {
			allRetryableFeedback = false
		}
	}
	if !sawRejected {
		return adjudicationOutcomeReset
	}
	if allRetryableFeedback {
		return adjudicationOutcomeToolFeedback
	}
	return adjudicationOutcomeDenyAll
}

func toolRejectionIsRetryableFeedback(v WireVerdict) bool {
	reason := strings.ToUpper(strings.TrimSpace(v.Reason))
	if reason == "MALFORMED" || reason == "MISROUTE" {
		return true
	}
	return strings.EqualFold(strings.TrimSpace(v.Disposition), "RETRYABLE")
}

func denyAllFingerprint(adjs []ToolAdjudication) string {
	seen := make(map[string]struct{}, len(adjs))
	pairs := make([]string, 0, len(adjs))
	for _, a := range adjs {
		if a.Admitted || a.Verdict.Kind == "ALLOW" || a.Verdict.Kind == "TRANSFORM" {
			continue
		}
		tool := strings.TrimSpace(a.Tool)
		reason := strings.ToUpper(strings.TrimSpace(a.Verdict.Reason))
		if tool == "" && reason == "" {
			continue
		}
		key := tool + "\x1f" + reason
		if _, ok := seen[key]; ok {
			continue
		}
		seen[key] = struct{}{}
		pairs = append(pairs, key)
	}
	sort.Strings(pairs)
	return strings.Join(pairs, "\x1e")
}

type servedVerdict struct {
	tool       string
	policyArgs string
	wv         WireVerdict
	repaired   string
	seq        uint64
	// from and gen bound the adjudication-generation span the probe occupied; see currentAt.
	from     uint64
	gen      uint64
	poisoned bool
}

type servedVerdicts map[int]servedVerdict

func (m servedVerdicts) remember(origin int, v servedVerdict) {
	if m == nil {
		return
	}
	if _, seen := m[origin]; seen {
		m[origin] = servedVerdict{poisoned: true}
		return
	}
	m[origin] = v
}

func (m servedVerdicts) take(origin int, tool, policyArgs string) (servedVerdict, bool) {
	v, ok := m[origin]
	if !ok {
		return servedVerdict{}, false
	}
	m[origin] = servedVerdict{poisoned: true}
	if v.poisoned || v.tool != tool || v.policyArgs != policyArgs {
		return servedVerdict{}, false
	}
	return v, true
}

func (s *Server) noteAdjudicationDone() uint64 {
	return atomic.AddUint64(&s.adjudicationGen, 1)
}

// adjudicationCount reads the current adjudication generation.
func (s *Server) adjudicationCount() uint64 {
	return atomic.LoadUint64(&s.adjudicationGen)
}

func (v servedVerdict) currentAt(gen uint64) bool {
	return !v.poisoned && v.gen == gen && v.from+1 == v.gen
}

func (s *Server) adjudicateProposed(ctx context.Context, calls []agent.ToolCall, reqTrace string) ([]agent.ToolCall, []ToolAdjudication, int) {
	return s.adjudicateProposedMemo(ctx, calls, nil, reqTrace, nil)
}

func (s *Server) adjudicateProposedMemo(ctx context.Context, calls []agent.ToolCall, origin []int, reqTrace string, verdicts servedVerdicts) ([]agent.ToolCall, []ToolAdjudication, int) {
	kept := make([]agent.ToolCall, 0, len(calls))
	adjs := make([]ToolAdjudication, 0, len(calls))
	dropped := 0
	now := time.Now()
	for i, tc := range calls {
		originalTool := tc.Function.Name
		tool := advertisedClientToolName(ctx, originalTool)
		tc.Function.Name = tool
		s.observePrunedToolProposal(reqTrace, originalTool)
		s.observeDeferredToolProposal(reqTrace, originalTool)
		argsDigest := guardrsi.ArgsDigest(tc.Function.Arguments)
		if conflictingClientToolArguments(tool, tc.Function.Arguments) {
			dropped++
			adjs = append(adjs, ToolAdjudication{ToolCallID: tc.ID, Tool: tool, ArgsDigest: argsDigest, Admitted: false,
				Verdict: WireVerdict{Kind: "DENY", Reason: "MALFORMED", Disposition: "RETRYABLE"}})
			continue
		}
		policyArguments := clientToolPolicyArguments(tool, tc.Function.Arguments)
		var seq uint64
		if wv, refused := s.subagentDepthRefusal(ctx, tool); refused {
			dropped++
			adjs = append(adjs, ToolAdjudication{ToolCallID: tc.ID, Tool: tool, ArgsDigest: argsDigest, Admitted: false,
				Verdict: wv})
			continue
		}
		var wv WireVerdict
		var repaired string
		var memo servedVerdict
		reused := false
		if verdicts != nil {
			memo, reused = verdicts.take(origin[i], tool, policyArguments)
			if reused && !memo.currentAt(s.adjudicationCount()) {
				// A sibling adjudicated after the probe: re-adjudicate rather than reuse.
				reused = false
			}
		}
		if reused {
			wv, repaired, seq = memo.wv, memo.repaired, memo.seq
		} else {
			seq = s.nextOriginSeq()
			var aerr error
			wv, repaired, aerr = s.adjudicateWithSeq(ctx, tool, policyArguments, false, "", reqTrace, seq)
			if aerr != nil {
				dropped++
				adjs = append(adjs, ToolAdjudication{ToolCallID: tc.ID, Tool: tool, ArgsDigest: argsDigest, Admitted: false,
					Verdict: WireVerdict{Kind: "DENY", Reason: "MALFORMED", Disposition: "RETRYABLE"}})
				continue
			}
		}
		adj := ToolAdjudication{ToolCallID: tc.ID, Tool: tool, ArgsDigest: argsDigest, Verdict: wv}
		switch wv.Kind {
		case "ALLOW":
			adj.Admitted = true
			tc.Function.Arguments = clientToolArguments(ctx, tool, tc.Function.Arguments, tc.Function.Arguments)
			s.rememberOriginSeqID(reqTrace, tc.ID, seq)
			s.rememberOriginSeq(reqTrace, tool, tc.Function.Arguments, seq)
			kept = append(kept, tc)
		case "TRANSFORM":
			adj.Admitted = true
			if repaired != "" {
				repaired = clientToolArguments(ctx, tool, tc.Function.Arguments, repaired)
				tc.Function.Arguments = repaired
				adj.RepairedArguments = json.RawMessage(repaired)
			}
			s.rememberOriginSeqID(reqTrace, tc.ID, seq)
			s.rememberOriginSeq(reqTrace, tool, tc.Function.Arguments, seq)
			kept = append(kept, tc)
		default:
			dropped++
		}
		adjs = append(adjs, adj)
		if adj.Admitted {
			s.activity.stampProposed(reqTrace, tool, now)
		}
	}
	return kept, adjs, dropped
}

func (s *Server) subagentDepthRefusal(ctx context.Context, tool string) (WireVerdict, bool) {
	if !s.subagentSpawnOperation(tool) {
		return WireVerdict{}, false
	}
	parentDepth := sessionDepthFrom(ctx)
	var rule *policy.SubagentDepthRule
	if pr := s.PolicyRuntime(); pr != nil {
		rule = pr.SubagentDepth
	}
	if err := rule.AdmitChildOf(parentDepth); err != nil {
		return WireVerdict{
			Kind:        "DENY",
			Reason:      ReasonSubagentDepthExceeded,
			By:          "subagent-depth-cap",
			Disposition: "RETRYABLE",
			Detail: map[string]string{
				"parent_depth": strconv.Itoa(parentDepth),
				"cap":          strconv.Itoa(rule.Cap()),
			},
		}, true
	}
	return WireVerdict{}, false
}

func withTextToolOffer(ctx context.Context, tools []agent.ToolDef) context.Context {
	counts := make(map[string]int, len(tools))
	for _, tool := range tools {
		counts[tool.Function.Name]++
	}
	return agent.WithTextToolExtension(ctx, func(name string) bool {
		if len(counts) == 0 {
			return false
		}
		if isRestoreTool(name) {
			return true
		}
		target := map[string]string{"read_file": "read", "edit_file": "edit", "write_file": "write"}[name]
		return target != "" && counts[target] == 1
	})
}

func (s *Server) withToolCallParseObserver(ctx context.Context) context.Context {
	m := s.metrics
	return agent.WithTextToolLiftObserver(ctx, func(dialect string, liftedCalls int) {
		if liftedCalls <= 0 {
			return
		}
		m.observeToolCallParse(toolCallParseOutcomeLifted, dialect, "")
	})
}

type clientToolSchemasContextKey struct{}

func withClientToolSchemas(ctx context.Context, tools []agent.ToolDef) context.Context {
	if len(tools) == 0 {
		return ctx
	}
	return context.WithValue(ctx, clientToolSchemasContextKey{}, tools)
}

const restoreAffordanceCorrection = "[fak] fak_context_restore is a tool call, not a shell command: " +
	"this session's tool list does not include it, so the call cannot be executed here. " +
	"The CLI spelling does not exist either — `fak-sync context restore` fails with unknown verb \"context\". " +
	"Do not retry the shell form; if a compaction tombstone advertised a restorable id, " +
	"the affordance is a tool call named fak_context_restore on a wire that offers it."

func wireAdvertisesRestoreTool(ctx context.Context) (advertised, wired bool) {
	tools, ok := ctx.Value(clientToolSchemasContextKey{}).([]agent.ToolDef)
	if !ok || len(tools) == 0 {
		return false, false
	}
	for _, t := range tools {
		if isRestoreTool(t.Function.Name) {
			return true, true
		}
	}
	return false, true
}

func clientToolArguments(ctx context.Context, tool, original, repaired string) string {
	var before, after map[string]json.RawMessage
	if json.Unmarshal([]byte(original), &before) != nil || json.Unmarshal([]byte(repaired), &after) != nil || after == nil {
		return repaired
	}
	groups := clientToolArgumentAliases(tool)
	if len(groups) == 0 || conflictingArgumentAliases(before, groups) {
		return repaired
	}
	if properties, bound, ambiguous := advertisedToolProperties(ctx, tool); bound {
		if ambiguous {
			return repaired
		}
		changed := false
		for _, aliases := range groups {
			declared := declaredArgumentAlias(properties, aliases)
			if declared == "" {
				return repaired
			}
			value, present, onlyAlias := argumentAliasValue(after, aliases)
			if !present {
				continue
			}
			if onlyAlias == declared {
				continue
			}
			for _, alias := range aliases {
				delete(after, alias)
			}
			after[declared] = value
			changed = true
		}
		if !changed {
			return repaired
		}
		if encoded, err := json.Marshal(after); err == nil {
			return string(encoded)
		}
		return repaired
	}
	if !strings.EqualFold(tool, "read") {
		return repaired
	}
	if _, canonical := before["file_path"]; canonical {
		return repaired
	}
	for _, alias := range []string{"filePath", "path"} {
		if _, present := before[alias]; !present {
			continue
		}
		if value, present := after["file_path"]; present {
			after[alias] = value
			delete(after, "file_path")
			if encoded, err := json.Marshal(after); err == nil {
				return string(encoded)
			}
		}
		break
	}
	return repaired
}

func clientReadArguments(ctx context.Context, tool, original, repaired string) string {
	return clientToolArguments(ctx, tool, original, repaired)
}

func advertisedClientToolName(ctx context.Context, source string) string {
	tools, _ := ctx.Value(clientToolSchemasContextKey{}).([]agent.ToolDef)
	for _, def := range tools {
		if def.Function.Name == source {
			return source
		}
	}
	targets := map[string]string{"read_file": "read", "edit_file": "edit", "write_file": "write"}
	target, ok := targets[source]
	if !ok {
		return source
	}
	count := 0
	for _, def := range tools {
		if def.Function.Name == target {
			count++
		}
	}
	if count == 1 {
		return target
	}
	return source
}

func advertisedToolProperties(ctx context.Context, tool string) (map[string]json.RawMessage, bool, bool) {
	tools, _ := ctx.Value(clientToolSchemasContextKey{}).([]agent.ToolDef)
	var properties map[string]json.RawMessage
	found := 0
	for _, def := range tools {
		if def.Function.Name != tool {
			continue
		}
		found++
		var schema struct {
			Properties map[string]json.RawMessage `json:"properties"`
		}
		if json.Unmarshal(def.Function.Parameters, &schema) != nil || schema.Properties == nil {
			return nil, true, true
		}
		properties = schema.Properties
	}
	return properties, found > 0, found > 1
}

func clientToolArgumentAliases(tool string) [][]string {
	switch {
	case strings.EqualFold(tool, "read"), strings.EqualFold(tool, "write"):
		return [][]string{{"file_path", "filePath", "path"}}
	case strings.EqualFold(tool, "edit"):
		return [][]string{
			{"file_path", "filePath", "path"},
			{"old_string", "oldString"},
			{"new_string", "newString"},
		}
	default:
		return nil
	}
}

func clientToolPolicyArguments(tool, raw string) string {
	var args map[string]json.RawMessage
	if json.Unmarshal([]byte(raw), &args) != nil || args == nil {
		return raw
	}
	changed := false
	for _, aliases := range clientToolArgumentAliases(tool) {
		value, present, _ := argumentAliasValue(args, aliases)
		if !present {
			continue
		}
		for _, alias := range aliases {
			if _, exists := args[alias]; exists {
				continue
			}
			args[alias] = value
			changed = true
		}
	}
	if !changed {
		return raw
	}
	if encoded, err := json.Marshal(args); err == nil {
		return string(encoded)
	}
	return raw
}

func declaredArgumentAlias(properties map[string]json.RawMessage, aliases []string) string {
	declared := ""
	for _, alias := range aliases {
		if _, ok := properties[alias]; !ok {
			continue
		}
		if declared != "" {
			return ""
		}
		declared = alias
	}
	return declared
}

func argumentAliasValue(args map[string]json.RawMessage, aliases []string) (json.RawMessage, bool, string) {
	found := ""
	count := 0
	var value json.RawMessage
	for _, alias := range aliases {
		candidate, ok := args[alias]
		if !ok {
			continue
		}
		if count == 0 {
			value = candidate
		}
		count++
		found = alias
	}
	if count != 1 {
		found = ""
	}
	return value, value != nil, found
}

func conflictingClientToolArguments(tool, raw string) bool {
	var args map[string]json.RawMessage
	if json.Unmarshal([]byte(raw), &args) != nil {
		return false
	}
	return conflictingArgumentAliases(args, clientToolArgumentAliases(tool))
}

func conflictingReadPathArguments(raw string) bool {
	return conflictingClientToolArguments("read", raw)
}

func conflictingArgumentAliases(args map[string]json.RawMessage, groups [][]string) bool {
	for _, aliases := range groups {
		if conflictingArgumentAliasGroup(args, aliases) {
			return true
		}
	}
	return false
}

func conflictingArgumentAliasGroup(args map[string]json.RawMessage, aliases []string) bool {
	var first json.RawMessage
	for _, key := range aliases {
		value, ok := args[key]
		if !ok {
			continue
		}
		if first == nil {
			first = value
			continue
		}
		var a, b any
		if json.Unmarshal(first, &a) != nil || json.Unmarshal(value, &b) != nil || !reflect.DeepEqual(a, b) {
			return true
		}
	}
	return false
}

func (s *Server) adjudicateProposedTurn(ctx context.Context, asst agent.Message, reqTrace string) (kept []agent.ToolCall, adjs []ToolAdjudication, dropped int, servedText string, servedHits int, bodyRefused bool) {
	kept, adjs, dropped, servedText, servedHits = s.adjudicateProposedServed(ctx, asst.ToolCalls, reqTrace)
	if !turnBodyClaimsCompletedEdit(asst.Content) || !turnHasAdmittedCall(adjs) || turnHasEffectCapableCall(kept) || (turnHasVerificationCall(asst.ToolCalls) && turnBodyIndicatesVerification(asst.Content)) {
		return kept, adjs, dropped, servedText, servedHits, false
	}
	residual := WireVerdict{
		Kind:        "RESIDUAL",
		Reason:      ReasonLoopBodyUnwitnessed,
		By:          "loop-body-witness",
		Disposition: "RETRYABLE",
	}
	for i := range adjs {
		if !adjs[i].Admitted {
			continue
		}
		if adjs[i].Verdict.Reason == "SERVED_INLINE" {
			servedHits--
		}
		adjs[i].Admitted = false
		adjs[i].Verdict = residual
		adjs[i].RepairedArguments = nil
		dropped++
	}
	servedText = ""
	if servedHits < 0 {
		servedHits = 0
	}
	return nil, adjs, dropped, servedText, servedHits, true
}

func turnBodyClaimsCompletedEdit(content string) bool {
	body := " " + strings.ToLower(strings.Join(strings.Fields(content), " ")) + " "
	if strings.TrimSpace(body) == "" {
		return false
	}
	if containsAnySubstring(body, []string{
		" changes are complete ",
		" edits are complete ",
		" file has been updated ",
		" file was updated ",
	}) {
		return true
	}
	if !turnBodyNamesEditableArtifact(body) {
		return false
	}
	return containsAnySubstring(body, []string{
		" i edited ",
		" i've edited ",
		" i have edited ",
		" i modified ",
		" i've modified ",
		" i have modified ",
		" i updated ",
		" i've updated ",
		" i have updated ",
		" i created ",
		" i deleted ",
		" i removed ",
		" i replaced ",
		" i renamed ",
		" i wrote ",
	})
}

// containsAnySubstring reports whether s contains at least one of subs.
func containsAnySubstring(s string, subs []string) bool {
	for _, sub := range subs {
		if strings.Contains(s, sub) {
			return true
		}
	}
	return false
}

func turnBodyNamesEditableArtifact(body string) bool {
	return containsAnySubstring(body, []string{
		" file ", " files ", " folder ", " directory ", " repo ", " code ",
		" readme", " doc ", " docs ", ".go", ".md", ".json", ".yaml", ".yml",
		".txt", ".ps1", ".sh", ".py", ".ts", ".tsx", ".js", ".jsx",
	})
}

func turnHasAdmittedCall(adjs []ToolAdjudication) bool {
	for _, adj := range adjs {
		if adj.Admitted {
			return true
		}
	}
	return false
}

func turnBodyIndicatesVerification(content string) bool {
	body := " " + strings.ToLower(strings.Join(strings.Fields(content), " ")) + " "
	return containsAnySubstring(body, []string{
		" verify", " check", " confirm", " inspect", " validate", " review",
		" let me read ", " now read ", " reading ", " test ", " tests ",
	})
}

func turnHasVerificationCall(calls []agent.ToolCall) bool {
	for _, tc := range calls {
		name := strings.ToLower(tc.Function.Name)
		if containsAnySubstring(name, []string{
			"read", "view", "grep", "glob", "diff", "test",
			"inspect", "vet", "lint", "list",
		}) {
			return true
		}
	}
	return false
}

func turnHasEffectCapableCall(calls []agent.ToolCall) bool {
	for _, tc := range calls {
		name := strings.ToLower(tc.Function.Name)
		if containsAnySubstring(name, []string{
			"write", "edit", "patch", "apply", "create", "delete", "remove",
			"replace", "rename", "move", "commit", "bash", "shell", "exec",
			"command", "python",
		}) {
			return true
		}
	}
	return false
}

func isRestoreTool(tool string) bool {
	return NormalizeToolName(tool) == "fak_context_restore"
}
