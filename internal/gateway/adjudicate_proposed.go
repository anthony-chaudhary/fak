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

// fastPathLookupReceipt probes the registered vDSO fast paths (the same
// abi.FastPaths() registry kernel.Submit consults) for a fresh cached answer,
// returning the first hit. It is the served-turn analogue of the kernel's
// fast-path loop — Lookup-only, so a miss executes nothing — and respects
// whichever vDSO instance the gateway wired. The returned receipt retains real
// vDSO provenance from the same lookup that supplies the response (the caller
// checks receipt.Matches(res)); consumers still enforce freshness and result
// gates.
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

// toolCallDropRefusal renders a dropped-but-typed tool call as a typed gateway
// refusal. When Completion.ToolCallsDroppedReason names a closed abi.ReasonCode,
// the refusal carries that token as the error `code` (so a client can branch on
// the closed vocabulary rather than parse prose) and a message naming the reason.
// It reports typed=false for ReasonNone — the generic unparseable-upstream-format
// case, whose historical opaque message is preserved. This is the #2088 fix: an
// empty-`properties` forced tool schema used to surface as an opaque 502 because
// the runtime could not synthesize the forced call; it now surfaces as a typed
// MALFORMED refusal.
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

// toolCallDropReasonName is the log-only companion to toolCallDropRefusal: the
// closed reason name, or NONE when unspecified.
func toolCallDropReasonName(comp *agent.Completion) string {
	if comp == nil {
		return abi.ReasonName(abi.ReasonNone)
	}
	return abi.ReasonName(comp.ToolCallsDroppedReason)
}

// ReasonLivelockFuse is the refusal reason stamped when the livelock hard fuse
// converts a repeated admitted call into a denial. It is RETRYABLE per-tool feedback
// (the model can make progress by changing approach), never a deny-all session stop.
const ReasonLivelockFuse = "LIVELOCK_FUSE"

// ReasonSubagentDepthExceeded is the refusal reason stamped when a spawn-shaped tool
// is proposed by a session whose child would exceed policy.SubagentDepthRule (#12631).
// It is RETRYABLE per-tool feedback: the model can decompose the work instead of
// recursing, and the refusal never reaches the wire (Admitted:false => dropped).
const ReasonSubagentDepthExceeded = "SUBAGENT_DEPTH_EXCEEDED"

// ReasonRestoreAffordanceUnadvertised is the wire-affordance gate's (#2498) decline
// reason: the active client wire declares tools but carries no restore tool def, so
// the restore call cannot be executed on this wire. RETRYABLE per-tool feedback —
// the model can re-address the affordance correctly (or drop the call) next turn.
const ReasonRestoreAffordanceUnadvertised = "RESTORE_AFFORDANCE_UNADVERTISED"

// ReasonRestoreAdjudicateError is the explicit-deny gate's fail-closed refusal: an
// adjudicate error on a restore call while an operator rule is configured. A
// configured rule the gateway cannot evaluate must not be read as "no deny", so the
// restore is refused with this typed reason rather than served.
const ReasonRestoreAdjudicateError = "RESTORE_ADJUDICATE_ERROR"

// adjudicateProposedServed is the served-turn vDSO fast path (issue: vDSO live in
// the hot path). It is adjudicateProposed plus a vDSO Lookup probe FIRST for every
// read-only-shaped proposed call: on a fresh cache hit the answer is served LOCALLY
// (no engine round-trip, no client re-execution) and folded into servedText, and the
// call is dropped from kept. On a miss it is byte-identical to adjudicateProposed —
// the call falls through to the normal adjudicate -> k.Decide -> return-to-client path.
//
// Why a direct vdso.Default.Lookup and not k.Syscall: Submit would dispatch to an
// engine (which the proxy does not own for a client's arbitrary tools), store a
// pending call, and bump the kernel VDSOHits counter. We want ONLY the fast-path
// probe: Lookup executes nothing on a miss (vdso.go) and a hit equals a fresh call
// (world-versioned + integrity-gated). Served bytes are screened through
// ctxmmu.ScreenBytes before folding, so a poisoned cache entry can never enter the
// model-visible transcript as prose.
//
// The three result buckets are DISJOINT: a call is in exactly one of kept (survives
// to the wire as tool_use), dropped (denied), or servedHits (answered inline). A
// served hit is NOT a surviving tool call, so the caller's stop-reason logic (keyed
// on len(kept)) collapses a fully-served turn to end_turn/stop correctly, and the
// deny-all guard must exclude servedHits (a served turn is a SUCCESS, not a deny).
func (s *Server) adjudicateProposedServed(ctx context.Context, calls []agent.ToolCall, reqTrace string) (kept []agent.ToolCall, adjs []ToolAdjudication, dropped int, servedText string, servedHits int) {
	// RAW PASS-THROUGH (ToolGuard off, #14327): the router intercepts nothing —
	// every proposed call reaches the client unadjudicated, no vDSO/reuse probe
	// runs, and the kernel Decide fold never starts. Zero interception processing.
	// That deliberately includes the Responses-restore branch and the
	// principal-authority gate below: raw mode makes the router a dumb pipe, and
	// the client harness owns safety.
	if s.toolGuardOff {
		return calls, nil, 0, "", 0
	}
	// PRINCIPAL AUTHORITY FLOOR (#2412): before any adjudication (or vDSO fast-path
	// probe), type-check the turn's authority-consuming acts against the inbound
	// principal. A confirmation token is a consent-shaped act, honored only under the
	// human principal; a peer-agent / timer / network-tool / unknown turn has it
	// stripped here, so the underlying irreversible call falls back to its
	// REQUIRE_WITNESS hold instead of being waved through by a relayed approval. The
	// human principal (the common direct-wire default) is a no-op passthrough.
	if p := s.tracePrincipalOf(reqTrace); !p.IsHuman() {
		calls, _ = gateInboundAuthority(p, calls)
	}
	pass := make([]agent.ToolCall, 0, len(calls))
	// passOrigin[k] is the position in calls of pass[k]. That position is the call's
	// memo identity (#3947): tool-call ids are model-supplied and may be empty or reused,
	// so only the exact call that was probed can reuse its own served-hit verdict.
	passOrigin := make([]int, 0, len(calls))
	var served []string
	// verdicts is the per-turn memo of adjudications a served-hit probe already ran
	// (#3947), keyed by call position: a call that falls through to adjudicateProposed
	// reuses the verdict of its own probe and of no other call.
	verdicts := servedVerdicts{}
	for i, tc := range calls {
		// keep queues this call for the ordinary adjudication path, tagged with its
		// position so the memo lookup there names this exact call.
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
		// Responses consumes gateway-owned restores as structured model input.
		// Client-owned restores retain their call ID and ordinary MCP execution;
		// converting either kind into assistant prose would terminate the task.
		if ctx.Value(responsesRestoreContextKey{}) != nil && isRestoreTool(tool) {
			keep(tc)
			continue
		}
		// Force-fresh / model cache-control directives (#_fak_fresh, _fak_max_age_ms, _fak_reuse_only):
		// - _fak_fresh: true (or _fak_max_age_ms: 0) bypasses the cache probe and runs fresh.
		// - _fak_max_age_ms: N rejects any cached hit older than N ms.
		// - _fak_reuse_only: true serves from cache if available and fresh, or skips live execution on miss.
		forceFresh, maxAgeMS, hasMaxAge, reuseOnly, probeArgs := parseModelCacheControl(tc.Function.Arguments)
		if forceFresh {
			if probeArgs != tc.Function.Arguments {
				tc.Function.Arguments = probeArgs
			}
			keep(tc)
			continue
		}
		// The served-hit probe keys its memo on the directive-stripped arguments, the same
		// arguments the fall-through adjudicates, so the memo lookup can match (#3947).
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
		// Child creation must reach ordinary adjudication, including its depth
		// cap, even when a namespace looks read-only or reuse sees read-shaped
		// arguments. Non-spawn reads such as list_agents remain cache-eligible.
		if s.subagentSpawnOperation(tool) {
			if probeArgs != tc.Function.Arguments {
				tc.Function.Arguments = probeArgs
			}
			keep(tc)
			continue
		}
		// TOOLPROC REUSE PROBE (#5119) — the content-keyed twin of the vDSO name probe
		// below, and the live caller internal/gateway/toolproc_reuse.go was written to
		// have. It keys on the command CONTENT (`read:<path>@<digest>` / `query:<canon>`)
		// rather than the tool NAME, so it reaches exactly the family readOnlyPrefix
		// cannot match — native Read/Bash/Grep, where the name gate serves 0 for a
		// structural reason (served_inline_guardtrace_test.go measures it).
		//
		// It runs BEFORE the vDSO probe because it is the stricter of the two where they
		// overlap (a `read_file`-shaped name): it serves an immutable read only under a
		// content digest witnessed RIGHT NOW, whereas a vDSO tier-2 hit may be stale by
		// up to its max-age ceiling. Unarmed — the default — reuseServe is one lock-free
		// map probe and a nil check, so the pre-#5119 path stays byte-identical.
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
		if isRestoreTool(tool) {
			var req ContextRestoreRequest
			if err := json.Unmarshal([]byte(tc.Function.Arguments), &req); err == nil && req.ID != "" {
				// WIRE-AFFORDANCE GATE (#2498): a restore call may be served inline ONLY
				// when the active client wire actually advertises the restore affordance —
				// i.e. the request's declared tools (the withClientToolSchemas ctx value
				// the chat wire rides req.Tools into) carry a restore tool def. On a wire
				// that declares tools but no restore tool (the pi openai-completions
				// shape: no MCP tools, shrink levers inert), serving the banner fabricated
				// a success for an affordance the model could only reach by mis-spelling
				// it as a shell command — the observed `fak-sync context restore <handle>`
				// loop that repeated ~40 times. The gate declines BEFORE restoreContext
				// runs, so the compaction-restore counter never counts a restore no wire
				// could act on, and the model gets a correction naming the real affordance
				// instead of a fabricated banner. The Responses-restore pass-through above
				// is untouched: it consumes restores as structured model input and never
				// reaches this branch.
				//
				// Fallback: when the ctx carries NO client-tool schemas at all (the
				// direct-call shape the reproducer tests exercise, and every wire that
				// does not ride req.Tools into ctx — the Anthropic guard passthrough among
				// them), the gate stays silent and the historical serve behavior stands.
				// An ABSENT tools list is not evidence of a missing affordance; only an
				// EXPLICIT tools list lacking a restore def declines.
				//
				// The decline is NOT a served-inline hit: the correction rides the served
				// slice as prose (applyAdjudicatedTurn folds any non-empty servedText into
				// assistant content), but servedHits stays flat so the correction never
				// inflates cache_attribution.fak_inline_served_calls, and the adjudication
				// is a structured RETRYABLE DENY, not an ALLOW. restoreContext is never
				// reached on this path, so CompactionRestoredTurns stays flat too.
				if advertised, wired := wireAdvertisesRestoreTool(ctx); wired && !advertised {
					served = append(served, restoreAffordanceCorrection)
					adjs = append(adjs, ToolAdjudication{
						ToolCallID: tc.ID,
						Tool:       tool,
						ArgsDigest: argsDigest,
						Admitted:   false,
						Verdict: WireVerdict{Kind: "DENY", Reason: ReasonRestoreAffordanceUnadvertised,
							By: "restore-affordance-gate", Disposition: "RETRYABLE"},
					})
					continue
				}
				// EXPLICIT-DENY GATE (#3941): an operator Deny rule that names the restore
				// tool binds the inline serve (deny wins). Only the explicit POLICY_BLOCK
				// verdict refuses here; the default posture's DEFAULT_DENY fall-through does
				// not, so restores stay served on the default-open floor. The refusal is a
				// dropped adjudication and restoreContext never runs.
				if refusal := s.restoreExplicitDeny(ctx, probeTC, i, argsDigest, reqTrace, verdicts); refusal != nil {
					dropped++
					adjs = append(adjs, *refusal)
					continue
				}
				if req.TraceID == "" {
					req.TraceID = reqTrace
				}
				caller, _ := s.traceOwnerOf(reqTrace)
				res, err := s.restoreContext(caller, req)
				if err == nil {
					served = append(served, fmt.Sprintf("[fak: restored context id=%s]\n%s", req.ID, res.Bytes))
					servedHits++
					adjs = append(adjs, ToolAdjudication{
						ToolCallID: tc.ID,
						Tool:       tool,
						ArgsDigest: argsDigest,
						Admitted:   true,
						Verdict:    WireVerdict{Kind: "ALLOW", Reason: "SERVED_INLINE", By: "restoreContext"},
					})
					continue
				}
			}
		}
		// vDSO-eligible iff the tool name is read-only-shaped (the same readOnlyPrefix
		// gate buildCall uses to stamp readOnlyHint+idempotentHint). A write-shaped tool
		// is never probed; vdso.Lookup's own destructive gate is the backstop.
		if !readOnlyPrefix(tool) {
			missOrFallback()
			continue
		}
		c2, err := s.buildCall(ctx, tool, probeArgs, true, "", reqTrace)
		if err != nil {
			missOrFallback()
			continue
		}
		// Probe the SAME registered fast paths the kernel consults in Submit
		// (abi.FastPaths() -> the wired vDSO), not vdso.Default directly, so the seam
		// respects whatever instance the gateway wired (production vdso.Default, or a
		// fresh per-test vDSO). A miss returns ok=false and executes nothing.
		res, ok, proofReceipt := fastPathLookupReceipt(ctx, c2)
		proofSource := proofReceipt.Matches(res)
		if !ok || res == nil {
			missOrFallback() // miss -> normal adjudication path (or skip if _fak_reuse_only)
			continue
		}
		// Operator TTL ceiling (#1349) + model max-age directive (_fak_max_age_ms):
		// if either ceiling is exceeded, decline the inline serve.
		if s.servedHitOverMaxAge(tool, res.Meta) || hitExceedsModelMaxAge(res.Meta, maxAgeMS, hasMaxAge) {
			missOrFallback()
			continue
		}
		body := resolveBytes(ctx, res.Payload)
		// Never fold a poisoned cache entry into context as prose. If the served bytes
		// trip the screen, drop the served hit and let the call go through normal
		// adjudication instead (fail-safe: behave as a miss).
		if _, held := ctxmmu.ScreenBytes(body); held {
			missOrFallback()
			continue
		}
		if serve, refusal := s.admitServedHit(ctx, probeTC, i, argsDigest, reqTrace, verdicts); !serve {
			if refusal != nil {
				dropped++
				adjs = append(adjs, *refusal)
			} else {
				missOrFallback()
			}
			continue
		}
		served = append(served, servedToolLine(tool, body, res.Meta))
		servedHits++
		if proofSource {
			FeatureActivationTrackerFromContext(ctx).RecordActivation(FeatureVDSO, FeatureOutcomeUsed)
			s.recordVDSOServeProof(ctx, c2, body, proofReceipt, res)
		}
		adjs = append(adjs, ToolAdjudication{ToolCallID: tc.ID, Tool: tool, ArgsDigest: argsDigest, Admitted: true,
			Verdict: WireVerdict{Kind: "ALLOW", Reason: "SERVED_INLINE", By: "vdso"}})
	}
	kept, adjs2, passDropped := s.adjudicateProposedMemo(ctx, pass, passOrigin, reqTrace, verdicts)
	dropped += passDropped
	adjs = append(adjs, adjs2...)
	fusedIDs := s.annotateToolLivelock(reqTrace, adjs)
	// A fused call had its adjudication flipped to DENY above, but it is still sitting
	// in `kept` (adjudicateProposed admitted it before the fuse ran). Drop it here so it
	// never reaches the wire — the fuse is only real if the call actually stops.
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

// admitServedHit folds this server's current adjudicator chain over a call a
// cache seam is about to answer inline: cached bytes were admitted under some
// earlier policy or another server's chain, so they prove nothing about this
// call now. Plain ALLOW serves, and transparent dispatch-shape redirects
// (monitor/*_to_fak_*, emitted only after the floor already allowed the call)
// also serve because no backend engine dispatch occurs on a local hit. A refusal
// is returned for the caller to record as dropped; any other TRANSFORM (secret
// redaction, command sidestep) or build error returns (false, nil) so the call
// takes the ordinary adjudicateProposed path, which owns repaired arguments and
// MALFORMED handling.
func (s *Server) admitServedHit(ctx context.Context, tc agent.ToolCall, origin int, argsDigest, reqTrace string, verdicts servedVerdicts) (bool, *ToolAdjudication) {
	if s.k == nil {
		return false, nil
	}
	tool := advertisedClientToolName(ctx, tc.Function.Name)
	policyArgs := clientToolPolicyArguments(tool, tc.Function.Arguments)
	// The probe takes its own sequence number and hands it to the adjudicator. A
	// fall-through that reuses this verdict records that same number (#3947).
	seq := s.nextOriginSeq()
	wv, repaired, from, gen, err := s.adjudicateWithSeqGen(ctx, tool, policyArgs, false, "", reqTrace, seq)
	if err != nil {
		return false, nil
	}
	// Remember the verdict this probe paid for, keyed by this call's position. A
	// non-serving TRANSFORM falls through to adjudicateProposed, which must reuse it.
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

// restoreExplicitDeny returns a refusal when an explicit operator Deny (POLICY_BLOCK)
// binds a fak_context_restore call that would otherwise be served inline. Any other
// verdict, including the default-posture DEFAULT_DENY, returns nil so the restore
// serve proceeds as before. An adjudication error fails CLOSED when an adjudicator
// is configured: the error may hide an operator Deny, so the restore is refused with
// ReasonRestoreAdjudicateError. With no adjudicator registered there is no rule to
// bind and the restore keeps serving.
//
// The verdict is remembered in verdicts (#3949): when the inline serve fails and the
// call falls through to adjudicateProposed, that path reuses this verdict instead of
// adjudicating the same call a second time.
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

// isDispatchRedirectTransform reports whether a TRANSFORM verdict is solely a
// host->fak_* dispatch redirect emitted after the floor already allowed the call.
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

// fakFreshMarker is the reserved arg key the served-cache line tells the model to set
// to force a fresh read. It is namespaced under "_fak_" so it cannot collide with a real
// tool argument (no real tool defines a leading-underscore _fak_-prefixed param).
const (
	fakFreshMarker     = "_fak_fresh"
	fakMaxAgeMSMarker  = "_fak_max_age_ms"
	fakReuseOnlyMarker = "_fak_reuse_only"
)

// servedToolLine renders one vDSO-served tool result as an assistant-text line — the
// only wire-valid surface for a locally-served answer (a tool_result block is a
// user-turn block, illegal in an assistant response). The model's next turn reads it
// as the assistant's own statement of the tool's result. When the hit carries an age
// (tier-2 only), the line names how stale the read is AND how to force a fresh one, so
// the model can decide for itself whether the cached value is good enough.
func servedToolLine(tool string, body []byte, meta map[string]string) string {
	suffix := "served from cache"
	if age, ok := cacheAgeLabel(meta); ok {
		suffix += ", ~" + age + " old; to force a fresh read, re-call with \"" + fakFreshMarker + "\": true"
	}
	return "[fak] " + tool + " (" + suffix + "): " + strings.TrimSpace(string(body))
}

// cacheAgeLabel turns a tier-2 hit's age_ms into a coarse human/model label ("3m", "45s").
// ok=false when no age_ms is present (tier-1 pure / tier-3 static hits, or a non-vdso
// caller), so the line renders WITHOUT an age clause — byte-identical to the pre-age text.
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

// SetToolMaxAge sets the operator's served-read freshness ceiling for one tool (#1349):
// a vDSO tier-2 hit older than d is declined inline and runs fresh (see
// servedHitOverMaxAge). A zero/negative d removes the ceiling. It is a wiring-time seam
// (the same inject-after-New posture as the other host-set knobs) — set it before Serve
// accepts turns; the served path reads maxAgeByTool without a lock.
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

// servedHitOverMaxAge reports whether a tier-2 served hit for tool exceeds the tool's
// configured max-age ceiling (#1349) — the deterministic gate adjudicateProposedServed
// uses to decline an over-age inline serve. It is fail-open by construction: no config
// for the tool, a non-positive ceiling, or a hit that carries no age (tier-1 pure /
// tier-3 static, which recompute every hit and so have no staleness) all return false,
// leaving the served path byte-identical to today. Only a tool WITH a positive ceiling
// AND a hit whose age_ms strictly exceeds it declines the serve.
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

// callRequestsFresh reports whether the proposed call's JSON args set _fak_fresh truthy —
// the model's signal to bypass the served-inline cache and run the tool for real. A
// non-JSON or unparseable args blob is treated as NO marker (today's behavior), so a model
// that ignores the affordance gets exactly today's served-inline path.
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

// parseModelCacheControl parses the reserved _fak_* cache-control directives from a
// proposed tool call's JSON arguments, returning the parsed directives and strippedArgs
// (with _fak_max_age_ms and _fak_reuse_only removed when present; _fak_fresh is
// preserved for existing caller compatibility).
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

// hitExceedsModelMaxAge reports whether a served cache hit's age_ms strictly exceeds the
// model-requested maxAgeMS bound. Hits without a valid non-negative age_ms (e.g.
// digest-verified immutable reads) pass unless maxAgeMS == 0 already forced fresh.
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

// livelockObservationOf builds the livelock observation for one adjudicated tool
// call — the identical field-fill the admitted and failed observation paths both
// record.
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

// reusableCapabilityDiscovery reports the exact tool identities through
// which fak's MCP capabilities operation reaches adjudication. That operation is
// side-effect-free and its MCP implementation bounds successful-result reuse, so
// applying the generic call-level livelock advisory as well only spams the model.
// Exact identities are intentional: another discovery tool, another MCP server,
// or any stateful call keeps the generic detector.
func reusableCapabilityDiscovery(a ToolAdjudication) bool {
	if !a.Admitted || a.Verdict.Kind != "ALLOW" {
		return false
	}
	return a.Tool == "fak_capabilities" ||
		a.Tool == "mcp__fak__fak_capabilities" ||
		a.Tool == "mcp__fak_guard__fak_capabilities"
}

// annotateToolLivelock attaches the livelock envelope to each repeated adjudication
// and, when an admitted call's envelope has armed the hard Fuse, converts that call
// into a retryable DENY in place. It returns the set of tool-call IDs it fused so the
// caller can drop them from the kept slice (they were admitted before the fuse ran).
//
// KNOWN BOUND (ticket #2498 DoD): the livelock/advisory path observes only calls the
// guard adjudicated. A client-executed tool (e.g. pi's bash) fails CLIENT-side — the
// failure surfaces in the client's next tool-result message, never as a guard
// adjudication — so the fuse cannot fire on it. This is a documented bound,
// deliberately not fixed here: teaching the fuse about every client-executed tool is
// out of scope per the ticket's gold-plating boundary. The wire-affordance gate
// (adjudicateProposedServed, RESTORE_AFFORDANCE_UNADVERTISED) is the fix for the
// restore-shaped instance of that blindness: it declines the unexecutable restore
// call at the guard, where the livelock detector CAN see the repeat, instead of
// letting the model loop on a shell spelling the guard never observes fail.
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
			// Ignore rather than clear: interleaving a cached discovery call must
			// not reset a stateful tool's generic livelock run.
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
		// Hard fuse: an ADMITTED call that has repeated identically past the fuse count
		// has ignored every advisory note. Admitting it again just burns tokens on a loop
		// the model won't leave on its own, so convert it into a real refusal here. The
		// refusal is retryable per-tool feedback (not a deny-all session stop): the
		// existing adjudicationNote machinery renders LIVELOCK_FUSE as "fak refused this
		// repeated call", which is the structural break the advisory note alone never was.
		//
		// Terminal escalation: once the run passes the ABORT count (env.Escalate), even
		// the retryable fuse has been ignored turn after turn — the model keeps
		// re-proposing the identical call and the auto-continue burns tokens without end
		// (worker #2704: an identical Bash call fused at 6, then spun to ~125k tokens
		// because RETRYABLE feedback is auto-continued). Stamp the refusal TERMINAL so
		// toolRejectionIsRetryableFeedback returns false and the all-refused turn becomes
		// a deny-all — the bounded give-up path that actually ends the session. This only
		// engages far above the fuse, so the advisory + retryable fuse always fire first.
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
			// An ALREADY-denied call the model keeps re-proposing past the abort count:
			// its per-tool refusal is being ignored just like the admitted loop, so lift
			// its retryable disposition to TERMINAL and let the all-refused turn escalate
			// to a deny-all stop. (MALFORMED/MISROUTE reasons stay retryable by classifier
			// design — those are genuinely fixable, not a stuck loop.)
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

// denyAllFingerprint builds a stable identity for a deny-all turn: the sorted, distinct set of
// (tool, reason) pairs the capability floor hard-refused. Two deny-all turns share a fingerprint
// iff they refused the SAME tools for the SAME reasons — the "same issue" test the guard Stop
// hook keys its bounded give-up on (a session that re-proposes the identical refused action turn
// after turn is genuinely spinning; one hitting a fresh block each turn is exploring and must not
// be stopped). Order- and args-insensitive by construction, mirroring session.DenyAllBreaker's
// tool+reason identity. Returns "" when nothing is fingerprintable (no refused call carried a
// tool name or reason), which the fold treats as fail-open — an unidentifiable turn never
// accumulates toward a stop.
func denyAllFingerprint(adjs []ToolAdjudication) string {
	seen := make(map[string]struct{}, len(adjs))
	pairs := make([]string, 0, len(adjs))
	for _, a := range adjs {
		// A deny-all turn admitted nothing, but guard against a stray admitted entry so the
		// fingerprint only ever reflects the refusals that define the issue.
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

// servedVerdict is one adjudication a served-hit probe already ran for a proposed call.
// policyArgs is the exact policy-argument string it was run on, and seq is the sequence
// number the adjudicator saw: the memo is only reused when the fall-through call would
// adjudicate those same arguments, and the fall-through records that same seq.
type servedVerdict struct {
	tool       string
	policyArgs string
	wv         WireVerdict
	repaired   string
	seq        uint64
	// from and gen bound the adjudication-generation span the probe occupied; see currentAt.
	from uint64
	gen  uint64
	// poisoned marks a position that was remembered more than once in the turn, or
	// whose verdict was already handed out. Such a verdict is never reused.
	poisoned bool
}

// servedVerdicts is the per-turn memo of served-hit verdicts, keyed by the call's position
// in the turn's tool-call slice (#3947). The position is the identity: tool-call ids are
// model-supplied and may be empty or reused, so an id cannot name a call. A call that was
// never probed has no entry and is always adjudicated fresh.
type servedVerdicts map[int]servedVerdict

// remember records the verdict the probe for the call at origin paid for. A second
// remember on the same position poisons it: the probe ran twice, so neither verdict is
// handed out and the call is adjudicated fresh.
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

// take returns the verdict remembered for the call at origin, but only when it was
// computed for the same tool and the same policy arguments. Every take leaves a poisoned
// tombstone, so the verdict is handed out at most once and a later remember on the same
// position is still seen as a repeat.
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

// noteAdjudicationDone advances the adjudication generation when an adjudication completes
// and returns the generation it produced. The advance and the capture are one atomic op, so
// the value returned is exactly the one this completion stamped (#3947).
func (s *Server) noteAdjudicationDone() uint64 {
	return atomic.AddUint64(&s.adjudicationGen, 1)
}

// adjudicationCount reads the current adjudication generation.
func (s *Server) adjudicationCount() uint64 {
	return atomic.LoadUint64(&s.adjudicationGen)
}

// currentAt reports whether a remembered probe verdict may stand in for a fresh
// adjudication at generation gen. It is stale once any adjudication has completed since the
// probe paid for it: a same-turn sibling may have changed stateful kernel rules the probe
// never saw (#3947). Two checks make that exact. The verdict's gen must still be the current
// generation, so no sibling completed after the probe. And the probe's span must be exactly
// its own completion (from+1 == gen): a sibling that completed while the probe was still in
// flight advances the count between from and gen, and the verdict is not current even
// though gen still matches. Poisoned verdicts are never current.
func (v servedVerdict) currentAt(gen uint64) bool {
	return !v.poisoned && v.gen == gen && v.from+1 == v.gen
}

func (s *Server) adjudicateProposed(ctx context.Context, calls []agent.ToolCall, reqTrace string) ([]agent.ToolCall, []ToolAdjudication, int) {
	return s.adjudicateProposedMemo(ctx, calls, nil, reqTrace, nil)
}

// adjudicateProposedMemo is adjudicateProposed with the served-hit verdict memo: a call
// whose own served-hit probe already produced a verdict on the same policy arguments is
// not adjudicated a second time (#3947). origin[i] is the position of calls[i] in the
// turn's original tool-call slice; it is only read when verdicts is non-nil.
func (s *Server) adjudicateProposedMemo(ctx context.Context, calls []agent.ToolCall, origin []int, reqTrace string, verdicts servedVerdicts) ([]agent.ToolCall, []ToolAdjudication, int) {
	kept := make([]agent.ToolCall, 0, len(calls))
	adjs := make([]ToolAdjudication, 0, len(calls))
	dropped := 0
	// One clock for the whole turn's admitted-activity stamps (#2627): the calls in a
	// single adjudicateProposed are effectively simultaneous, so a shared `now` keeps the
	// agents pane's last_tool/idle deterministic and spares a time.Now() per call.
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
		// SUBAGENT DEPTH GATE (#12631): a spawn-shaped call is refused BEFORE any spend
		// or backend adjudication when the caller's session depth would push the child
		// past the policy-bound fan-out cap. The refusal is a structured, RETRYABLE
		// denial — the model can decompose instead of recursing — and Admitted:false
		// means the call is dropped and never reaches the wire.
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
			// Reuse the probe's verdict together with the seq the adjudicator saw, so the
			// origin-seq bookkeeping below records the same number as the verdict.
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
				// The in-kernel read redirect targets fak_read's schema. Here
				// execution stays in the client and retains its original tool name,
				// so restore its path spelling without undoing repaired values.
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
		// Stamp the agents pane's live-status cell (#2627) for admitted calls only: an
		// admitted call is what the trace is actually DOING. last_tool takes the last
		// admitted tool of the turn; spawn_count counts admitted subagent-shaped calls.
		if adj.Admitted {
			s.activity.stampProposed(reqTrace, tool, now)
		}
	}
	return kept, adjs, dropped
}

// subagentDepthRefusal decides whether a proposed spawn-shaped call exceeds the
// policy-bound subagent fan-out cap (#12631) and, if so, returns the structured
// refusal verdict. Non-spawn tools and calls that pass the cap return (_, false).
//
// The rule is nil-safe: an absent policy runtime or an absent subagent_depth block
// evaluates the nil *policy.SubagentDepthRule, whose AdmitChildOf applies the
// fail-closed DefaultMaxSubagentDepth — so recursion is bounded even when nothing
// is declared. The check runs at the adjudication seam, before adjudicateWithSeq,
// so a refused spawn spends nothing and is never forwarded.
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

// withTextToolOffer snapshots this call's pre-prune names. It replaces inherited
// extensions and never consults another request's client-schema context.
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

// withToolCallParseObserver installs the text-lift observer on the served-turn
// context so a promoted text-form tool call is counted as a parse outcome
// rather than only logged. The observer fires once per lift event with the
// dialect name and the number of calls promoted.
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

// restoreAffordanceCorrection is the model-actionable line the wire-affordance
// gate (#2498) serves INSTEAD of the restore banner when the active wire declares
// tools but no restore tool. It corrects the mis-spelling the pi session looped on:
// fak_context_restore is a tool call, not a shell command, and the CLI verb does
// not exist (`unknown verb "context"` is the honest fak-sync behavior and stays).
// It deliberately carries NO `[fak: restored context` banner prefix and NO handle —
// a declined restore must never read as a success, and the only id in play is one
// the model invented. It rides the same served slice as a genuine serve, so
// applyAdjudicatedTurn folds it into assistant prose unchanged.
const restoreAffordanceCorrection = "[fak] fak_context_restore is a tool call, not a shell command: " +
	"this session's tool list does not include it, so the call cannot be executed here. " +
	"The CLI spelling does not exist either — `fak-sync context restore` fails with unknown verb \"context\". " +
	"Do not retry the shell form; if a compaction tombstone advertised a restorable id, " +
	"the affordance is a tool call named fak_context_restore on a wire that offers it."

// wireAdvertisesRestoreTool reports whether the request's declared client tools
// (the withClientToolSchemas ctx value) contain a restore tool def, and whether
// the ctx carries a tools list at all. The boolean pair is the gate's whole
// contract: wired=false (no schemas in ctx — the direct-call/test shape, and every
// wire that does not ride req.Tools into ctx) means the caller CANNOT know the
// wire's affordance surface, so the historical serve behavior stands; only
// wired=true && !advertised (an EXPLICIT tools list lacking a restore def) is
// positive evidence the wire offers no restore affordance and the call must be
// declined with a correction instead of served with a fabricated banner.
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
	// Preserve the pre-schema read repair fallback for clients that do not send
	// tool definitions. It can restore only a spelling the model itself used.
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

// clientReadArguments retains the focused read-repair seam introduced by #12824.
// The generic adapter delegates all standard coding tools through the same rules.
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
			// The canonical alias is first. A repair may update it while the
			// policy-only compatibility aliases retain their pre-repair value.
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
	if !turnBodyClaimsCompletedEdit(asst.Content) || !turnHasAdmittedCall(adjs) || turnHasEffectCapableCall(kept) {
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

// isRestoreTool recognizes fak_context_restore under every client dialect spelling
// NormalizeToolDialect decodes (functions., mcp__<server>__, mcp:<server>:, OpenCode's
// fak_fak_ double prefix).
func isRestoreTool(tool string) bool {
	return NormalizeToolName(tool) == "fak_context_restore"
}
