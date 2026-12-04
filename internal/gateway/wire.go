package gateway

import (
	"encoding/json"

	"github.com/anthony-chaudhary/fak/internal/abi"
	"github.com/anthony-chaudhary/fak/internal/adjudicator"
	"github.com/anthony-chaudhary/fak/internal/agent"
	"github.com/anthony-chaudhary/fak/internal/guardrsi"
	"github.com/anthony-chaudhary/fak/internal/kernel"
	"github.com/anthony-chaudhary/fak/internal/metrics"
	"github.com/anthony-chaudhary/fak/internal/model"
	"github.com/anthony-chaudhary/fak/internal/modelroute/inputtrigger"
	"github.com/anthony-chaudhary/fak/internal/numfmt"
	"github.com/anthony-chaudhary/fak/internal/toolplugin"
	"github.com/anthony-chaudhary/fak/internal/toolshape"
	"github.com/anthony-chaudhary/fak/pkg/turncost"
)

// ---------------------------------------------------------------------------
// The verdict, rendered for a non-Go client.
// ---------------------------------------------------------------------------

// WireVerdict is the stable, named projection of an abi.Verdict. The ABI carries
// the kind/reason as bare integers with no String(); the gateway attaches the
// stable names (the closed vocabulary) so a client never has to know an integer.
// Disposition is the actionable deny-loopback class — it is what lets a refusal
// cost a non-Go agent zero extra model turns.
type WireVerdict struct {
	Kind           string            `json:"kind"`                      // ALLOW|DENY|TRANSFORM|QUARANTINE|REQUIRE_WITNESS|DEFER|RESIDUAL|KIND_<n>
	Reason         string            `json:"reason,omitempty"`          // closed refusal vocabulary, e.g. POLICY_BLOCK
	RefusalSubtype string            `json:"refusal_subtype,omitempty"` // granular subtype for TRUST_VIOLATION, e.g. injection_quarantine
	By             string            `json:"by,omitempty"`              // which adjudicator decided (forensics)
	Disposition    string            `json:"disposition,omitempty"`     // RETRYABLE|WAIT|ESCALATE|TERMINAL
	Detail         map[string]string `json:"detail,omitempty"`          // bounded disclosure (e.g. the offending self-modify glob)
}

// renderVerdict projects a folded abi.Verdict (and the optional result Meta) onto
// the wire. resultMeta is the admitted Result's Meta, consulted only to surface a
// context-MMU quarantine that happened at admit-time (after an Allow verdict).
func renderVerdict(v abi.Verdict, resultMeta map[string]string) WireVerdict {
	w := WireVerdict{Kind: verdictKindName(v.Kind), By: v.By}
	if v.Reason != abi.ReasonNone {
		w.Reason = abi.ReasonName(v.Reason)
	}

	switch v.Kind {
	case abi.VerdictDeny:
		w.Disposition = kernel.VerdictDisposition(v)
	case abi.VerdictRequireWitness:
		// The gate is unresolved at adjudicate-time: route it for escalation rather
		// than collapsing it to a plain refusal, so the client can hand it to a
		// witness / human-approval queue.
		w.Disposition = "ESCALATE"
	default:
		// Any OTHER kind (an unknown/registered restrictive kind, e.g. a plan-CFI
		// RequireApproval) — fail closed. The kernel's Submit holds ANY non-core kind
		// as deny-as-value STRUCTURALLY, regardless of its declared FallbackClass, so
		// we mirror that unconditionally rather than gating on abi.Fallback (which
		// would drop the disposition for a kind declaring FallbackDefer/FallbackAllow
		// that the kernel nonetheless refused). Allow/Transform/Quarantine/Defer are
		// the only non-deny outcomes and are excluded.
		if v.Kind != abi.VerdictAllow && v.Kind != abi.VerdictTransform &&
			v.Kind != abi.VerdictQuarantine && v.Kind != abi.VerdictDefer {
			w.Disposition = "ESCALATE"
		}
	}

	// Bounded disclosure: a witness payload carries ONLY the offending claim/glob
	// (the deny channel is not a policy oracle).
	if wp, ok := v.Payload.(abi.WitnessPayload); ok && wp.Claim != "" {
		w.Detail = map[string]string{"claim": wp.Claim}
	}
	// The refusal's sanctioned alternative rides to every wire through ONE field
	// (Detail["remedy"]) so a refusal renders as a redirect, not a dead end — and a
	// single renderer (remedyNote) surfaces it regardless of which rung refused. Both
	// rungs feed the one seam (#2749): the arg-predicate rung stamps Meta["fix"]
	// (manifest arg_rules[].fix), the reversibility rung stamps Meta["dry_run_hint"]
	// (its preview affordance). Same disclosure budget as the claim: static
	// operator-authored text, never the arg value.
	remedy := v.Meta["fix"]
	if remedy == "" {
		remedy = v.Meta["dry_run_hint"]
	}
	if remedy != "" {
		if w.Detail == nil {
			w.Detail = map[string]string{}
		}
		w.Detail["remedy"] = remedy
	}

	// A refusal an operator may lift per call carries its approval id
	// (adjudicator.MetaOperatorApprovalID): an identifier, not a grant.
	if id := v.Meta[detailOperatorApprovalID]; id != "" {
		if w.Detail == nil {
			w.Detail = map[string]string{}
		}
		w.Detail[detailOperatorApprovalID] = id
		if v.Meta["posture"] == adjudicator.PostureOperatorApproved {
			w.Detail["posture"] = adjudicator.PostureOperatorApproved
		}
	}

	// A result quarantined by the context-MMU at admit-time overrides the (Allow)
	// submit verdict — the poisoned bytes were already paged out.
	if resultMeta["admit"] == "quarantined" {
		w.Kind = "QUARANTINE"
	}

	if w.Reason == "TRUST_VIOLATION" || w.Reason == "TRUSTVIOLATION" {
		merged := make(map[string]string, len(v.Meta)+len(resultMeta)+2)
		for k, val := range v.Meta {
			merged[k] = val
		}
		for k, val := range resultMeta {
			merged[k] = val
		}
		if v.By != "" {
			if _, ok := merged["by"]; !ok {
				merged["by"] = v.By
			}
		}
		if wp, ok := v.Payload.(abi.WitnessPayload); ok && wp.Claim != "" {
			if _, ok := merged["claim"]; !ok {
				merged["claim"] = wp.Claim
			}
		}
		w.RefusalSubtype = metrics.ClassifyRefusalSubtype(w.Reason, merged)
	}

	return w
}

// verdictKindName maps a VerdictKind to its stable wire name. Unknown registered
// kinds render as KIND_<n> rather than leaking an integer or panicking.
func verdictKindName(k abi.VerdictKind) string {
	switch k {
	case abi.VerdictAllow:
		return "ALLOW"
	case abi.VerdictDeny:
		return "DENY"
	case abi.VerdictTransform:
		return "TRANSFORM"
	case abi.VerdictQuarantine:
		return "QUARANTINE"
	case abi.VerdictRequireWitness:
		return "REQUIRE_WITNESS"
	case abi.VerdictDefer:
		return "DEFER"
	case abi.VerdictIndeterminate:
		return "INDETERMINATE"
	}
	return "KIND_" + itoa(uint64(k))
}

func statusName(s abi.Status) string {
	switch s {
	case abi.StatusOK:
		return "OK"
	case abi.StatusError:
		return "ERROR"
	case abi.StatusPending:
		return "PENDING"
	}
	return "UNKNOWN"
}

// ---------------------------------------------------------------------------
// The fak-native syscall/adjudicate wire (the simplest non-Go integration).
// ---------------------------------------------------------------------------

// SyscallRequest is the body of POST /v1/fak/syscall and /v1/fak/adjudicate, and
// the `arguments` of the fak_syscall / fak_adjudicate MCP tools. Arguments accepts
// EITHER a JSON object (run with these args) OR a JSON-encoded string (the OpenAI
// `function.arguments` convention) — never an abi.Ref. ReadOnly is an optional
// vDSO hint.
type SyscallRequest struct {
	Tool      string          `json:"tool"`
	Arguments json.RawMessage `json:"arguments,omitempty"`
	ReadOnly  bool            `json:"read_only,omitempty"`
	// Witness is an optional external world-state token (a git commit / blob hash /
	// lease epoch) the caller is reading at. It keys the vDSO entry for cross-agent
	// dedup and binds it for causal revocation: a later fak_revoke(witness) evicts every
	// pooled entry admitted under it. Empty => the consistency eraser alone (v0.1).
	Witness string `json:"witness,omitempty"`
	// TraceID correlates a session's calls so the result-side IFC ledger + plan-CFI
	// key their per-session state on it end-to-end. Optional: the gateway mints a
	// fresh non-empty id when the wire omits it (never the empty shared trace).
	TraceID string `json:"trace_id,omitempty"`
	// Principal is the OPTIONAL isolation principal (a tenant / user / auth subject)
	// this call is made on behalf of. When set (here or via the X-Fak-Principal header,
	// which takes precedence), the vDSO scopes its tier-2 cache entry to it: a DIFFERENT
	// principal can neither be served nor fill the same (tool,args) entry — closing the
	// cross-tenant cache leak and the hit/miss timing oracle. Empty => single-tenant
	// (every caller shares, v0.1 behavior). A tool declared vdso-Shareable ignores it
	// (public, identity-independent reads stay cross-tenant shared).
	Principal string `json:"principal,omitempty"`
	// Preferences is a per-call narrowing/convenience layer. Kernel and
	// organization requirements remain monotone when it is resolved.
	Preferences toolplugin.Preference `json:"preferences,omitempty"`
}

// AdmitRequest is the body of POST /v1/fak/admit and the `arguments` of the
// fak_admit MCP tool. It carries a tool RESULT the CLIENT executed, so the gateway
// can run it through the kernel's result-side stack (context-MMU quarantine + IFC
// source-stamp) — arming the exfil floor on the path where fak does NOT run the
// tool. Result is the raw result content (a JSON object or a JSON-encoded string),
// never an abi.Ref.
type AdmitRequest struct {
	Tool    string          `json:"tool"`
	Result  json.RawMessage `json:"result,omitempty"`
	Witness string          `json:"witness,omitempty"`
	TraceID string          `json:"trace_id,omitempty"`
}

// ChangesRequest drains the cross-agent "what changed" feed. Since is the client's
// cursor (the Seq of the last event it saw); 0 returns everything retained.
type ChangesRequest struct {
	Since uint64 `json:"since,omitempty"`
	// Principal scopes the drained feed to one isolation principal (here or via the
	// X-Fak-Principal header, which takes precedence): a tenant sees only its OWN
	// mutations plus global broadcasts (revocations), never a peer tenant's write tags —
	// closing the cross-tenant metadata leak. Empty => see everything (single-tenant /
	// admin, the v0.1 behavior).
	Principal string `json:"principal,omitempty"`
}

// ChangesResponse is the drained feed slice plus the client's next cursor.
type ChangesResponse struct {
	Events []CoherenceEvent `json:"events"`
	Cursor uint64           `json:"cursor"`
}

// RevokeRequest triggers a fleet-wide refutation of an external world-state witness.
type RevokeRequest struct {
	Witness string `json:"witness"`
}

// RevokeResponse reports how many pooled entries the refutation stranded locally and the
// post-bump integrity epoch (the monotone refutation clock).
type RevokeResponse struct {
	Witness    string `json:"witness"`
	Evicted    int    `json:"evicted"`
	TrustEpoch uint64 `json:"trust_epoch"`
}

// SessionResetRequest is the `arguments` shape for the fak_session_reset MCP tool.
// It is the cooperative reset path for an MCP client that cannot have its whole
// model wire proxied through fak: the client may report the context-token count it
// just observed, and supplies the transcript it wants distilled into the fresh-window
// carryover seed.
type SessionResetRequest struct {
	TraceID       string          `json:"trace_id,omitempty"`
	ContextTokens int             `json:"context_tokens,omitempty"`
	Messages      []agent.Message `json:"messages,omitempty"`
}

// SessionResetResponse reports whether fak re-armed a fresh continuation trace and,
// when it did, returns the seed messages the client should prepend in the new window.
// Reset=false is a normal tool result, not an MCP protocol error: it means there was
// no budget-drained session to continue, or the host did not wire ResetOnBudget.
type SessionResetResponse struct {
	Reset       bool                   `json:"reset"`
	TraceID     string                 `json:"trace_id"`
	FromTraceID string                 `json:"from_trace_id,omitempty"`
	ToTraceID   string                 `json:"to_trace_id,omitempty"`
	Reason      string                 `json:"reason,omitempty"`
	Note        string                 `json:"note,omitempty"`
	Session     SessionState           `json:"session,omitempty"`
	Seed        []agent.Message        `json:"seed_messages,omitempty"`
	Directive   *SessionResetDirective `json:"reset_directive,omitempty"`
}

// ContextChangeRequest is the body of POST /v1/fak/context/change and the
// `arguments` of the fak_context_change MCP tool. The internal context-change
// primitive is negative-only, but HTTP and MCP currently refuse its persisted
// mutation until they can hold an act-bound lease. The core image's CAS bytes
// remain available for audit.
type ContextChangeRequest struct {
	ImageDir    string `json:"image_dir"`
	Action      string `json:"action,omitempty"`
	Step        int    `json:"step"`
	Digest      string `json:"digest,omitempty"`
	Reason      string `json:"reason"`
	RequestedBy string `json:"requested_by,omitempty"`
	Witness     string `json:"witness,omitempty"`
}

// ContextChangeResponse is the applied context-control ledger row plus the image
// directory it was persisted to. Tombstoned is a convenience boolean for clients
// that only need to know whether future recall will skip the page.
type ContextChangeResponse struct {
	ImageDir    string `json:"image_dir"`
	ID          string `json:"id"`
	Action      string `json:"action"`
	Step        int    `json:"step"`
	Digest      string `json:"digest"`
	Reason      string `json:"reason"`
	RequestedBy string `json:"requested_by"`
	Witness     string `json:"witness,omitempty"`
	TrustEpoch  uint64 `json:"trust_epoch,omitempty"`
	Applied     bool   `json:"applied"`
	Tombstoned  bool   `json:"tombstoned"`
}

// SyscallResponse is the result of an adjudicate(-and-execute). Result is present
// only on the execute path (fak_syscall); RepairedArguments is present only when
// the verdict is TRANSFORM (the canonical args the client should run instead).
type SyscallResponse struct {
	Verdict              WireVerdict                    `json:"verdict"`
	Result               *ResultEnvelope                `json:"result,omitempty"`
	RepairedArguments    json.RawMessage                `json:"repaired_arguments,omitempty"`
	TraceID              string                         `json:"trace_id,omitempty"`
	Receipt              *AdjudicateReceipt             `json:"receipt,omitempty"`
	PluginTrace          []toolplugin.TraceEvent        `json:"plugin_trace,omitempty"`
	EffectivePreferences *toolplugin.ResolvedPreference `json:"effective_preferences,omitempty"`
}

// AdjudicateReceipt is additive evidence for the pre-execution fak_adjudicate
// boundary. Its closed vocabulary lets clients distinguish every kernel decision
// without parsing prose while preserving the legacy verdict/trace fields.
type AdjudicateReceipt struct {
	Schema     string                  `json:"schema"`
	Outcome    string                  `json:"outcome"`
	DurationNS int64                   `json:"duration_ns"`
	Execution  string                  `json:"execution"`
	Provenance string                  `json:"provenance"`
	Error      *AdjudicateReceiptError `json:"error,omitempty"`
}

// AdjudicateReceiptError is deliberately bounded: raw arguments, paths, secrets,
// and platform-specific error strings never cross the model-facing boundary.
type AdjudicateReceiptError struct {
	Code   string `json:"code"`
	Source string `json:"source"`
}

// ResultEnvelope is a tool result rendered for the wire (bytes resolved, never a
// Ref handle).
type ResultEnvelope struct {
	Status  string            `json:"status"`
	Content string            `json:"content"`
	Meta    map[string]string `json:"meta,omitempty"`
}

// rawArgs normalizes the `arguments` field to the raw argument bytes the kernel
// adjudicates. A JSON string is unquoted (OpenAI convention); a JSON object is
// used verbatim; absent/empty becomes "{}".
func rawArgs(m json.RawMessage) string {
	b := []byte(m)
	// trim leading whitespace to find the first significant byte
	i := 0
	for i < len(b) && (b[i] == ' ' || b[i] == '\t' || b[i] == '\n' || b[i] == '\r') {
		i++
	}
	if i >= len(b) {
		return ""
	}
	if b[i] == '"' {
		var s string
		if err := json.Unmarshal(b, &s); err == nil {
			return s
		}
	}
	return string(b)
}

// ---------------------------------------------------------------------------
// The OpenAI /v1/chat/completions wire (exported mirrors of agent's unexported
// chatRequest/chatResponse; the message/tool/usage vocabulary is reused).
// ---------------------------------------------------------------------------

// ChatRequest is the inbound /v1/chat/completions body. The sampling fields
// (max_tokens, temperature, top_p, stop) are parsed and forwarded to the upstream
// model per request — an omitted field falls through to the planner default, so a
// client that asks for a long completion is no longer hard-capped at the planner's
// 1024-token floor. The structured-output carriers (response_format, logit_bias) ride
// through to the ride engine VERBATIM (#907): in ride mode vLLM/SGLang enforce the
// JSON-schema/regex/grammar constraint, then fak adjudicates the resulting tool
// candidate — fak forwards the constraint, it does not own it on this path. tool_choice
// and other unknown OpenAI fields are still accepted and ignored (drop-in
// compatibility); there is, by construction, no Ref field to smuggle. stream=true is
// supported by buffering the upstream turn, adjudicating the complete proposed
// tool-call set, then emitting a synthetic SSE stream. Raw upstream deltas are never
// passed through before adjudication.
type ChatRequest struct {
	Model     string          `json:"model"`
	Messages  []agent.Message `json:"messages"`
	Tools     []agent.ToolDef `json:"tools,omitempty"`
	MaxTokens int             `json:"max_tokens,omitempty"`
	// MaxCompletionTokens is the current OpenAI name for the output-token cap
	// (max_tokens is its deprecated alias). Clients such as Pi send only this field;
	// normalizeChatMaxTokens folds it into MaxTokens right after decode so every
	// downstream reader sees one cap instead of silently falling to the planner default.
	MaxCompletionTokens int      `json:"max_completion_tokens,omitempty"`
	Temperature         *float64 `json:"temperature,omitempty"`
	TopP                *float64 `json:"top_p,omitempty"`
	Seed                *int64   `json:"seed,omitempty"`
	// Stop is raw because the OpenAI wire allows EITHER a bare string OR an array of
	// strings; decoding straight into []string would reject the common `"stop":"\n"`
	// form. normalizeStop folds both shapes to a slice.
	Stop json.RawMessage `json:"stop,omitempty"`
	// ResponseFormat is the OpenAI structured-output carrier (#907 / the #560
	// guided-decode seam): the raw `response_format` object the client sent (a
	// json_object or a json_schema). It is forwarded to the upstream verbatim so a ride
	// engine (vLLM `guided_json`/`response_format`, SGLang `json_schema`) enforces the
	// constraint during generation. Absent => unset on the wire (bit-exact drop-in).
	ResponseFormat json.RawMessage `json:"response_format,omitempty"`
	ToolChoice     json.RawMessage `json:"tool_choice,omitempty"`
	// LogitBias is the OpenAI per-token logit-bias map (token id -> bias, the standard
	// -100..100 mask), forwarded verbatim to the upstream. Absent => unset on the wire.
	LogitBias map[int]float64 `json:"logit_bias,omitempty"`
	// FrequencyPenalty / PresencePenalty are the OpenAI repetition-penalty controls
	// (#1705): forwarded to agent.WithFrequencyPenalty/WithPresencePenalty, which the
	// in-kernel sampler applies per-token before the softmax/argmax draw so a
	// reasoning model can break out of a non-terminating repetition loop the way an
	// upstream ride engine already could. Absent => nil => unset (byte-for-byte the
	// pre-#1705 sampler behavior).
	FrequencyPenalty *float64 `json:"frequency_penalty,omitempty"`
	PresencePenalty  *float64 `json:"presence_penalty,omitempty"`
	// TopK / MinP / ChatTemplateKwargs are the llama.cpp/vLLM chat extensions a
	// proxied upstream honors (Qwen's recommended sampling, enable_thinking).
	// Absent => unset on the upstream wire; chat_template_kwargs rides verbatim.
	TopK               *int            `json:"top_k,omitempty"`
	MinP               *float64        `json:"min_p,omitempty"`
	ChatTemplateKwargs json.RawMessage `json:"chat_template_kwargs,omitempty"`
	// SpeculativeNMax caps a llama-server's speculative draft length for this
	// request (0 disables drafting). Absent => unset on the upstream wire.
	SpeculativeNMax *int            `json:"speculative.n_max,omitempty"`
	ReasoningEffort string          `json:"reasoning_effort,omitempty"`
	ThinkingConfig  json.RawMessage `json:"thinking_config,omitempty"`
	// Loops / VLLMXArgs carry the per-request recurrent depth for looped models in
	// vLLM's wire shape (top-level "loops" or vllm_xargs.loops); see resolveLoopDepth.
	Loops     *int            `json:"loops,omitempty"`
	VLLMXArgs json.RawMessage `json:"vllm_xargs,omitempty"`
	// Guided* are provider-native guided-decode controls accepted by common
	// OpenAI-compatible ride engines. They are not part of the core OpenAI request,
	// so the gateway collects only these known keys and threads them through the
	// planner's guided-decode carrier instead of forwarding arbitrary unknown fields.
	GuidedJSON            json.RawMessage `json:"guided_json,omitempty"`
	GuidedRegex           json.RawMessage `json:"guided_regex,omitempty"`
	GuidedChoice          json.RawMessage `json:"guided_choice,omitempty"`
	GuidedGrammar         json.RawMessage `json:"guided_grammar,omitempty"`
	GuidedDecodingBackend json.RawMessage `json:"guided_decoding_backend,omitempty"`
	JSONSchema            json.RawMessage `json:"json_schema,omitempty"`
	Regex                 json.RawMessage `json:"regex,omitempty"`
	EBNF                  json.RawMessage `json:"ebnf,omitempty"`
	// StructuredOutputs is vLLM's unified carrier, the replacement for the guided_*
	// fields it removed in v0.12.0. The gateway checks only that it is an object.
	StructuredOutputs json.RawMessage `json:"structured_outputs,omitempty"`
	Stream            bool            `json:"stream,omitempty"`
	// StreamOptions is the OpenAI chat `stream_options` carrier. The gateway honors
	// exactly one member, include_usage; arbitrary unknown options are NOT forwarded
	// (this path is not a proxy pass-through). See DeclaredStreamUsage.
	StreamOptions *ChatStreamOptions `json:"stream_options,omitempty"`
	// FakDecodeTrace opts into the fak-native token-commit trace. The gateway
	// accepts it only for a buffered request routed to a capable native planner.
	FakDecodeTrace bool `json:"fak_decode_trace,omitempty"`
	// Fak carries explicit fak-only request extensions. nil keeps the OpenAI wire
	// byte-compatible and does not enable any measurement work.
	Fak *FakRequestExt `json:"fak,omitempty"`
	// AffinityKey carries an optional affinity key for multi-turn prompt cache affinity.
	AffinityKey string `json:"session_id,omitempty"`
	// ServiceTier is the optional OpenAI service tier; see parseClientServiceTier.
	ServiceTier string `json:"service_tier,omitempty"`
}

// FakRequestExt is the opt-in request half of fak's response extension.
type FakRequestExt struct {
	// BeamSearch selects bounded, nonstreaming native CPU search on the chat route.
	BeamSearch *agent.NativeBeamSearchParams `json:"beam_search,omitempty"`

	NativeInferenceReceipt bool `json:"native_inference_receipt,omitempty"`
	NativeDecodeTokenIDs   bool `json:"native_decode_token_ids,omitempty"`
	// NativeDecodeTop5 asks /v1/completions for per-generated-token top-5
	// {token_id, logprob} rows computed from the native decode logits.
	NativeDecodeTop5 bool `json:"native_decode_top5,omitempty"`
	// MultimodalMode must be "quarantine" to admit image-bearing native input.
	// Empty preserves the fail-closed model default.
	MultimodalMode string `json:"multimodal_mode,omitempty"`
	// InputTrigger is validated against the real message envelope before the
	// gateway creates the immutable value used by request routing.
	InputTrigger *inputtrigger.Explicit `json:"input_trigger,omitempty"`
}

func (r ChatRequest) DeclaredMultimodalMode() string {
	if r.Fak == nil {
		return ""
	}
	return r.Fak.MultimodalMode
}

// ChatStreamOptions is the typed OpenAI `stream_options` request carrier. Only
// include_usage is modeled; the struct is deliberately narrow so an arbitrary
// unknown option is never forwarded or silently honored (no proxy pass-through).
type ChatStreamOptions struct {
	// IncludeUsage mirrors OpenAI's stream_options.include_usage: when true the
	// native chat SSE emits a dedicated terminal usage chunk with an EMPTY choices
	// array and every earlier chunk carries `usage:null`; when omitted or false the
	// usage field is absent and no usage-only chunk is emitted. The pointer carries
	// the three-state distinction (absent / false / true) the wire contract needs.
	IncludeUsage bool `json:"include_usage,omitempty"`
}

// DeclaredStreamUsage reports whether the client explicitly asked this streamed
// chat response to carry token usage (stream_options.include_usage=true). It is the
// single reader of the tri-state carrier, so the live and buffered native emitters
// can never disagree about the opt-in.
func (r ChatRequest) DeclaredStreamUsage() bool {
	return r.StreamOptions != nil && r.StreamOptions.IncludeUsage
}

func (r ChatRequest) GuidedDecodeFields() map[string]json.RawMessage {
	fields := map[string]json.RawMessage{}
	addGuidedDecodeField(fields, "guided_json", r.GuidedJSON)
	addGuidedDecodeField(fields, "guided_regex", r.GuidedRegex)
	addGuidedDecodeField(fields, "guided_choice", r.GuidedChoice)
	addGuidedDecodeField(fields, "guided_grammar", r.GuidedGrammar)
	addGuidedDecodeField(fields, "guided_decoding_backend", r.GuidedDecodingBackend)
	addGuidedDecodeField(fields, "json_schema", r.JSONSchema)
	addGuidedDecodeField(fields, "regex", r.Regex)
	addGuidedDecodeField(fields, "ebnf", r.EBNF)
	addGuidedDecodeField(fields, "structured_outputs", r.StructuredOutputs)
	if len(fields) == 0 {
		return nil
	}
	return fields
}

func addGuidedDecodeField(fields map[string]json.RawMessage, key string, raw json.RawMessage) {
	if len(raw) == 0 {
		return
	}
	fields[key] = append(json.RawMessage(nil), raw...)
}

// DeclaredStop decodes the OpenAI stop carrier into the planner's string sequences.
func (r ChatRequest) DeclaredStop() []string {
	return normalizeStop(r.Stop)
}

// normalizeStop folds the OpenAI `stop` field (a bare string, an array of strings,
// or absent/null) into a string slice for the planner seam. Anything malformed
// degrades to nil (treated as "no stop sequences") rather than erroring the request.
func normalizeStop(raw json.RawMessage) []string {
	b := []byte(raw)
	i := 0
	for i < len(b) && (b[i] == ' ' || b[i] == '\t' || b[i] == '\n' || b[i] == '\r') {
		i++
	}
	if i >= len(b) {
		return nil
	}
	switch b[i] {
	case '"':
		var s string
		if err := json.Unmarshal(raw, &s); err == nil && s != "" {
			return []string{s}
		}
	case '[':
		var arr []string
		if err := json.Unmarshal(raw, &arr); err == nil {
			return arr
		}
	}
	return nil
}

// ChatResponse is the outbound completion. The `fak` extension carries the
// per-tool-call adjudications for a fak-aware client; a fak-unaware client simply
// never sees the denied tool_calls (they are stripped from the message).
type ChatResponse struct {
	ID      string       `json:"id"`
	Object  string       `json:"object"`
	Created int64        `json:"created"`
	Model   string       `json:"model"`
	Choices []ChatChoice `json:"choices"`
	Usage   agent.Usage  `json:"usage"`
	// Timings is llama.cpp's per-request prefill/decode split, present only for a
	// natively served turn.
	Timings *agent.Timings `json:"timings,omitempty"`
	// ServiceTier echoes the realized tier only when the request sent one.
	ServiceTier string  `json:"service_tier,omitempty"`
	Fak         *FakExt `json:"fak,omitempty"`
}

// ChatStreamResponse is the OpenAI-compatible SSE chunk shape emitted when the
// downstream client requests stream=true. Two paths produce it. The LIVE path
// (streamChatLive, taken for a no-tools request whose planner can stream the wire)
// relays each upstream content fragment as its own chunk for a real
// time-to-first-token, then emits a terminal finish/usage chunk. The BUFFERED path
// (chatStreamWriter, taken for a non-streaming planner) opens the stream with the role
// chunk BEFORE the decode (#5399) and synthesizes the remaining chunks once the whole
// turn is adjudicated. Either way a tool-call delta carries only filtered/repaired
// calls — no un-adjudicated call is ever streamed.
type ChatStreamResponse struct {
	ID      string             `json:"id"`
	Object  string             `json:"object"`
	Created int64              `json:"created"`
	Model   string             `json:"model"`
	Choices []ChatStreamChoice `json:"choices"`
	// Usage is the OpenAI streaming usage field, which is TRI-STATE:
	//
	//   - nil + UsageEmitted=false  → the key is OMITTED (option not requested)
	//   - nil + UsageEmitted=true   → `"usage":null` (option requested, non-final chunk)
	//   - non-nil                    → the usage object (the terminal usage-only chunk)
	//
	// A plain `*agent.Usage` with omitempty cannot express the middle state (nil
	// omits, never nulls), so the wire shape is produced by MarshalJSON below.
	Usage        *agent.Usage
	UsageEmitted bool
	// Timings is the upstream engine's llama.cpp `timings` object (prefill/decode
	// split, cache_n, speculative draft counters), set only on the stream's terminal
	// chunk and only when the planner reported one; omitted otherwise.
	Timings *agent.Timings `json:"timings,omitempty"`
	Fak     *FakExt        `json:"fak,omitempty"`
}

// chatStreamResponseNoUsage is a marshal-view of ChatStreamResponse that hoists the
// tri-state Usage handling out of the concrete struct: a nil Usage with
// UsageEmitted=true becomes an explicit JSON null, a nil Usage with
// UsageEmitted=false is omitted, and a non-nil Usage is emitted verbatim.
type chatStreamResponseNoUsage struct {
	ID      string             `json:"id"`
	Object  string             `json:"object"`
	Created int64              `json:"created"`
	Model   string             `json:"model"`
	Choices []ChatStreamChoice `json:"choices"`
	Usage   *agent.Usage       `json:"usage,omitempty"`
	Timings *agent.Timings     `json:"timings,omitempty"`
	Fak     *FakExt            `json:"fak,omitempty"`
}

// MarshalJSON renders the streaming chunk with the OpenAI tri-state `usage` field:
// an opted-in non-final chunk nulls the field (UsageEmitted), the terminal usage
// chunk carries the object, and an un-opted stream omits the field entirely.
func (c ChatStreamResponse) MarshalJSON() ([]byte, error) {
	if c.UsageEmitted && c.Usage == nil {
		type withNull struct {
			chatStreamResponseNoUsage
			Usage *agent.Usage `json:"usage"`
		}
		return json.Marshal(withNull{chatStreamResponseNoUsage: chatStreamResponseNoUsage{
			ID: c.ID, Object: c.Object, Created: c.Created, Model: c.Model,
			Choices: c.Choices, Timings: c.Timings, Fak: c.Fak,
		}})
	}
	return json.Marshal(chatStreamResponseNoUsage{
		ID: c.ID, Object: c.Object, Created: c.Created, Model: c.Model,
		Choices: c.Choices, Usage: c.Usage, Timings: c.Timings, Fak: c.Fak,
	})
}

// ChatStreamChoice is one streamed completion choice.
type ChatStreamChoice struct {
	Index        int       `json:"index"`
	Delta        ChatDelta `json:"delta"`
	FinishReason *string   `json:"finish_reason"`
}

// ChatDelta is the incremental assistant payload in an SSE chunk.
type ChatDelta struct {
	Role             string              `json:"role,omitempty"`
	Content          string              `json:"content,omitempty"`
	ReasoningContent string              `json:"reasoning_content,omitempty"`
	ToolCalls        []ChatDeltaToolCall `json:"tool_calls,omitempty"`
}

// ChatDeltaToolCall mirrors OpenAI's streaming tool-call delta entries.
type ChatDeltaToolCall struct {
	Index    int        `json:"index"`
	ID       string     `json:"id,omitempty"`
	Type     string     `json:"type,omitempty"`
	Function agent.Func `json:"function"`
}

// ChatChoice is one completion choice.
type ChatChoice struct {
	Index        int           `json:"index"`
	Message      agent.Message `json:"message"`
	FinishReason string        `json:"finish_reason"`
}

// CompletionRequest is the LEGACY OpenAI text-completion wire (`POST
// /v1/completions`) — the pre-chat surface vLLM, SGLang, and llama.cpp-server all
// still serve, and that older clients and embedding/eval harnesses still hit. The
// gateway adapts it onto the same in-kernel/upstream completion path the chat route
// uses by wrapping `prompt` as a single user message; there are no tools on this
// wire, so there is no tool-call adjudication. `prompt` is raw because the OpenAI
// wire allows either a bare string or an array of strings; normalizePrompt
// accepts a bare string or a one-element array and refuses a multi-prompt batch.
type CompletionRequest struct {
	Model       string          `json:"model"`
	Prompt      json.RawMessage `json:"prompt"`
	MaxTokens   int             `json:"max_tokens,omitempty"`
	Temperature *float64        `json:"temperature,omitempty"`
	TopP        *float64        `json:"top_p,omitempty"`
	Stop        json.RawMessage `json:"stop,omitempty"`
	Stream      bool            `json:"stream,omitempty"`
	// FakDecodeTrace and Fak.NativeDecodeTokenIDs are the same opt-in pair the
	// chat route honors; only native_decode_token_ids and native_decode_top5 are
	// read from Fak here.
	FakDecodeTrace bool           `json:"fak_decode_trace,omitempty"`
	Fak            *FakRequestExt `json:"fak,omitempty"`
	// Logprobs is the OpenAI legacy top-candidate count. nil keeps it off;
	// a native route answers it from the decode logits on buffered requests.
	Logprobs *int `json:"logprobs,omitempty"`
}

// CompletionResponse is the legacy `text_completion` object: choices carry a bare
// `text` field rather than a chat `message`.
type CompletionResponse struct {
	ID      string             `json:"id"`
	Object  string             `json:"object"`
	Created int64              `json:"created"`
	Model   string             `json:"model"`
	Choices []CompletionChoice `json:"choices"`
	Usage   agent.Usage        `json:"usage"`
	Fak     *FakExt            `json:"fak,omitempty"`
}

// CompletionChoice is one legacy completion choice (text, not a message).
type CompletionChoice struct {
	Index        int                 `json:"index"`
	Text         string              `json:"text"`
	Logprobs     *CompletionLogprobs `json:"logprobs,omitempty"`
	FinishReason *string             `json:"finish_reason"`
}

// CompletionLogprobs is the OpenAI legacy per-generated-token logprob object.
// Rows align with the generated tokens; top_logprobs maps decoded pieces to
// logprobs, so pieces that decode identically keep the most probable entry.
type CompletionLogprobs struct {
	Tokens        []string             `json:"tokens"`
	TokenLogprobs []float64            `json:"token_logprobs"`
	TopLogprobs   []map[string]float64 `json:"top_logprobs"`
}

// CompletionStreamResponse is the legacy SSE chunk shape for `stream: true` on
// `/v1/completions`. It mirrors ChatStreamResponse but each chunk's choice carries a
// `text` fragment instead of a chat `delta`, matching what a legacy OpenAI streaming
// client expects from the text-completion endpoint.
type CompletionStreamResponse struct {
	ID      string                   `json:"id"`
	Object  string                   `json:"object"`
	Created int64                    `json:"created"`
	Model   string                   `json:"model"`
	Choices []CompletionStreamChoice `json:"choices"`
	Usage   *agent.Usage             `json:"usage,omitempty"`
}

// CompletionStreamChoice is one streamed legacy completion choice.
type CompletionStreamChoice struct {
	Index        int     `json:"index"`
	Text         string  `json:"text"`
	FinishReason *string `json:"finish_reason"`
}

// FakExt is the gateway's non-standard response extension: inbound result
// admissions plus the adjudication of every tool_call the model proposed,
// including the dropped ones.
type FakExt struct {
	BeamSearch *NativeBeamSearchWireReceipt `json:"beam_search,omitempty"`

	Adjudications    []ToolAdjudication `json:"adjudications,omitempty"`
	ResultAdmissions []ResultAdmission  `json:"result_admissions,omitempty"`
	// Redactions are the OUTBOUND span-redactions the rung-5 wire point applied to
	// this turn's messages before they were serialized upstream (#572/#882), surfaced
	// so a client/auditor can see what was rewritten AND reverse it: each carries the
	// CAS handle to the byte-exact original. Present only on the non-passthrough
	// re-marshal path (the OpenAI-compatible proxy) where redaction actually runs.
	Redactions []WireRedaction `json:"redactions,omitempty"`
	// NativeArm is the per-turn ArmMetrics of fak's OWNED agent loop (agent.RunArm),
	// present only on a `fak serve --native` response (#1316). It is the witness that the
	// native loop — not an external harness — drove this turn: Turns is the model
	// round-trip count, VDSOHits/Repairs/Quarantines/Denies are the kernel's own tallies
	// over the served loop, and StoppedBySession names the session boundary if one ended
	// the loop early. nil on the proxy path.
	NativeArm *agent.ArmMetrics `json:"native_arm,omitempty"`
	// Compaction is the machine-readable continuation contract for the compaction
	// boundary this turn crossed (#2422), or nil on every turn that did not compact.
	// It is the TYPED twin of the in-band `[fak]` note: the note tells the model what
	// survived, this tells an orchestrator the same fact without parsing prose.
	Compaction *CompactionContract `json:"compaction,omitempty"`
	// NativeInferenceReceipt is emitted only for an explicitly requested,
	// successfully measured in-kernel turn.
	NativeInferenceReceipt *model.NativeInferenceReceipt `json:"native_inference_receipt,omitempty"`
	InputTriggerRoute      *InputTriggerRouteReceipt     `json:"input_trigger_route,omitempty"`
	// NativeDecodeTokenIDs is emitted only alongside an explicitly requested
	// native decode trace and carries the ordered committed token IDs.
	NativeDecodeTokenIDs *agent.NativeDecodeTokenIDs `json:"native_decode_token_ids,omitempty"`
	// NativeDecodeTop5 is emitted only when fak.native_decode_top5 was requested:
	// rows[i] is the top-5 {token_id, logprob} list for generated token i.
	NativeDecodeTop5 *agent.NativeDecodeTopLogprobs `json:"native_decode_top5,omitempty"`
	// DecodeTrace is emitted only for an explicitly requested buffered fak-native
	// turn. Its schema and engine fields make the provenance self-describing.
	DecodeTrace *agent.NativeDecodeTrace `json:"decode_trace,omitempty"`
	// TurnCost is the per-turn cost record (#924), emitted only when the surface is
	// enabled and a record was collected. Omitted otherwise, so response bytes are
	// unchanged when disabled.
	TurnCost *turncost.TurnCostRecord `json:"turn_cost,omitempty"`
	// LoopDepth is emitted only when the request set a loop count or the model is looped.
	LoopDepth *LoopDepthReceipt `json:"loop_depth,omitempty"`
}

// CompactionContract is what a compaction boundary PROMISES the turn that continues past
// it (#2422). A harness that merely summarizes-and-continues has to state that behavior as
// prose convention and hope the model reads it; this is the same statement made verifiable —
// emitted once per boundary, derived from the planner's actual survival sets rather than
// from a description of them.
//
// The two consumers read the SAME record. The model reads it rendered as an in-band note
// (compactionContractNote) and learns which classes survived and which evicted pages are
// re-derivable; an orchestrator reads this struct off `fak.compaction` and needs no prose
// parsing at all. Both therefore cannot disagree about what a boundary did.
type CompactionContract struct {
	// ContractVersion is the schema version of this record (compactionContractVersion). A
	// reader that does not recognise the version must treat the rest as opaque rather than
	// guess: the whole point is that the boundary's meaning is not inferred.
	ContractVersion int `json:"contract_version"`
	// PreservedClasses is the per-survival-class kept/evicted split of the eviction plan,
	// in resistance order (PINNED, REPLAYABLE, EVICTABLE), listing only classes the page
	// set actually contained. This is the "what survived" half, and it is a projection of
	// the plan the compaction ran under — not a re-derivation that could drift from it.
	PreservedClasses []PreservedClassSplit `json:"preserved_classes"`
	// EvictedByteCount is the total wire bytes of the evicted pages: the size of the loss,
	// stated rather than left for the model to notice.
	EvictedByteCount int `json:"evicted_byte_count"`
	// ReplayablePageDigests are the content digests of the evicted pages that class
	// REPLAYABLE — the "what is re-derivable" half. An evicted EVICTABLE page has no digest
	// here because it has no recovery either, and listing one would imply a restore that
	// cannot happen. Capped at maxReplayablePageDigests so a huge shed cannot inflate the
	// response body it is meant to be shrinking.
	ReplayablePageDigests []string `json:"replayable_page_digests,omitempty"`
	// RetentionEffects reports bounded keep/drop metadata that participated in this plan. It
	// contains stable page addresses and provenance tokens only — never transcript bytes or
	// free-form reason text.
	RetentionEffects []RetentionEffect `json:"retention_effects,omitempty"`
	// Instruction is the closed continuation token (compactionContractInstruction): the
	// boundary is a summarize-and-continue, so the turn after it must not treat the
	// shortened transcript as a reason to wrap up.
	Instruction string `json:"instruction"`
}

// RetentionEffect is the bounded wire projection of one retention annotation and the outcome
// of the page it addressed. Reason codes stay internal; the contract exposes only stable IDs,
// the closed intent, provenance, and whether the page was kept or evicted.
type RetentionEffect struct {
	PageID  string `json:"page_id"`
	Intent  string `json:"intent"`
	Source  string `json:"source"`
	Outcome string `json:"outcome"`
}

// PreservedClassSplit is one survival class's outcome in an eviction plan: how many pages of
// that class the plan kept and how many it dropped. Both counts ride together because either
// alone is unreadable — "2 kept" says nothing without the denominator.
type PreservedClassSplit struct {
	Class   string `json:"class"`
	Kept    int    `json:"kept"`
	Evicted int    `json:"evicted"`
}

// WireRedaction is the response view of one agent.TranscriptRedaction: enough to
// audit (which message, which redactor, how many spans, the redacted length) and to
// REVERSE it — Original is the CAS digest wirescreen.Restore resolves byte-exact.
type WireRedaction struct {
	Index    int    `json:"index"`
	Tool     string `json:"tool,omitempty"`
	By       string `json:"by"`
	Original string `json:"original"` // CAS digest of the unredacted original (reversible audit)
	Len      int    `json:"len"`
	Spans    int    `json:"spans,omitempty"` // count of redacted spans
}

// wireRedactionsFrom projects the agent's reversible redaction records onto the wire
// view, or nil when there were none (so the `redactions` key is omitted).
func wireRedactionsFrom(recs []agent.TranscriptRedaction) []WireRedaction {
	if len(recs) == 0 {
		return nil
	}
	out := make([]WireRedaction, 0, len(recs))
	for _, r := range recs {
		out = append(out, WireRedaction{
			Index:    r.Index,
			Tool:     r.Tool,
			By:       r.By,
			Original: r.Original.Digest,
			Len:      r.Len,
			Spans:    len(r.Spans),
		})
	}
	return out
}

// ToolAdjudication is one proposed tool_call's verdict.
type ToolAdjudication struct {
	ToolCallID        string                     `json:"tool_call_id,omitempty"`
	Tool              string                     `json:"tool"`
	ArgsDigest        string                     `json:"args_digest,omitempty"`
	Admitted          bool                       `json:"admitted"`
	Verdict           WireVerdict                `json:"verdict"`
	RepairedArguments json.RawMessage            `json:"repaired_arguments,omitempty"`
	Livelock          *guardrsi.LivelockEnvelope `json:"livelock,omitempty"`
}

// ResultAdmission is one inbound tool result admitted before it is forwarded to
// an upstream model on the OpenAI-compatible proxy path.
type ResultAdmission struct {
	ToolCallID   string                        `json:"tool_call_id,omitempty"`
	Tool         string                        `json:"tool"`
	ResultDigest string                        `json:"result_digest,omitempty"`
	Verdict      WireVerdict                   `json:"verdict"`
	Livelock     *guardrsi.LivelockEnvelope    `json:"livelock,omitempty"`
	ResultShape  *toolshape.ResultShapeReceipt `json:"result_shape,omitempty"`
	// fresh marks a result the admission ledger screened for the FIRST time this turn
	// (#2417) — the held-out banner is announced once, when a result is first admitted,
	// not on every client replay. Request-local and unexported, so it never rides the
	// `fak` wire extension; freshAdmissionNotes reads it to select what to announce.
	fresh bool
}

// itoa is the package-local alias for numfmt.Itoa. The hand-rolled body was
// hoisted into internal/numfmt (it was byte-identical to internal/abi's copy);
// this thin shim stays because internal/gateway/gateway.go — a file outside this
// change's scope — calls itoa directly, and keeping the name avoids touching it.
func itoa(n uint64) string { return numfmt.Itoa(n) }

// normalizeChatMaxTokens folds the OpenAI max_completion_tokens field into MaxTokens.
// max_completion_tokens wins when both are present because max_tokens is the
// deprecated alias; a negative value is carried through so validateSampling still
// rejects it with a 400.
func normalizeChatMaxTokens(req *ChatRequest) {
	if req.MaxCompletionTokens != 0 {
		req.MaxTokens = req.MaxCompletionTokens
	}
}
