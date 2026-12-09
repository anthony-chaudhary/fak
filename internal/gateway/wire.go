package gateway

import (
	"encoding/json"
	"strings"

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

type WireVerdict struct {
	Kind           string            `json:"kind"`                      // ALLOW|DENY|TRANSFORM|QUARANTINE|REQUIRE_WITNESS|DEFER|RESIDUAL|KIND_<n>
	Reason         string            `json:"reason,omitempty"`          // closed refusal vocabulary, e.g. POLICY_BLOCK
	RefusalSubtype string            `json:"refusal_subtype,omitempty"` // granular subtype for TRUST_VIOLATION, e.g. injection_quarantine
	By             string            `json:"by,omitempty"`              // which adjudicator decided (forensics)
	Disposition    string            `json:"disposition,omitempty"`     // RETRYABLE|WAIT|ESCALATE|TERMINAL
	Detail         map[string]string `json:"detail,omitempty"`          // bounded disclosure (e.g. the offending self-modify glob)
}

func renderVerdict(v abi.Verdict, resultMeta map[string]string) WireVerdict {
	w := WireVerdict{Kind: verdictKindName(v.Kind), By: v.By}
	if v.Reason != abi.ReasonNone {
		w.Reason = abi.ReasonName(v.Reason)
		if v.Reason == adjudicator.ReasonTestTamperRefused {
			w.Reason = adjudicator.ReasonTestTamperRefusedName
		}
	}

	switch v.Kind {
	case abi.VerdictDeny:
		w.Disposition = kernel.VerdictDisposition(v)
	case abi.VerdictRequireWitness:
		w.Disposition = "ESCALATE"
	default:
		if v.Kind != abi.VerdictAllow && v.Kind != abi.VerdictTransform &&
			v.Kind != abi.VerdictQuarantine && v.Kind != abi.VerdictDefer {
			w.Disposition = "ESCALATE"
		}
	}

	if wp, ok := v.Payload.(abi.WitnessPayload); ok && wp.Claim != "" {
		w.Detail = map[string]string{"claim": wp.Claim}
	}
	if target := strings.TrimSpace(v.Meta["target"]); target != "" {
		if w.Detail == nil {
			w.Detail = map[string]string{}
		}
		w.Detail["target"] = target
	}
	if recovery := strings.TrimSpace(v.Meta["recovery"]); recovery != "" {
		if w.Detail == nil {
			w.Detail = map[string]string{}
		}
		w.Detail["recovery"] = recovery
	}
	if w.Reason == "TEST_TAMPER_REFUSED" && strings.TrimSpace(w.Detail["recovery"]) == "" {
		if w.Detail == nil {
			w.Detail = map[string]string{}
		}
		w.Detail["recovery"] = RecoveryTestTamper
	}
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

	if id := v.Meta[detailOperatorApprovalID]; id != "" {
		if w.Detail == nil {
			w.Detail = map[string]string{}
		}
		w.Detail[detailOperatorApprovalID] = id
		if v.Meta["posture"] == adjudicator.PostureOperatorApproved {
			w.Detail["posture"] = adjudicator.PostureOperatorApproved
		}
	}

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

type SyscallRequest struct {
	Tool        string                `json:"tool"`
	Arguments   json.RawMessage       `json:"arguments,omitempty"`
	ReadOnly    bool                  `json:"read_only,omitempty"`
	Witness     string                `json:"witness,omitempty"`
	TraceID     string                `json:"trace_id,omitempty"`
	Principal   string                `json:"principal,omitempty"`
	Preferences toolplugin.Preference `json:"preferences,omitempty"`
}

type AdmitRequest struct {
	Tool    string          `json:"tool"`
	Result  json.RawMessage `json:"result,omitempty"`
	Witness string          `json:"witness,omitempty"`
	TraceID string          `json:"trace_id,omitempty"`
}

type ChangesRequest struct {
	Since     uint64 `json:"since,omitempty"`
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

type RevokeResponse struct {
	Witness    string `json:"witness"`
	Evicted    int    `json:"evicted"`
	TrustEpoch uint64 `json:"trust_epoch"`
}

type SessionResetRequest struct {
	TraceID       string          `json:"trace_id,omitempty"`
	ContextTokens int             `json:"context_tokens,omitempty"`
	Messages      []agent.Message `json:"messages,omitempty"`
}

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

type ContextChangeRequest struct {
	ImageDir    string `json:"image_dir"`
	Action      string `json:"action,omitempty"`
	Step        int    `json:"step"`
	Digest      string `json:"digest,omitempty"`
	Reason      string `json:"reason"`
	RequestedBy string `json:"requested_by,omitempty"`
	Witness     string `json:"witness,omitempty"`
}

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

type SyscallResponse struct {
	Verdict              WireVerdict                    `json:"verdict"`
	Result               *ResultEnvelope                `json:"result,omitempty"`
	RepairedArguments    json.RawMessage                `json:"repaired_arguments,omitempty"`
	TraceID              string                         `json:"trace_id,omitempty"`
	Receipt              *AdjudicateReceipt             `json:"receipt,omitempty"`
	PluginTrace          []toolplugin.TraceEvent        `json:"plugin_trace,omitempty"`
	EffectivePreferences *toolplugin.ResolvedPreference `json:"effective_preferences,omitempty"`
}

type AdjudicateReceipt struct {
	Schema     string                  `json:"schema"`
	Outcome    string                  `json:"outcome"`
	DurationNS int64                   `json:"duration_ns"`
	Execution  string                  `json:"execution"`
	Provenance string                  `json:"provenance"`
	Error      *AdjudicateReceiptError `json:"error,omitempty"`
}

type AdjudicateReceiptError struct {
	Code   string `json:"code"`
	Source string `json:"source"`
}

type ResultEnvelope struct {
	Status  string            `json:"status"`
	Content string            `json:"content"`
	Meta    map[string]string `json:"meta,omitempty"`
}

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

type ChatRequest struct {
	Model                 string             `json:"model"`
	Messages              []agent.Message    `json:"messages"`
	Tools                 []agent.ToolDef    `json:"tools,omitempty"`
	MaxTokens             int                `json:"max_tokens,omitempty"`
	MaxCompletionTokens   int                `json:"max_completion_tokens,omitempty"`
	Temperature           *float64           `json:"temperature,omitempty"`
	TopP                  *float64           `json:"top_p,omitempty"`
	Seed                  *int64             `json:"seed,omitempty"`
	Stop                  json.RawMessage    `json:"stop,omitempty"`
	ResponseFormat        json.RawMessage    `json:"response_format,omitempty"`
	ToolChoice            json.RawMessage    `json:"tool_choice,omitempty"`
	LogitBias             map[int]float64    `json:"logit_bias,omitempty"`
	FrequencyPenalty      *float64           `json:"frequency_penalty,omitempty"`
	PresencePenalty       *float64           `json:"presence_penalty,omitempty"`
	TopK                  *int               `json:"top_k,omitempty"`
	MinP                  *float64           `json:"min_p,omitempty"`
	ChatTemplateKwargs    json.RawMessage    `json:"chat_template_kwargs,omitempty"`
	SpeculativeNMax       *int               `json:"speculative.n_max,omitempty"`
	ReasoningEffort       string             `json:"reasoning_effort,omitempty"`
	ThinkingConfig        json.RawMessage    `json:"thinking_config,omitempty"`
	Loops                 *int               `json:"loops,omitempty"`
	VLLMXArgs             json.RawMessage    `json:"vllm_xargs,omitempty"`
	GuidedJSON            json.RawMessage    `json:"guided_json,omitempty"`
	GuidedRegex           json.RawMessage    `json:"guided_regex,omitempty"`
	GuidedChoice          json.RawMessage    `json:"guided_choice,omitempty"`
	GuidedGrammar         json.RawMessage    `json:"guided_grammar,omitempty"`
	GuidedDecodingBackend json.RawMessage    `json:"guided_decoding_backend,omitempty"`
	JSONSchema            json.RawMessage    `json:"json_schema,omitempty"`
	Regex                 json.RawMessage    `json:"regex,omitempty"`
	EBNF                  json.RawMessage    `json:"ebnf,omitempty"`
	StructuredOutputs     json.RawMessage    `json:"structured_outputs,omitempty"`
	Stream                bool               `json:"stream,omitempty"`
	StreamOptions         *ChatStreamOptions `json:"stream_options,omitempty"`
	FakDecodeTrace        bool               `json:"fak_decode_trace,omitempty"`
	Fak                   *FakRequestExt     `json:"fak,omitempty"`
	// AffinityKey carries an optional affinity key for multi-turn prompt cache affinity.
	AffinityKey string `json:"session_id,omitempty"`
	// ServiceTier is the optional OpenAI service tier; see parseClientServiceTier.
	ServiceTier string `json:"service_tier,omitempty"`
}

// FakRequestExt is the opt-in request half of fak's response extension.
type FakRequestExt struct {
	// BeamSearch selects bounded, nonstreaming native CPU search on the chat route.
	BeamSearch *agent.NativeBeamSearchParams `json:"beam_search,omitempty"`

	NativeInferenceReceipt bool                   `json:"native_inference_receipt,omitempty"`
	NativeDecodeTokenIDs   bool                   `json:"native_decode_token_ids,omitempty"`
	NativeDecodeTop5       bool                   `json:"native_decode_top5,omitempty"`
	MultimodalMode         string                 `json:"multimodal_mode,omitempty"`
	InputTrigger           *inputtrigger.Explicit `json:"input_trigger,omitempty"`
}

func (r ChatRequest) DeclaredMultimodalMode() string {
	if r.Fak == nil {
		return ""
	}
	return r.Fak.MultimodalMode
}

type ChatStreamOptions struct {
	IncludeUsage bool `json:"include_usage,omitempty"`
}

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

type ChatResponse struct {
	ID      string         `json:"id"`
	Object  string         `json:"object"`
	Created int64          `json:"created"`
	Model   string         `json:"model"`
	Choices []ChatChoice   `json:"choices"`
	Usage   agent.Usage    `json:"usage"`
	Timings *agent.Timings `json:"timings,omitempty"`
	// ServiceTier echoes the realized tier only when the request sent one.
	ServiceTier string  `json:"service_tier,omitempty"`
	Fak         *FakExt `json:"fak,omitempty"`
}

type ChatStreamResponse struct {
	ID           string             `json:"id"`
	Object       string             `json:"object"`
	Created      int64              `json:"created"`
	Model        string             `json:"model"`
	Choices      []ChatStreamChoice `json:"choices"`
	Usage        *agent.Usage
	UsageEmitted bool
	Timings      *agent.Timings `json:"timings,omitempty"`
	Fak          *FakExt        `json:"fak,omitempty"`
}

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

type CompletionRequest struct {
	Model          string          `json:"model"`
	Prompt         json.RawMessage `json:"prompt"`
	MaxTokens      int             `json:"max_tokens,omitempty"`
	Temperature    *float64        `json:"temperature,omitempty"`
	TopP           *float64        `json:"top_p,omitempty"`
	Stop           json.RawMessage `json:"stop,omitempty"`
	Stream         bool            `json:"stream,omitempty"`
	FakDecodeTrace bool            `json:"fak_decode_trace,omitempty"`
	Fak            *FakRequestExt  `json:"fak,omitempty"`
	Logprobs       *int            `json:"logprobs,omitempty"`
}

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

type CompletionLogprobs struct {
	Tokens        []string             `json:"tokens"`
	TokenLogprobs []float64            `json:"token_logprobs"`
	TopLogprobs   []map[string]float64 `json:"top_logprobs"`
}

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

type FakExt struct {
	BeamSearch *NativeBeamSearchWireReceipt `json:"beam_search,omitempty"`

	Adjudications          []ToolAdjudication             `json:"adjudications,omitempty"`
	ResultAdmissions       []ResultAdmission              `json:"result_admissions,omitempty"`
	Redactions             []WireRedaction                `json:"redactions,omitempty"`
	NativeArm              *agent.ArmMetrics              `json:"native_arm,omitempty"`
	Compaction             *CompactionContract            `json:"compaction,omitempty"`
	NativeInferenceReceipt *model.NativeInferenceReceipt  `json:"native_inference_receipt,omitempty"`
	InputTriggerRoute      *InputTriggerRouteReceipt      `json:"input_trigger_route,omitempty"`
	NativeDecodeTokenIDs   *agent.NativeDecodeTokenIDs    `json:"native_decode_token_ids,omitempty"`
	NativeDecodeTop5       *agent.NativeDecodeTopLogprobs `json:"native_decode_top5,omitempty"`
	DecodeTrace            *agent.NativeDecodeTrace       `json:"decode_trace,omitempty"`
	TurnCost               *turncost.TurnCostRecord       `json:"turn_cost,omitempty"`
	// LoopDepth is emitted only when the request set a loop count or the model is looped.
	LoopDepth *LoopDepthReceipt `json:"loop_depth,omitempty"`
}

type CompactionContract struct {
	ContractVersion       int                   `json:"contract_version"`
	PreservedClasses      []PreservedClassSplit `json:"preserved_classes"`
	EvictedByteCount      int                   `json:"evicted_byte_count"`
	ReplayablePageDigests []string              `json:"replayable_page_digests,omitempty"`
	RetentionEffects      []RetentionEffect     `json:"retention_effects,omitempty"`
	Instruction           string                `json:"instruction"`
}

type RetentionEffect struct {
	PageID  string `json:"page_id"`
	Intent  string `json:"intent"`
	Source  string `json:"source"`
	Outcome string `json:"outcome"`
}

type PreservedClassSplit struct {
	Class   string `json:"class"`
	Kept    int    `json:"kept"`
	Evicted int    `json:"evicted"`
}

type WireRedaction struct {
	Index    int    `json:"index"`
	Tool     string `json:"tool,omitempty"`
	By       string `json:"by"`
	Original string `json:"original"` // CAS digest of the unredacted original (reversible audit)
	Len      int    `json:"len"`
	Spans    int    `json:"spans,omitempty"` // count of redacted spans
}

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

type ResultAdmission struct {
	ToolCallID   string                        `json:"tool_call_id,omitempty"`
	Tool         string                        `json:"tool"`
	ResultDigest string                        `json:"result_digest,omitempty"`
	Verdict      WireVerdict                   `json:"verdict"`
	Livelock     *guardrsi.LivelockEnvelope    `json:"livelock,omitempty"`
	ResultShape  *toolshape.ResultShapeReceipt `json:"result_shape,omitempty"`
	fresh        bool
}

func itoa(n uint64) string { return numfmt.Itoa(n) }

func normalizeChatMaxTokens(req *ChatRequest) {
	if req.MaxCompletionTokens != 0 {
		req.MaxTokens = req.MaxCompletionTokens
	}
}

// applyDefaultReasoningEffort fills an unset request effort from the server
// default; an explicit request value, including "none", is never overridden.
func applyDefaultReasoningEffort(effort *string, serverDefault string) {
	if *effort == "" {
		*effort = serverDefault
	}
}
