package agent

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"strconv"
	"strings"

	"github.com/anthony-chaudhary/fak/internal/modelroute"
)

// Provider names the remote transcript wire to use at the model boundary.
type Provider string

const (
	ProviderOpenAI          Provider = "openai"           // GPT / OpenAI-compatible chat completions
	ProviderOpenAIResponses Provider = "openai-responses" // GPT Responses API item wire
	ProviderAnthropic       Provider = "anthropic"        // Claude Messages API
	ProviderGemini          Provider = "gemini"           // Gemini generateContent API
	ProviderXAI             Provider = "xai"              // Grok / xAI chat completions
)

// ParseProvider accepts the public names and common model-family aliases.
func ParseProvider(s string) (Provider, bool) {
	switch strings.ToLower(strings.TrimSpace(s)) {
	case "", "openai", "gpt", "chat-completions", "openai-compatible":
		return ProviderOpenAI, true
	case "responses", "responses-api", "openai-responses", "astra", "router":
		return ProviderOpenAIResponses, true
	case "anthropic", "claude":
		return ProviderAnthropic, true
	case "gemini", "google":
		return ProviderGemini, true
	case "xai", "grok":
		return ProviderXAI, true
	default:
		return "", false
	}
}

// TranscriptAdapter converts the canonical agent transcript into one provider's
// request/response wire shape. Adapters do not decide policy; HTTPPlanner applies
// pre-send quarantine before invoking them.
type TranscriptAdapter interface {
	Provider() Provider
	Endpoint(baseURL, model string) string
	Headers(apiKey string) map[string]string
	MarshalRequest(adapterRequest) ([]byte, error)
	ParseResponse(raw []byte) (*Completion, error)
}

// responseFieldsParser separates provider field decoding from optional text-tool
// recovery, which needs the tools offered by the current planner request.
type responseFieldsParser interface {
	parseResponseFields(raw []byte) (*Completion, error)
}

type adapterRequest struct {
	Model       string
	Messages    []Message
	Tools       []ToolDef
	Temperature float64
	Seed        *int64
	// OmitTemperature suppresses the temperature field for provider variants that reject
	// it. The normal OpenAI Responses API leaves this false; Codex's ChatGPT backend
	// requires it when using the subscription route.
	OmitTemperature bool
	ServiceTier     modelroute.ServiceMode
	// OmitMaxOutputTokens suppresses max_output_tokens for provider variants that reject
	// it, again scoped to Codex's ChatGPT subscription backend.
	OmitMaxOutputTokens  bool
	MaxTokens            int
	CompletionTokenField string
	ToolChoice           json.RawMessage
	TopP                 *float64 // nil => omit from the wire (planner/provider default)
	TopK                 *int     // nil => omit; only the providers with a native top-k field carry it
	FrequencyPenalty     *float64 // nil => omit; OpenAI-compatible chat wire only
	PresencePenalty      *float64 // nil => omit; OpenAI-compatible chat wire only
	ChatWireTopK         *int     // nil => omit; a client top_k relayed on the OpenAI-compatible chat wire
	MinP                 *float64 // nil => omit; OpenAI-compatible chat wire only
	ChatTemplateKwargs   json.RawMessage
	SpeculativeNMax      *int     // nil => omit; ProviderOpenAI chat wire only (llama-server)
	Loops                int      // 0 => omit; OpenAI-compatible chat wire only, as vllm_xargs.loops
	Stop                 []string // empty => omit from the wire
	// ResponseFormat / LogitBias are the OpenAI structured/guided-decode carriers
	// (#560). They ride on the wire ONLY where the provider has a native field
	// (OpenAI/xAI chat-completions); other providers omit them (their path is
	// ExtraBody). Empty => omit, so an unset structured-decode request is byte-for-byte
	// the pre-seam body.
	ResponseFormat json.RawMessage
	LogitBias      map[int]float64
	ExtraBody      json.RawMessage
	// Stream asks the provider to deliver the completion as an incremental SSE token
	// stream (the StreamingPlanner path). Only the OpenAI-compatible chat wire honors
	// it; every other adapter ignores the field, so a streamed request to them is
	// byte-identical to a buffered one.
	Stream bool
	// OpenAIToolMessagesAsText lowers prior assistant tool_calls and role=tool
	// continuation messages into Qwen text blocks for OpenAI-compatible servers that
	// accept tool schemas but reject OpenAI's continuation fields. It is opt-in only;
	// the default OpenAI/vLLM/SGLang wire keeps native tool_calls + role=tool.
	OpenAIToolMessagesAsText bool
	SystemPlacement          SystemPlacement
	ReasoningEffort          string
	ThinkingBudget           *int
	LocalEndpoint            bool
}

// NewTranscriptAdapter returns the adapter for a provider.
func NewTranscriptAdapter(provider Provider) (TranscriptAdapter, error) {
	if provider == "" {
		provider = ProviderOpenAI
	}
	switch provider {
	case ProviderOpenAI:
		return openAIAdapter{provider: ProviderOpenAI}, nil
	case ProviderOpenAIResponses:
		return openAIResponsesAdapter{}, nil
	case ProviderXAI:
		return openAIAdapter{provider: ProviderXAI}, nil
	case ProviderAnthropic:
		return anthropicAdapter{}, nil
	case ProviderGemini:
		return geminiAdapter{}, nil
	default:
		return nil, fmt.Errorf("unknown provider %q", provider)
	}
}

// OpenAIChatRequestSpec is the planner-free input to MarshalOpenAIChatRequest: the
// canonical request fields an OpenAI-compatible chat-completions upstream accepts.
// Zero-valued optional fields are omitted from the wire exactly as the planner's
// adapterRequest defaults omit them, so a translated body differs from the
// planner-sent body for the same inputs by nothing but the fields the caller set.
// Temperature is the one deliberate caller-visible distinction: nil omits the
// field (upstream default applies), while a non-nil 0 encodes an explicit 0 —
// the /v1/messages planner path sends an explicit 0 when its client omits the
// value, so a translator that wants that shape passes a non-nil 0.
type OpenAIChatRequestSpec struct {
	Model    string
	Messages []Message
	Tools    []ToolDef
	// ToolChoice overrides the adapter default ("auto" when Tools is non-empty).
	// It is the already-mapped OPENAI wire value; a caller holding an Anthropic
	// tool_choice maps it first (pkg/anthropicbridge does).
	ToolChoice      json.RawMessage
	MaxTokens       int
	Temperature     *float64 // nil => omit from the wire (planner/provider default)
	TopP            *float64 // nil => omit from the wire
	Stop            []string // empty => omit from the wire
	Stream          bool     // true => SSE + stream_options.include_usage
	ExtraBody       json.RawMessage
	SystemPlacement SystemPlacement
}

// MarshalOpenAIChatRequest encodes the canonical request as an OpenAI
// chat-completions body — the same encoder HTTPPlanner uses on the OpenAI wire,
// exported for wire-translation callers that hold no planner (the /v1/messages
// routing mode in pkg/anthropicbridge). It adds nothing the planner path does
// not send: a streamed body differs from a buffered one only by the stream flag
// and the usage-carrying stream option.
func MarshalOpenAIChatRequest(spec OpenAIChatRequestSpec) ([]byte, error) {
	req := adapterRequest{
		Model:           spec.Model,
		Messages:        spec.Messages,
		Tools:           spec.Tools,
		ToolChoice:      spec.ToolChoice,
		MaxTokens:       spec.MaxTokens,
		TopP:            spec.TopP,
		Stop:            spec.Stop,
		Stream:          spec.Stream,
		ExtraBody:       spec.ExtraBody,
		SystemPlacement: spec.SystemPlacement,
	}
	if spec.Temperature != nil {
		req.Temperature = *spec.Temperature
	} else {
		req.OmitTemperature = true
	}
	return openAIAdapter{provider: ProviderOpenAI}.MarshalRequest(req)
}

func joinEndpoint(baseURL, suffix string) string {
	return strings.TrimRight(baseURL, "/") + suffix
}

// jsonAuthHeaders builds the common JSON-content request header map and, when
// apiKey is non-empty, sets a single credential header named authHeader to
// authValue (e.g. "Authorization":"Bearer "+key, or "x-goog-api-key":key). The
// providers whose only auth is one such header share this; the anthropic adapter
// has a richer scheme and builds its own.
func jsonAuthHeaders(apiKey, authHeader, authValue string) map[string]string {
	h := map[string]string{"Content-Type": "application/json"}
	if apiKey != "" {
		h[authHeader] = authValue
	}
	return h
}

type apiError struct {
	Message string `json:"message"`
	Type    string `json:"type,omitempty"`
	Code    any    `json:"code,omitempty"`
}

// ---------------------------------------------------------------------------
// OpenAI-compatible chat completions (OpenAI GPT and xAI Grok).
// ---------------------------------------------------------------------------

type openAIAdapter struct{ provider Provider }

// Provider reports the provider this adapter speaks for — ProviderOpenAI or
// ProviderXAI, since both ride the same chat-completions wire.
func (a openAIAdapter) Provider() Provider { return a.provider }

func (a openAIAdapter) Endpoint(baseURL, model string) string {
	return joinEndpoint(baseURL, "/chat/completions")
}

// Headers sets Content-Type and, when apiKey is non-empty, an "Authorization:
// Bearer" header for the OpenAI-compatible chat endpoint.
func (a openAIAdapter) Headers(apiKey string) map[string]string {
	return jsonAuthHeaders(apiKey, "Authorization", "Bearer "+apiKey)
}

// openAIWireMessages omits canonical tool-result status from the OpenAI wire,
// which has no corresponding field, without changing the caller's transcript.
func openAIWireMessages(messages []Message) []Message {
	for _, m := range messages {
		if m.ToolResultIsError {
			out := append([]Message(nil), messages...)
			for i := range out {
				out[i].ToolResultIsError = false
			}
			return out
		}
	}
	return messages
}

type openAIRequest struct {
	ServiceTier         string               `json:"service_tier,omitempty"`
	Model               string               `json:"model"`
	Messages            []Message            `json:"messages"`
	Tools               []ToolDef            `json:"tools,omitempty"`
	ToolChoice          any                  `json:"tool_choice,omitempty"`
	Temperature         *float64             `json:"temperature,omitempty"`
	Seed                *int64               `json:"seed,omitempty"`
	MaxTokens           int                  `json:"max_tokens,omitempty"`
	MaxCompletionTokens int                  `json:"max_completion_tokens,omitempty"`
	ReasoningEffort     string               `json:"reasoning_effort,omitempty"`
	TopP                *float64             `json:"top_p,omitempty"`
	FrequencyPenalty    *float64             `json:"frequency_penalty,omitempty"`
	PresencePenalty     *float64             `json:"presence_penalty,omitempty"`
	TopK                *int                 `json:"top_k,omitempty"`
	MinP                *float64             `json:"min_p,omitempty"`
	ChatTemplateKwargs  json.RawMessage      `json:"chat_template_kwargs,omitempty"` // llama.cpp/vLLM, verbatim
	SpeculativeNMax     *int                 `json:"speculative.n_max,omitempty"`    // llama-server draft-length cap
	VLLMXArgs           json.RawMessage      `json:"vllm_xargs,omitempty"`
	Stop                []string             `json:"stop,omitempty"`
	ResponseFormat      json.RawMessage      `json:"response_format,omitempty"` // #560 structured/guided decode (OpenAI/xAI native)
	LogitBias           map[int]float64      `json:"logit_bias,omitempty"`      // #560 per-token logit mask (OpenAI/xAI native)
	Stream              bool                 `json:"stream,omitempty"`          // true => SSE token stream (StreamingPlanner)
	StreamOptions       *openAIStreamOptions `json:"stream_options,omitempty"`
}

// openAIStreamOptions carries the OpenAI/vLLM/SGLang stream control that asks the
// server to emit a final usage chunk, so a streamed turn still reports token counts.
type openAIStreamOptions struct {
	IncludeUsage bool `json:"include_usage"`
}

type openAIResponse struct {
	ServiceTier string `json:"service_tier,omitempty"`
	Model       string `json:"model"` // the model the upstream reports it served (#82 echo)
	Choices     []struct {
		Message      *Message `json:"message"`
		Delta        *Message `json:"delta,omitempty"`
		FinishReason string   `json:"finish_reason"`
	} `json:"choices"`
	Usage   Usage           `json:"usage"`
	Timings json.RawMessage `json:"timings,omitempty"`
	Error   *apiError       `json:"error"`
}

// MarshalRequest encodes the canonical request as an OpenAI chat-completions body,
// normalizing tool schemas, forwarding the structured-decode carriers (response_format
// /logit_bias), opting into a usage-bearing SSE stream when r.Stream is set, and
// merging any provider ExtraBody.
func (a openAIAdapter) MarshalRequest(r adapterRequest) ([]byte, error) {
	tools := openAICompatibleTools(r.Tools)
	// xAI is a cloud wire and is never slimmed. ProviderOpenAI cannot be told apart from a
	// local OpenAI-wire upstream by name, so the env gate is the only guard there: do not
	// arm FAK_SLIM_TOOL_SCHEMAS against api.openai.com. See tool_slim.go.
	if SlimToolSchemasEnabledFor(r.LocalEndpoint) && a.provider != ProviderXAI {
		tools = SlimToolSchemasForOpenAI(tools, DefaultHotToolNames)
	}
	var toolChoice any
	if len(tools) > 0 {
		toolChoice = "auto"
	}
	if len(r.ToolChoice) > 0 {
		toolChoice = r.ToolChoice
	}
	messages := placeSystemMessages(r.Messages, r.SystemPlacement)
	if r.OpenAIToolMessagesAsText {
		messages = openAIToolMessagesAsText(messages)
	}
	var temp *float64
	if !r.OmitTemperature {
		temp = &r.Temperature
	}
	kwargs, extra := mergeChatTemplateKwargs(r.ChatTemplateKwargs, r.ExtraBody)
	req := openAIRequest{
		ServiceTier:        serviceTierWire(a.Provider(), r.ServiceTier),
		Model:              r.Model,
		Messages:           openAIWireMessages(messages),
		Tools:              tools,
		ToolChoice:         toolChoice,
		Temperature:        temp,
		Seed:               r.Seed,
		MaxTokens:          r.MaxTokens,
		ReasoningEffort:    r.ReasoningEffort,
		TopP:               r.TopP,
		FrequencyPenalty:   unlessExtra(r.FrequencyPenalty, r.ExtraBody, "frequency_penalty"),
		PresencePenalty:    unlessExtra(r.PresencePenalty, r.ExtraBody, "presence_penalty"),
		TopK:               unlessExtra(r.ChatWireTopK, r.ExtraBody, "top_k"),
		MinP:               unlessExtra(r.MinP, r.ExtraBody, "min_p"),
		Stop:               r.Stop,
		ResponseFormat:     r.ResponseFormat,
		LogitBias:          r.LogitBias,
		ChatTemplateKwargs: kwargs,
	}
	switch r.CompletionTokenField {
	case "", "max_tokens":
	case "max_completion_tokens":
		req.MaxTokens = 0
		req.MaxCompletionTokens = r.MaxTokens
	default:
		return nil, fmt.Errorf("unsupported completion token field %q", r.CompletionTokenField)
	}
	var extraFields map[string]json.RawMessage
	if len(extra) > 0 && json.Unmarshal(extra, &extraFields) == nil {
		for _, key := range []string{"max_tokens", "max_completion_tokens"} {
			if _, exists := extraFields[key]; exists {
				return nil, fmt.Errorf("provider extra body must not override %q", key)
			}
		}
	}
	if r.Stream {
		// Ask for usage on the terminal chunk so a streamed turn still reports token
		// counts (OpenAI/vLLM/SGLang honor stream_options.include_usage).
		req.Stream = true
		req.StreamOptions = &openAIStreamOptions{IncludeUsage: true}
	}
	if r.SpeculativeNMax != nil && a.provider == ProviderOpenAI {
		req.SpeculativeNMax = r.SpeculativeNMax
		extra = withoutExtraKey(extra, speculativeNMaxKey)
	}
	if r.Loops > 0 {
		xargs, rest, err := mergeVLLMXArgsLoops(extra, r.Loops)
		if err != nil {
			return nil, err
		}
		req.VLLMXArgs, extra = xargs, rest
	}
	return marshalWithExtraBody(req, extra)
}

const vllmXArgsKey = "vllm_xargs"

// mergeVLLMXArgsLoops folds the per-request loop count into any operator
// vllm_xargs object from ExtraBody, so operator xargs survive and the duplicate
// key does not make marshalWithExtraBody refuse the turn.
func mergeVLLMXArgsLoops(extra json.RawMessage, loops int) (json.RawMessage, json.RawMessage, error) {
	xargs := map[string]json.RawMessage{}
	if len(extra) > 0 {
		var keys map[string]json.RawMessage
		if json.Unmarshal(extra, &keys) == nil {
			if raw, ok := keys[vllmXArgsKey]; ok {
				if err := json.Unmarshal(raw, &xargs); err != nil || xargs == nil {
					return nil, nil, fmt.Errorf("provider extra body %s must be a JSON object", vllmXArgsKey)
				}
				extra = withoutExtraKey(extra, vllmXArgsKey)
			}
		}
	}
	xargs["loops"] = json.RawMessage(strconv.Itoa(loops))
	out, err := json.Marshal(xargs)
	if err != nil {
		return nil, nil, err
	}
	return out, extra, nil
}

const speculativeNMaxKey = "speculative.n_max"

// withoutExtraKey drops key from an ExtraBody object so a per-request value for it
// wins instead of colliding in marshalWithExtraBody. Unlike the sampling keys (see
// unlessExtra), the speculative draft cap is a per-request throughput decision, not a
// sampling control, so the process-wide value is only a default. An unparseable
// extra is returned unchanged for marshalWithExtraBody to refuse.
func withoutExtraKey(extra json.RawMessage, key string) json.RawMessage {
	if len(extra) == 0 {
		return extra
	}
	var keys map[string]json.RawMessage
	if json.Unmarshal(extra, &keys) != nil {
		return extra
	}
	if _, ok := keys[key]; !ok {
		return extra
	}
	delete(keys, key)
	if len(keys) == 0 {
		return nil
	}
	rest, err := json.Marshal(keys)
	if err != nil {
		return extra
	}
	return rest
}

// unlessExtra keeps an operator ExtraBody sampling value authoritative: a client
// value for the same key would otherwise make marshalWithExtraBody refuse the turn.
func unlessExtra[T any](v *T, extra json.RawMessage, key string) *T {
	if v == nil || len(extra) == 0 {
		return v
	}
	var keys map[string]json.RawMessage
	if json.Unmarshal(extra, &keys) == nil {
		if _, ok := keys[key]; ok {
			return nil
		}
	}
	return v
}

// chatWireTopK is the top_k the OpenAI-compatible chat wire carries: only one a
// client sent on that wire, never a TopK aimed at a native-top_k provider.
func chatWireTopK(sp SampleParams) *int {
	if !sp.ChatWireTopK {
		return nil
	}
	return sp.TopK
}

// mergeChatTemplateKwargs folds a client's chat_template_kwargs into an operator
// ExtraBody one: operator keys win, client keys fill the rest, and the key leaves
// the returned ExtraBody so marshalWithExtraBody does not refuse the duplicate.
// A client value that is not an object yields to the operator's.
func mergeChatTemplateKwargs(client, extra json.RawMessage) (json.RawMessage, json.RawMessage) {
	if len(client) == 0 || len(extra) == 0 {
		return client, extra
	}
	var keys map[string]json.RawMessage
	if json.Unmarshal(extra, &keys) != nil {
		return client, extra
	}
	op, ok := keys["chat_template_kwargs"]
	if !ok {
		return client, extra
	}
	var opObj, merged map[string]json.RawMessage
	if json.Unmarshal(op, &opObj) != nil || json.Unmarshal(client, &merged) != nil {
		return nil, extra
	}
	if merged == nil {
		merged = map[string]json.RawMessage{}
	}
	for k, v := range opObj {
		merged[k] = v
	}
	kwargs, err := json.Marshal(merged)
	if err != nil {
		return nil, extra
	}
	delete(keys, "chat_template_kwargs")
	if len(keys) == 0 {
		return kwargs, nil
	}
	rest, err := json.Marshal(keys)
	if err != nil {
		return nil, extra
	}
	return kwargs, rest
}

// foldLateSystemMessages moves every system/developer message that follows the
// first non-system message into a user turn. Qwen-family jinja chat templates
// served by llama.cpp raise "System message must be at the beginning" (HTTP 500)
// on a mid-conversation system message, and the agent loop splices those in as
// steering directives. The leading system run is untouched, so the cacheable
// prefix is stable, and a late directive is never placed between an assistant
// tool call and its tool results.
func foldLateSystemMessages(messages []Message) []Message {
	head := 0
	for head < len(messages) && isSystemRole(messages[head].Role) {
		head++
	}
	late := false
	for _, m := range messages[head:] {
		if isSystemRole(m.Role) {
			late = true
			break
		}
	}
	if !late {
		return messages
	}
	out := make([]Message, 0, len(messages))
	out = append(out, messages[:head]...)
	var pending []string
	for _, m := range messages[head:] {
		if isSystemRole(m.Role) {
			if strings.TrimSpace(m.Content) != "" {
				pending = append(pending, "[system]\n"+m.Content)
			}
			continue
		}
		if len(pending) > 0 && m.Role != RoleTool {
			text := strings.Join(pending, "\n\n")
			pending = nil
			if m.Role == RoleUser {
				m.Content = joinNonEmpty(text, m.Content, "\n\n")
			} else {
				out = append(out, Message{Role: RoleUser, Content: text})
			}
		}
		out = append(out, m)
	}
	if len(pending) > 0 {
		text := strings.Join(pending, "\n\n")
		if last := len(out) - 1; out[last].Role == RoleUser {
			out[last].Content = joinNonEmpty(out[last].Content, text, "\n\n")
		} else {
			out = append(out, Message{Role: RoleUser, Content: text})
		}
	}
	return out
}

func isSystemRole(role string) bool {
	return role == RoleSystem || role == RoleDeveloper
}

func openAIToolMessagesAsText(messages []Message) []Message {
	if len(messages) == 0 {
		return messages
	}
	out := make([]Message, 0, len(messages))
	toolByID := make(map[string]string)
	// prevToolText marks the last emitted message as a tool-response user turn this
	// pass produced, so a run of adjacent RoleTool messages folds into it instead of
	// stacking N single-block user turns (#5797: parallel tool results must stay one
	// logical turn or provider parallelism degrades and the prompt cache bursts).
	prevToolText := false
	for _, m := range messages {
		msg := m
		switch msg.Role {
		case RoleAssistant:
			content := msg.Content
			for _, tc := range msg.ToolCalls {
				name := strings.TrimSpace(tc.Function.Name)
				if id := strings.TrimSpace(tc.ID); id != "" && name != "" {
					toolByID[id] = name
				}
				if name != "" {
					content += qwenToolCallBlock(name, tc.Function.Arguments)
				}
			}
			if msg.FunctionCall != nil {
				if name := strings.TrimSpace(msg.FunctionCall.Name); name != "" {
					content += qwenToolCallBlock(name, msg.FunctionCall.Arguments)
				}
			}
			msg.Content = content
			msg.ToolCalls = nil
			msg.FunctionCall = nil
			prevToolText = false
		case RoleTool:
			name := strings.TrimSpace(msg.Name)
			if name == "" && strings.TrimSpace(msg.ToolCallID) != "" {
				name = toolByID[strings.TrimSpace(msg.ToolCallID)]
			}
			block := qwenToolResponseBlock(name, msg.Content)
			if prevToolText {
				// Join the run, preserving order, into the existing tool-result turn.
				out[len(out)-1].Content += "\n" + block
				continue
			}
			msg.Role = RoleUser
			msg.Content = block
			msg.ToolCalls = nil
			msg.FunctionCall = nil
			msg.ToolCallID = ""
			msg.Name = ""
			prevToolText = true
			out = append(out, msg)
			continue
		default:
			prevToolText = false
		}
		out = append(out, msg)
	}
	return out
}

// openAICompatibleTools keeps only named function tools: a chat-completions
// upstream has no shape for hosted or opaque Responses tools.
func openAICompatibleTools(tools []ToolDef) []ToolDef {
	if len(tools) == 0 {
		return tools
	}
	var out []ToolDef
	for _, td := range tools {
		if len(td.ResponsesWire) > 0 || (td.Type != "" && td.Type != "function") || td.Function.Name == "" {
			continue
		}
		td.Function.Parameters = openAICompatibleSchema(td.Function.Parameters, true)
		out = append(out, td)
	}
	return out
}

func openAICompatibleSchema(raw json.RawMessage, root bool) json.RawMessage {
	// Tool parameter schemas are static for the model's lifetime but MarshalRequest
	// re-normalizes them every turn (#796). Memoize the (provider, root, raw-bytes) ->
	// normalized-bytes mapping: a changed schema is simply a new key, so the cache is
	// self-invalidating with no TTL and no event — the same content-addressed idiom
	// internal/grammar uses one rung over. The cached value is the marshaled bytes (not
	// the parsed tree), so a hit can never alias a map a caller might mutate.
	if cached, ok := loadNormalizedSchema(schemaCacheKeyOpenAI, root, raw); ok {
		return cached
	}
	out := openAICompatibleSchemaCompute(raw, root)
	storeNormalizedSchema(schemaCacheKeyOpenAI, root, raw, out)
	return out
}

func openAICompatibleSchemaCompute(raw json.RawMessage, root bool) json.RawMessage {
	var v any
	if len(raw) == 0 || json.Unmarshal(raw, &v) != nil {
		return rawSchema(`{"type":"object","properties":{}}`)
	}
	normalized := normalizeSchemaValue(v, root)
	b, err := json.Marshal(normalized)
	if err != nil {
		return rawSchema(`{"type":"object","properties":{}}`)
	}
	return b
}

func normalizeSchemaValue(v any, root bool) any {
	obj, ok := v.(map[string]any)
	if !ok {
		if root {
			return map[string]any{"type": "object", "properties": map[string]any{}}
		}
		return map[string]any{"type": "string"}
	}
	if props, ok := obj["properties"].(map[string]any); ok {
		for k, child := range props {
			props[k] = normalizeSchemaValue(child, false)
		}
	}
	if items, ok := obj["items"]; ok {
		obj["items"] = normalizeSchemaValue(items, false)
	}
	if addl, ok := obj["additionalProperties"]; ok {
		switch addl.(type) {
		case map[string]any, []any:
			obj["additionalProperties"] = normalizeSchemaValue(addl, false)
		}
	}
	for _, key := range []string{"anyOf", "oneOf", "allOf"} {
		if alts, ok := obj[key].([]any); ok {
			for i, alt := range alts {
				alts[i] = normalizeSchemaValue(alt, false)
			}
		}
	}
	if _, ok := obj["type"]; !ok && !hasSchemaComposition(obj) {
		switch {
		case root || obj["properties"] != nil || obj["required"] != nil || obj["additionalProperties"] != nil:
			obj["type"] = "object"
			if root && obj["properties"] == nil {
				obj["properties"] = map[string]any{}
			}
		case obj["items"] != nil:
			obj["type"] = "array"
		default:
			obj["type"] = "string"
		}
	}
	return obj
}

func hasSchemaComposition(obj map[string]any) bool {
	for _, key := range []string{"anyOf", "oneOf", "allOf", "$ref", "enum", "const"} {
		if _, ok := obj[key]; ok {
			return true
		}
	}
	return false
}

func marshalWithExtraBody(base any, extra json.RawMessage) ([]byte, error) {
	raw, err := json.Marshal(base)
	if err != nil {
		return nil, err
	}
	if len(extra) == 0 {
		return raw, nil
	}
	var add map[string]json.RawMessage
	if err := json.Unmarshal(extra, &add); err != nil {
		return nil, fmt.Errorf("provider extra body: %w", err)
	}
	if len(add) == 0 {
		return raw, nil
	}
	var doc map[string]json.RawMessage
	if err := json.Unmarshal(raw, &doc); err != nil {
		return nil, err
	}
	for k, v := range add {
		if _, exists := doc[k]; exists {
			return nil, fmt.Errorf("provider extra body must not override %q", k)
		}
		doc[k] = v
	}
	return json.Marshal(doc)
}

// ParseResponse decodes an OpenAI chat-completions response into a Completion,
// taking the first choice's message/finish-reason, upgrading any legacy
// function_call into a tool call, and carrying through usage and the echoed model.
func (a openAIAdapter) ParseResponse(raw []byte) (*Completion, error) {
	comp, err := a.parseResponseFields(raw)
	return normalizeCompletionFields(comp), err
}

func (a openAIAdapter) parseResponseFields(raw []byte) (*Completion, error) {
	var cr openAIResponse
	if err := json.Unmarshal(raw, &cr); err != nil {
		return nil, fmt.Errorf("decode: %w (body: %s)", err, truncate(raw, 200))
	}
	if cr.Error != nil {
		return nil, fmt.Errorf("api error: %s", cr.Error.Message)
	}
	if len(cr.Choices) == 0 {
		return nil, fmt.Errorf("no choices (body: %s)", truncate(raw, 200))
	}
	if cr.Choices[0].Message == nil && cr.Choices[0].Delta == nil {
		return nil, fmt.Errorf("missing or null message and delta")
	}
	var msg Message
	if cr.Choices[0].Message != nil {
		msg = *cr.Choices[0].Message
	}
	if cr.Choices[0].Delta != nil {
		if msg.Role == "" && msg.Content == "" && len(msg.ToolCalls) == 0 && msg.FunctionCall == nil {
			msg = *cr.Choices[0].Delta
		}
	}
	finish := cr.Choices[0].FinishReason
	normalizeLegacyOpenAIFunctionCall(&msg, &finish)
	separateMessageReasoning(&msg)
	return &Completion{
		Message:      msg,
		FinishReason: finish,
		Usage:        cr.Usage,
		Model:        cr.Model,
		ServiceTier:  parseServiceTier(a.Provider(), cr.ServiceTier),
		Timings:      parseOptionalTimings(cr.Timings),
	}, nil
}

// parseOptionalTimings keeps malformed provider metadata from rejecting a valid
// completion or stream chunk. Discard the entire timing object on decode errors;
// a partially decoded measurement must not become a reported timing.
func parseOptionalTimings(raw json.RawMessage) *Timings {
	if len(raw) == 0 {
		return nil
	}
	var timings *Timings
	if json.Unmarshal(raw, &timings) != nil {
		return nil
	}
	return timings
}

func normalizeLegacyOpenAIFunctionCall(msg *Message, finish *string) {
	if msg == nil || msg.FunctionCall == nil {
		return
	}
	if len(msg.ToolCalls) == 0 && msg.FunctionCall.Name != "" {
		msg.ToolCalls = []ToolCall{{
			ID:       "legacy_function_call",
			Type:     "function",
			Function: *msg.FunctionCall,
		}}
		if finish != nil && *finish == "function_call" {
			*finish = "tool_calls"
		}
	}
	msg.FunctionCall = nil
}

// extractDelimitedThinking separates reasoning wrapped between openTag and closeTag
// (case-insensitively) from user-visible content.
func extractDelimitedThinking(s, openTag, closeTag string) (string, string) {
	lower := strings.ToLower(s)
	if !strings.Contains(lower, openTag) && !strings.Contains(lower, closeTag) {
		return s, ""
	}

	var contentBuilder strings.Builder
	var reasoningParts []string

	for len(s) > 0 {
		lower = strings.ToLower(s)
		openIdx := strings.Index(lower, openTag)
		closeIdx := strings.Index(lower, closeTag)

		// Prompt-preseeded case: closing tag before any opening tag.
		if closeIdx >= 0 && (openIdx < 0 || closeIdx < openIdx) {
			r := strings.TrimSpace(s[:closeIdx])
			if r != "" {
				reasoningParts = append(reasoningParts, r)
			}
			s = s[closeIdx+len(closeTag):]
			continue
		}

		if openIdx < 0 {
			// No more think blocks; rest is content.
			contentBuilder.WriteString(s)
			break
		}

		// Content preceding the open tag survives as content.
		if openIdx > 0 {
			contentBuilder.WriteString(s[:openIdx])
		}

		afterOpen := s[openIdx+len(openTag):]
		lowerAfter := strings.ToLower(afterOpen)
		nextClose := strings.Index(lowerAfter, closeTag)
		if nextClose < 0 {
			// Unclosed tag: truncated stream / completion.
			r := strings.TrimSpace(afterOpen)
			if r != "" {
				reasoningParts = append(reasoningParts, r)
			}
			break
		}

		r := strings.TrimSpace(afterOpen[:nextClose])
		if r != "" {
			reasoningParts = append(reasoningParts, r)
		}
		s = afterOpen[nextClose+len(closeTag):]
	}

	content := tidyAfterStrip(contentBuilder.String())
	reasoning := strings.Join(reasoningParts, "\n")
	return content, reasoning
}

// extractThinking separates reasoning content wrapped in thinking delimiters
// (<think>...</think> or <thought>...</thought>) from user-visible content,
// guaranteeing strict separation of reasoning and content.
func extractThinking(s string) (string, string) {
	var allReasoning []string
	c1, r1 := extractDelimitedThinking(s, thinkOpen, thinkClose)
	if r1 != "" {
		allReasoning = append(allReasoning, r1)
	}
	c2, r2 := extractDelimitedThinking(c1, "<thought>", "</thought>")
	if r2 != "" {
		allReasoning = append(allReasoning, r2)
	}
	return c2, strings.Join(allReasoning, "\n")
}

// separateMessageReasoning ensures strict separation of reasoning content and
// tool call tokens on a message. Any thinking delimiters in msg.Content are extracted
// into msg.ReasoningContent, ensuring that tool call syntax and speculative tool
// invocations inside thinking blocks are never exposed to text-tool-call lifting.
func separateMessageReasoning(msg *Message) {
	if msg == nil || msg.Content == "" {
		return
	}
	content, reasoning := extractThinking(msg.Content)
	if reasoning == "" && content == msg.Content {
		return
	}
	msg.Content = content
	if reasoning != "" {
		if msg.ReasoningContent != "" {
			msg.ReasoningContent = strings.TrimSpace(msg.ReasoningContent + "\n" + reasoning)
		} else {
			msg.ReasoningContent = reasoning
		}
		if msg.Thinking != "" {
			msg.Thinking = strings.TrimSpace(msg.Thinking + "\n" + reasoning)
		}
	}
}

// ---------------------------------------------------------------------------
// OpenAI Responses API.
// ---------------------------------------------------------------------------

// Placement decision: the Responses adapter does NOT fold late system messages. Its input
// items carry a typed system/developer role the Responses backend accepts mid-stream, so
// folding would rewrite a legal transcript and move a non-strict cache prefix. The
// leading-only fold is reserved for chat-completions backends that declare
// SystemPlacementLeadingOnly (see system_placement.go).
type openAIResponsesAdapter struct{}

// Provider reports ProviderOpenAIResponses (the OpenAI Responses-API wire).
func (openAIResponsesAdapter) Provider() Provider { return ProviderOpenAIResponses }

func (openAIResponsesAdapter) Endpoint(baseURL, model string) string {
	return joinEndpoint(baseURL, "/responses")
}

// Headers sets Content-Type and, when apiKey is non-empty, an "Authorization:
// Bearer" header for the Responses endpoint.
func (openAIResponsesAdapter) Headers(apiKey string) map[string]string {
	return jsonAuthHeaders(apiKey, "Authorization", "Bearer "+apiKey)
}

type openAIResponsesRequest struct {
	Model           string                    `json:"model"`
	Input           []openAIResponsesItem     `json:"input"`
	Tools           []json.RawMessage         `json:"tools,omitempty"`
	ToolChoice      string                    `json:"tool_choice,omitempty"`
	Temperature     *float64                  `json:"temperature,omitempty"`
	MaxOutputTokens *int                      `json:"max_output_tokens,omitempty"`
	TopP            *float64                  `json:"top_p,omitempty"` // Responses API has no `stop`
	Reasoning       *openAIResponsesReasoning `json:"reasoning,omitempty"`
	// Text carries the Responses-API structured-output control. The chat wire's
	// `response_format` carrier (adapterRequest.ResponseFormat) maps here as
	// `text.format`: a `json_schema` body is flattened (its inner `json_schema`
	// wrapper hoisted into `format`), `json_object`/`text` pass through. The
	// Responses API deprecated the flat `response_format` key in favor of this
	// nesting, so this is how the SAME structured-output request reaches /responses.
	Text   *openAIResponsesText `json:"text,omitempty"`
	Store  bool                 `json:"store"`
	Stream bool                 `json:"stream,omitempty"`
	// PromptCacheKey is the OpenAI Responses cross-shard cache-routing hint. On this
	// wire the provider prompt cache is AUTOMATIC and prefix-keyed (no cache_control
	// grammar, unlike Anthropic), so the documented lever to raise its hit rate is to
	// pin a stable prompt_cache_key that routes requests sharing a prefix onto the same
	// upstream cache node. responsesPromptCacheKey derives it from the cacheable HEAD
	// (model + system instructions + tools), so it is identical across every turn of a
	// session AND across sessions that share the same fixed harness prefix — the Codex
	// case, where a large constant system prompt then stays warm on one node instead of
	// re-warming per session. This is the Responses-wire analogue of the Anthropic
	// managed-cache 1h-TTL upgrade; responsesPromptCacheKey is the single live producer
	// of this hint (there is no parallel implementation elsewhere to keep in sync). It
	// rides at the END of the body, behind the model+input head, so it never perturbs the
	// stable leading bytes the prefix cache keys on.
	// Empty => omit (so a caller that computed no key is byte-for-byte the pre-seam body).
	PromptCacheKey string `json:"prompt_cache_key,omitempty"`
}

type openAIResponsesReasoning struct {
	Effort string `json:"effort,omitempty"`
}

// openAIResponsesText is the `text` envelope on the Responses API; only its
// `format` member carries the structured-output spec we forward.
type openAIResponsesText struct {
	Format json.RawMessage `json:"format,omitempty"`
}

type openAIResponsesItem struct {
	Type      string `json:"type,omitempty"`
	Role      string `json:"role,omitempty"`
	Content   any    `json:"content,omitempty"`
	ID        string `json:"id,omitempty"`
	CallID    string `json:"call_id,omitempty"`
	Name      string `json:"name,omitempty"`
	Namespace string `json:"namespace,omitempty"`
	Arguments string `json:"arguments,omitempty"`
	Output    string `json:"output,omitempty"`
	Summary   any    `json:"summary,omitempty"`
}

type openAIResponsesTool struct {
	Type        string          `json:"type"`
	Name        string          `json:"name"`
	Description string          `json:"description,omitempty"`
	Parameters  json.RawMessage `json:"parameters,omitempty"`
	Strict      bool            `json:"strict"`
}

type openAIResponsesResponse struct {
	ServiceTier string `json:"service_tier,omitempty"`
	Status      string `json:"status"`
	Model       string `json:"model"` // the model the upstream reports it served (#82 echo)
	Output      []struct {
		ID        string          `json:"id"`
		Type      string          `json:"type"`
		Role      string          `json:"role,omitempty"`
		Status    string          `json:"status,omitempty"`
		CallID    string          `json:"call_id,omitempty"`
		Name      string          `json:"name,omitempty"`
		Namespace string          `json:"namespace,omitempty"`
		Arguments string          `json:"arguments,omitempty"`
		Text      string          `json:"text,omitempty"`
		Summary   json.RawMessage `json:"summary,omitempty"`
		Content   []struct {
			Type string `json:"type"`
			Text string `json:"text,omitempty"`
		} `json:"content,omitempty"`
	} `json:"output"`
	OutputText string `json:"output_text,omitempty"`
	Usage      struct {
		ServiceTier         string                       `json:"service_tier,omitempty"`
		InputTokens         int                          `json:"input_tokens"`
		OutputTokens        int                          `json:"output_tokens"`
		TotalTokens         int                          `json:"total_tokens"`
		InputTokensDetails  *UsageTokenDetails           `json:"input_tokens_details,omitempty"`
		PromptTokensDetails *UsageTokenDetails           `json:"prompt_tokens_details,omitempty"`
		OutputTokensDetails *UsageCompletionTokenDetails `json:"output_tokens_details,omitempty"`
	} `json:"usage"`
	Error             *apiError       `json:"error"`
	IncompleteDetails json.RawMessage `json:"incomplete_details"`
}

// MarshalRequest encodes the canonical request as a Responses-API body: messages
// become input items, tools become function declarations, and the chat-style
// response_format carrier is mapped onto the Responses `text.format` shape. The
// Responses API has no `stop`, so Stop is dropped, and Store is forced false.
// Any provider ExtraBody (the FAK_PROVIDER_EXTRA_BODY_JSON / guided-decode escape
// hatch) is merged into the body top-level via marshalWithExtraBody, same as the
// chat openAIAdapter — this wire is the sanctioned ExtraBody path for top_k and
// friends (chat.go: "OpenAI/xAI/Responses have none, so ... via ExtraBody"), and
// reservedExtraBodyKey already fences the Responses core keys (input,
// max_output_tokens, store), so a merge can extend the body but never rewrite it.
func (openAIResponsesAdapter) MarshalRequest(r adapterRequest) ([]byte, error) {
	if r.Seed != nil {
		return nil, fmt.Errorf("provider %s: %w", ProviderOpenAIResponses, ErrSeedUnsupported)
	}
	if err := validateModelSamplingParams(r.Model, !r.OmitTemperature, r.TopP, r.ExtraBody); err != nil {
		return nil, fmt.Errorf("provider %s: %w", ProviderOpenAIResponses, err)
	}
	toolChoice := ""
	if len(r.Tools) > 0 {
		toolChoice = "auto"
	}
	var temp *float64
	if !r.OmitTemperature {
		temp = &r.Temperature
	}
	var maxOutput *int
	if !r.OmitMaxOutputTokens && r.MaxTokens > 0 {
		maxOutput = &r.MaxTokens
	}
	var reasoning *openAIResponsesReasoning
	if r.ReasoningEffort != "" {
		reasoning = &openAIResponsesReasoning{Effort: r.ReasoningEffort}
	}
	return marshalWithExtraBody(openAIResponsesRequest{
		Model:           r.Model,
		Input:           openAIResponsesInput(r.Messages),
		Tools:           openAIResponsesTools(r.Tools),
		ToolChoice:      toolChoice,
		Temperature:     temp,
		MaxOutputTokens: maxOutput,
		TopP:            r.TopP,
		Reasoning:       reasoning,
		Text:            responsesText(r.ResponseFormat),
		Store:           false,
		Stream:          r.Stream,
		PromptCacheKey:  responsesPromptCacheKey(r.Model, r.Messages, r.Tools),
	}, r.ExtraBody)
}

// responsesPromptCacheKey derives the stable prompt_cache_key for the Responses wire
// from the request's cacheable HEAD — the model, the leading contiguous run of
// system/developer instruction messages (a RoleSystem item appearing after the first
// non-system message is conversation suffix, not head, and never feeds the key),
// and the tool declarations — the bytes the provider's automatic prefix cache
// actually keys on. Hashing only the head (never the per-turn user/assistant/tool
// suffix) makes the key identical across every turn of a session AND across sessions
// that share the same fixed harness prefix, so a large constant system prompt (Codex)
// stays warm on ONE upstream cache node instead of re-warming per session. Routing is a
// bias, never a correctness input (a miss only ever costs latency), so an over-broad key
// is safe: it can only share warmth, never leak state.
//
// The value is a 32-hex-char (128-bit) sha256 truncation. The 32-char width is
// load-bearing, not cosmetic: the Responses API caps prompt_cache_key at 64 characters
// and the Codex/ChatGPT subscription backend returns a 400 on a longer value, so the
// truncation keeps the routing hint safely under the cap (do NOT widen this to the full
// 64-hex digest). 128 bits is still wide enough that two distinct heads colliding is a
// cryptographic non-event. This function is the ONLY live producer of the hint — it does
// not mirror any other implementation (the once-referenced vcachegov.AffinityHeader was
// dead code, cut in #5190), so this [:32] and the NUL separators below are the single
// place the invariant lives. A NUL separator between components guards against
// concatenation collisions; an empty head still hashes to a deterministic key, so even
// a bare request is pinned rather than left to per-request routing.
// RoleDeveloper is the OpenAI developer message role, treated equivalently to RoleSystem
// in the leading instruction head.
const RoleDeveloper = "developer"

func responsesPromptCacheKey(model string, messages []Message, tools []ToolDef) string {
	h := sha256.New()
	_, _ = h.Write([]byte(strings.TrimSpace(model)))
	_, _ = h.Write([]byte{0})
	for _, m := range messages {
		// Only the LEADING contiguous run of system/developer turns is the instruction
		// head; the first non-system/non-developer message anchors it. Everything after — including a
		// late RoleSystem or RoleDeveloper steering item spliced mid-conversation — is conversation suffix
		// and is deliberately excluded so the key stays stable turn-to-turn and shareable
		// across sessions with the same harness prompt.
		if m.Role != RoleSystem && m.Role != RoleDeveloper && m.Role != "developer" {
			break
		}
		_, _ = h.Write([]byte(m.Content))
		_, _ = h.Write([]byte{0})
	}
	_, _ = h.Write([]byte{0})
	for _, t := range tools {
		if len(t.ResponsesWire) > 0 {
			_, _ = h.Write(t.ResponsesWire)
			_, _ = h.Write([]byte{0})
			continue
		}
		_, _ = h.Write([]byte(t.Function.Name))
		_, _ = h.Write([]byte{0})
		_, _ = h.Write([]byte(t.Function.Description))
		_, _ = h.Write([]byte{0})
		_, _ = h.Write([]byte(t.Function.Parameters))
		_, _ = h.Write([]byte{0})
	}
	// [:32] is a hard cap, not a preference: the Codex/ChatGPT backend 400s a prompt_cache_key
	// longer than 64 chars (see doc above). TestResponsesPromptCacheKeyPresentAndStable pins len==32.
	return hex.EncodeToString(h.Sum(nil))[:32]
}

func openAIResponsesInput(messages []Message) []openAIResponsesItem {
	out := make([]openAIResponsesItem, 0, len(messages))
	for _, m := range messages {
		switch m.Role {
		case RoleAssistant:
			if m.ReasoningContent != "" {
				out = append(out, openAIResponsesItem{
					Type: "reasoning",
					Summary: []map[string]string{{
						"type": "summary_text", "text": m.ReasoningContent,
					}},
				})
			}
			if m.Content != "" {
				out = append(out, openAIResponsesItem{Type: "message", Role: "assistant", Content: []map[string]string{{
					"type": "output_text", "text": m.Content,
				}}})
			}
			for _, tc := range m.ToolCalls {
				callID := tc.ID
				out = append(out, openAIResponsesItem{
					Type:      "function_call",
					CallID:    callID,
					Name:      tc.Function.Name,
					Namespace: tc.Function.Namespace,
					Arguments: tc.Function.Arguments,
				})
			}
		case RoleTool:
			out = append(out, openAIResponsesItem{
				Type:   "function_call_output",
				CallID: m.ToolCallID,
				Output: m.Content,
			})
		default:
			if m.Content != "" {
				out = append(out, openAIResponsesItem{Role: m.Role, Content: m.Content})
			}
		}
	}
	return out
}

func openAIResponsesTools(tools []ToolDef) []json.RawMessage {
	if len(tools) == 0 {
		return nil
	}
	out := make([]json.RawMessage, 0, len(tools))
	for _, t := range tools {
		if len(t.ResponsesWire) > 0 {
			out = append(out, append(json.RawMessage(nil), t.ResponsesWire...))
			continue
		}
		w, err := json.Marshal(openAIResponsesTool{Type: "function", Name: t.Function.Name, Description: t.Function.Description, Parameters: t.Function.Parameters, Strict: false})
		if err == nil {
			out = append(out, w)
		}
	}
	return out
}

// ParseResponse decodes a Responses-API response into a Completion: it gathers
// output_text parts as content and function_call items as tool calls, falls back to
// the top-level output_text, extracts reasoning items into ReasoningContent, derives
// the finish reason from the calls/status, and maps the input/output/cached/reasoning
// token details into Usage.
func (a openAIResponsesAdapter) ParseResponse(raw []byte) (*Completion, error) {
	comp, err := a.parseResponseFields(raw)
	return normalizeCompletionFields(comp), err
}

func (a openAIResponsesAdapter) parseResponseFields(raw []byte) (*Completion, error) {
	var rr openAIResponsesResponse
	if err := json.Unmarshal(raw, &rr); err != nil {
		return nil, fmt.Errorf("decode: %w (body: %s)", err, truncate(raw, 200))
	}
	if rr.Error != nil {
		return nil, fmt.Errorf("api error: %s", rr.Error.Message)
	}
	// An output item is not completion authority for its enclosing response.
	// Keep omitted status compatible with existing Responses-style endpoints.
	if rr.Status != "" && rr.Status != "completed" {
		return nil, fmt.Errorf("response status %q is not completed: incomplete_details=%s", rr.Status, rr.IncompleteDetails)
	}
	var content []string
	var reasoning []string
	var calls []ToolCall
	for _, item := range rr.Output {
		switch item.Type {
		case "message":
			for _, part := range item.Content {
				if part.Type == "output_text" && part.Text != "" {
					cText, rText := extractThinking(part.Text)
					if cText != "" {
						content = append(content, cText)
					}
					if rText != "" {
						reasoning = append(reasoning, rText)
					}
				}
			}
		case "reasoning":
			var rparts []string
			if item.Text != "" {
				rparts = append(rparts, item.Text)
			}
			for _, part := range item.Content {
				if part.Text != "" {
					rparts = append(rparts, part.Text)
				}
			}
			if len(item.Summary) > 0 {
				var s string
				if err := json.Unmarshal(item.Summary, &s); err == nil && s != "" {
					rparts = append(rparts, s)
				} else {
					var sumParts []struct {
						Type string `json:"type"`
						Text string `json:"text,omitempty"`
					}
					if err := json.Unmarshal(item.Summary, &sumParts); err == nil {
						for _, p := range sumParts {
							if p.Text != "" {
								rparts = append(rparts, p.Text)
							}
						}
					} else {
						var strList []string
						if err := json.Unmarshal(item.Summary, &strList); err == nil {
							for _, str := range strList {
								if str != "" {
									rparts = append(rparts, str)
								}
							}
						}
					}
				}
			}
			if len(rparts) > 0 {
				reasoning = append(reasoning, strings.Join(rparts, "\n"))
			}
		case "function_call":
			id := item.CallID
			if id == "" {
				id = item.ID
			}
			args := item.Arguments
			if strings.TrimSpace(args) == "" {
				args = "{}"
			}
			calls = append(calls, ToolCall{ID: id, Type: "function", Function: Func{Name: item.Name, Namespace: item.Namespace, Arguments: args}})
		}
	}
	if len(content) == 0 && rr.OutputText != "" {
		cText, rText := extractThinking(rr.OutputText)
		if cText != "" {
			content = append(content, cText)
		}
		if rText != "" {
			reasoning = append(reasoning, rText)
		}
	}
	if len(content) == 0 && len(calls) == 0 && len(reasoning) == 0 {
		return nil, fmt.Errorf("no output items (body: %s)", truncate(raw, 200))
	}
	finish := "stop"
	if len(calls) > 0 {
		finish = "tool_calls"
	} else if rr.Status != "" && rr.Status != "completed" {
		finish = rr.Status
	}
	details := rr.Usage.InputTokensDetails
	if details == nil {
		details = rr.Usage.PromptTokensDetails
	}
	msg := Message{
		Role:             RoleAssistant,
		Content:          strings.Join(content, "\n"),
		ReasoningContent: strings.Join(reasoning, "\n"),
		ToolCalls:        calls,
	}
	separateMessageReasoning(&msg)
	return &Completion{
		Message:      msg,
		FinishReason: finish,
		Model:        rr.Model,
		ServiceTier:  parseServiceTier(ProviderOpenAIResponses, rr.ServiceTier),
		Usage: Usage{
			PromptTokens:            rr.Usage.InputTokens,
			CompletionTokens:        rr.Usage.OutputTokens,
			TotalTokens:             rr.Usage.TotalTokens,
			PromptTokensDetails:     details,
			CompletionTokensDetails: rr.Usage.OutputTokensDetails,
		},
	}, nil
}
