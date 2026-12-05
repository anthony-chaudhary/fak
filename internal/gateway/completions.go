package gateway

import (
	"context"
	"encoding/json"
	"net/http"
	"strings"
	"time"

	"github.com/anthony-chaudhary/fak/internal/agent"
)

func decodeAndValidateCompletionRequest(w http.ResponseWriter, r *http.Request) (completionCarrierRequest, string, bool) {
	var body completionCarrierRequest
	if !decodeRequestBody(w, r, &body) {
		return body, "", false
	}
	req, carriers := body.CompletionRequest, body.carriers()
	if req.Fak != nil && req.Fak.BeamSearch != nil {
		writeErrCode(w, http.StatusBadRequest, "native_beam_search_unsupported", "beam search is supported only by nonstreaming native /v1/chat/completions")
		return body, "", false
	}
	prompt, batched := normalizePrompt(req.Prompt)
	if batched {
		writeErrCode(w, http.StatusBadRequest, "prompt_batch_unsupported", "prompt: an array of more than one prompt is a batch, which this route does not serve; send one request per prompt")
		return body, "", false
	}
	if strings.TrimSpace(prompt) == "" {
		writeErr(w, http.StatusBadRequest, "prompt: field required")
		return body, "", false
	}
	if rejectStopLimits(w, normalizeStop(req.Stop)) ||
		rejectGuidedRegexLimits(w, carriers) ||
		rejectInvalidStructuredOutputs(w, carriers.StructuredOutputs) ||
		rejectInvalidSampling(w, validateCompletionSampling(req)) {
		return body, "", false
	}
	if msg := validateSamplingPenalties(body.FrequencyPenalty, body.PresencePenalty); msg != "" {
		writeErrCode(w, http.StatusBadRequest, codeSamplingParamOutOfRange, msg)
		return body, "", false
	}
	if rejectInvalidResponseFormatCarrier(w, carriers.ResponseFormat) {
		return body, "", false
	}
	if msg := validateCompletionDecodeTrace(req); msg != "" {
		writeErr(w, http.StatusBadRequest, msg)
		return body, "", false
	}
	return body, prompt, true
}

func buildCompletionResponse(comp *agent.Completion, req CompletionRequest, respModel, finish string, decodeTraceRequested, decodeTokenIDsRequested, top5Requested bool) CompletionResponse {
	resp := CompletionResponse{
		ID:      "cmpl-fak-" + itoa(uint64(time.Now().UnixNano())),
		Object:  "text_completion",
		Created: time.Now().Unix(),
		Model:   respModel,
		Choices: []CompletionChoice{{Index: 0, Text: comp.Message.Content, FinishReason: &finish}},
		Usage:   comp.Usage,
	}
	if decodeTraceRequested {
		resp.Fak = &FakExt{DecodeTrace: comp.DecodeTrace}
		if decodeTokenIDsRequested {
			resp.Fak.NativeDecodeTokenIDs = comp.NativeDecodeTokenIDs
		}
	}
	if req.Logprobs != nil {
		resp.Choices[0].Logprobs = completionLogprobs(comp.NativeDecodeTopLogprobs, *req.Logprobs)
	}
	if top5Requested {
		if resp.Fak == nil {
			resp.Fak = &FakExt{}
		}
		resp.Fak.NativeDecodeTop5 = truncateTopLogprobs(comp.NativeDecodeTopLogprobs, 5)
	}
	return resp
}

func (s *Server) handleCompletions(w http.ResponseWriter, r *http.Request) {
	if !requireMethod(w, r, http.MethodPost) || s.checkWarmupPending(w) {
		return
	}
	if dl := s.ScalarConfig().CompletionDeadlineMs; dl > 0 {
		ctx, cancel := context.WithTimeout(r.Context(), time.Duration(dl)*time.Millisecond)
		defer cancel()
		r = r.WithContext(ctx)
	}
	releaseEPFanout, waitEPFanout, ok := s.prepareChatEPFanout(w, r, epRouteCompletions)
	if !ok {
		return
	}
	defer waitEPFanout()

	body, prompt, ok := decodeAndValidateCompletionRequest(w, r)
	if !ok {
		return
	}
	req, carriers := body.CompletionRequest, body.carriers()
	decodeTraceRequested := req.FakDecodeTrace
	decodeTokenIDsRequested := req.Fak != nil && req.Fak.NativeDecodeTokenIDs
	top5Requested := req.Fak != nil && req.Fak.NativeDecodeTop5
	topLogprobsK := completionTopLogprobsK(req)

	r, ok = s.prepareChatRoute(w, r, req.Model)
	if !ok || s.refuseNativeModelMismatch(w, r, req.Model, "") {
		return
	}
	if decodeTraceRequested && !s.chatDecodeTraceSupported(req.Model) {
		writeErr(w, http.StatusBadRequest, "fak_decode_trace requires a fak-native model route")
		return
	}
	if !releaseEPFanout(r) {
		return
	}
	reqModel := req.Model
	if reqModel == "" {
		reqModel = s.model
	}
	messages := []agent.Message{{Role: agent.RoleUser, Content: prompt}}

	outcomeOwner := principalFromContext(r.Context())
	ctx, reqTrace, messages, sessionTurn, admitted := s.admitServedRequest(w, r, messages)
	if !admitted {
		return
	}
	finishOutcome := s.beginRequestOutcome(ctx, outcomeOwner, reqTrace, w.Header())
	defer finishOutcome(nil, nil)

	var stream *completionStreamWriter
	if req.Stream && body.Seed == nil {
		stream = newCompletionStreamWriter(w, reqModel)
		if err := stream.open(); err != nil {
			s.logf("gateway: client vanished before the streamed preamble landed: %v", err)
			return
		}
	}

	began := time.Now()
	comp, err := s.completeServed(ctx, sessionTurn, messages, nil,
		agent.WithModel(req.Model),
		agent.WithMaxTokens(sessionTurn.maxTokensFor(req.MaxTokens)),
		agent.WithClientTemperature(req.Temperature),
		agent.WithTopP(req.TopP),
		agent.WithSeed(body.Seed),
		agent.WithStop(normalizeStop(req.Stop)),
		agent.WithResponseFormat(carriers.ResponseFormat),
		agent.WithLogitBias(body.LogitBias),
		agent.WithGuidedDecode(carriers.GuidedDecodeFields()),
		agent.WithFrequencyPenalty(body.FrequencyPenalty),
		agent.WithPresencePenalty(body.PresencePenalty),
		agent.WithChatWireTopK(body.TopK),
		agent.WithMinP(body.MinP),
		agent.WithRawPrompt(),
		agent.WithDecodeTrace(decodeTraceRequested),
		agent.WithNativeDecodeTokenIDs(decodeTokenIDsRequested),
		agent.WithNativeDecodeTopLogprobs(topLogprobsK),
	)
	finishOutcome(comp, err)
	if err != nil {
		s.logf("gateway: upstream model error: %v", err)
		if stream != nil {
			status, code, msg := s.plannerErrorStatus(err)
			stream.fail(status, code, msg)
			return
		}
		s.writeUpstreamErr(w, err)
		return
	}
	if req.Stream && stream == nil {
		stream = newCompletionStreamWriter(w, reqModel)
		if err := stream.open(); err != nil {
			s.logf("gateway: client vanished before the streamed response landed: %v", err)
			return
		}
	}
	if decodeTraceRequested && comp.DecodeTrace == nil {
		writeErr(w, http.StatusBadGateway, "fak-native planner did not produce a decode trace")
		return
	}
	if decodeTokenIDsRequested && comp.NativeDecodeTokenIDs == nil {
		writeErr(w, http.StatusBadGateway, "fak-native planner did not produce native decode token IDs")
		return
	}
	if top5Requested && comp.NativeDecodeTopLogprobs == nil {
		writeErr(w, http.StatusBadGateway, "fak-native planner did not produce native decode top-5 logprobs")
		return
	}

	finish := comp.FinishReason
	if finish == "" {
		finish = "stop"
	}
	respModel := s.responseModel(comp.Model, reqModel, completionStreamModel(stream), "#5514")
	s.logInferenceTurnAs(reqTrace, "openai_completions", req.Stream, comp.Usage, finish, time.Since(began), false, s.consumeDecodedCtxViewEvent(reqTrace), principalFromContext(r.Context()))

	resp := buildCompletionResponse(comp, req, respModel, finish, decodeTraceRequested, decodeTokenIDsRequested, top5Requested)
	if stream != nil {
		writeCompletionStream(stream, resp)
		return
	}
	writeJSON(w, http.StatusOK, resp)
}

type completionCarrierRequest struct {
	CompletionRequest
	Seed                  *int64          `json:"seed,omitempty"`
	LogitBias             map[int]float64 `json:"logit_bias,omitempty"`
	FrequencyPenalty      *float64        `json:"frequency_penalty,omitempty"`
	PresencePenalty       *float64        `json:"presence_penalty,omitempty"`
	TopK                  *int            `json:"top_k,omitempty"`
	MinP                  *float64        `json:"min_p,omitempty"`
	ResponseFormat        json.RawMessage `json:"response_format,omitempty"`
	GuidedJSON            json.RawMessage `json:"guided_json,omitempty"`
	GuidedRegex           json.RawMessage `json:"guided_regex,omitempty"`
	GuidedChoice          json.RawMessage `json:"guided_choice,omitempty"`
	GuidedGrammar         json.RawMessage `json:"guided_grammar,omitempty"`
	GuidedDecodingBackend json.RawMessage `json:"guided_decoding_backend,omitempty"`
	JSONSchema            json.RawMessage `json:"json_schema,omitempty"`
	Regex                 json.RawMessage `json:"regex,omitempty"`
	EBNF                  json.RawMessage `json:"ebnf,omitempty"`
	StructuredOutputs     json.RawMessage `json:"structured_outputs,omitempty"`
}

func (r completionCarrierRequest) carriers() ChatRequest {
	return ChatRequest{
		ResponseFormat:        r.ResponseFormat,
		GuidedJSON:            r.GuidedJSON,
		GuidedRegex:           r.GuidedRegex,
		GuidedChoice:          r.GuidedChoice,
		GuidedGrammar:         r.GuidedGrammar,
		GuidedDecodingBackend: r.GuidedDecodingBackend,
		JSONSchema:            r.JSONSchema,
		Regex:                 r.Regex,
		EBNF:                  r.EBNF,
		StructuredOutputs:     r.StructuredOutputs,
	}
}

func completionStreamModel(stream *completionStreamWriter) string {
	if stream == nil {
		return ""
	}
	return stream.model
}

func validateCompletionSampling(req CompletionRequest) string {
	if req.MaxTokens < 0 {
		return "max_tokens: must be a positive integer"
	}
	return validateSamplingRanges(req.Temperature, req.TopP)
}

func validateCompletionDecodeTrace(req CompletionRequest) string {
	if req.Fak != nil && (req.Fak.NativeInferenceReceipt || req.Fak.InputTrigger != nil) {
		return "fak: only native_decode_token_ids is supported on /v1/completions"
	}
	if req.Fak != nil && req.Fak.NativeDecodeTokenIDs && !req.FakDecodeTrace {
		return "native decode token IDs require fak_decode_trace"
	}
	if req.FakDecodeTrace && req.Stream {
		return "fak_decode_trace requires a buffered fak-native request"
	}
	if req.Logprobs != nil && (*req.Logprobs < 0 || *req.Logprobs > agent.MaxNativeDecodeTopLogprobs) {
		return "logprobs: must be an integer between 0 and 20"
	}
	if req.Fak != nil && req.Fak.NativeDecodeTop5 && req.Stream {
		return "fak.native_decode_top5 requires a buffered fak-native request"
	}
	return ""
}

func completionTopLogprobsK(req CompletionRequest) int {
	k := 0
	if req.Logprobs != nil && !req.Stream {
		k = max(*req.Logprobs, 1)
	}
	if req.Fak != nil && req.Fak.NativeDecodeTop5 {
		k = max(k, 5)
	}
	return k
}

func completionLogprobs(r *agent.NativeDecodeTopLogprobs, n int) *CompletionLogprobs {
	if r == nil {
		return nil
	}
	out := &CompletionLogprobs{
		Tokens:        make([]string, len(r.Chosen)),
		TokenLogprobs: make([]float64, len(r.Chosen)),
		TopLogprobs:   make([]map[string]float64, len(r.Chosen)),
	}
	for i, c := range r.Chosen {
		out.Tokens[i] = c.Token
		out.TokenLogprobs[i] = c.Logprob
		top := map[string]float64{}
		if i < len(r.Rows) {
			for _, cand := range r.Rows[i][:min(n, len(r.Rows[i]))] {
				if _, seen := top[cand.Token]; !seen {
					top[cand.Token] = cand.Logprob
				}
			}
		}
		out.TopLogprobs[i] = top
	}
	return out
}

func truncateTopLogprobs(r *agent.NativeDecodeTopLogprobs, k int) *agent.NativeDecodeTopLogprobs {
	if r == nil {
		return nil
	}
	cp := *r
	cp.K = min(cp.K, k)
	cp.Rows = make([][]agent.NativeTokenLogprob, len(r.Rows))
	for i, row := range r.Rows {
		cp.Rows[i] = row[:min(k, len(row))]
	}
	return &cp
}

func normalizePrompt(raw json.RawMessage) (prompt string, batched bool) {
	b := []byte(raw)
	i := 0
	for i < len(b) && (b[i] == ' ' || b[i] == '\t' || b[i] == '\n' || b[i] == '\r') {
		i++
	}
	if i >= len(b) {
		return "", false
	}
	switch b[i] {
	case '"':
		var s string
		if err := json.Unmarshal(raw, &s); err == nil {
			return s, false
		}
	case '[':
		var arr []string
		if err := json.Unmarshal(raw, &arr); err == nil {
			switch len(arr) {
			case 0:
				return "", false
			case 1:
				return arr[0], false
			default:
				return "", true
			}
		}
	}
	return "", false
}

type completionStreamWriter struct {
	sseStreamWriter
}

func newCompletionStreamWriter(w http.ResponseWriter, model string) *completionStreamWriter {
	return &completionStreamWriter{sseStreamWriter: newSSEStreamWriter(w, "cmpl-fak-", model)}
}

func (p *completionStreamWriter) chunk(text string, finish *string, usage *agent.Usage) CompletionStreamResponse {
	return CompletionStreamResponse{
		ID:      p.id,
		Object:  "text_completion",
		Created: p.created,
		Model:   p.model,
		Choices: []CompletionStreamChoice{{Index: 0, Text: text, FinishReason: finish}},
		Usage:   usage,
	}
}

func (p *completionStreamWriter) open() error {
	return p.openWith(p.chunk("", nil, nil))
}

func writeCompletionStream(p *completionStreamWriter, resp CompletionResponse) {
	if err := p.open(); err != nil {
		return
	}
	choice := resp.Choices[0]
	for _, seg := range segmentContent(choice.Text) {
		if err := writeSSEData(p.w, p.chunk(seg, nil, nil)); err != nil {
			return
		}
	}
	if err := writeSSEData(p.w, p.chunk("", choice.FinishReason, &resp.Usage)); err != nil {
		return
	}
	writeSSEDone(p.w, p.flusher)
}
