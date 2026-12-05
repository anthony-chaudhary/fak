package gateway

import (
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"strings"

	"github.com/anthony-chaudhary/fak/internal/agent"
)

var errGeminiToolCallConformance = errors.New("upstream tool-call format not recognized; refusing to skip adjudication")

type geminiGenerateContentResponse struct {
	Candidates    []geminiCandidateOut `json:"candidates"`
	UsageMetadata geminiUsageOut       `json:"usageMetadata"`
	ModelVersion  string               `json:"modelVersion,omitempty"`
	Fak           *FakExt              `json:"fak,omitempty"`
}

type geminiCandidateOut struct {
	Content      geminiContentOut `json:"content"`
	FinishReason string           `json:"finishReason"`
	Index        int              `json:"index,omitempty"`
}

type geminiContentOut struct {
	Role  string                `json:"role,omitempty"`
	Parts []agent.GeminiPartOut `json:"parts"`
}

// geminiUsageOut mirrors the generateContent usageMetadata object.
type geminiUsageOut struct {
	PromptTokenCount        int `json:"promptTokenCount"`
	CandidatesTokenCount    int `json:"candidatesTokenCount"`
	TotalTokenCount         int `json:"totalTokenCount"`
	CachedContentTokenCount int `json:"cachedContentTokenCount,omitempty"`
}

type geminiTurn struct {
	candidates       []geminiCandidateOut
	usage            geminiUsageOut
	model            string
	adjs             []ToolAdjudication
	resultAdmissions []ResultAdmission
}

func (t *geminiTurn) response() geminiGenerateContentResponse {
	return geminiGenerateContentResponse{
		Candidates:    t.candidates,
		UsageMetadata: t.usage,
		ModelVersion:  t.model,
		Fak:           fakExtFrom(t.adjs, t.resultAdmissions),
	}
}

func (s *Server) handleGeminiGenerateContent(w http.ResponseWriter, r *http.Request) {
	if !requireMethod(w, r, http.MethodPost) {
		return
	}
	if s.checkWarmupPending(w) {
		return
	}
	model, method, ok := parseGeminiPath(r.URL.Path)
	if !ok {
		writeErr(w, http.StatusNotFound, "unknown Gemini route")
		return
	}
	switch method {
	case "generateContent", "streamGenerateContent":
	default:
		writeErr(w, http.StatusNotFound, "unknown Gemini method "+method)
		return
	}
	releaseEPFanout, waitEPFanout, ok := s.prepareChatEPFanout(w, r, epRouteGeminiGenerateContent)
	if !ok {
		return
	}
	defer waitEPFanout()
	r.Body = http.MaxBytesReader(w, r.Body, maxBody)
	raw := make([]byte, 0, 4096)
	buf := make([]byte, 32*1024)
	for {
		n, err := r.Body.Read(buf)
		raw = append(raw, buf[:n]...)
		if err != nil {
			break
		}
	}
	req, err := agent.DecodeGeminiGenerateContentRequest(raw, model)
	if err != nil {
		writeErr(w, http.StatusBadRequest, "malformed request body: "+err.Error())
		return
	}
	if len(req.Messages) == 0 {
		writeErr(w, http.StatusBadRequest, "contents: field required")
		return
	}
	if rejectStopLimits(w, req.StopSequences) {
		return
	}
	s.bindUnkeyedWireConversation(w, r, "gemini", model, raw)
	stream := req.Stream || method == "streamGenerateContent"
	r, ok = s.prepareChatRoute(w, r, model)
	if !ok {
		return
	}
	if s.refuseNativeModelMismatch(w, r, model, "") {
		return
	}
	if !releaseEPFanout(r) {
		return
	}

	ctx, reqTrace, sessionTurn, ok, canceled := s.beginServedRequest(w, r)
	if canceled {
		return
	}
	if !ok {
		writeSessionRefusal(w, sessionTurn.state)
		return
	}
	defer sessionTurn.complete()
	r = r.WithContext(ctx)

	if len(req.Messages) > 0 {
		req.Messages = CanonicalizePromptOrder(req.Messages)
	}
	if len(req.Tools) > 1 {
		req.Tools = CanonicalizeToolDefs(req.Tools)
	}

	resultAdmissions, err := s.admitInboundResults(ctx, req.Messages, req.Tools, reqTrace)
	if err != nil {
		writeErr(w, http.StatusBadGateway, "upstream cache invalidation failed")
		return
	}

	var temp *float64
	if req.Temperature != 0 {
		temp = &req.Temperature
	}
	opts := []agent.SampleOpt{
		agent.WithModel(model),
		agent.WithMaxTokens(sessionTurn.maxTokensFor(req.MaxTokens)),
		agent.WithClientTemperature(temp),
		agent.WithTopP(req.TopP),
		agent.WithTopK(req.TopK),
		agent.WithStop(req.StopSequences),
	}

	if stream {
		s.streamGeminiPending(w, r, req, opts, reqTrace, model, sessionTurn, resultAdmissions)
		return
	}

	turn, err := s.completeGeminiTurn(ctx, req, opts, reqTrace, model, sessionTurn, resultAdmissions)
	if err != nil {
		s.writeGeminiUpstreamError(w, err)
		return
	}
	writeJSON(w, http.StatusOK, turn.response())
}

func (s *Server) completeGeminiTurn(ctx context.Context, req *agent.GeminiGenerateContentRequest, opts []agent.SampleOpt, reqTrace, model string, sessionTurn servedSessionTurn, resultAdmissions []ResultAdmission) (*geminiTurn, error) {
	ctx = s.withToolCallParseObserver(ctx)
	comp, err := s.completeServed(ctx, sessionTurn, req.Messages, req.Tools, opts...)
	if err != nil {
		return nil, err
	}
	asst := comp.Message
	asst.Role = agent.RoleAssistant

	if comp.ToolCallsDropped && len(asst.ToolCalls) == 0 {
		s.metrics.observeToolCallParse(toolCallParseOutcomeFailClosed, "", toolCallDropReasonName(comp))
		s.logf("gateway: upstream announced tool_calls but none parsed (conformance fail-closed); model=%s reason=%s finish_reason=%s completion_tokens=%d", model, toolCallDropReasonName(comp), toolCallLogFinishReason(comp.FinishReason), comp.Usage.CompletionTokens)
		return nil, errGeminiToolCallConformance
	} else if len(asst.ToolCalls) > 0 {
		s.metrics.observeToolCallParse(toolCallParseOutcomeStructured, "", "")
	}

	kept, adjs, dropped, servedText, servedHits, bodyRefused := s.adjudicateProposedTurn(ctx, asst, reqTrace)
	asst.ToolCalls = kept
	if bodyRefused {
		asst.Content = ""
	}
	if servedText != "" {
		if asst.Content != "" {
			asst.Content += "\n" + servedText
		} else {
			asst.Content = servedText
		}
	}
	if servedHits > 0 {
		s.metrics.recordServedInline(servedHits)
	}

	parts := agent.GeminiResponseParts(asst)

	if dropped > 0 || anyRepaired(adjs) || anyLivelock(adjs) {
		if note := adjudicationNote(adjs); note != "" {
			parts = prependGeminiTextPart(parts, note)
		}
	}
	if note := resultAdmissionNote(freshAdmissionNotes(resultAdmissions)); note != "" {
		parts = prependGeminiTextPart(parts, note)
	}
	if note := s.toolFailureNoteOnce(reqTrace, req.Messages); note != "" {
		parts = prependGeminiTextPart(parts, note)
	}
	if len(parts) == 0 && dropped > 0 {
		parts = prependGeminiTextPart(parts, denySummary(adjs))
	}

	modelVersion := comp.Model
	if modelVersion == "" {
		modelVersion = model
	}
	if modelVersion == "" {
		modelVersion = s.model
	}

	total := comp.Usage.TotalTokens
	if total == 0 {
		total = comp.Usage.PromptTokens + comp.Usage.CompletionTokens
	}
	return &geminiTurn{
		candidates: []geminiCandidateOut{{
			Content:      geminiContentOut{Role: "model", Parts: parts},
			FinishReason: agent.GeminiFinishReason(comp.FinishReason),
		}},
		usage: geminiUsageOut{
			PromptTokenCount:        comp.Usage.PromptTokens,
			CandidatesTokenCount:    comp.Usage.CompletionTokens,
			TotalTokenCount:         total,
			CachedContentTokenCount: comp.Usage.CachedPromptTokens(),
		},
		model:            modelVersion,
		adjs:             adjs,
		resultAdmissions: resultAdmissions,
	}, nil
}

func (s *Server) streamGeminiPending(w http.ResponseWriter, r *http.Request, req *agent.GeminiGenerateContentRequest, opts []agent.SampleOpt, reqTrace, model string, sessionTurn servedSessionTurn, resultAdmissions []ResultAdmission) {
	turn, err := s.completeGeminiTurn(r.Context(), req, opts, reqTrace, model, sessionTurn, resultAdmissions)
	if err != nil {
		s.writeGeminiUpstreamError(w, err)
		return
	}
	w.Header().Set("Content-Type", "text/event-stream")
	w.Header().Set("Cache-Control", "no-cache")
	w.Header().Set("Connection", "keep-alive")
	w.WriteHeader(http.StatusOK)
	b, _ := json.Marshal(turn.response())
	for _, part := range [][]byte{[]byte("data: "), b, []byte("\n\n")} {
		if n, err := w.Write(part); err != nil || n != len(part) {
			return
		}
	}
	if f, ok := w.(http.Flusher); ok {
		f.Flush()
	}
}

func (s *Server) writeGeminiUpstreamError(w http.ResponseWriter, err error) {
	if errors.Is(err, errGeminiToolCallConformance) {
		s.logf("gateway: %v", err)
		writeErr(w, http.StatusBadGateway, err.Error())
		return
	}
	s.logf("gateway: upstream model error (gemini): %v", err)
	s.writeUpstreamErr(w, err)
}

func prependGeminiTextPart(parts []agent.GeminiPartOut, text string) []agent.GeminiPartOut {
	out := make([]agent.GeminiPartOut, 0, len(parts)+1)
	out = append(out, agent.GeminiPartOut{Text: text})
	return append(out, parts...)
}

func parseGeminiPath(path string) (model, method string, ok bool) {
	for _, pfx := range []string{"/v1beta/", "/v1/"} {
		if strings.HasPrefix(path, pfx) {
			path = strings.TrimPrefix(path, pfx)
			break
		}
	}
	path = strings.TrimPrefix(path, "models/")
	idx := strings.LastIndex(path, ":")
	if idx < 0 {
		return "", "", false
	}
	model, method = path[:idx], path[idx+1:]
	if model == "" || method == "" {
		return "", "", false
	}
	return model, method, true
}
