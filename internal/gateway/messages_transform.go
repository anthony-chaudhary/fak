package gateway

import (
	"context"
	"errors"
	"net/http"
	"strconv"

	"github.com/anthony-chaudhary/fak/internal/agent"
)

const defaultStaleProtectTail = 6

func (s *Server) maybeElideStaleReadMessages(trace string, messages []agent.Message) []agent.Message {
	if s == nil || !s.elideStaleReads {
		return messages
	}
	return agent.ElideStaleReadMessages(messages, func(id, excerpt string, body []byte) {
		s.stashRestore(trace, id, excerpt, body)
	})
}

type anthropicServedRequest struct {
	compacted    bool
	contextEvent bool
	hcoh         harnessCoherenceInputs
	upstreamKey  string
	upstreamBeta string
}

func (s *Server) prepareServedAnthropicRequest(ctx context.Context, r *http.Request, req *agent.AnthropicMessagesRequest, reqTrace string, sessionTurn servedSessionTurn) anthropicServedRequest {
	inboundPrefixDigest := inboundProtectedPrefixDigest(req.Raw)
	s.observeCtxFootprint(reqTrace, req)
	s.sanitizeAnthropicToolReferences(req)
	s.maybeAnchorAnthropicRaw(req, reqTrace)
	ttl1hUpgraded, ttl1hMessagePrefix := s.maybeUpgradeAnthropicCacheTTL1HScoped(req)
	if ttl1hUpgraded {
		s.noteCtxValueTTL1hScope(reqTrace, ttl1hMessagePrefix)
	}
	viewPlanned, _ := s.maybePlanAnthropicRaw(ctx, reqTrace, req)
	compacted, compactReason := s.compactAnthropicRawWithReason(req, sessionTurn.state.Budget.TurnsLeft, reqTrace)
	if compacted {
		FeatureActivationTrackerFromContext(ctx).RecordActivation(FeatureCompactHistory, FeatureOutcomeUsed)
	}
	fakBail := fakBailReasonFor(compactReason)
	hcoh := harnessCoherenceInputs{inboundPrefixDigest: inboundPrefixDigest, fakBail: fakBail}
	contextEvent := compacted || viewPlanned
	s.maybeElideStaleReads(req, reqTrace)
	if s.maybeElideAnthropicRaw(req, reqTrace) {
		FeatureActivationTrackerFromContext(ctx).RecordActivation(FeatureElideResults, FeatureOutcomeUsed)
	}
	s.recordInboundPrunedToolDefinitions(reqTrace, s.maybeCompactInboundTools(req))
	s.logInboundSystemPrune(s.maybeCompactInboundSystem(req))
	s.maybeDeferColdTools(req, reqTrace)
	upstreamKey := s.anthropicUpstreamCredential(r)
	upstreamBeta := filterRetiredAnthropicBetas(r.Header.Get("anthropic-beta"))
	migrateRetiredToolSearch(req)
	if ttl1hUpgraded {
		upstreamBeta = unionBeta(upstreamBeta, extendedCacheTTLBeta)
	}
	return anthropicServedRequest{compacted: compacted, contextEvent: contextEvent, hcoh: hcoh, upstreamKey: upstreamKey, upstreamBeta: upstreamBeta}
}

func (s *Server) readAnthropicMessagesRequest(w http.ResponseWriter, r *http.Request) (*agent.AnthropicMessagesRequest, bool) {
	r.Body = http.MaxBytesReader(w, r.Body, maxTranscriptBody)
	raw := make([]byte, 0, 4096)
	buf := make([]byte, 32*1024)
	for {
		n, readErr := r.Body.Read(buf)
		raw = append(raw, buf[:n]...)
		if readErr != nil {
			var maxErr *http.MaxBytesError
			if errors.As(readErr, &maxErr) {
				writeErr(w, http.StatusRequestEntityTooLarge,
					"request body exceeds the gateway limit ("+strconv.Itoa(maxTranscriptBody>>20)+" MiB); the transcript is too large to forward")
				return nil, false
			}
			break
		}
	}
	req, err := agent.DecodeAnthropicMessagesRequest(raw)
	if err != nil {
		writeErr(w, http.StatusBadRequest, "malformed request body: "+err.Error())
		return nil, false
	}
	return req, true
}

func applySessionPaceToAnthropicRequest(req *agent.AnthropicMessagesRequest, turn servedSessionTurn) {
	if req == nil {
		return
	}
	cap := turn.maxTokensFor(req.MaxTokens)
	if cap <= 0 || cap == req.MaxTokens {
		return
	}
	req.MaxTokens = cap
	if len(req.Raw) == 0 {
		return
	}
	if out, ok := spliceMaxTokens(req.Raw, cap); ok {
		req.Raw = out
	}
}
