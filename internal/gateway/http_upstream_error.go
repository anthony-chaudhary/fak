package gateway

import (
	"fmt"
	"net/http"
	"strings"

	"github.com/anthony-chaudhary/fak/internal/agent"
	"github.com/anthony-chaudhary/fak/internal/resume"
)

func upstream4xxStatus(se *agent.UpstreamStatusError) (status int, code, msg string) {
	if (se.Status == http.StatusForbidden || se.Status == http.StatusPaymentRequired) && isUsageCapReason(se.LimitReason) {
		return se.Status, "upstream_usage_cap",
			fmt.Sprintf("upstream is at a usage/overage cap (HTTP %d): a rolling 5h/7d window hit its limit with overage disabled. "+
				"The credential is VALID and RECOVERS on its own at the window reset — do NOT re-login (a fresh token hits the same cap). "+
				"Wait for the reset (see the Retry-After response header), reduce usage, or ask the org admin to enable overage.", se.Status)
	}
	if se.Status == http.StatusBadRequest && parseUpstream400(se.Body).ContextOverflow {
		return se.Status, "context_length_exceeded",
			"upstream rejected the request: the prompt exceeds the upstream context window (HTTP 400); reduce the prompt or route to a longer-context engine"
	}
	switch se.Status {
	case http.StatusBadRequest: // 400
		return se.Status, "upstream_invalid_request",
			"upstream rejected the request as malformed (HTTP 400) — check the model name, message roles, and parameter ranges"
	case http.StatusUnauthorized: // 401
		return se.Status, "upstream_unauthorized",
			"upstream rejected the credential (HTTP 401) — the upstream API key/token is missing, wrong, or expired (re-login or check --api-key-env)"
	case http.StatusForbidden: // 403
		if agent.IsOrgOAuthDisabled([]byte(se.Body)) {
			return se.Status, "upstream_org_oauth_disabled",
				"upstream denied access (HTTP 403): this organization has OAuth/subscription inference disabled upstream (and this was not a usage-cap rejection, which would have self-recovered at its reset). The credential is valid but the ORG is walled, so re-login cannot fix it — every login mints another token for the same org. Fix: switch to an account whose organization permits access, or use a plain API key (ANTHROPIC_API_KEY / --api-key-env) for API billing, or ask the org admin to re-enable subscription access."
		}
		return se.Status, "upstream_forbidden",
			"upstream denied access (HTTP 403), persisting past fak's retry window — the credential is valid but lacks permission for this model, org, or region. If this entitlement should exist, re-login or check the subscription/plan; if you meant a different model, switch to a permitted one. (A transient 403 would have self-healed; this one did not.)"
	case http.StatusNotFound: // 404
		return se.Status, "upstream_model_not_found",
			"upstream does not know this model or endpoint (HTTP 404) — verify the model id and that --base-url targets the right API"
	case http.StatusRequestTimeout: // 408
		return se.Status, "upstream_request_timeout",
			"upstream timed out receiving the request (HTTP 408) — retry; if it persists, reduce the request size"
	case http.StatusRequestEntityTooLarge: // 413
		return se.Status, "upstream_payload_too_large",
			"upstream rejected the request as too large (HTTP 413) — reduce the prompt/context size or max_tokens"
	case http.StatusTooManyRequests: // 429
		return se.Status, "upstream_rate_limited",
			"upstream rate-limited the request (HTTP 429) — back off and retry (see the Retry-After response header when the provider supplied one)"
	default:
		return se.Status, "upstream_request_rejected",
			fmt.Sprintf("upstream rejected the request (HTTP %d)", se.Status)
	}
}

var upstreamContextOverflowSignatures = []string{
	"exceed_context_size_error",          // llama-server error type
	"exceeds the available context size", // llama-server message
	"context_length_exceeded",            // OpenAI-compatible code
	"maximum context length",             // OpenAI / vLLM message
}

func isUpstreamContextOverflow(body string) bool {
	if body == "" {
		return false
	}
	lower := strings.ToLower(body)
	for _, sig := range upstreamContextOverflowSignatures {
		if strings.Contains(lower, sig) {
			return true
		}
	}
	return false
}

func (s *Server) surfaceUpstreamStatus(w http.ResponseWriter, err error, note string) {
	status, code, msg := upstreamErrorStatus(err)
	if ra := responseRetryAfter(err); ra != "" {
		w.Header().Set("Retry-After", ra)
	}
	s.logf("gateway: %s: %v", note, err)
	writeErrCodeFields(w, status, code, msg, s.upstreamErrorFields(err, code))
}

func (s *Server) failClosedOnUnparsedToolCalls(w http.ResponseWriter, comp *agent.Completion, started bool, preTag, midTag string, terminal func()) bool {
	if comp == nil {
		return false
	}
	if len(comp.Message.ToolCalls) > 0 {
		s.metrics.observeToolCallParse(toolCallParseOutcomeStructured, "", "")
		return false
	}
	if !comp.ToolCallsDropped {
		return false
	}
	s.metrics.observeToolCallParse(toolCallParseOutcomeFailClosed, "", toolCallDropReasonName(comp))
	if !started {
		s.logf("gateway: upstream announced tool_calls but none parsed (%s); model=%s reason=%s finish_reason=%s completion_tokens=%d", preTag, s.model, toolCallDropReasonName(comp), toolCallLogFinishReason(comp.FinishReason), comp.Usage.CompletionTokens)
		if msg, code, typed := toolCallDropRefusal(comp); typed {
			writeErrCode(w, http.StatusBadGateway, code, msg)
			return true
		}
		writeErr(w, http.StatusBadGateway, "upstream tool-call format not recognized; refusing to skip adjudication")
		return true
	}
	s.logf("gateway: upstream announced tool_calls but none parsed mid-stream (%s); model=%s reason=%s finish_reason=%s completion_tokens=%d", midTag, s.model, toolCallDropReasonName(comp), toolCallLogFinishReason(comp.FinishReason), comp.Usage.CompletionTokens)
	terminal()
	return true
}

func isUsageCapReason(reason string) bool {
	switch reason {
	case resume.LimitSession, resume.LimitWeekly, resume.LimitUsage:
		return true
	default:
		return false
	}
}

func isAccountBlockCode(code string) bool {
	switch code {
	case "upstream_retry_ceiling", "upstream_usage_cap", "upstream_unauthorized",
		"upstream_forbidden", "upstream_org_oauth_disabled", "upstream_rate_limited":
		return true
	default:
		return false
	}
}

func (s *Server) activeAccountLabel() string {
	ep, ok := s.sessionEndpoints()
	if !ok {
		return ""
	}
	var active *SessionAccount
	walled := 0
	for i := range ep.Accounts {
		if ep.Accounts[i].Active {
			active = &ep.Accounts[i]
		}
		if ep.Accounts[i].Walled {
			walled++
		}
	}
	if active == nil {
		return ""
	}
	label := "Active account: " + active.Name
	if active.Email != "" {
		label += " <" + active.Email + ">"
	}
	if walled > 0 {
		label += fmt.Sprintf(" (%d sibling seat(s) already walled this session)", walled)
	}
	return label + "."
}
