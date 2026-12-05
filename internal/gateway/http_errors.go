package gateway

import (
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"strings"
	"time"

	"github.com/anthony-chaudhary/fak/internal/agent"
	"github.com/anthony-chaudhary/fak/internal/metalgemm"
	"github.com/anthony-chaudhary/fak/internal/model"
	"github.com/anthony-chaudhary/fak/pkg/deadlineadmit"
)

func inKernelErrorStatus(err error) (status int, code, msg string, ok bool) {
	switch {
	case errors.Is(err, agent.ErrSeedUnsupported):
		return http.StatusBadRequest, "sampling_seed_unsupported", "the selected model route does not support a sampling seed", true
	case errors.Is(err, agent.ErrNativeStructuredUnsupported):
		return http.StatusBadRequest, "native_structured_output_unsupported", "the native model route does not support this structured-output request", true
	case errors.Is(err, agent.ErrNativeStructuredNoToken):
		return http.StatusInternalServerError, "native_structured_decode_failed", "native structured decoding could not select a valid token", true
	case errors.Is(err, model.ErrSamplingModeUnsupported):
		return http.StatusBadRequest, "sampling_mode_unsupported", "the native model route does not support this sampling parameter", true
	case errors.Is(err, agent.ErrNonFiniteLogits) || errors.Is(err, model.ErrSpeculativeNonFiniteLogits):
		return http.StatusInternalServerError, "native_sampler_nonfinite_logits", "the native model produced non-finite logits", true
	}
	var deadlineErr *deadlineAdmissionError
	if errors.As(err, &deadlineErr) {
		return http.StatusServiceUnavailable, deadlineadmit.CodeDeadlineInfeasible, deadlineErr.Error(), true
	}
	if status, code, msg, matched := admissionErrorStatus(err); matched {
		return status, code, msg, true
	}
	if recurrentEvictUnsupported(err) {
		return http.StatusConflict, "in_kernel_recurrent_evict_unsupported",
			"context budget exhausted but this Gated-DeltaNet recurrent cache cannot evict in place; retry in a fresh session or start fak serve with --reset-on-budget", true
	}
	var contextErr *agent.InKernelContextLengthError
	if errors.As(err, &contextErr) {
		return http.StatusBadRequest, "context_length_exceeded",
			fmt.Sprintf("in-kernel request exceeds the context window (prompt_tokens=%d, max_tokens=%d, context_window=%d); reduce the prompt or max_tokens",
				contextErr.PromptTokens, contextErr.MaxNewTokens, contextErr.MaxContext), true
	}
	var oom *agent.InKernelOOMError
	if errors.As(err, &oom) {
		class := strings.TrimSpace(string(oom.Class))
		if class == "" || class == "unknown" {
			class = "device"
		}
		class = strings.ReplaceAll(class, "_", " ")
		return http.StatusServiceUnavailable, "in_kernel_oom",
			fmt.Sprintf("in-kernel GPU out of memory for this request (%s allocation of %d bytes failed); "+
				"reduce the prompt/context size or max_tokens, or serve a smaller model / shorter --ctx", class, oom.Bytes), true
	}
	var stall metalgemm.MetalCommandBufferStallError
	if errors.As(err, &stall) {
		return http.StatusServiceUnavailable, "metal_command_buffer_stalled",
			fmt.Sprintf("Metal command buffer stall during %s: waited %.3fms at/over %.3fms limit; "+
				"retry the request — if it persists, reduce the batch/prompt or restart the GPU server",
				stall.Operation, stall.WaitedMilliseconds, stall.LimitMilliseconds), true
	}
	var capErr *agent.InKernelCapacityError
	if errors.As(err, &capErr) {
		if errors.Is(capErr, agent.ErrInKernelRuntimeExtrasUnknown) {
			return http.StatusServiceUnavailable, "in_kernel_oom",
				capErr.Error() + "; the engine could not bound its runtime-extras memory for this request", true
		}
		class := strings.TrimSpace(string(capErr.Class))
		if class == "" || class == "unknown" {
			class = "device"
		}
		class = strings.ReplaceAll(class, "_", " ")
		scope := strings.TrimSpace(string(capErr.Scope))
		if scope == "" {
			scope = "device"
		}
		subject := "GPU"
		if scope == "host" {
			subject = "host memory"
		}
		return http.StatusServiceUnavailable, "in_kernel_oom",
			fmt.Sprintf("in-kernel %s capacity precheck refused this request (%s %s plan needs %d bytes; available budget is %d bytes); "+
				"reduce the prompt/context size or max_tokens, or serve a smaller model / shorter --ctx", subject, scope, class, capErr.Want, capErr.Avail), true
	}
	var lfe *agent.LocalForwardError
	if errors.As(err, &lfe) {
		if lfe.Retryable {
			return http.StatusServiceUnavailable, "local_forward_retryable",
				fmt.Sprintf("local forward engine failed during %s; reduce the prompt/context size or max_tokens, or serve a smaller model / shorter --ctx: %v", lfe.Op, lfe.Err), true
		}
		return http.StatusInternalServerError, "local_forward_failed",
			fmt.Sprintf("local forward engine failed during %s: %v", lfe.Op, lfe.Err), true
	}
	var bfo *model.BackendForwardOperationError
	if errors.As(err, &bfo) {
		path := strings.TrimSpace(string(bfo.Path))
		if path == "" {
			path = "device stage"
		}
		return http.StatusInternalServerError, "in_kernel_device_stage_failed",
			fmt.Sprintf("in-kernel device stage failed during %s at layer %d; the session was closed and no host retry is available", path, bfo.Layer), true
	}
	return 0, "", "", false
}

func upstreamErrorStatus(err error) (status int, code, msg string) {
	if status, code, msg, ok := inKernelErrorStatus(err); ok {
		return status, code, msg
	}
	var ue *agent.UpstreamUnreachableError
	if errors.As(err, &ue) {
		return http.StatusBadGateway, "upstream_unreachable",
			"upstream unreachable — check that --base-url points at a running server"
	}
	var ir *agent.UpstreamIdleResetError
	if errors.As(err, &ir) {
		return http.StatusBadGateway, "upstream_idle_reset",
			"upstream reset the connection after a silent wait with no response headers — likely a proxy or tunnel idle timeout during a long prefill; raise that proxy's idle/read timeout"
	}
	var stalled *agent.UpstreamStalledError
	if errors.As(err, &stalled) {
		if agent.IsFirstTokenStall(err) {
			return http.StatusGatewayTimeout, "upstream_stalled",
				"upstream stalled — no first token within the first-token watchdog window (long prefill or wedged model); the request was terminated instead of hanging"
		}
		return http.StatusGatewayTimeout, "upstream_stalled",
			"upstream stalled — the model or provider opened the stream then went silent within the idle window"
	}
	// RetryCeilingError unwraps to UpstreamStatusError, so it must precede the generic se arm.
	var rc *agent.RetryCeilingError
	if errors.As(err, &rc) {
		status := http.StatusTooManyRequests
		if rc.Cause != nil && rc.Cause.Status != 0 {
			status = rc.Cause.Status
		}
		return status, "upstream_retry_ceiling",
			fmt.Sprintf("upstream is rate-limited/overloaded (HTTP %d) and fak already retried: the provider-named wait (~%s) is LONGER than this client can hold a request open, so fak surfaced the truth now instead of sleeping past your timeout. Do NOT retry this turn immediately — an in-handler retry hits the same wall. Recover instead: let a supervisor park and resume it across the reset (fak guard, which carries the turn), or re-issue the whole turn only AFTER the wait named in the Retry-After response header. This will not self-heal by hammering.",
				status, rc.Wait.Round(time.Second))
	}
	var se *agent.UpstreamStatusError
	if errors.As(err, &se) {
		if se.Status >= 400 && se.Status < 500 {
			return upstream4xxStatus(se)
		}
		if agent.IsChatTemplateRejected([]byte(se.Body)) {
			return http.StatusBadGateway, codeUpstreamTemplateRender, templateRenderMessage(se.Body)
		}
		if se.Status == 529 { // statusOverloaded (agent.statusOverloaded is unexported)
			return 529, "upstream_overloaded",
				"upstream is overloaded (HTTP 529) — the provider is over capacity (not a rate limit and not a crash); back off with exponential jitter, and consider failing over"
		}
		if se.Status == http.StatusServiceUnavailable && se.RetryAfter != "" {
			return http.StatusServiceUnavailable, "",
				"upstream temporarily unavailable (HTTP 503) — back off and retry (see the Retry-After response header)"
		}
	}
	return http.StatusBadGateway, "", "upstream model error"
}

func (s *Server) plannerErrorStatus(err error) (status int, code, msg string) {
	if s != nil && s.metrics != nil {
		if _, _, _, ok := admissionErrorStatus(err); !ok {
			s.metrics.observeInKernelOOM(err)
			s.metrics.observeUpstreamError(err)
			var se *agent.UpstreamStatusError
			if errors.As(err, &se) && se.Status == http.StatusForbidden {
				s.metrics.recordForbiddenDetail(se.Body)
			}
		}
	}
	status, code, msg = upstreamErrorStatus(err)
	if s != nil && s.exposeUpstreamErrorDetail && status == http.StatusBadRequest {
		var se *agent.UpstreamStatusError
		if errors.As(err, &se) {
			if detail := scrubForbiddenDetail(se.Body); detail != "" {
				msg = msg + " — upstream said: " + detail
				if s.upstreamBadRequestNotify != nil {
					s.upstreamBadRequestNotify(detail)
				}
			}
		}
	}
	if s != nil && s.exposeUpstreamErrorDetail && isAccountBlockCode(code) {
		if seat := s.activeAccountLabel(); seat != "" {
			msg = msg + " " + seat
		}
	}
	return status, code, msg
}

func (s *Server) writeUpstreamErr(w http.ResponseWriter, err error) {
	var deadlineErr *deadlineAdmissionError
	if errors.As(err, &deadlineErr) {
		deadlineadmit.WriteRefusal(w, deadlineErr.verdict)
		return
	}
	status, code, msg := s.plannerErrorStatus(err)
	if ra := responseRetryAfter(err); ra != "" {
		w.Header().Set("Retry-After", ra)
	}
	writeErrCodeFields(w, status, code, msg, s.upstreamErrorFields(err, code))
}

func responseRetryAfter(err error) string {
	if ra := upstreamRetryAfter(err); ra != "" {
		return ra
	}
	var raErr interface{ RetryAfterHeader() string }
	if errors.As(err, &raErr) {
		return raErr.RetryAfterHeader()
	}
	return ""
}

func upstreamRetryAfter(err error) string {
	var se *agent.UpstreamStatusError
	if errors.As(err, &se) {
		return se.RetryAfter
	}
	return ""
}

func decodeJSON(w http.ResponseWriter, r *http.Request, v any) error {
	r.Body = http.MaxBytesReader(w, r.Body, maxTranscriptBody)
	return json.NewDecoder(r.Body).Decode(v)
}

func decodeRequestBody(w http.ResponseWriter, r *http.Request, v any) bool {
	if err := decodeJSON(w, r, v); err != nil {
		writeErr(w, http.StatusBadRequest, "malformed request body: "+err.Error())
		return false
	}
	return true
}

func rejectInvalidSampling(w http.ResponseWriter, msg string) bool {
	if msg != "" {
		writeErr(w, http.StatusBadRequest, msg)
		return true
	}
	return false
}

func writeJSON(w http.ResponseWriter, status int, v any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(v)
}

func writeErr(w http.ResponseWriter, status int, msg string) {
	writeErrCode(w, status, "", msg)
}

func requireMethod(w http.ResponseWriter, r *http.Request, method string) bool {
	if r.Method != method {
		writeErr(w, http.StatusMethodNotAllowed, "use "+method)
		return false
	}
	return true
}

func writeErrCode(w http.ResponseWriter, status int, code, msg string) {
	writeErrCodeFields(w, status, code, msg, nil)
}

func writeErrCodeFields(w http.ResponseWriter, status int, code, msg string, fields map[string]any) {
	writeJSON(w, status, map[string]any{"error": errObject(status, code, msg, fields)})
}

func errObject(status int, code, msg string, fields map[string]any) map[string]any {
	var codeVal any
	if code != "" {
		codeVal = code
	}
	obj := make(map[string]any, 4+len(fields))
	for k, v := range fields {
		obj[k] = v
	}
	obj["message"], obj["type"], obj["code"], obj["param"] = msg, errType(status), codeVal, nil
	return obj
}

func errType(status int) string {
	switch {
	case status == http.StatusBadRequest:
		return "invalid_request_error"
	case status == http.StatusUnauthorized || status == http.StatusForbidden:
		return "authentication_error"
	case status == http.StatusTooManyRequests:
		return "rate_limit_error"
	case status == 529:
		return "overloaded_error"
	case status >= 500:
		return "server_error"
	default:
		return "invalid_request_error"
	}
}
