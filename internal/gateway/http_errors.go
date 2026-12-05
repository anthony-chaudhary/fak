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

// upstreamErrorStatus maps a planner error to the HTTP status, an OpenAI-style
// error `code`, and a client-facing message the proxy should return. An
// *agent.UpstreamUnreachableError (a deterministic dial failure — refused / DNS
// NXDOMAIN / TLS) becomes a 502 with the distinct code "upstream_unreachable" so a
// client can tell a misconfigured --base-url apart from a 5xx or a parse failure,
// instead of the opaque code:null "upstream model error" (#346). An
// *agent.UpstreamStatusError carries the upstream provider's OWN status: a 4xx (a
// request error the client can act on — an unknown model 404, a malformed argument
// 400) is SURFACED to the client with that same status, so it is no longer masked
// as a misleading 200 or a generic 502 (#82); a 5xx (the upstream itself failed)
// becomes a 502 Bad Gateway. Any other planner error (transient transport failure,
// response parse error) is also a 502. The provider's raw body / underlying dial
// detail is NEVER forwarded — only the status + classification cross the boundary —
// so an upstream error message cannot leak to a possibly-unauthenticated caller.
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
			// A PERSISTENT 403 (one that survived the agent's bounded transient-recovery arm):
			// snapshot its scrubbed body to the operator-only /debug/vars drilldown so the reason
			// for the denial — org-disabled vs model-not-permitted vs abuse gate — is not lost.
			// The body never crosses to the downstream client (upstreamErrorStatus builds the
			// client message from fixed literals only); this is the operator's private copy.
			var se *agent.UpstreamStatusError
			if errors.As(err, &se) && se.Status == http.StatusForbidden {
				s.metrics.recordForbiddenDetail(se.Body)
			}
		}
	}
	status, code, msg = upstreamErrorStatus(err)
	// On the TRUSTED LOCAL path (fak guard, loopback-bound — s.exposeUpstreamErrorDetail),
	// fold the upstream's OWN 400 detail into the message so the wrapped agent sees WHICH
	// field it got wrong and can self-correct, instead of the generic "check the model name,
	// roles, and parameter ranges". This is the one place the #82/#346 no-leak boundary is
	// relaxed, and only here: the caller is the trusted child, not a possibly-unauthenticated
	// remote. The detail is scrubbed (secret-shaped runs redacted) and bounded by the same
	// scrubForbiddenDetail used for the operator-only 403 drilldown, so a credential an
	// upstream echoed into its body can never ride out. Off (the default) — and every
	// externally-exposed serve — keeps the generic string byte-for-byte. Scoped to 400 (the
	// reported case); 401/403 stay generic (see follow-up note on ExposeUpstreamErrorDetail).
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
	// Name WHICH account/seat hit an account-scoped block (a 403 wall, a 429 ceiling, a
	// usage cap) so the operator/wrapped agent reading the message that STOPPED the turn
	// knows which seat to switch off or wait on — the roster on /debug/vars shows the
	// active seat, but the blocking message never did, so a multi-account session could not
	// tell which of its seats got walled. Gated on the SAME trusted-local path as the 400
	// fold (fak guard, loopback-bound): the seat name is display metadata, but on an
	// externally-exposed serve the caller may be untrusted, so it stays off there — and it
	// is empty anyway on a plain serve, which wires no endpoints provider. Purely additive
	// (the generic message is preserved as a prefix), and only for the account-scoped codes,
	// so a request-shaped error (bad model, too large) is never dressed up as an account
	// problem. Reads the live pull provider, so a mid-run failover names the CURRENT seat.
	if s != nil && s.exposeUpstreamErrorDetail && isAccountBlockCode(code) {
		if seat := s.activeAccountLabel(); seat != "" {
			msg = msg + " " + seat
		}
	}
	return status, code, msg
}

// writeUpstreamErr is the single buffered-error fold for the proxy/planner paths:
// it classifies the upstream failure (observing the metric + mapping it to an
// HTTP status/code/message via plannerErrorStatus), echoes the upstream's
// Retry-After header downstream when the failure carried one, then writes the
// OpenAI-style error envelope. Centralizing it here is what lets EVERY served
// wire — chat, completions, responses, gemini, both Anthropic messages paths,
// and the streaming proxy — surface the same distinct codes AND the same
// Retry-After signal without each handler re-deriving it. The Retry-After value
// is the upstream's header VERBATIM; fak never parses it, so a malformed provider
// value can never reach fak's control flow — it only ever becomes a response
// header (or, absent, a clean no-op). It must be set BEFORE writeErrCode, which
// calls w.WriteHeader and freezes the header block.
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

// upstreamRetryAfter returns the upstream's Retry-After header from a
// *agent.UpstreamStatusError, or "" for any other error (or an absent header).
// It is the only place the gateway reaches into the upstream error for that one
// safe-to-forward field; everything else about the upstream error stays off the
// wire.
func upstreamRetryAfter(err error) string {
	var se *agent.UpstreamStatusError
	if errors.As(err, &se) {
		return se.RetryAfter
	}
	return ""
}

// decodeJSON reads a bounded body and decodes JSON. It does NOT reject unknown
// fields — drop-in OpenAI compatibility requires ignoring extra fields — but the
// DTOs have no Ref field, so a client cannot smuggle a kernel CAS handle.
func decodeJSON(w http.ResponseWriter, r *http.Request, v any) error {
	// The chat-completions passthrough carries the same resumed transcript as the
	// Anthropic wire, so it gets the larger transcript cap, not the tool-args cap.
	r.Body = http.MaxBytesReader(w, r.Body, maxTranscriptBody)
	return json.NewDecoder(r.Body).Decode(v)
}

// decodeRequestBody decodes the request body into v via decodeJSON. On a malformed
// body it writes the standard 400 ("malformed request body: ...") and returns false
// so the caller returns immediately; on success it returns true. It centralizes the
// decode-or-400 block repeated across every JSON handler entry (parallel to
// requireMethod). Handlers that need a different error phrasing keep their own block.
func decodeRequestBody(w http.ResponseWriter, r *http.Request, v any) bool {
	if err := decodeJSON(w, r, v); err != nil {
		writeErr(w, http.StatusBadRequest, "malformed request body: "+err.Error())
		return false
	}
	return true
}

// rejectInvalidSampling writes the sampling-validation 400 and returns true when a
// validator reports a problem (a non-empty msg), so the caller returns immediately;
// an empty msg returns false to continue. It folds the "validator message → 400"
// block the chat, completions, and responses sampling wires share (#326).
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

// writeErr emits an OpenAI-style error envelope, which both the fak-native and
// OpenAI-compatible clients understand. The error `type` is derived from the
// status class so a client that branches on it (retry server_error, not
// invalid_request_error) classifies a transient 502 correctly.
func writeErr(w http.ResponseWriter, status int, msg string) {
	writeErrCode(w, status, "", msg)
}

// requireMethod enforces a single allowed HTTP method on a handler entry. On a
// mismatch it writes the standard 405 ("use <METHOD>") and returns false so the
// caller returns immediately; on a match it returns true.
func requireMethod(w http.ResponseWriter, r *http.Request, method string) bool {
	if r.Method != method {
		writeErr(w, http.StatusMethodNotAllowed, "use "+method)
		return false
	}
	return true
}

// writeErrCode is writeErr with an explicit OpenAI-style error `code`. An empty
// code keeps the historical code:null shape; a non-empty code (e.g.
// "upstream_unreachable") lets a client branch on the specific failure class
// rather than guessing from the message text (#346).
func writeErrCode(w http.ResponseWriter, status int, code, msg string) {
	writeErrCodeFields(w, status, code, msg, nil)
}

// writeErrCodeFields is writeErrCode plus typed extra fields on the error object (e.g.
// context_window on a context_length_exceeded). The four standard keys always win.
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
		// 429 gets the OpenAI/Anthropic-standard rate_limit_error type so a client that
		// branches on `type` (back off on a rate limit, don't on a malformed request)
		// classifies it correctly — without this it fell through to invalid_request_error
		// and was indistinguishable from a 400.
		return "rate_limit_error"
	case status == 529:
		// 529 is Anthropic's "Overloaded": a PROVIDER-capacity failure, distinct from a 500
		// crash. Give it the Anthropic-standard overloaded_error type so a client can apply
		// backoff+jitter (a 529 has no trustworthy Retry-After) instead of treating it like
		// a generic server_error. Must precede the status>=500 arm.
		return "overloaded_error"
	case status >= 500:
		return "server_error"
	default:
		return "invalid_request_error"
	}
}
