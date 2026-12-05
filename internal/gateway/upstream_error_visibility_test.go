package gateway

import (
	"net"
	"net/http"
	"strings"
	"syscall"
	"testing"
	"time"

	"github.com/anthony-chaudhary/fak/internal/agent"
)

func TestUpstreamErrorStatus_StallIsDistinct504(t *testing.T) {
	status, code, msg := upstreamErrorStatus(&agent.UpstreamStalledError{Idle: 60 * time.Second})

	if status != http.StatusGatewayTimeout {
		t.Fatalf("a stall should be 504 Gateway Timeout, got %d", status)
	}
	if code != "upstream_stalled" {
		t.Fatalf("a stall should carry the distinct code, got %q", code)
	}
	if !strings.Contains(msg, "stalled") || !strings.Contains(msg, "silent") {
		t.Fatalf("stall message should name the condition: %q", msg)
	}
	if code == "in_kernel_oom" || code == "upstream_unreachable" {
		t.Fatalf("stall misclassified as %q", code)
	}
}

func TestUpstreamErrorStatus_UsageCapIsNotAWall(t *testing.T) {
	for _, reason := range []string{"session_limit", "weekly_limit", "usage_limit"} {
		t.Run(reason, func(t *testing.T) {
			status, code, msg := upstreamErrorStatus(&agent.UpstreamStatusError{
				Status:      http.StatusForbidden,
				Body:        `{"type":"error","error":{"type":"permission_error","message":"OAuth authentication is currently not allowed for this organization."}}`,
				LimitReason: reason,
			})
			if status != http.StatusForbidden {
				t.Fatalf("status = %d, want 403", status)
			}
			if code != "upstream_usage_cap" {
				t.Fatalf("code = %q, want upstream_usage_cap (a cap must not read as an org wall)", code)
			}
			lower := strings.ToLower(msg)
			if !strings.Contains(lower, "recovers") || !strings.Contains(lower, "do not re-login") {
				t.Fatalf("message must say it recovers and NOT to re-login: %q", msg)
			}
			if strings.Contains(msg, "walled") || strings.Contains(strings.ToLower(msg), "disabled upstream") {
				t.Fatalf("a usage cap must not carry the permanent org-wall wording: %q", msg)
			}
		})
	}
}

func TestUpstreamErrorStatus_RealWallStillReLogins(t *testing.T) {
	status, code, _ := upstreamErrorStatus(&agent.UpstreamStatusError{
		Status: http.StatusForbidden,
		Body:   `{"type":"error","error":{"type":"permission_error","message":"OAuth authentication is currently not allowed for this organization."}}`,
	})
	if status != http.StatusForbidden {
		t.Fatalf("status = %d, want 403", status)
	}
	if code == "upstream_usage_cap" {
		t.Fatalf("a 403 with no cap reason must NOT be classified a usage cap, got %q", code)
	}
}

func TestUpstreamErrorKind_ClassifiesEveryArm(t *testing.T) {
	cases := []struct {
		name string
		err  error
		want string
	}{
		{"nil", nil, ""},
		{"stalled", &agent.UpstreamStalledError{Idle: time.Second}, "stalled"},
		{"unreachable", &agent.UpstreamUnreachableError{Err: http.ErrServerClosed}, "unreachable"},
		{"rate_limited", &agent.UpstreamStatusError{Status: 429}, "rate_limited"},
		{"auth", &agent.UpstreamStatusError{Status: 401}, "auth"},
		{"forbidden", &agent.UpstreamStatusError{Status: 403}, "forbidden"},
		{"status_4xx", &agent.UpstreamStatusError{Status: 404}, "status_4xx"},
		{"status_4xx_400", &agent.UpstreamStatusError{Status: 400}, "status_4xx"},
		{"status_5xx", &agent.UpstreamStatusError{Status: 503}, "status_5xx"},
		{"transport", &net.OpError{Op: "read", Err: syscall.ECONNRESET}, "transport"},
		{"other", http.ErrHandlerTimeout, "other"},
	}
	for _, c := range cases {
		if got := upstreamErrorKind(c.err); got != c.want {
			t.Errorf("upstreamErrorKind(%s) = %q, want %q", c.name, got, c.want)
		}
	}
}

func TestObserveUpstreamError_CountsByKind(t *testing.T) {
	m := newGatewayMetrics(time.Now())

	m.observeUpstreamError(&agent.UpstreamStalledError{Idle: time.Second})
	m.observeUpstreamError(&agent.UpstreamStalledError{Idle: time.Second})
	m.observeUpstreamError(&agent.UpstreamStatusError{Status: 429}) // rate_limited, NOT status_4xx
	m.observeUpstreamError(&agent.UpstreamStatusError{Status: 404}) // generic 4xx
	m.observeUpstreamError(nil)                                     // no-op

	m.upstreamErrMu.Lock()
	defer m.upstreamErrMu.Unlock()
	if m.upstreamErrors["stalled"] != 2 {
		t.Fatalf("stalled count = %d, want 2", m.upstreamErrors["stalled"])
	}
	if m.upstreamErrors["rate_limited"] != 1 {
		t.Fatalf("rate_limited count = %d, want 1", m.upstreamErrors["rate_limited"])
	}
	if m.upstreamErrors["status_4xx"] != 1 {
		t.Fatalf("status_4xx count = %d, want 1", m.upstreamErrors["status_4xx"])
	}
	if _, ok := m.upstreamErrors[""]; ok {
		t.Fatal("a nil error must not create an empty-kind counter")
	}
}

func TestObserveUpstreamAuthRefresh_CountsAndRenders(t *testing.T) {
	m := newGatewayMetrics(time.Now())

	m.observeUpstreamAuthRefresh("recovered")
	m.observeUpstreamAuthRefresh("recovered")
	m.observeUpstreamAuthRefresh("exhausted")
	m.observeUpstreamAuthRefresh("bogus") // unknown outcome: must be ignored.

	m.upstreamErrMu.Lock()
	if m.upstreamAuthRefreshes["recovered"] != 2 {
		t.Fatalf("recovered count = %d, want 2", m.upstreamAuthRefreshes["recovered"])
	}
	if m.upstreamAuthRefreshes["exhausted"] != 1 {
		t.Fatalf("exhausted count = %d, want 1", m.upstreamAuthRefreshes["exhausted"])
	}
	if _, ok := m.upstreamAuthRefreshes["bogus"]; ok {
		t.Fatal("an unknown outcome must not create a junk series")
	}
	m.upstreamErrMu.Unlock()

	var b strings.Builder
	m.writeUpstreamErrorMetrics(&b)
	out := b.String()
	for _, want := range []string{
		`fak_gateway_upstream_auth_refresh_total{outcome="recovered"} 2`,
		`fak_gateway_upstream_auth_refresh_total{outcome="exhausted"} 1`,
	} {
		if !strings.Contains(out, want) {
			t.Fatalf("/metrics did not render %q:\n%s", want, out)
		}
	}
}

func TestDebugVarsExposeUpstreamIncidents(t *testing.T) {
	srv := newTestServer(t)
	srv.metrics.observeUpstreamError(&agent.UpstreamStatusError{Status: 401})
	srv.metrics.observeUpstreamError(&agent.UpstreamStatusError{Status: 429})
	srv.metrics.observeUpstreamAuthRefresh("exhausted")
	srv.metrics.observeUpstreamRetry(30 * time.Second)
	srv.metrics.observeUpstreamRetry(90 * time.Second)

	vars := srv.debugVars(time.Now())
	if vars.Upstream.ErrorsByKind["auth"] != 1 {
		t.Fatalf("/debug/vars upstream auth count = %d, want 1: %+v", vars.Upstream.ErrorsByKind["auth"], vars.Upstream)
	}
	if vars.Upstream.ErrorsByKind["rate_limited"] != 1 {
		t.Fatalf("/debug/vars upstream rate_limited count = %d, want 1: %+v", vars.Upstream.ErrorsByKind["rate_limited"], vars.Upstream)
	}
	if vars.Upstream.AuthRefreshByOutcome["exhausted"] != 1 {
		t.Fatalf("/debug/vars auth-refresh exhausted = %d, want 1: %+v", vars.Upstream.AuthRefreshByOutcome["exhausted"], vars.Upstream)
	}
	if _, ok := vars.Upstream.AuthRefreshByOutcome["recovered"]; !ok {
		t.Fatalf("/debug/vars must carry recovered even at zero: %+v", vars.Upstream.AuthRefreshByOutcome)
	}
	if vars.Upstream.Retries != 2 {
		t.Fatalf("/debug/vars upstream retries = %d, want 2: %+v", vars.Upstream.Retries, vars.Upstream)
	}
	if vars.Upstream.RetryWaitSeconds != 120 {
		t.Fatalf("/debug/vars retry wait = %v, want 120 (30s + 90s slept)", vars.Upstream.RetryWaitSeconds)
	}
}

func TestDebugVarsExposeAccountFailover(t *testing.T) {
	srv := newTestServer(t)
	srv.metrics.observeUpstreamAccountFailover("recovered")
	srv.metrics.observeUpstreamAccountFailover("recovered")
	srv.metrics.observeUpstreamAccountFailover("exhausted")
	srv.metrics.observeUpstreamAccountFailover("rehomed_seat")
	srv.metrics.observeUpstreamAccountFailover("rehome_seat_unavailable")
	srv.metrics.observeUpstreamAccountFailover("bogus") // must be ignored

	vars := srv.debugVars(time.Now())
	if vars.Upstream.AccountFailoverByOutcome["recovered"] != 2 {
		t.Fatalf("/debug/vars account-failover recovered = %d, want 2: %+v", vars.Upstream.AccountFailoverByOutcome["recovered"], vars.Upstream)
	}
	if vars.Upstream.AccountFailoverByOutcome["exhausted"] != 1 {
		t.Fatalf("/debug/vars account-failover exhausted = %d, want 1: %+v", vars.Upstream.AccountFailoverByOutcome["exhausted"], vars.Upstream)
	}
	if vars.Upstream.AccountFailoverByOutcome["rehomed_seat"] != 1 {
		t.Fatalf("/debug/vars seat rehome rehomed_seat = %d, want 1: %+v", vars.Upstream.AccountFailoverByOutcome["rehomed_seat"], vars.Upstream)
	}
	if vars.Upstream.AccountFailoverByOutcome["rehome_seat_unavailable"] != 1 {
		t.Fatalf("/debug/vars seat rehome rehome_seat_unavailable = %d, want 1: %+v", vars.Upstream.AccountFailoverByOutcome["rehome_seat_unavailable"], vars.Upstream)
	}
	if _, ok := vars.Upstream.AccountFailoverByOutcome["bogus"]; ok {
		t.Fatalf("a junk outcome must not create a series: %+v", vars.Upstream.AccountFailoverByOutcome)
	}
}

func TestUpstreamRetryWaitSecondsRenders(t *testing.T) {
	m := newGatewayMetrics(time.Now())
	m.observeUpstreamRetry(30 * time.Second)
	m.observeUpstreamRetry(90 * time.Second)
	var b strings.Builder
	m.writeUpstreamErrorMetrics(&b)
	got := b.String()
	if !strings.Contains(got, "fak_gateway_upstream_retries_total 2") {
		t.Fatalf("retry count missing:\n%s", got)
	}
	if !strings.Contains(got, "fak_gateway_upstream_retry_wait_seconds_total 120") {
		t.Fatalf("retry wait seconds missing:\n%s", got)
	}

	var zero strings.Builder
	newGatewayMetrics(time.Now()).writeUpstreamErrorMetrics(&zero)
	if !strings.Contains(zero.String(), "fak_gateway_upstream_retry_wait_seconds_total 0") {
		t.Fatalf("zero-state retry wait row missing:\n%s", zero.String())
	}
}

func TestUpstreamAuthRefreshRendersBothSeriesAtZero(t *testing.T) {
	m := newGatewayMetrics(time.Now())
	var b strings.Builder
	m.writeUpstreamErrorMetrics(&b)
	out := b.String()
	for _, want := range []string{
		`fak_gateway_upstream_auth_refresh_total{outcome="recovered"} 0`,
		`fak_gateway_upstream_auth_refresh_total{outcome="exhausted"} 0`,
	} {
		if !strings.Contains(out, want) {
			t.Fatalf("/metrics must render %q even at zero:\n%s", want, out)
		}
	}
}

func TestUpstreamErrorsRenderDistinctKinds(t *testing.T) {
	m := newGatewayMetrics(time.Now())
	m.observeUpstreamError(&agent.UpstreamStatusError{Status: 429})
	m.observeUpstreamError(&agent.UpstreamStatusError{Status: 401})
	m.observeUpstreamError(&agent.UpstreamStatusError{Status: 403})

	var b strings.Builder
	m.writeUpstreamErrorMetrics(&b)
	out := b.String()
	for _, want := range []string{
		`fak_gateway_upstream_errors_total{kind="rate_limited"} 1`,
		`fak_gateway_upstream_errors_total{kind="auth"} 1`,
		`fak_gateway_upstream_errors_total{kind="forbidden"} 1`,
	} {
		if !strings.Contains(out, want) {
			t.Fatalf("/metrics did not render %q:\n%s", want, out)
		}
	}
}

func TestUpstreamError400DetailOnlyOnTrustedLocalPath(t *testing.T) {
	const upstreamBody = `{"type":"error","error":{"type":"invalid_request_error","message":"messages: roles must alternate between user and assistant"}}`
	se := &agent.UpstreamStatusError{Status: http.StatusBadRequest, Body: upstreamBody}

	genericStatus, genericCode, genericMsg := upstreamErrorStatus(se)
	if genericStatus != http.StatusBadRequest || genericCode != "upstream_invalid_request" {
		t.Fatalf("baseline 400 = (%d,%q), want (400,upstream_invalid_request)", genericStatus, genericCode)
	}

	off := newTestServerWithConfig(t, Config{EngineID: "test", Model: "test-model", VDSO: true})
	if off.exposeUpstreamErrorDetail {
		t.Fatal("exposeUpstreamErrorDetail must default to false (the no-leak external path)")
	}
	status, code, msg := off.plannerErrorStatus(se)
	if status != genericStatus || code != genericCode || msg != genericMsg {
		t.Fatalf("flag OFF changed the 400 envelope: got (%d,%q,%q), want the generic (%d,%q,%q)",
			status, code, msg, genericStatus, genericCode, genericMsg)
	}
	if strings.Contains(msg, "roles must alternate") || strings.Contains(msg, "upstream said") {
		t.Fatalf("flag OFF leaked the upstream 400 body: %q", msg)
	}

	on := newTestServerWithConfig(t, Config{EngineID: "test", Model: "test-model", VDSO: true, ExposeUpstreamErrorDetail: true})
	if !on.exposeUpstreamErrorDetail {
		t.Fatal("ExposeUpstreamErrorDetail=true must set the server flag")
	}
	onStatus, onCode, onMsg := on.plannerErrorStatus(se)
	if onStatus != genericStatus || onCode != genericCode {
		t.Fatalf("flag ON must not remap status/code: got (%d,%q), want (%d,%q)", onStatus, onCode, genericStatus, genericCode)
	}
	if !strings.HasPrefix(onMsg, genericMsg) {
		t.Fatalf("flag ON must keep the generic message as a prefix, then append detail: %q", onMsg)
	}
	if !strings.Contains(onMsg, "roles must alternate") {
		t.Fatalf("flag ON must surface the real upstream 400 detail: %q", onMsg)
	}
}

func TestUpstreamError400DetailIsScrubbedAndBounded(t *testing.T) {
	on := newTestServerWithConfig(t, Config{EngineID: "test", Model: "test-model", VDSO: true, ExposeUpstreamErrorDetail: true})

	secretBody := `{"error":{"message":"bad key sk-ant-abcdef0123456789 supplied"}}`
	_, _, msg := on.plannerErrorStatus(&agent.UpstreamStatusError{Status: http.StatusBadRequest, Body: secretBody})
	if strings.Contains(msg, "sk-ant-abcdef0123456789") {
		t.Fatalf("trusted-path 400 fold leaked a token-shaped secret: %q", msg)
	}
	if !strings.Contains(msg, "[redacted]") {
		t.Fatalf("trusted-path 400 fold must redact the secret run: %q", msg)
	}

	_, _, msg401 := on.plannerErrorStatus(&agent.UpstreamStatusError{
		Status: http.StatusUnauthorized,
		Body:   `{"error":{"message":"x-api-key header is required"}}`,
	})
	if strings.Contains(msg401, "x-api-key header is required") || strings.Contains(msg401, "upstream said") {
		t.Fatalf("401 must stay generic even on the trusted path (scoped to 400): %q", msg401)
	}
}

func TestUpstreamErrorStatus_RetryCeilingSteersToRecovery(t *testing.T) {
	cause := &agent.UpstreamStatusError{Status: http.StatusTooManyRequests, RetryAfter: "4200"}
	rc := &agent.RetryCeilingError{Cause: cause, Wait: 70 * time.Minute, Ceiling: 90 * time.Second}

	status, code, msg := upstreamErrorStatus(rc)
	if status != http.StatusTooManyRequests {
		t.Fatalf("status = %d, want 429 (the real upstream status is preserved)", status)
	}
	if code != "upstream_retry_ceiling" {
		t.Fatalf("code = %q, want upstream_retry_ceiling (a ceiling bail must NOT read as a bare throttle)", code)
	}
	lower := strings.ToLower(msg)
	if !strings.Contains(lower, "already retried") {
		t.Fatalf("message must say fak already retried: %q", msg)
	}
	if !strings.Contains(lower, "do not retry this turn immediately") {
		t.Fatalf("message must tell the model NOT to retry immediately: %q", msg)
	}
	if !strings.Contains(lower, "park") || !strings.Contains(lower, "resume") {
		t.Fatalf("message must point at the park/resume recovery path: %q", msg)
	}
	if !strings.Contains(msg, "1h10m0s") {
		t.Fatalf("message must name the announced wait inline: %q", msg)
	}
	if strings.Contains(lower, "back off and retry") {
		t.Fatalf("ceiling bail must NOT wear the generic 'back off and retry' wording: %q", msg)
	}
}

func TestUpstreamErrorStatus_RetryCeilingPreservesUnderlyingStatus(t *testing.T) {
	cause := &agent.UpstreamStatusError{Status: 529, RetryAfter: "600"}
	rc := &agent.RetryCeilingError{Cause: cause, Wait: 10 * time.Minute, Ceiling: 90 * time.Second}
	status, code, _ := upstreamErrorStatus(rc)
	if status != 529 {
		t.Fatalf("status = %d, want 529 (the ceiling arm preserves the underlying overload status)", status)
	}
	if code != "upstream_retry_ceiling" {
		t.Fatalf("code = %q, want upstream_retry_ceiling", code)
	}
}

func TestUpstreamErrorsRenderOnMetrics(t *testing.T) {
	m := newGatewayMetrics(time.Now())
	m.observeUpstreamError(&agent.UpstreamStalledError{Idle: time.Second})

	var b strings.Builder
	m.writeUpstreamErrorMetrics(&b)
	out := b.String()
	if !strings.Contains(out, `fak_gateway_upstream_errors_total{kind="stalled"} 1`) {
		t.Fatalf("/metrics did not render the stalled upstream-error counter:\n%s", out)
	}
	if !strings.Contains(out, "# TYPE fak_gateway_upstream_errors_total counter") {
		t.Fatalf("/metrics missing the counter HELP/TYPE header:\n%s", out)
	}
}

func TestRotationEvidenceSnapshotExposesOnlyCredentialScopedKinds(t *testing.T) {
	s := &Server{metrics: newGatewayMetrics(time.Now())}
	s.metrics.upstreamErrors["auth"] = 2
	s.metrics.upstreamErrors["rate_limited"] = 1
	s.metrics.upstreamErrors["other"] = 9
	got := s.RotationEvidenceSnapshot()
	if got["auth"] != 2 || got["rate_limited"] != 1 || len(got) != 2 {
		t.Fatalf("snapshot=%v", got)
	}
}

func TestUpstreamBlockNamesActiveAccountOnTrustedPath(t *testing.T) {
	s := &Server{exposeUpstreamErrorDetail: true}
	s.SetSessionEndpointsProvider(func() SessionEndpoints {
		return SessionEndpoints{Accounts: []SessionAccount{
			{Name: "work", Email: "me@work.io", Walled: true},
			{Name: "personal", Email: "me@home.io", Active: true},
		}}
	})

	cause := &agent.UpstreamStatusError{Status: http.StatusTooManyRequests, RetryAfter: "4200"}
	rc := &agent.RetryCeilingError{Cause: cause, Wait: 70 * time.Minute, Ceiling: 90 * time.Second}
	_, code, msg := s.plannerErrorStatus(rc)
	if code != "upstream_retry_ceiling" {
		t.Fatalf("code = %q, want upstream_retry_ceiling", code)
	}
	if !strings.Contains(msg, "Active account: personal") {
		t.Fatalf("ceiling message must name the active seat: %q", msg)
	}
	if !strings.Contains(msg, "me@home.io") {
		t.Fatalf("ceiling message should carry the active seat's advisory email: %q", msg)
	}
	if !strings.Contains(msg, "1 sibling seat(s) already walled") {
		t.Fatalf("ceiling message should note the already-walled sibling count: %q", msg)
	}
	if !strings.Contains(strings.ToLower(msg), "already retried") || !strings.Contains(strings.ToLower(msg), "park") {
		t.Fatalf("account fold must be purely additive — the recovery steer is lost: %q", msg)
	}

	_, code403, msg403 := s.plannerErrorStatus(&agent.UpstreamStatusError{Status: http.StatusForbidden})
	if code403 != "upstream_forbidden" {
		t.Fatalf("code = %q, want upstream_forbidden", code403)
	}
	if !strings.Contains(msg403, "Active account: personal") {
		t.Fatalf("403 wall must name the active seat: %q", msg403)
	}

	_, _, msg404 := s.plannerErrorStatus(&agent.UpstreamStatusError{Status: http.StatusNotFound})
	if strings.Contains(msg404, "Active account") {
		t.Fatalf("a 404 model error must not be dressed up as an account block: %q", msg404)
	}
}

func TestUpstreamBlockOmitsAccountOffTrustedPath(t *testing.T) {
	s := &Server{} // exposeUpstreamErrorDetail == false: the external serve default.
	s.SetSessionEndpointsProvider(func() SessionEndpoints {
		return SessionEndpoints{Accounts: []SessionAccount{{Name: "personal", Active: true}}}
	})
	wantStatus, wantCode, wantMsg := upstreamErrorStatus(&agent.UpstreamStatusError{Status: http.StatusForbidden})
	status, code, msg := s.plannerErrorStatus(&agent.UpstreamStatusError{Status: http.StatusForbidden})
	if status != wantStatus || code != wantCode || msg != wantMsg {
		t.Fatalf("off-path changed the 403 envelope: (%d,%q,%q), want the generic (%d,%q,%q)",
			status, code, msg, wantStatus, wantCode, wantMsg)
	}
	if strings.Contains(msg, "personal") {
		t.Fatalf("off the trusted path must NOT leak the account name: %q", msg)
	}
}

func TestTrusted400NotifiesScrubbedBoundedOperatorDetail(t *testing.T) {
	var notified string
	s := &Server{exposeUpstreamErrorDetail: true, upstreamBadRequestNotify: func(detail string) { notified = detail }}
	raw := `{"error":"input[3].id invalid","token":"sk-abcdefghijklmnopqrstuvwxyz0123456789","padding":"` + strings.Repeat("x", forbiddenDetailMax*2) + `"}`
	_, _, msg := s.plannerErrorStatus(&agent.UpstreamStatusError{Status: http.StatusBadRequest, Body: raw})
	if notified == "" || !strings.Contains(notified, "input[3].id") {
		t.Fatalf("notified=%q", notified)
	}
	if strings.Contains(notified, "sk-abcdefghijklmnopqrstuvwxyz") || len(notified) > forbiddenDetailMax {
		t.Fatalf("detail leaked/unbounded len=%d detail=%q", len(notified), notified)
	}
	if !strings.Contains(msg, notified) {
		t.Fatalf("client msg and audit detail diverged: msg=%q detail=%q", msg, notified)
	}
}
