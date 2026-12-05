package gateway

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/anthony-chaudhary/fak/internal/abi"
	"github.com/anthony-chaudhary/fak/internal/agent"
	"github.com/anthony-chaudhary/fak/internal/resume"
)

func TestRetryCeiling_OverCeilingCapSurfacesTruthfulFast(t *testing.T) {
	t.Setenv("FAK_PLANNER_MAX_ATTEMPTS", "8")
	abi.ResetForTest()
	abi.RegisterRegionBackend(inlineBackend{})
	abi.RegisterEngine("test", echoEngine{})
	registerTestAdjudicator(t, 0, toolAdj{})

	const retryAfter = "4200"
	var hits int32
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		atomic.AddInt32(&hits, 1)
		w.Header().Set("Retry-After", retryAfter)
		w.WriteHeader(http.StatusTooManyRequests)
		_, _ = w.Write([]byte(`{"type":"error","error":{"type":"rate_limit_error","message":"usage limit reached"}}`))
	}))
	defer upstream.Close()

	srv, err := New(Config{EngineID: "test", Model: "claude-test", BaseURL: upstream.URL, Provider: "anthropic", APIKey: "k", VDSO: true})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(srv.Close)
	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()

	inbound := []byte(`{"model":"claude-test","max_tokens":64,"stream":true,"messages":[{"role":"user","content":"hi"}]}`)
	req, _ := http.NewRequest("POST", ts.URL+"/v1/messages", bytes.NewReader(inbound))
	req.Header.Set("Content-Type", "application/json")

	start := time.Now()
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatalf("post: %v", err)
	}
	defer resp.Body.Close()
	body, _ := io.ReadAll(resp.Body)
	elapsed := time.Since(start)

	if elapsed > 30*time.Second {
		t.Fatalf("took %s to answer an over-ceiling cap 429 — fak slept in-handler past what the client can survive (#2258)", elapsed)
	}

	if resp.StatusCode != http.StatusTooManyRequests {
		t.Fatalf("client status = %d, want 429 (the true upstream status rides downstream)", resp.StatusCode)
	}
	if got := resp.Header.Get("Retry-After"); got != retryAfter {
		t.Fatalf("Retry-After header = %q, want %q (the provider's own value, verbatim)", got, retryAfter)
	}

	var env struct {
		Error struct {
			Code    string `json:"code"`
			Type    string `json:"type"`
			Message string `json:"message"`
		} `json:"error"`
	}
	if err := json.Unmarshal(body, &env); err != nil {
		t.Fatalf("error envelope did not decode: %v (body %q)", err, body)
	}
	if env.Error.Code != "upstream_retry_ceiling" {
		t.Fatalf("error code = %q, want upstream_retry_ceiling (a ceiling stop is not a plain throttle)", env.Error.Code)
	}
	if env.Error.Message == "" {
		t.Fatalf("ceiling bail must carry an actionable message, got an empty one (body %q)", body)
	}

	if got := atomic.LoadInt32(&hits); got != 1 {
		t.Fatalf("upstream hits = %d, want 1 — the ceiling must stop the loop at the first over-ceiling wait, not retry into the same wall", got)
	}
}

func TestRetryCeiling_UnderCeilingWaitStillAbsorbsInHandler(t *testing.T) {
	t.Setenv("FAK_INHANDLER_WAIT_CEILING", "1h")
	t.Setenv("FAK_PLANNER_MAX_ATTEMPTS", "2")
	abi.ResetForTest()
	abi.RegisterRegionBackend(inlineBackend{})
	abi.RegisterEngine("test", echoEngine{})
	registerTestAdjudicator(t, 0, toolAdj{})

	var hits int32
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		atomic.AddInt32(&hits, 1)
		w.Header().Set("Retry-After", "1")
		w.WriteHeader(http.StatusTooManyRequests)
	}))
	defer upstream.Close()

	srv, err := New(Config{EngineID: "test", Model: "claude-test", BaseURL: upstream.URL, Provider: "anthropic", APIKey: "k", VDSO: true})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(srv.Close)
	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()

	inbound := []byte(`{"model":"claude-test","max_tokens":64,"stream":true,"messages":[{"role":"user","content":"hi"}]}`)
	req, _ := http.NewRequest("POST", ts.URL+"/v1/messages", bytes.NewReader(inbound))
	req.Header.Set("Content-Type", "application/json")
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatalf("post: %v", err)
	}
	defer resp.Body.Close()
	body, _ := io.ReadAll(resp.Body)

	if resp.StatusCode != http.StatusTooManyRequests {
		t.Fatalf("client status = %d, want 429", resp.StatusCode)
	}
	var env struct {
		Error struct {
			Code string `json:"code"`
		} `json:"error"`
	}
	if err := json.Unmarshal(body, &env); err != nil {
		t.Fatalf("error envelope did not decode: %v (body %q)", err, body)
	}
	if env.Error.Code != "upstream_rate_limited" {
		t.Fatalf("error code = %q, want upstream_rate_limited (an under-ceiling wait is absorbed, not a ceiling bail)", env.Error.Code)
	}
	if got := atomic.LoadInt32(&hits); got != 2 {
		t.Fatalf("upstream hits = %d, want 2 — an under-ceiling wait must still be slept and retried in-handler", got)
	}
}

func capCeilingErr() error {
	return fmt.Errorf("planner: %w", &agent.RetryCeilingError{
		Cause: &agent.UpstreamStatusError{
			Status:      http.StatusTooManyRequests,
			LimitReason: resume.LimitUsage,
			RetryAfter:  "4236",
		},
		Wait:    time.Hour + 10*time.Minute + 36*time.Second,
		Ceiling: 90 * time.Second,
	})
}

func TestObserveUpstreamError_RetryCeilingBail_CountsRateLimited(t *testing.T) {
	if kind := upstreamErrorKind(capCeilingErr()); kind != "rate_limited" {
		t.Fatalf("upstreamErrorKind = %q, want rate_limited (a ceiling bail is still a rate limit)", kind)
	}
	m := newGatewayMetrics(time.Now())
	m.observeUpstreamError(capCeilingErr())
	m.upstreamErrMu.Lock()
	got := m.upstreamErrors["rate_limited"]
	m.upstreamErrMu.Unlock()
	if got != 1 {
		t.Fatalf("upstreamErrors[rate_limited] = %d, want 1", got)
	}
}

func TestDebugErrorDetail_RetryCeilingCarriesCapKindAndBounds(t *testing.T) {
	got := debugErrorDetail(capCeilingErr())
	for _, want := range []string{
		"kind=" + resume.LimitUsage, // the closed cap-kind token
		"announced_wait=1h10m36s",   // the wait fak refused to sleep
		"ceiling=1m30s",             // the bound it broke
		"relayed=true",              // and that the truth went downstream instead
	} {
		if !strings.Contains(got, want) {
			t.Fatalf("debugErrorDetail = %q, want it to contain %q", got, want)
		}
	}
}
