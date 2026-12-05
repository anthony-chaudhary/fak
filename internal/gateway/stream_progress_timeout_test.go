package gateway

import (
	"context"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/anthony-chaudhary/fak/internal/agent"
)

const streamProgressOff = -1 * time.Second

func TestNewConfiguredHTTPPlannerCarriesStreamProgressTimeout(t *testing.T) {
	for _, c := range []struct {
		name string
		set  time.Duration
		want time.Duration
	}{
		{"an unset Config leaves the planner's zero (the agent default)", 0, 0},
		{"an in-band window rides through verbatim", 45 * time.Second, 45 * time.Second},
		{"the off switch keeps its negative encoding", streamProgressOff, streamProgressOff},
		{"an out-of-band window is NOT clamped here (the agent resolver decides)", 601 * time.Second, 601 * time.Second},
	} {
		t.Run(c.name, func(t *testing.T) {
			p, err := newConfiguredHTTPPlanner(Config{
				Provider:              "openai",
				APIKey:                "test-key",
				StreamProgressTimeout: c.set,
			}, "m", "https://example.invalid")
			if err != nil {
				t.Fatalf("newConfiguredHTTPPlanner: %v", err)
			}
			if p.StreamProgressTimeout != c.want {
				t.Fatalf("planner StreamProgressTimeout = %s, want %s", p.StreamProgressTimeout, c.want)
			}
		})
	}
}

func TestNewProxyPlannerPropagatesStreamProgressTimeout(t *testing.T) {
	cfg := Config{Provider: "openai", APIKey: "test-key", StreamProgressTimeout: streamProgressOff}

	lone, err := newProxyPlanner(cfg, "m", []string{"https://a.example"})
	if err != nil {
		t.Fatalf("newProxyPlanner (lone): %v", err)
	}
	hp, ok := lone.(*agent.HTTPPlanner)
	if !ok {
		t.Fatalf("planner = %T, want *agent.HTTPPlanner", lone)
	}
	if hp.StreamProgressTimeout != streamProgressOff {
		t.Fatalf("lone-upstream planner StreamProgressTimeout = %s, want %s", hp.StreamProgressTimeout, streamProgressOff)
	}

	fleet, err := newProxyPlanner(cfg, "m", []string{"https://a.example", "https://b.example"})
	if err != nil {
		t.Fatalf("newProxyPlanner (fleet): %v", err)
	}
	if _, ok := fleet.(*agent.HTTPPlanner); ok {
		t.Fatal("two base URLs must build a replica router, not a bare planner")
	}
}

func TestStreamProgressTimeoutFromConfigReachesTheStallReader(t *testing.T) {
	const armedWindow = 6 * time.Second

	type result struct {
		comp    *agent.Completion
		err     error
		elapsed time.Duration
	}
	run := func(url string, window time.Duration, out chan<- result) {
		p, err := newConfiguredHTTPPlanner(Config{
			Provider:              "openai",
			APIKey:                "test-key",
			StreamProgressTimeout: window,
		}, "m", url)
		if err != nil {
			out <- result{err: err}
			return
		}
		p.StreamStallTimeout = 5 * time.Second
		start := time.Now()
		comp, cerr := p.CompleteStream(context.Background(), func(string) error { return nil },
			[]agent.Message{{Role: agent.RoleUser, Content: "hi"}}, nil)
		out <- result{comp: comp, err: cerr, elapsed: time.Since(start)}
	}

	armedSrv := warmSSEUpstream(t, time.Minute)
	offSrv := warmSSEUpstream(t, 8*time.Second)

	armedCh, offCh := make(chan result, 1), make(chan result, 1)
	go run(armedSrv.URL, armedWindow, armedCh)
	go run(offSrv.URL, streamProgressOff, offCh)

	await := func(name string, ch <-chan result) result {
		t.Helper()
		select {
		case r := <-ch:
			return r
		case <-time.After(90 * time.Second):
			t.Fatalf("%s arm: CompleteStream never returned — a keepalive-only upstream is still riding the whole-request ceiling", name)
			return result{}
		}
	}

	armed := await("armed", armedCh)
	var stalled *agent.UpstreamStalledError
	if !errors.As(armed.err, &stalled) {
		t.Fatalf("armed arm: err = %v (%T), want *agent.UpstreamStalledError — the Config window never reached the stall reader", armed.err, armed.err)
	}
	if !errors.Is(armed.err, agent.ErrUpstreamStalled) {
		t.Fatalf("armed arm: errors.Is(err, ErrUpstreamStalled) = false, err = %v", armed.err)
	}
	if stalled.Idle != armedWindow {
		t.Fatalf("armed arm: stalled window = %s, want the configured %s (the deadline that fired was not the one gateway.Config asked for)", stalled.Idle, armedWindow)
	}
	if !strings.Contains(stalled.Error(), "no content progress") {
		t.Fatalf("armed arm: %q must name the no-progress cause, not report a silent upstream", stalled.Error())
	}
	if armed.elapsed < armedWindow {
		t.Fatalf("armed arm: returned after %s, sooner than the %s window — something other than the progress deadline ended the turn", armed.elapsed, armedWindow)
	}

	off := await("off", offCh)
	if off.err != nil {
		t.Fatalf("off arm: a disabled progress deadline still cut the turn: %v", off.err)
	}
	if off.comp == nil || off.comp.Message.Content != "Hello" {
		t.Fatalf("off arm: content = %+v, want the completed \"Hello\"", off.comp)
	}
	if off.elapsed <= armedWindow {
		t.Fatalf("off arm: returned in %s, inside the %s window the armed arm was cut at — it outran nothing and proves nothing", off.elapsed, armedWindow)
	}
}

func warmSSEUpstream(t *testing.T, warm time.Duration) *httptest.Server {
	t.Helper()
	const opener = "data: {\"choices\":[{\"delta\":{\"role\":\"assistant\"},\"finish_reason\":null}]}\n\n" +
		"data: {\"choices\":[{\"delta\":{\"content\":\"Hel\"},\"finish_reason\":null}]}\n\n"
	const keepalive = ": keepalive\n\n" +
		"data: {\"choices\":[{\"delta\":{},\"finish_reason\":null}]}\n\n"
	const finish = "data: {\"choices\":[{\"delta\":{\"content\":\"lo\"},\"finish_reason\":\"stop\"}]}\n\n" +
		"data: [DONE]\n\n"

	release := make(chan struct{})
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		w.WriteHeader(http.StatusOK)
		f, _ := w.(http.Flusher)
		send := func(s string) bool {
			if _, err := io.WriteString(w, s); err != nil {
				return false
			}
			if f != nil {
				f.Flush()
			}
			return true
		}
		if !send(opener) {
			return
		}
		done := time.After(warm)
		for {
			select {
			case <-r.Context().Done(): // the deadline tripped and the stall reader closed the body
				return
			case <-release: // test over
				return
			case <-done:
				send(finish)
				return
			case <-time.After(250 * time.Millisecond):
			}
			if !send(keepalive) {
				return
			}
		}
	}))
	t.Cleanup(func() {
		close(release)
		srv.Close()
	})
	return srv
}
