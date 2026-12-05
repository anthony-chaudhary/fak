package gateway

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/abi"
	"github.com/anthony-chaudhary/fak/internal/engine"
	"github.com/anthony-chaudhary/fak/internal/modelroute"
)

type markerEngine struct{ id string }

func (markerEngine) Caps() []abi.Capability { return nil }
func (e markerEngine) Complete(ctx context.Context, c *abi.ToolCall) (*abi.Result, error) {
	return &abi.Result{Call: c, Status: abi.StatusOK, Payload: c.Args,
		Meta: map[string]string{"engine": e.id}}, nil
}

func routeServer(t *testing.T, m *modelroute.Manifest) *Server {
	t.Helper()
	abi.ResetForTest()
	abi.RegisterRegionBackend(inlineBackend{})
	abi.RegisterEngine("test", echoEngine{}) // the kernel-default local engine
	abi.RegisterEngine("routed2", markerEngine{"routed2"})
	registerTestAdjudicator(t, 0, toolAdj{}) // allow*/deny* by tool-name prefix
	engine.RegisterResidencyGate()           // the REAL residency floor (rank 12)
	srv, err := New(Config{EngineID: "test", Model: "m", VDSO: true, RouteManifest: m})
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	t.Cleanup(srv.Close)
	return srv
}

func pickManifest(tool, model string) *modelroute.Manifest {
	return &modelroute.Manifest{
		Default: modelroute.Plan{Members: []modelroute.Member{{Model: "test"}}},
		Rules: []modelroute.Rule{{
			Name:  "rule-" + tool,
			Match: modelroute.Match{Tool: tool},
			Plan:  modelroute.Plan{Members: []modelroute.Member{{Model: model}}},
		}},
	}
}

func TestRoutePickSetsEnginePreSubmit(t *testing.T) {
	s := routeServer(t, pickManifest("read_doc", "remote:openai"))
	tc, err := s.buildCall(context.Background(), "read_doc", `{"q":1}`, true, "", "")
	if err != nil {
		t.Fatalf("buildCall: %v", err)
	}
	if tc.Engine != "remote:openai" {
		t.Fatalf("route not written to Engine pre-submit: got %q, want remote:openai", tc.Engine)
	}
}

func TestRouteSensitiveRemoteDeniedByResidency(t *testing.T) {
	s := routeServer(t, pickManifest("fetch", "remote:openai"))
	ctx := context.Background()

	tc, err := s.buildCall(ctx, "fetch", `{"id":7}`, true, "", "")
	if err != nil {
		t.Fatalf("buildCall: %v", err)
	}
	if tc.Engine != "remote:openai" {
		t.Fatalf("route precondition: Engine=%q, want remote:openai", tc.Engine)
	}
	tc.Meta["sensitivity"] = "tenant" // the sensitive-labeled subject
	_, v := s.k.Syscall(ctx, tc)
	if v.Kind != abi.VerdictDeny || v.By != "engine-residency" {
		t.Fatalf("sensitive->remote must be denied by engine-residency, got kind=%v by=%q", v.Kind, v.By)
	}
	if v.Reason != abi.ReasonScopeCrossing {
		t.Fatalf("residency deny reason = %v, want SCOPE_CROSSING", v.Reason)
	}

	tc2, err := s.buildCall(ctx, "fetch", `{"id":8}`, true, "", "")
	if err != nil {
		t.Fatalf("buildCall: %v", err)
	}
	_, v2 := s.k.Syscall(ctx, tc2)
	if v2.By == "engine-residency" {
		t.Fatalf("a non-sensitive call must not be denied by residency, got %+v", v2)
	}
}

func TestRouteBackCompatNoManifest(t *testing.T) {
	s := routeServer(t, nil)
	tc, err := s.buildCall(context.Background(), "anything", `{}`, false, "", "")
	if err != nil {
		t.Fatalf("buildCall: %v", err)
	}
	if tc.Engine != "" {
		t.Fatalf("no manifest must leave Engine empty (kernel default), got %q", tc.Engine)
	}
}

func TestRouteEnsembleNotCollapsed(t *testing.T) {
	m := &modelroute.Manifest{
		Default: modelroute.Plan{Members: []modelroute.Member{{Model: "test"}}},
		Rules: []modelroute.Rule{{
			Name:  "guard-write",
			Match: modelroute.Match{Tool: "risky_write"},
			Plan: modelroute.Plan{
				Members: []modelroute.Member{{Model: "guard-a"}, {Model: "guard-b"}},
				Reduce:  modelroute.ReduceVote,
			},
		}},
	}
	s := routeServer(t, m)
	tc, err := s.buildCall(context.Background(), "risky_write", `{}`, false, "", "")
	if err != nil {
		t.Fatalf("buildCall: %v", err)
	}
	if tc.Engine != "" {
		t.Fatalf("ensemble must not collapse to one member; Engine=%q, want empty (deferred to #597)", tc.Engine)
	}
}

func TestRouteDispatchesToRoutedEngine(t *testing.T) {
	s := routeServer(t, pickManifest("allow_run", "routed2"))
	ctx := context.Background()
	tc, err := s.buildCall(ctx, "allow_run", `{"x":1}`, false, "", "")
	if err != nil {
		t.Fatalf("buildCall: %v", err)
	}
	if tc.Engine != "routed2" {
		t.Fatalf("route precondition: Engine=%q, want routed2", tc.Engine)
	}
	r, v := s.k.Syscall(ctx, tc)
	if v.Kind != abi.VerdictAllow {
		t.Fatalf("expected ALLOW, got %v (%v)", v.Kind, v.Reason)
	}
	if r == nil || r.Meta["engine"] != "routed2" {
		t.Fatalf("call must dispatch to the routed engine; result meta = %v", r.Meta)
	}
}

func TestRouteManifestDispatchesToLLMDEngine(t *testing.T) {
	upstreamHits := 0
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		upstreamHits++
		if r.URL.Path != "/v1/chat/completions" {
			t.Errorf("llm-d upstream path = %q, want /v1/chat/completions", r.URL.Path)
		}
		if got := r.Header.Get("Authorization"); got != "Bearer llmd-key" {
			t.Errorf("Authorization = %q, want Bearer llmd-key", got)
		}
		raw, err := io.ReadAll(r.Body)
		if err != nil {
			t.Fatalf("read llm-d upstream body: %v", err)
		}
		var req struct {
			Model         string `json:"model"`
			Stream        bool   `json:"stream"`
			StreamOptions struct {
				IncludeUsage bool `json:"include_usage"`
			} `json:"stream_options"`
		}
		if err := json.Unmarshal(raw, &req); err != nil {
			t.Fatalf("decode llm-d upstream request: %v\n%s", err, raw)
		}
		if req.Model != "route-model" {
			t.Errorf("llm-d upstream model = %q, want route-model", req.Model)
		}
		if !req.Stream || !req.StreamOptions.IncludeUsage {
			t.Errorf("llm-d upstream stream flags = stream:%v include_usage:%v, want true/true", req.Stream, req.StreamOptions.IncludeUsage)
		}

		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = io.WriteString(w, "data: {\"model\":\"llm-d-served\",\"choices\":[{\"delta\":{\"content\":\"ok\"},\"finish_reason\":null}]}\n\n")
		_, _ = io.WriteString(w, "data: {\"model\":\"llm-d-served\",\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":2,\"completion_tokens\":1,\"total_tokens\":3}}\n\n")
		_, _ = io.WriteString(w, "data: [DONE]\n\n")
	}))
	defer upstream.Close()

	abi.ResetForTest()
	abi.RegisterRegionBackend(inlineBackend{})
	abi.RegisterEngine("test", echoEngine{}) // kernel default
	abi.RegisterEngine(engine.LLMDEngineID, engine.NewLLMDEngine(engine.LLMDConfig{
		BaseURL:  upstream.URL + "/v1",
		Model:    "route-model",
		APIKey:   "llmd-key",
		WorkerID: "llmd-route",
	}))
	registerTestAdjudicator(t, 0, toolAdj{})
	engine.RegisterResidencyGate()

	srv, err := New(Config{
		EngineID:      "test",
		Model:         "m",
		VDSO:          true,
		RouteManifest: pickManifest("allow_llmd", engine.LLMDEngineID),
	})
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	t.Cleanup(srv.Close)

	wv, env, err := srv.syscall(context.Background(), "allow_llmd", `{"messages":[{"role":"user","content":"dispatch through llm-d"}]}`, false, "", "")
	if err != nil {
		t.Fatalf("syscall: %v", err)
	}
	if wv.Kind != "ALLOW" {
		t.Fatalf("verdict = %+v, want ALLOW", wv)
	}
	if upstreamHits != 1 {
		t.Fatalf("llm-d upstream hits = %d, want 1", upstreamHits)
	}
	if env == nil {
		t.Fatal("missing result envelope")
	}
	if env.Meta["engine"] != engine.LLMDEngineID || env.Meta["worker"] != "llmd-route" || env.Meta["model"] != "llm-d-served" {
		t.Fatalf("llm-d result meta = %v", env.Meta)
	}
	if env.Meta["input_tokens"] != "2" || env.Meta["output_tokens"] != "1" || env.Meta["total_tokens"] != "3" {
		t.Fatalf("llm-d usage meta = %v", env.Meta)
	}
	if !strings.Contains(env.Content, `"text":"ok"`) {
		t.Fatalf("llm-d result content = %q, want assembled ok text", env.Content)
	}
}

func TestRouteLiveHotSwapAffectsBuildCall(t *testing.T) {
	s := routeServer(t, pickManifest("fetch", "routed2"))
	ctx := context.Background()
	tc, err := s.buildCall(ctx, "fetch", `{}`, true, "", "")
	if err != nil {
		t.Fatalf("buildCall before swap: %v", err)
	}
	if tc.Engine != "routed2" {
		t.Fatalf("before swap Engine=%q, want routed2", tc.Engine)
	}

	live := s.RouteLive()
	if live == nil {
		t.Fatal("RouteLive() = nil with a route manifest installed")
	}
	next := pickManifest("fetch", "remote:openai")
	if err := next.Validate(); err != nil {
		t.Fatalf("replacement manifest should validate: %v", err)
	}
	live.Store(next)

	tc, err = s.buildCall(ctx, "fetch", `{}`, true, "", "")
	if err != nil {
		t.Fatalf("buildCall after swap: %v", err)
	}
	if tc.Engine != "remote:openai" {
		t.Fatalf("after swap Engine=%q, want remote:openai", tc.Engine)
	}
}
