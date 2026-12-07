package gateway

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/anthony-chaudhary/fak/internal/agent"
)

type nativeTokenizeProbePlanner struct {
	encodeCalls   int
	completeCalls int
	messages      []agent.Message
}

func (p *nativeTokenizeProbePlanner) Model() string { return "test-model" }

func (p *nativeTokenizeProbePlanner) Complete(context.Context, []agent.Message, []agent.ToolDef, ...agent.SampleOpt) (*agent.Completion, error) {
	p.completeCalls++
	return nil, errors.New("tokenize route must not enter decode")
}

func (p *nativeTokenizeProbePlanner) EncodePrompt(_ context.Context, messages []agent.Message, _ []agent.ToolDef, _ ...agent.SampleOpt) (agent.PromptEncoding, error) {
	p.encodeCalls++
	p.messages = append([]agent.Message(nil), messages...)
	return agent.PromptEncoding{
		ModelID:              "test-model",
		RendererID:           "test-renderer",
		TokenizerID:          "test-tokenizer",
		TokenIDs:             []int{17, 23, 42},
		PromptTokens:         3,
		ContextWindowTokens:  4096,
		ReservedOutputTokens: 32,
		RenderedSHA256:       strings.Repeat("a", 64),
	}, nil
}

type epFanoutProbe struct {
	pattern   string
	name      string
	urlPath   string
	body      string
	wantRoute string
}

var epFanoutProbes = []epFanoutProbe{
	{
		pattern: "/v1/chat/completions", name: "buffered",
		urlPath:   "/v1/chat/completions",
		body:      `{"model":"test-model","messages":[{"role":"user","content":"decode across ranks"}],"max_tokens":16}`,
		wantRoute: epRouteChatCompletions,
	},
	{
		pattern: "/v1/chat/completions", name: "streaming",
		urlPath:   "/v1/chat/completions",
		body:      `{"model":"test-model","messages":[{"role":"user","content":"decode across ranks"}],"max_tokens":16,"stream":true}`,
		wantRoute: epRouteChatCompletions,
	},
	{
		pattern: "/v1/completions", name: "buffered",
		urlPath:   "/v1/completions",
		body:      `{"model":"test-model","prompt":"decode across ranks","max_tokens":16}`,
		wantRoute: epRouteCompletions,
	},
	{
		pattern: "/v1/completions", name: "streaming",
		urlPath:   "/v1/completions",
		body:      `{"model":"test-model","prompt":"decode across ranks","max_tokens":16,"stream":true}`,
		wantRoute: epRouteCompletions,
	},
	{
		pattern: "/v1/messages", name: "buffered",
		urlPath:   "/v1/messages",
		body:      `{"model":"test-model","max_tokens":16,"messages":[{"role":"user","content":"decode across ranks"}]}`,
		wantRoute: epRouteMessages,
	},
	{
		pattern: "/v1/messages", name: "streaming",
		urlPath:   "/v1/messages",
		body:      `{"model":"test-model","max_tokens":16,"messages":[{"role":"user","content":"decode across ranks"}],"stream":true}`,
		wantRoute: epRouteMessages,
	},
	{
		pattern: "/v1/responses", name: "buffered",
		urlPath:   "/v1/responses",
		body:      `{"model":"test-model","input":"decode across ranks","max_output_tokens":16}`,
		wantRoute: epRouteResponses,
	},
	{
		pattern: "/v1/responses", name: "streaming",
		urlPath:   "/v1/responses",
		body:      `{"model":"test-model","input":"decode across ranks","max_output_tokens":16,"stream":true}`,
		wantRoute: epRouteResponses,
	},
	{
		pattern: "/v1beta/", name: "generateContent",
		urlPath:   "/v1beta/models/gemini-test:generateContent",
		body:      `{"contents":[{"role":"user","parts":[{"text":"decode across ranks"}]}]}`,
		wantRoute: epRouteGeminiGenerateContent,
	},
	{
		pattern: "/v1beta/", name: "streamGenerateContent",
		urlPath:   "/v1beta/models/gemini-test:streamGenerateContent",
		body:      `{"contents":[{"role":"user","parts":[{"text":"decode across ranks"}]}]}`,
		wantRoute: epRouteGeminiGenerateContent,
	},
}

const (
	epExemptNoDecode = "control/observability route: answers from gateway state and never enters a model decode, so there is no collective for a follower rank to join"

	epExemptLocalCompute = "answered by a deterministic local computation, not a planner call: no rank enters a decode"

	epExemptOwnedLoop = "runs fak's own multi-turn governed loop: N forward passes and real tool side effects from one inbound body, which a request mirror cannot reproduce without diverging the ranks; the in-loop barrier that covers it already exists as model.EPDecodeCoordinator/RunEPFollower (#4835) and only lacks serve wiring (#5532)"
)

var epFanoutExemptRoutes = map[string]string{
	"/":                  "read-only discovery homepage has no generation or expert work to fan out",
	"/a2a/v1/messages":   epExemptNoDecode,
	"/a2a/v1/tasks":      epExemptNoDecode,
	"/a2a/v1/agent-card": epExemptNoDecode,
	"/a2a/v1/tasks/":     epExemptNoDecode,
	"/v1/responses/":     epExemptNoDecode,

	"/v1/embeddings":            epExemptLocalCompute,
	"/v1/moderations":           epExemptLocalCompute,
	"/v1/messages/count_tokens": epExemptLocalCompute,
	"/v1/fak/tokenize":          epExemptLocalCompute,

	"/v1/fak/syscall":               epExemptNoDecode,
	"/v1/fak/features":              epExemptNoDecode,
	"/v1/fak/cache/posture":         epExemptNoDecode,
	"/v1/fak/adjudicate":            epExemptNoDecode,
	"/v1/fak/admit":                 epExemptNoDecode,
	"/v1/fak/changes":               epExemptNoDecode,
	"/v1/fak/events":                epExemptNoDecode,
	"/v1/fak/mcp":                   epExemptNoDecode,
	"/v1/fak/vcache/score":          epExemptNoDecode,
	"/v1/fak/vcache/actions":        epExemptNoDecode,
	"/v1/fak/usage/cache-alignment": epExemptNoDecode,
	"/v1/fak/usage/ledger":          epExemptNoDecode,
	"/v1/fak/session-audit/actions": epExemptNoDecode,
	"/v1/fak/ctxvalue":              epExemptNoDecode,
	"/v1/fak/revoke":                epExemptNoDecode,
	"/v1/fak/context/change":        epExemptNoDecode,
	"/v1/fak/policy":                epExemptNoDecode,
	"/v1/fak/policy/reload":         epExemptNoDecode,
	"/v1/fak/policy/rollback":       epExemptNoDecode,
	"/v1/fak/route/reload":          epExemptNoDecode,
	"/v1/fak/kv/reload":             epExemptNoDecode,
	"/v1/fak/components":            epExemptNoDecode,
	"/v1/fak/components/reload":     epExemptNoDecode,
	"/v1/fak/components/rollback":   epExemptNoDecode,
	"/v1/fak/trace/reset":           epExemptNoDecode,
	"/v1/fak/trace/":                epExemptNoDecode,
	"/v1/fak/session/changes":       epExemptNoDecode,
	"/v1/fak/session/":              epExemptNoDecode,
	"/v1/fak/fleet":                 epExemptNoDecode,
	"/v1/fak/sessions":              epExemptNoDecode,
	"/v1/fak/observation":           epExemptNoDecode,
	"/v1/fak/observation/requests":  epExemptNoDecode,
	"/v1/fak/observation/engine":    epExemptNoDecode,
	"/v1/fak/perf/recent":           epExemptNoDecode,
	"/v1/fak/perf/phases":           epExemptNoDecode,
	"/v1/fak/features/proof":        epExemptNoDecode,
	"/v1/fak/key-proof":             epExemptNoDecode,
	"/v1/fak/tasks":                 epExemptNoDecode,
	"/v1/fak/sharedtask/":           epExemptNoDecode,
	"/v1/fak/loops":                 epExemptNoDecode,
	"/v1/fak/account/rehome":        epExemptNoDecode,
	"/v1/fak/discovery/":            epExemptNoDecode,
	"/v1/fak/control/directives":    epExemptNoDecode,
	"/v1/fak/control/directives/":   epExemptNoDecode,

	"/v1/fak/agent/sessions": epExemptOwnedLoop,

	"/v1/router/status":         epExemptNoDecode,
	"/v1/models":                epExemptNoDecode,
	"/v1/control/config":        epExemptNoDecode,
	"/v1/fak/control/config":    epExemptNoDecode,
	"/v1/control/apply":         epExemptNoDecode,
	"/v1/fak/control/apply":     epExemptNoDecode,
	"/v1/control/events":        epExemptNoDecode,
	"/v1/fak/control/events":    epExemptNoDecode,
	"/v1/control/telemetry":     epExemptNoDecode,
	"/v1/fak/control/telemetry": epExemptNoDecode,
	"/v1/leases":                epExemptNoDecode,
	"/v1/leases/":               epExemptNoDecode,
	"/v1/sessions":              epExemptNoDecode,
	"/mcp":                      epExemptNoDecode,
	"/healthz":                  epExemptNoDecode,
	"/metrics":                  epExemptNoDecode,
	"/props":                    epExemptNoDecode,
	"/slots":                    epExemptNoDecode,
	"/v1/serve/status":          epExemptNoDecode,
	"/debug/vars":               epExemptNoDecode,
	"/debug/guard-audit":        epExemptNoDecode,
}

func epFanoutCoveredPatterns() map[string]bool {
	covered := make(map[string]bool, len(epFanoutProbes))
	for _, p := range epFanoutProbes {
		covered[p.pattern] = true
	}
	return covered
}

func TestEPFanoutCoverageClassifiesEveryServedRoute(t *testing.T) {
	covered := epFanoutCoveredPatterns()
	served := make(map[string]bool)
	for _, rt := range (&Server{}).routeTable() {
		served[rt.pattern] = true
		_, exempt := epFanoutExemptRoutes[rt.pattern]
		switch {
		case covered[rt.pattern] && exempt:
			t.Errorf("route %q is classified BOTH covered and exempt — pick one", rt.pattern)
		case !covered[rt.pattern] && !exempt:
			t.Errorf("route %q is served by routeTable() but unclassified for EP follower fanout: either add an epFanoutProbe (and call startEPFanoutFollowers from its handler) or name it in epFanoutExemptRoutes with a written reason (#5528)", rt.pattern)
		}
	}
	for pattern, reason := range epFanoutExemptRoutes {
		if !served[pattern] {
			t.Errorf("epFanoutExemptRoutes names %q, which routeTable() no longer serves — drop the stale exemption", pattern)
		}
		if strings.TrimSpace(reason) == "" {
			t.Errorf("route %q is exempt with an empty reason — an exemption without a reason is a silent drop", pattern)
		}
	}
	for _, p := range epFanoutProbes {
		if !served[p.pattern] {
			t.Errorf("epFanoutProbes drives %q, which routeTable() no longer serves — drop the stale probe", p.pattern)
		}
	}
}

func TestGatewayNativeTokenizeNoDecode(t *testing.T) {
	planner := &nativeTokenizeProbePlanner{}
	srv := newTestServer(t)
	srv.planner = planner
	ts := httptest.NewServer(srv.Handler())
	t.Cleanup(ts.Close)

	const source = "package privatefixture; const credential = `must-not-echo`"
	body := `{"model":"test-model","messages":[{"role":"user","content":` + nativeTokenizeJSONLiteral(source) + `}],"max_tokens":32}`
	resp, err := http.Post(ts.URL+"/v1/fak/tokenize", "application/json", strings.NewReader(body))
	if err != nil {
		t.Fatalf("POST native tokenize: %v", err)
	}
	defer resp.Body.Close()
	raw, err := io.ReadAll(resp.Body)
	if err != nil {
		t.Fatal(err)
	}
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("native tokenize status = %d, want 200; body=%s", resp.StatusCode, raw)
	}
	var got agent.PromptEncoding
	if err := json.Unmarshal(raw, &got); err != nil {
		t.Fatalf("decode native tokenize response: %v; body=%s", err, raw)
	}
	if got.ModelID != "test-model" || got.TokenizerID != "test-tokenizer" || got.PromptTokens != 3 || len(got.TokenIDs) != 3 {
		t.Fatalf("native tokenize encoding = %+v, want the planner's exact identity/counts", got)
	}
	if planner.encodeCalls != 1 || planner.completeCalls != 0 {
		t.Fatalf("planner calls: EncodePrompt=%d Complete=%d, want 1/0", planner.encodeCalls, planner.completeCalls)
	}
	if len(planner.messages) != 1 || planner.messages[0].Content != source {
		t.Fatalf("encoder messages = %+v, want exact source-bearing user message", planner.messages)
	}
	if strings.Contains(string(raw), source) || strings.Contains(string(raw), "must-not-echo") {
		t.Fatalf("native tokenize response echoed source: %s", raw)
	}
	if reason := epFanoutExemptRoutes["/v1/fak/tokenize"]; reason != epExemptLocalCompute {
		t.Fatalf("native tokenize EP classification = %q, want local-compute no-decode exemption", reason)
	}
}

func nativeTokenizeJSONLiteral(value string) string {
	raw, _ := json.Marshal(value)
	return string(raw)
}

func TestEveryEPFanoutCoveredRouteReleasesFollowerRanks(t *testing.T) {
	for _, probe := range epFanoutProbes {
		t.Run(probe.pattern+" "+probe.name, func(t *testing.T) {
			calls := startRecordingFollowerRank(t)
			ts := epFanoutProbeServer(t)

			resp, err := http.Post(ts.URL+probe.urlPath, "application/json", strings.NewReader(probe.body))
			if err != nil {
				t.Fatalf("front-rank request to %s failed: %v", probe.urlPath, err)
			}
			_, _ = io.Copy(io.Discard, resp.Body)
			resp.Body.Close()

			select {
			case got := <-calls:
				if got.path != probe.wantRoute {
					t.Fatalf("follower rank was asked for %q, want %q — a follower asked for a wire whose request schema differs from the one the front rank is serving answers 400 and never joins the decode (#5523)", got.path, probe.wantRoute)
				}
				if got.header != "1" {
					t.Fatalf("follower rank %s = %q, want 1 — without it a follower that is itself a fak front rank fans out again", epFollowerHeader, got.header)
				}
				if got.body != probe.body {
					t.Fatalf("follower rank body = %q, want the mirrored request %q — a follower running a different forward pass is not in the same collective", got.body, probe.body)
				}
			case <-time.After(epStallBudget):
				t.Fatalf("no follower rank was released into the decode served by %s (%s arm): the front rank enters a multi-rank collective alone (#5528)", probe.pattern, probe.name)
			}
		})
	}
}

func TestEPFanoutCoveredRoutesDoNotFanOutAgain(t *testing.T) {
	for _, probe := range epFanoutProbes {
		t.Run(probe.pattern+" "+probe.name, func(t *testing.T) {
			calls := startRecordingFollowerRank(t)
			ts := epFanoutProbeServer(t)

			req, err := http.NewRequest(http.MethodPost, ts.URL+probe.urlPath, strings.NewReader(probe.body))
			if err != nil {
				t.Fatal(err)
			}
			req.Header.Set("Content-Type", "application/json")
			req.Header.Set(epFollowerHeader, "1")
			resp, err := http.DefaultClient.Do(req)
			if err != nil {
				t.Fatalf("mirrored request to %s failed: %v", probe.urlPath, err)
			}
			_, _ = io.Copy(io.Discard, resp.Body)
			resp.Body.Close()

			select {
			case got := <-calls:
				t.Fatalf("a follower's own %s request fanned out again to %q — one client request would become an exponential EP broadcast", probe.pattern, got.path)
			case <-time.After(time.Second):
			}
		})
	}
}

func epFanoutProbeServer(t *testing.T) *httptest.Server {
	t.Helper()
	srv := newTestServer(t)
	srv.planner = stubPlanner{comp: &agent.Completion{
		Message:      agent.Message{Role: agent.RoleAssistant, Content: "front rank decoded"},
		FinishReason: "stop",
		Model:        "test-model",
		Usage:        agent.Usage{PromptTokens: 6, CompletionTokens: 4, TotalTokens: 10},
	}}
	ts := httptest.NewServer(srv.Handler())
	t.Cleanup(ts.Close)
	return ts
}
