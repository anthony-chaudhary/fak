package gateway

import (
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/agent"
)

// fak-route session recorded cached_input == 0 even when the gateway observed the

func TestResponsesUsageFromPreservesCachedInputDetails(t *testing.T) {
	cases := []struct {
		name       string
		usage      agent.Usage
		wantSub    string // required wire substring when a detail is expected
		wantDetail bool
		wantCached int
	}{
		{
			name:       "upstream_cached_hit",
			usage:      agent.Usage{PromptTokens: 1000, CompletionTokens: 20, TotalTokens: 1020, PromptTokensDetails: &agent.UsageTokenDetails{CachedTokens: 800}},
			wantSub:    `"input_tokens_details":{"cached_tokens":800}`,
			wantDetail: true,
			wantCached: 800,
		},
		{
			name:       "witnessed_zero",
			usage:      agent.Usage{PromptTokens: 500, CompletionTokens: 10, TotalTokens: 510, PromptTokensDetails: &agent.UsageTokenDetails{CachedTokens: 0}},
			wantSub:    `"input_tokens_details":{"cached_tokens":0}`,
			wantDetail: true,
			wantCached: 0,
		},
		{
			name:       "input_tokens_details_fallback",
			usage:      agent.Usage{PromptTokens: 100, CompletionTokens: 5, TotalTokens: 105, InputTokensDetails: &agent.UsageTokenDetails{CachedTokens: 42}},
			wantSub:    `"input_tokens_details":{"cached_tokens":42}`,
			wantDetail: true,
			wantCached: 42,
		},
		{
			name:       "omitted_unknown_detail",
			usage:      agent.Usage{PromptTokens: 300, CompletionTokens: 7, TotalTokens: 307},
			wantDetail: false,
		},
		{
			name:       "local_in_kernel_no_counter",
			usage:      agent.Usage{PromptTokens: 50, CompletionTokens: 5, TotalTokens: 55},
			wantDetail: false,
		},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			ru := responsesUsageFrom(c.usage)
			raw, err := json.Marshal(ru)
			if err != nil {
				t.Fatal(err)
			}
			if ru.InputTokens != c.usage.PromptTokens || ru.OutputTokens != c.usage.CompletionTokens || ru.TotalTokens != c.usage.TotalTokens {
				t.Fatalf("token triple not forwarded verbatim: wire=%+v from usage=%+v", ru, c.usage)
			}
			if c.wantDetail {
				if ru.InputTokensDetails == nil {
					t.Fatalf("expected input_tokens_details forwarded, got nil; wire=%s", raw)
				}
				if ru.InputTokensDetails.CachedTokens != c.wantCached {
					t.Fatalf("cached_tokens = %d, want %d", ru.InputTokensDetails.CachedTokens, c.wantCached)
				}
				if !strings.Contains(string(raw), c.wantSub) {
					t.Fatalf("wire = %s, want substring %s", raw, c.wantSub)
				}
			} else {
				if ru.InputTokensDetails != nil {
					t.Fatalf("no provider counter, but a detail was synthesized: %+v", ru.InputTokensDetails)
				}
				if strings.Contains(string(raw), "input_tokens_details") {
					t.Fatalf("omitted/unknown detail must NOT synthesize input_tokens_details on the wire: %s", raw)
				}
			}
		})
	}
}

func TestResponsesRouteForwardsUpstreamCachedInputParity(t *testing.T) {
	const upstreamResponsesJSON = `{"status":"completed","output":[{"id":"msg_1","type":"message","status":"completed","role":"assistant","content":[{"type":"output_text","text":"ok"}]}],"usage":{"input_tokens":13,"output_tokens":2,"total_tokens":15,"input_tokens_details":{"cached_tokens":6}}}`

	adapter, err := agent.NewTranscriptAdapter(agent.ProviderOpenAIResponses)
	if err != nil {
		t.Fatal(err)
	}
	directComp, err := adapter.ParseResponse([]byte(upstreamResponsesJSON))
	if err != nil {
		t.Fatalf("direct parse: %v", err)
	}
	if got := directComp.Usage.CachedPromptTokens(); got != 6 {
		t.Fatalf("direct-parsed cached tokens = %d, want 6", got)
	}

	srv := newTestServer(t)
	srv.planner = stubPlanner{comp: &agent.Completion{
		Message:      agent.Message{Role: agent.RoleAssistant, Content: "ok"},
		FinishReason: "stop",
		Usage:        directComp.Usage,
	}}
	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()

	httpResp, err := http.Post(ts.URL+"/v1/responses", "application/json",
		strings.NewReader(`{"model":"m","input":"hi"}`))
	if err != nil {
		t.Fatal(err)
	}
	defer httpResp.Body.Close()
	raw, _ := io.ReadAll(httpResp.Body)
	if httpResp.StatusCode != http.StatusOK {
		t.Fatalf("status = %d, want 200: %s", httpResp.StatusCode, raw)
	}

	if !strings.Contains(string(raw), `"input_tokens_details":{"cached_tokens":6}`) {
		t.Fatalf("Codex-visible wire dropped the cached-input detail (#4776): %s", raw)
	}

	var resp responsesResponse
	if err := json.Unmarshal(raw, &resp); err != nil {
		t.Fatalf("decode 200 body: %v: %s", err, raw)
	}
	if resp.Usage.InputTokens != directComp.Usage.PromptTokens ||
		resp.Usage.OutputTokens != directComp.Usage.CompletionTokens ||
		resp.Usage.TotalTokens != directComp.Usage.TotalTokens {
		t.Fatalf("token triple parity failed: wire=%+v vs direct in/out/total=%d/%d/%d",
			resp.Usage, directComp.Usage.PromptTokens, directComp.Usage.CompletionTokens, directComp.Usage.TotalTokens)
	}
	if resp.Usage.InputTokensDetails == nil ||
		resp.Usage.InputTokensDetails.CachedTokens != directComp.Usage.CachedPromptTokens() {
		t.Fatalf("cached-input parity failed: wire=%+v want cached=%d",
			resp.Usage.InputTokensDetails, directComp.Usage.CachedPromptTokens())
	}
}

func TestResponsesStreamTerminalEventCarriesCachedInputDetails(t *testing.T) {
	srv := newTestServer(t)
	srv.planner = stubPlanner{comp: &agent.Completion{
		Message:      agent.Message{Role: agent.RoleAssistant, Content: "hello"},
		FinishReason: "stop",
		Usage: agent.Usage{
			PromptTokens:        1000,
			CompletionTokens:    20,
			TotalTokens:         1020,
			PromptTokensDetails: &agent.UsageTokenDetails{CachedTokens: 800},
		},
	}}
	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()

	httpResp, err := http.Post(ts.URL+"/v1/responses", "application/json",
		strings.NewReader(`{"model":"m","input":"hi","stream":true}`))
	if err != nil {
		t.Fatal(err)
	}
	defer httpResp.Body.Close()
	body, err := io.ReadAll(httpResp.Body)
	if err != nil {
		t.Fatal(err)
	}
	if httpResp.StatusCode != http.StatusOK {
		t.Fatalf("status = %d, want 200: %s", httpResp.StatusCode, body)
	}

	events := parseTypedSSE(t, string(body))
	var created, completed typedSSEEvent
	for _, ev := range events {
		switch ev.Event {
		case "response.created":
			created = ev
		case "response.completed":
			completed = ev
		}
	}
	if created.Event == "" || completed.Event == "" {
		t.Fatalf("missing created/completed events: %v", events)
	}
	if strings.Contains(created.Data, "input_tokens_details") {
		t.Errorf("response.created must omit usage details, got: %s", created.Data)
	}
	if !strings.Contains(completed.Data, `"input_tokens_details":{"cached_tokens":800}`) {
		t.Errorf("terminal response.completed dropped the cached-input detail (#4776): %s", completed.Data)
	}
}
