package gateway

import (
	"bytes"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

func TestResolveAnthropicModelTierContract(t *testing.T) {
	tiers := map[string]string{
		"main":  "routed-main-a",
		"small": "routed-fast-b",
	}
	cases := []struct {
		in         string
		wantTarget string
		wantTier   string
		wantOK     bool
	}{
		{in: "claude-sonnet-4-6", wantTarget: "routed-main-a", wantTier: "main", wantOK: true},
		{in: "claude-opus-4-6[1m]", wantTarget: "routed-main-a", wantTier: "main", wantOK: true},
		{in: "sonnet", wantTarget: "routed-main-a", wantTier: "main", wantOK: true},
		{in: "opus", wantTarget: "routed-main-a", wantTier: "main", wantOK: true},
		{in: "main", wantTarget: "routed-main-a", wantTier: "main", wantOK: true},
		{in: "claude-haiku-4-5-20251001", wantTarget: "routed-fast-b", wantTier: "small", wantOK: true},
		{in: "claude-3-5-haiku-20241022", wantTarget: "routed-fast-b", wantTier: "small", wantOK: true},
		{in: "haiku", wantTarget: "routed-fast-b", wantTier: "small", wantOK: true},
		{in: "small", wantTarget: "routed-fast-b", wantTier: "small", wantOK: true},
		{in: "routed-main-a", wantTarget: "routed-main-a", wantTier: "direct", wantOK: true},
		{in: "routed-fast-b", wantTarget: "routed-fast-b", wantTier: "direct", wantOK: true},
		{in: "gpt-4o", wantOK: false},
		{in: "claude-unknown-9", wantOK: false},
		{in: "", wantOK: false},
	}
	for _, tc := range cases {
		t.Run(tc.in, func(t *testing.T) {
			gotTarget, gotTier, gotOK := ResolveAnthropicModelTier(tc.in, tiers)
			if gotOK != tc.wantOK || gotTarget != tc.wantTarget || gotTier != tc.wantTier {
				t.Fatalf("ResolveAnthropicModelTier(%q) = (%q, %q, %v), want (%q, %q, %v)",
					tc.in, gotTarget, gotTier, gotOK, tc.wantTarget, tc.wantTier, tc.wantOK)
			}
		})
	}
}

func TestGatewayAnthropicModelTierMappingAndUnknownRefusal(t *testing.T) {
	var seenModels []string
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		raw, _ := io.ReadAll(r.Body)
		var doc struct {
			Model  string `json:"model"`
			Stream bool   `json:"stream"`
		}
		_ = json.Unmarshal(raw, &doc)
		seenModels = append(seenModels, doc.Model)
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"id":"msg_1","type":"message","role":"assistant","model":"` + doc.Model + `","content":[{"type":"text","text":"ok"}],"stop_reason":"end_turn","usage":{"input_tokens":5,"output_tokens":2}}`))
	}))
	defer upstream.Close()

	srv, err := New(Config{
		EngineID:                "mock",
		Model:                   "routed-main-a",
		Provider:                "anthropic",
		BaseURL:                 upstream.URL,
		APIKey:                  "router-key",
		PinUpstreamCredential:   true,
		AnthropicModelTiers:     map[string]string{"main": "routed-main-a", "small": "routed-fast-b"},
		StrictAnthropicModelMap: true,
	})
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	gw := httptest.NewServer(srv.Handler())
	defer gw.Close()

	post := func(model string) *http.Response {
		body := `{"model":"` + model + `","max_tokens":32,"messages":[{"role":"user","content":"hi"}]}`
		req, err := http.NewRequest(http.MethodPost, gw.URL+"/v1/messages", bytes.NewBufferString(body))
		if err != nil {
			t.Fatal(err)
		}
		req.Header.Set("Content-Type", "application/json")
		resp, err := http.DefaultClient.Do(req)
		if err != nil {
			t.Fatal(err)
		}
		return resp
	}

	r1 := post("claude-sonnet-4-6")
	_ = r1.Body.Close()
	if r1.StatusCode != http.StatusOK {
		t.Fatalf("main turn status = %d, want 200", r1.StatusCode)
	}

	r2 := post("claude-haiku-4-5-20251001")
	_ = r2.Body.Close()
	if r2.StatusCode != http.StatusOK {
		t.Fatalf("subagent turn status = %d, want 200", r2.StatusCode)
	}

	if len(seenModels) != 2 || seenModels[0] != "routed-main-a" || seenModels[1] != "routed-fast-b" {
		t.Fatalf("routed models = %v, want [routed-main-a routed-fast-b]", seenModels)
	}

	r3 := post("unknown-claude-id")
	raw3, _ := io.ReadAll(r3.Body)
	_ = r3.Body.Close()
	if r3.StatusCode != http.StatusBadRequest || !strings.Contains(string(raw3), ErrCodeAliasModelNotFound) {
		t.Fatalf("unknown model status=%d body=%s, want 400 %s", r3.StatusCode, raw3, ErrCodeAliasModelNotFound)
	}
	if len(seenModels) != 2 {
		t.Fatalf("unknown model must never reach upstream, seen=%v", seenModels)
	}
}
