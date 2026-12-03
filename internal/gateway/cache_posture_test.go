package gateway

import (
	"bytes"
	"encoding/json"
	"log"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/anthony-chaudhary/fak/internal/agent"
)

func TestCachePostureFlipAppliesAtNextRequestBoundary(t *testing.T) {
	srv := newTestServerWithConfig(t, Config{EngineID: "test", Model: "claude", BaseURL: "https://api.anthropic.com", Provider: string(agent.ProviderAnthropic)})
	var logs bytes.Buffer
	priorOutput := log.Writer()
	log.SetOutput(&logs)
	t.Cleanup(func() { log.SetOutput(priorOutput) })

	post := httptest.NewRequest(http.MethodPost, "/v1/fak/cache/posture", strings.NewReader(`{"mode":"on"}`))
	w := httptest.NewRecorder()
	srv.handleFakCachePosture(w, post)
	if w.Code != http.StatusOK {
		t.Fatalf("POST status = %d, want 200: %s", w.Code, w.Body.String())
	}
	if !srv.cacheTTL1H.Load() {
		t.Fatal("POST on left managed-cache posture off")
	}
	if !strings.Contains(logs.String(), "managed-cache posture off->on") {
		t.Fatalf("flip log = %q, want prior->new posture", logs.String())
	}

	raw := []byte(`{"model":"claude","max_tokens":1024,"system":[{"type":"text","text":"stable policy","cache_control":{"type":"ephemeral"}}],"messages":[{"role":"user","content":"hi"}]}`)
	req, err := agent.DecodeAnthropicMessagesRequest(raw)
	if err != nil {
		t.Fatal(err)
	}
	if !srv.maybeUpgradeAnthropicCacheTTL1H(req) || !bytes.Contains(req.Raw, []byte(`"ttl":"1h"`)) {
		t.Fatalf("next request did not reflect live posture: %s", req.Raw)
	}
	if got := srv.debugVars(time.Now()).ManagedCache; got == nil || !got.Active {
		t.Fatalf("debug managed-cache = %+v, want active", got)
	}

	get := httptest.NewRequest(http.MethodGet, "/v1/fak/cache/posture", nil)
	w = httptest.NewRecorder()
	srv.handleFakCachePosture(w, get)
	var posture cachePostureResponse
	if err := json.NewDecoder(w.Body).Decode(&posture); err != nil || posture.Mode != "on" {
		t.Fatalf("GET posture = %+v, err=%v", posture, err)
	}
}

func TestCachePostureRefusesUnresolvedModesWithoutChangingPosture(t *testing.T) {
	for _, mode := range []string{"auto", "unknown"} {
		t.Run(mode, func(t *testing.T) {
			srv := newTestServerWithConfig(t, Config{EngineID: "test", Model: "claude", BaseURL: "https://api.anthropic.com", Provider: string(agent.ProviderAnthropic)})
			srv.cacheTTL1H.Store(true)
			w := httptest.NewRecorder()
			r := httptest.NewRequest(http.MethodPost, "/v1/fak/cache/posture", strings.NewReader(`{"mode":"`+mode+`"}`))
			srv.handleFakCachePosture(w, r)
			if w.Code != http.StatusBadRequest {
				t.Fatalf("status = %d, want 400", w.Code)
			}
			if !srv.cacheTTL1H.Load() {
				t.Fatal("refused posture changed the live lever")
			}
			if mode == "auto" && !strings.Contains(w.Body.String(), "launch-resolved") {
				t.Fatalf("auto refusal = %q, want launch reason", w.Body.String())
			}
		})
	}
}

func TestCachePostureDynamicInterArrivalSelection(t *testing.T) {
	srv := newTestServerWithConfig(t, Config{
		EngineID: "test",
		Model:    "claude",
		BaseURL:  "https://api.anthropic.com",
		Provider: string(agent.ProviderAnthropic),
	})
	t0 := time.Date(2026, 12, 3, 10, 0, 0, 0, time.UTC)

	// Fast session (2m inter-arrival): ephemeral stays warm, saving >15% vs 1h.
	d0 := srv.ApplyDynamicCachePosture("sess-fast", t0)
	d1 := srv.ApplyDynamicCachePosture("sess-fast", t0.Add(2*time.Minute))
	if d0.Posture != CacheTTLEphemeral || d1.Posture != CacheTTLEphemeral || srv.cacheTTL1H.Load() {
		t.Fatalf("fast session selected 1h unexpectedly: d0=%+v d1=%+v", d0, d1)
	}
	fastEph := EstimateNetCacheCost(CacheTTLEphemeral, 2*time.Minute, 5)
	fast1H := EstimateNetCacheCost(CacheTTL1H, 2*time.Minute, 5)
	if savings := (fast1H - fastEph) / fast1H; savings < 0.15 {
		t.Fatalf("fast session savings = %.3f, want >= 0.15 (eph=%.2f, 1h=%.2f)", savings, fastEph, fast1H)
	}

	// Medium/slow session (10m inter-arrival): 5m ephemeral expires, 1h saves >15%.
	_ = srv.ApplyDynamicCachePosture("sess-slow", t0)
	dSlow := srv.ApplyDynamicCachePosture("sess-slow", t0.Add(10*time.Minute))
	if dSlow.Posture != CacheTTL1H || !srv.cacheTTL1H.Load() {
		t.Fatalf("slow session did not select 1h: %+v", dSlow)
	}
	raw := []byte(`{"model":"claude","max_tokens":1024,"system":[{"type":"text","text":"stable policy","cache_control":{"type":"ephemeral"}}],"messages":[{"role":"user","content":"hi"}]}`)
	req, err := agent.DecodeAnthropicMessagesRequest(raw)
	if err != nil {
		t.Fatal(err)
	}
	if !srv.maybeUpgradeAnthropicCacheTTL1H(req) || !bytes.Contains(req.Raw, []byte(`"ttl":"1h"`)) {
		t.Fatalf("dynamic 1h posture did not upgrade request: %s", req.Raw)
	}
	slowEph := EstimateNetCacheCost(CacheTTLEphemeral, 10*time.Minute, 5)
	slow1H := EstimateNetCacheCost(CacheTTL1H, 10*time.Minute, 5)
	if savings := (slowEph - slow1H) / slowEph; savings < 0.15 {
		t.Fatalf("slow session savings = %.3f, want >= 0.15 (eph=%.2f, 1h=%.2f)", savings, slowEph, slow1H)
	}

	// Idle beyond 1h horizon (90m): reverts to ephemeral.
	dIdle := srv.ApplyDynamicCachePosture("sess-idle", t0)
	dIdle2 := srv.ApplyDynamicCachePosture("sess-idle", t0.Add(90*time.Minute))
	if dIdle.Posture != CacheTTLEphemeral || dIdle2.Posture != CacheTTLEphemeral || srv.cacheTTL1H.Load() {
		t.Fatalf("idle session selected 1h unexpectedly: d1=%+v d2=%+v", dIdle, dIdle2)
	}
}
