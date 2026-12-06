package main

import (
	"bytes"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/gateway"
)

func TestGuardRouterModelTiersCatalogValidationAndReporting(t *testing.T) {
	nodeTestRedirectConfig(t)
	t.Setenv("FAK_AGENT_ROUTER_ORIGIN", "")
	t.Setenv(guardRouterKeyEnv, "")
	t.Setenv(guardRouterModelMapEnv, "")

	router := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/healthz":
			w.WriteHeader(http.StatusOK)
			_, _ = w.Write([]byte(`{"ok":true}`))
		case "/v1/models":
			if r.Header.Get("Authorization") != "Bearer tier-secret" {
				http.Error(w, "unauthorized", http.StatusUnauthorized)
				return
			}
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{"object":"list","data":[{"id":"routed-main-a"},{"id":"routed-fast-b"}]}`))
		default:
			http.NotFound(w, r)
		}
	}))
	defer router.Close()

	getenv := func(name string) string {
		if name == guardRouterKeyEnv {
			return "tier-secret"
		}
		return ""
	}

	if _, err := resolveGuardRouterUpstream(guardRouterInputs{
		provider:       "anthropic",
		baseURL:        router.URL,
		modelFlag:      "single-model",
		routerModelMap: "main=routed-main-a",
	}, getenv); err == nil {
		t.Fatal("expected conflict between --model and --router-model-map")
	}

	if _, err := resolveGuardRouterUpstream(guardRouterInputs{
		provider:       "anthropic",
		baseURL:        router.URL,
		routerModelMap: "bogus=routed-main-a",
	}, getenv); err == nil {
		t.Fatal("expected error for unsupported tier key")
	}

	missing, err := resolveGuardRouterUpstream(guardRouterInputs{
		provider:       "anthropic",
		baseURL:        router.URL,
		routerModelMap: "main=routed-main-a,small=missing-model-z",
	}, getenv)
	if err != nil {
		t.Fatalf("resolveGuardRouterUpstream: %v", err)
	}
	if err := guardPreflightRouter(missing); err == nil || !strings.Contains(err.Error(), "missing-model-z") || !strings.Contains(err.Error(), "small") {
		t.Fatalf("preflight err = %v, want missing target model and tier", err)
	}

	up, err := resolveGuardRouterUpstream(guardRouterInputs{
		provider:       "anthropic",
		baseURL:        router.URL,
		routerModelMap: "main=routed-main-a,small=routed-fast-b",
	}, getenv)
	if err != nil {
		t.Fatalf("resolveGuardRouterUpstream valid: %v", err)
	}
	if err := guardPreflightRouter(up); err != nil {
		t.Fatalf("guardPreflightRouter valid: %v", err)
	}

	report := renderGuardStartupReport(guardStartupView{
		up:           "anthropic",
		command:      []string{"claude"},
		gwURL:        "http://127.0.0.1:43111",
		resolvedBase: up.origin,
		router:       &up,
	})
	if !strings.Contains(report, "main=routed-main-a") || !strings.Contains(report, "small=routed-fast-b") {
		t.Fatalf("startup report missing router model tiers:\n%s", report)
	}
	if !strings.Contains(guardRouterBanner(up), "main=routed-main-a") {
		t.Fatalf("banner missing router model tiers: %s", guardRouterBanner(up))
	}

	var seen []string
	modelRouter := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		raw, _ := io.ReadAll(r.Body)
		var doc struct {
			Model string `json:"model"`
		}
		_ = json.Unmarshal(raw, &doc)
		seen = append(seen, doc.Model)
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"id":"msg_r","type":"message","role":"assistant","model":"` + doc.Model + `","content":[{"type":"text","text":"ok"}],"stop_reason":"end_turn","usage":{"input_tokens":4,"output_tokens":2}}`))
	}))
	defer modelRouter.Close()

	p := up.posture(guardUpstreamPosture{})
	srv, err := gateway.New(gateway.Config{
		EngineID:                "mock",
		Model:                   "routed-main-a",
		Provider:                p.up,
		BaseURL:                 modelRouter.URL,
		ExtraHeaders:            p.extraHeaders,
		PinUpstreamCredential:   p.pinUpstream,
		AnthropicModelTiers:     p.modelTiers,
		StrictAnthropicModelMap: len(p.modelTiers) > 0,
	})
	if err != nil {
		t.Fatalf("gateway.New: %v", err)
	}
	srv.SetStartupReport(report)
	gw := httptest.NewServer(srv.Handler())
	defer gw.Close()

	varsResp, err := http.Get(gw.URL + "/debug/vars")
	if err != nil {
		t.Fatalf("GET /debug/vars: %v", err)
	}
	varsRaw, _ := io.ReadAll(varsResp.Body)
	_ = varsResp.Body.Close()
	if !strings.Contains(string(varsRaw), "main=routed-main-a") || !strings.Contains(string(varsRaw), "small=routed-fast-b") {
		t.Fatalf("/debug/vars startup_report missing tier map: %s", varsRaw)
	}

	for _, tc := range []struct {
		in   string
		code int
	}{
		{"claude-sonnet-4-6", http.StatusOK},
		{"claude-haiku-4-5-20251001", http.StatusOK},
		{"unmapped-model", http.StatusBadRequest},
	} {
		req, _ := http.NewRequest(http.MethodPost, gw.URL+"/v1/messages", bytes.NewBufferString(`{"model":"`+tc.in+`","max_tokens":16,"messages":[{"role":"user","content":"hi"}]}`))
		req.Header.Set("Content-Type", "application/json")
		resp, err := http.DefaultClient.Do(req)
		if err != nil {
			t.Fatal(err)
		}
		_ = resp.Body.Close()
		if resp.StatusCode != tc.code {
			t.Fatalf("model %q status = %d, want %d", tc.in, resp.StatusCode, tc.code)
		}
	}
	if len(seen) != 2 || seen[0] != "routed-main-a" || seen[1] != "routed-fast-b" {
		t.Fatalf("routed models = %v, want [routed-main-a routed-fast-b]", seen)
	}
}
