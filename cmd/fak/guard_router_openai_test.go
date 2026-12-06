package main

import (
	"bytes"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/gateway"
)

func TestGuardRouterOpenAIWiresAndCodexIsolation(t *testing.T) {
	nodeTestRedirectConfig(t)
	t.Setenv("FAK_AGENT_ROUTER_ORIGIN", "")
	t.Setenv(guardRouterKeyEnv, "")

	codexHome := t.TempDir()
	authJSON := `{"auth_mode":"chatgpt","tokens":{"access_token":"chatgpt-secret-tok","account_id":"acct-secret-123"}}`
	if err := os.WriteFile(filepath.Join(codexHome, "auth.json"), []byte(authJSON), 0o600); err != nil {
		t.Fatalf("write auth.json: %v", err)
	}

	getenv := func(name string) string {
		if name == guardRouterKeyEnv {
			return "router-secret-key"
		}
		if name == "OPENAI_API_KEY" {
			return "sk-client-openai-secret"
		}
		return ""
	}

	for _, tc := range []struct {
		provider string
		wantUp   string
		wantHint string
	}{
		{provider: "openai", wantUp: "openai", wantHint: "/v1/chat/completions"},
		{provider: "openai-compatible", wantUp: "openai", wantHint: "/v1/chat/completions"},
		{provider: "openai-responses", wantUp: "openai-responses", wantHint: "/v1/responses"},
	} {
		t.Run(tc.provider, func(t *testing.T) {
			up, err := resolveGuardRouterUpstream(guardRouterInputs{
				provider: tc.provider,
				baseURL:  "http://127.0.0.1:18101/v1/",
			}, getenv)
			if err != nil {
				t.Fatalf("resolveGuardRouterUpstream(%q): %v", tc.provider, err)
			}
			if up.origin != "http://127.0.0.1:18101" {
				t.Fatalf("origin = %q, want http://127.0.0.1:18101", up.origin)
			}
			if up.baseURL() != "http://127.0.0.1:18101/v1" {
				t.Fatalf("baseURL = %q, want http://127.0.0.1:18101/v1", up.baseURL())
			}
			p := resolveGuardUpstreamPosture(guardUpstreamPostureInputs{
				command:   []string{"codex", "exec", "hi"},
				profile:   newGuardLaunchPlan([]string{"codex"}).harnessProfile(),
				provider:  tc.provider,
				codexHome: codexHome,
				quiet:     true,
				router:    &up,
			})
			if p.up != tc.wantUp {
				t.Fatalf("posture.up = %q, want %q", p.up, tc.wantUp)
			}
			if p.resolvedBase != "http://127.0.0.1:18101/v1" {
				t.Fatalf("posture.resolvedBase = %q, want http://127.0.0.1:18101/v1", p.resolvedBase)
			}
			if !p.pinUpstream || p.apiKey != "" || p.oauthSource != "" {
				t.Fatalf("posture must pin router without client key or oauth: %+v", p)
			}
			if p.extraHeaders["Authorization"] != "Bearer router-secret-key" {
				t.Fatalf("Authorization = %q, want router bearer", p.extraHeaders["Authorization"])
			}
			if _, hasAcct := p.extraHeaders[guardCodexChatGPTAccountHeader]; hasAcct {
				t.Fatalf("Codex subscription header leaked into router posture: %+v", p.extraHeaders)
			}
			if !strings.Contains(guardRouterBanner(up), tc.wantHint) {
				t.Fatalf("banner = %q, want %q", guardRouterBanner(up), tc.wantHint)
			}
		})
	}

	if _, err := resolveGuardRouterUpstream(guardRouterInputs{provider: "gemini", baseURL: "http://127.0.0.1:18101"}, getenv); err == nil {
		t.Fatal("expected error for unsupported gemini wire")
	}
	if _, err := resolveGuardRouterUpstream(guardRouterInputs{provider: "openai-responses", anthropicOAuth: true}, getenv); err == nil {
		t.Fatal("expected conflict for --anthropic-oauth")
	}

	cmd, install := installGuardCodexConfigForProfile([]string{"codex", "exec", "say ok"}, newGuardLaunchPlan([]string{"codex"}).harnessProfile(), true, "http://127.0.0.1:44444", "")
	if !install.Applied || install.BaseURL != "http://127.0.0.1:44444/v1" {
		t.Fatalf("codex install = %+v, want gateway base URL http://127.0.0.1:44444/v1", install)
	}
	joined := strings.Join(cmd, " ")
	if !strings.Contains(joined, "http://127.0.0.1:44444/v1") || strings.Contains(joined, "18101") {
		t.Fatalf("codex config must point at gateway, not router: %s", joined)
	}
	authEnv, err := guardCodexAuthEnv(install, "", true, func(string) string { return "" })
	if err != nil || len(authEnv) != 1 || authEnv[0][1] != guardCodexLocalPlaceholderAPIKey {
		t.Fatalf("codex router authEnv = %v, err=%v; want placeholder", authEnv, err)
	}
}

func TestGuardRouterOpenAIEndToEndGatewayProxy(t *testing.T) {
	nodeTestRedirectConfig(t)
	t.Setenv("FAK_AGENT_ROUTER_ORIGIN", "")
	t.Setenv(guardRouterKeyEnv, "router-wire-key")

	var gotPaths []string
	var gotAuths []string
	var gotAcctHeaders []string
	router := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		gotPaths = append(gotPaths, r.URL.Path)
		gotAuths = append(gotAuths, r.Header.Get("Authorization"))
		gotAcctHeaders = append(gotAcctHeaders, r.Header.Get(guardCodexChatGPTAccountHeader))
		w.Header().Set("Content-Type", "application/json")
		switch r.URL.Path {
		case "/v1/responses":
			_, _ = w.Write([]byte(`{"id":"resp_1","object":"response","status":"completed","model":"gpt-5","output":[{"type":"message","role":"assistant","content":[{"type":"output_text","text":"router-responses-ok"}]}],"usage":{"input_tokens":5,"output_tokens":3,"total_tokens":8}}`))
		case "/v1/chat/completions":
			_, _ = w.Write([]byte(`{"id":"chat_1","object":"chat.completion","model":"gpt-5","choices":[{"index":0,"message":{"role":"assistant","content":"router-chat-ok"},"finish_reason":"stop"}],"usage":{"prompt_tokens":5,"completion_tokens":3,"total_tokens":8}}`))
		default:
			http.NotFound(w, r)
		}
	}))
	defer router.Close()

	for _, tc := range []struct {
		provider string
		endpoint string
		body     string
		wantText string
	}{
		{
			provider: "openai-responses",
			endpoint: "/v1/responses",
			body:     `{"model":"gpt-5","input":"say ok","stream":false}`,
			wantText: "router-responses-ok",
		},
		{
			provider: "openai",
			endpoint: "/v1/chat/completions",
			body:     `{"model":"gpt-5","messages":[{"role":"user","content":"say ok"}],"stream":false}`,
			wantText: "router-chat-ok",
		},
	} {
		t.Run(tc.provider, func(t *testing.T) {
			gotPaths, gotAuths, gotAcctHeaders = nil, nil, nil
			up, err := resolveGuardRouterUpstream(guardRouterInputs{provider: tc.provider, baseURL: router.URL}, os.Getenv)
			if err != nil {
				t.Fatalf("resolveGuardRouterUpstream: %v", err)
			}
			p := up.posture(guardUpstreamPosture{})
			srv, err := gateway.New(gateway.Config{
				EngineID:              "mock",
				Model:                 "gpt-5",
				Provider:              p.up,
				BaseURL:               p.resolvedBase,
				APIKey:                p.apiKey,
				ExtraHeaders:          p.extraHeaders,
				PinUpstreamCredential: p.pinUpstream,
			})
			if err != nil {
				t.Fatalf("gateway.New: %v", err)
			}
			gw := httptest.NewServer(srv.Handler())
			defer gw.Close()

			req, err := http.NewRequest(http.MethodPost, gw.URL+tc.endpoint, bytes.NewBufferString(tc.body))
			if err != nil {
				t.Fatal(err)
			}
			req.Header.Set("Content-Type", "application/json")
			req.Header.Set("Authorization", "Bearer sk-child-openai-credential")
			req.Header.Set(guardCodexChatGPTAccountHeader, "acct-child-subscription")
			resp, err := http.DefaultClient.Do(req)
			if err != nil {
				t.Fatalf("gateway Do: %v", err)
			}
			raw, _ := io.ReadAll(resp.Body)
			_ = resp.Body.Close()
			if resp.StatusCode != http.StatusOK {
				t.Fatalf("status = %d, body = %s", resp.StatusCode, raw)
			}
			if !strings.Contains(string(raw), tc.wantText) {
				t.Fatalf("response = %s, want %q", raw, tc.wantText)
			}
			var decoded map[string]any
			if err := json.Unmarshal(raw, &decoded); err != nil {
				t.Fatalf("invalid json response: %v", err)
			}
			if len(gotPaths) != 1 || gotPaths[0] != tc.endpoint {
				t.Fatalf("router paths = %v, want [%s]", gotPaths, tc.endpoint)
			}
			if gotAuths[0] != "Bearer router-wire-key" || strings.Contains(gotAuths[0], "sk-child") {
				t.Fatalf("router Authorization = %q, want Bearer router-wire-key", gotAuths[0])
			}
			if gotAcctHeaders[0] != "" {
				t.Fatalf("ChatGPT account header leaked to router: %q", gotAcctHeaders[0])
			}
		})
	}
}
