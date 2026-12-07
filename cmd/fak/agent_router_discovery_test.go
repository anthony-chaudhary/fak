package main

import (
	"crypto/hmac"
	"crypto/sha256"
	"encoding/base64"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// proofRouter is a keyed stand-in for the supervised router: it answers the
// HMAC possession challenge and gates /v1/models behind the bearer.
func proofRouter(t *testing.T, key string, modelsBody string) (*httptest.Server, *[]string) {
	t.Helper()
	var auths []string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if challenge := r.Header.Get(routerAuthChallengeHeader); challenge != "" {
			nonce, err := base64.StdEncoding.DecodeString(challenge)
			if err != nil {
				http.Error(w, "bad challenge", http.StatusBadRequest)
				return
			}
			mac := hmac.New(sha256.New, []byte(key))
			_, _ = mac.Write([]byte(routerAuthProofDomain))
			_, _ = mac.Write(nonce)
			w.Header().Set(routerAuthProofHeader, base64.StdEncoding.EncodeToString(mac.Sum(nil)))
			_, _ = w.Write([]byte(`{"ok":true}`))
			return
		}
		if r.URL.Path == "/v1/models" {
			auths = append(auths, r.Header.Get("Authorization"))
			if r.Header.Get("Authorization") != "Bearer "+key {
				http.Error(w, `{"error":"missing_bearer"}`, http.StatusUnauthorized)
				return
			}
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(modelsBody))
			return
		}
		http.NotFound(w, r)
	}))
	t.Cleanup(srv.Close)
	return srv, &auths
}

func isolateGatewayKeyHome(t *testing.T, fileKey string) {
	t.Helper()
	isolateAgentEndpointEnv(t)
	home := t.TempDir()
	t.Setenv("HOME", home)
	t.Setenv("USERPROFILE", home)
	t.Setenv("FAK_ROUTER_GATEWAY_KEY", "")
	_ = os.Unsetenv("FAK_ROUTER_GATEWAY_KEY")
	if fileKey != "" {
		p := filepath.Join(home, ".fak", "router", "gateway.key")
		if err := os.MkdirAll(filepath.Dir(p), 0o700); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(p, []byte(fileKey+"\n"), 0o600); err != nil {
			t.Fatal(err)
		}
	}
}

// fak-test:runtime fast est=1s lane=default
func TestResolveAgentCredentialDiscoversGatewayKeyFile(t *testing.T) {
	const key = "file-gateway-key-for-test"
	isolateGatewayKeyHome(t, key)
	srv, _ := proofRouter(t, key, `{"data":[]}`)

	if got := resolveAgentCredential("GEMINI_API_KEY", false, srv.URL+"/v1"); got != key {
		t.Fatal("gateway.key file was not discovered for an explicit --base-url without --api-key-env")
	}
}

// fak-test:runtime fast est=1s lane=default
func TestResolveAgentCredentialExplicitKeyEnvWins(t *testing.T) {
	const key = "file-gateway-key-for-test"
	isolateGatewayKeyHome(t, key)
	srv, _ := proofRouter(t, key, `{"data":[]}`)
	t.Setenv("MY_ROUTER_KEY", "explicit-env-key")

	if got := resolveAgentCredential("MY_ROUTER_KEY", true, srv.URL+"/v1"); got != "explicit-env-key" {
		t.Fatalf("explicit --api-key-env must win over discovery, got a different credential")
	}
}

// A key the endpoint cannot prove it holds is never released: a stray local
// server must not harvest the gateway key.
// fak-test:runtime fast est=1s lane=default
func TestResolveAgentCredentialRefusesUnprovenEndpoint(t *testing.T) {
	isolateGatewayKeyHome(t, "file-gateway-key-for-test")
	stray := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		http.NotFound(w, r)
	}))
	defer stray.Close()
	t.Setenv("GEMINI_API_KEY", "")

	if got := resolveAgentCredential("GEMINI_API_KEY", false, stray.URL+"/v1"); got != "" {
		t.Fatal("gateway key released to an endpoint that did not prove possession")
	}
}

// fak-test:runtime fast est=1s lane=default
func TestAdvertisedModelWindow(t *testing.T) {
	const key = "k"
	body := `{"data":[` +
		`{"id":"aegis/inkling2-mini","context_length":131072,"max_context_length":131072},` +
		`{"id":"win-only","context_window":4096},` +
		`{"id":"no-window"}]}`
	srv, auths := proofRouter(t, key, body)
	base := srv.URL + "/v1"

	if got := advertisedModelWindow(base, key, "aegis/inkling2-mini"); got != 131072 {
		t.Fatalf("window = %d, want 131072", got)
	}
	if got := advertisedModelWindow(base, key, "win-only"); got != 4096 {
		t.Fatalf("context_window fallback = %d, want 4096", got)
	}
	if got := advertisedModelWindow(base, key, "no-window"); got != 0 {
		t.Fatalf("no advertised window = %d, want 0", got)
	}
	if got := advertisedModelWindow(base, key, "absent"); got != 0 {
		t.Fatalf("absent model = %d, want 0", got)
	}
	if got := advertisedModelWindow(base, "", "aegis/inkling2-mini"); got != 0 {
		t.Fatalf("keyless request to a keyed router = %d, want 0 (401)", got)
	}
	if len(*auths) == 0 || !strings.HasPrefix((*auths)[0], "Bearer ") {
		t.Fatal("expected the keyed lookup to present a bearer")
	}
}
