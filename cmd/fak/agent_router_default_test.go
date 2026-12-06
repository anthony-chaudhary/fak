package main

import (
	"crypto/hmac"
	"crypto/sha256"
	"encoding/base64"
	"encoding/json"
	"errors"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"strings"
	"testing"
	"time"

	"github.com/anthony-chaudhary/fak/internal/dropin"
)

// isolateAgentEndpointEnv unsets every ambient input resolveAgentEndpoint reads
// ahead of (or alongside) the stubbed probe, restoring them at cleanup. A host
// that exports a provider base URL (a WSL distro with OPENAI_BASE_URL pointed at
// its local router) otherwise resolves before the probe and a live endpoint
// answers the model-detect call, so the same commit passed on Windows and failed
// under WSL. FAK_GATEWAY_KEY would trigger a live credential challenge.
func isolateAgentEndpointEnv(t *testing.T) {
	t.Helper()
	nodeTestRedirectConfig(t) // ambient node.json must not change loopback tests
	for _, k := range []string{
		dropin.EnvVar("openai", ""),
		dropin.EnvVar("anthropic", ""),
		dropin.EnvVar("gemini", ""),
		"FAK_AGENT_ROUTER_ORIGIN",
		"FAK_GATEWAY_KEY",
	} {
		t.Setenv(k, "") // records the original value for cleanup
		_ = os.Unsetenv(k)
	}
}

// stubAgentRouterProbe installs a canned router probe for the duration of one
// test so the native-router resolution is hermetic: no test binds
// 127.0.0.1:8080, and a live dev-box mock serve on that port can never flip a
// test verdict.
func stubAgentRouterProbe(t *testing.T, model string, ok bool, hit *bool) {
	t.Helper()
	isolateAgentEndpointEnv(t)
	prev := agentRouterProbe
	agentRouterProbe = func() (string, string, bool) {
		if hit != nil {
			*hit = true
		}
		return agentRouterOrigin, model, ok
	}
	t.Cleanup(func() { agentRouterProbe = prev })
}

// stubAgentRouterProbeOrigin installs a canned router probe that reports a
// specific origin (e.g. the localhost fallback) so a test can pin that the
// resolver adopts the origin that actually answered.
func stubAgentRouterProbeOrigin(t *testing.T, origin, model string, ok bool) {
	t.Helper()
	isolateAgentEndpointEnv(t)
	prev := agentRouterProbe
	agentRouterProbe = func() (string, string, bool) {
		return origin, model, ok
	}
	t.Cleanup(func() { agentRouterProbe = prev })
}

func TestAgentEndpointResolverRouterDefaultLive(t *testing.T) {
	stubAgentRouterProbe(t, "Qwen3.8-27B-UD-Q2_K_XL", true, nil)
	fs, af := newAgentFlagSet()
	if err := fs.Parse([]string{}); err != nil {
		t.Fatalf("Parse: %v", err)
	}
	ep := agentEndpointResolver(af, false, false, false, io.Discard)
	if ep.baseURL != agentRouterOrigin+"/v1" {
		t.Fatalf("baseURL = %q, want %q", ep.baseURL, agentRouterOrigin+"/v1")
	}
	if !ep.routerProbed {
		t.Fatal("routerProbed = false, want true on the native-router path")
	}
	if *af.model != "Qwen3.8-27B-UD-Q2_K_XL" {
		t.Fatalf("model = %q, want the probed served model id", *af.model)
	}
}

// TestAgentEndpointResolverRouterDownFailsLoud pins the COMPOSED behavior: on
// trunk the native agent fails loud when no endpoint resolves, so a router-down
// bare-resolve must yield an empty base URL (no offline-mock fallback) while
// still recording that the probe ran.
func TestAgentEndpointResolverRouterDownFailsLoud(t *testing.T) {
	stubAgentRouterProbe(t, "", false, nil)
	fs, af := newAgentFlagSet()
	if err := fs.Parse([]string{}); err != nil {
		t.Fatalf("Parse: %v", err)
	}
	ep := agentEndpointResolver(af, false, false, false, io.Discard)
	if ep.baseURL != "" {
		t.Fatalf("baseURL = %q, want empty (the fail-loud case when the router is not live)", ep.baseURL)
	}
	if !ep.routerProbed {
		t.Fatal("routerProbed = false, want true (the probe ran and failed)")
	}
	if *af.model != "gemini-3.8-flash" {
		t.Fatalf("model = %q, want the unchanged default", *af.model)
	}
}

func TestAgentEndpointResolverMockIdNotAdopted(t *testing.T) {
	stubAgentRouterProbe(t, "mock", true, nil)
	fs, af := newAgentFlagSet()
	if err := fs.Parse([]string{}); err != nil {
		t.Fatalf("Parse: %v", err)
	}
	ep := agentEndpointResolver(af, false, false, false, io.Discard)
	if ep.baseURL != agentRouterOrigin+"/v1" {
		t.Fatalf("baseURL = %q, want %q", ep.baseURL, agentRouterOrigin+"/v1")
	}
	if *af.model != "gemini-3.8-flash" {
		t.Fatalf("model = %q, want the default (a mock id must never be adopted)", *af.model)
	}
}

func TestAgentEndpointResolverExplicitBaseURLWinsNoProbe(t *testing.T) {
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/healthz" {
			w.Header().Set("Content-Type", "application/json")
			_ = json.NewEncoder(w).Encode(map[string]any{"ok": true, "model": "served-explicit"})
			return
		}
		http.NotFound(w, r)
	}))
	defer ts.Close()
	hit := false
	stubAgentRouterProbe(t, "should-not-matter", true, &hit)
	fs, af := newAgentFlagSet()
	if err := fs.Parse([]string{"--base-url", ts.URL + "/v1"}); err != nil {
		t.Fatalf("Parse: %v", err)
	}
	ep := agentEndpointResolver(af, true, false, false, io.Discard)
	if hit {
		t.Fatal("the router probe ran despite an explicit --base-url")
	}
	if ep.baseURL != ts.URL+"/v1" {
		t.Fatalf("baseURL = %q, want %q", ep.baseURL, ts.URL+"/v1")
	}
	if *af.model != "served-explicit" {
		t.Fatalf("model = %q, want the served id auto-detected from the explicit endpoint", *af.model)
	}
}

func TestAgentFlagSetDoesNotExposeRetiredOfflineMode(t *testing.T) {
	fs, af := newAgentFlagSet()
	if fs.Lookup("offline") != nil {
		t.Fatal("retired --offline flag is still public")
	}
	if got := strings.TrimSpace(*af.task); got != "" {
		t.Fatalf("agent default task = %q, want no scripted scenario", got)
	}
	if err := fs.Parse([]string{"--task", "--offline"}); err != nil {
		t.Fatalf("task whose literal value is --offline must remain valid: %v", err)
	}
	if got := *af.task; got != "--offline" {
		t.Fatalf("task = %q, want literal --offline", got)
	}
}

func TestAgentOneShotRequiresOnlyUnrecoverableTask(t *testing.T) {
	if err := validateAgentOneShotTask(true, ""); err != nil {
		t.Fatalf("interactive agent unexpectedly requires a task: %v", err)
	}
	if err := validateAgentOneShotTask(false, "recovered checkpoint task"); err != nil {
		t.Fatalf("recovered one-shot task unexpectedly rejected: %v", err)
	}
	if err := validateAgentOneShotTask(false, ""); !errors.Is(err, errAgentTaskRequired) {
		t.Fatalf("missing one-shot task error = %v, want errAgentTaskRequired", err)
	}
}

func TestAgentEndpointResolverEnvVarWins(t *testing.T) {
	hit := false
	stubAgentRouterProbe(t, "anything", true, &hit)
	t.Setenv("OPENAI_BASE_URL", "http://127.0.0.1:65530/v1")
	fs, af := newAgentFlagSet()
	if err := fs.Parse([]string{}); err != nil {
		t.Fatalf("Parse: %v", err)
	}
	ep := agentEndpointResolver(af, false, false, false, io.Discard)
	if hit {
		t.Fatal("the router probe ran despite the provider env var")
	}
	if ep.baseURL != "http://127.0.0.1:65530/v1" {
		t.Fatalf("baseURL = %q, want http://127.0.0.1:65530/v1", ep.baseURL)
	}
	if *af.model != "gemini-3.8-flash" {
		t.Fatalf("model = %q, want the unchanged default (a closed port detects nothing)", *af.model)
	}
}

func TestAgentEndpointResolverModelExplicitNotOverridden(t *testing.T) {
	stubAgentRouterProbe(t, "Qwen3.8-27B-UD-Q2_K_XL", true, nil)
	fs, af := newAgentFlagSet()
	if err := fs.Parse([]string{"--model", "my-model"}); err != nil {
		t.Fatalf("Parse: %v", err)
	}
	ep := agentEndpointResolver(af, false, false, true, io.Discard)
	if ep.baseURL != agentRouterOrigin+"/v1" {
		t.Fatalf("baseURL = %q, want %q", ep.baseURL, agentRouterOrigin+"/v1")
	}
	if *af.model != "my-model" {
		t.Fatalf("model = %q, want the explicit flag preserved", *af.model)
	}
}

// TestAgentNativeRouterFallbackBareRun pins the COMPOSED bare-run behavior: a
// bare `fak agent` on trunk fails loud when no endpoint resolves, and when the
// native-router probe ran and the router was not live the guidance must name
// the probed router rather than claim no base URL was given. The fail-loud path
// calls os.Exit(2), which cannot be captured in-process and whose subprocess
// form hangs under this box's Defender (the pre-existing TestAgentNoEndpoint-
// FailsLoud hangs identically), so this exercises the two pure pieces the exit
// path composes: the resolver's router-down verdict, then the guidance text.
func TestAgentNativeRouterFallbackBareRun(t *testing.T) {
	stubAgentRouterProbe(t, "", false, nil)
	fs, af := newAgentFlagSet()
	if err := fs.Parse([]string{}); err != nil {
		t.Fatalf("Parse: %v", err)
	}
	ep := agentEndpointResolver(af, false, false, false, io.Discard)
	if ep.baseURL != "" {
		t.Fatalf("baseURL = %q, want empty (the fail-loud case when the router is not live)", ep.baseURL)
	}
	if !ep.routerProbed {
		t.Fatal("routerProbed = false, want true (the probe ran and failed)")
	}

	var stderr strings.Builder
	agentNoEndpointGuidance(&stderr, ep.routerProbed)
	out := stderr.String()
	if !strings.Contains(out, "not responding") || !strings.Contains(out, agentRouterOrigin) {
		t.Fatalf("fail-loud guidance did not name the probed router (%s):\n%s", agentRouterOrigin, out)
	}
	if !strings.Contains(out, "fak up") || strings.Contains(out, "agentdemo") || strings.Contains(out, "--offline") {
		t.Fatalf("fail-loud guidance did not point to a real runtime, or retained retired demo guidance:\n%s", out)
	}
}

// TestAgentEndpointResolverUsesProbedOrigin pins the loopback family fix: when
// the probe answers via a fallback origin (e.g. localhost for a host where the
// 127.0.0.1 literal is refused), the resolver must build the effective baseURL
// from THAT origin, not the hardcoded literal, or the later inference calls
// would fail on the same family the probe just fell back from.
func TestAgentEndpointResolverUsesProbedOrigin(t *testing.T) {
	const fallbackOrigin = "http://localhost:8080"
	stubAgentRouterProbeOrigin(t, fallbackOrigin, "qwen38:27b-q4", true)
	fs, af := newAgentFlagSet()
	if err := fs.Parse([]string{}); err != nil {
		t.Fatalf("Parse: %v", err)
	}
	ep := agentEndpointResolver(af, false, false, false, io.Discard)
	if ep.baseURL != fallbackOrigin+"/v1" {
		t.Fatalf("baseURL = %q, want %q (the origin that actually answered)", ep.baseURL, fallbackOrigin+"/v1")
	}
	if !ep.routerProbed {
		t.Fatal("routerProbed = false, want true")
	}
	if *af.model != "qwen38:27b-q4" {
		t.Fatalf("model = %q, want the probed served model id", *af.model)
	}
}

// A paired gateway is the bare agent's default endpoint, and its saved key is
// released only after that endpoint answers a fresh keyed health challenge.
func TestAgentEndpointResolverUsesPairedNode(t *testing.T) {
	isolateAgentEndpointEnv(t)
	const key = "paired-gateway-key"
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/healthz" {
			http.NotFound(w, r)
			return
		}
		if challenge := r.Header.Get(routerAuthChallengeHeader); challenge != "" {
			nonce, err := base64.StdEncoding.DecodeString(challenge)
			if err != nil || len(nonce) != 32 { //boundarylint:ignore CHANGE_DETECTOR_TEST router auth challenge nonce is a fixed 32-byte protocol width
				http.Error(w, "invalid challenge", http.StatusBadRequest)
				return
			}
			mac := hmac.New(sha256.New, []byte(key))
			_, _ = mac.Write([]byte(routerAuthProofDomain))
			_, _ = mac.Write(nonce)
			w.Header().Set(routerAuthProofHeader, base64.StdEncoding.EncodeToString(mac.Sum(nil)))
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, `{"ok":true,"model":"served-paired"}`)
	}))
	defer srv.Close()
	if err := nodeWriteCfg(nodeCfg{URL: srv.URL, Key: key}); err != nil {
		t.Fatalf("nodeWriteCfg: %v", err)
	}
	if got := routerOrigin(); got != srv.URL {
		t.Fatalf("routerOrigin = %q, want paired node %q", got, srv.URL)
	}

	fs, af := newAgentFlagSet()
	if err := fs.Parse(nil); err != nil {
		t.Fatalf("Parse: %v", err)
	}
	ep := agentEndpointResolver(af, false, false, false, io.Discard)
	if ep.baseURL != srv.URL+"/v1" || ep.routerKey != key || *af.model != "served-paired" {
		t.Fatalf("paired baseURL = %q, key verified = %t, model = %q; want %s/v1, true, served-paired", ep.baseURL, ep.routerKey == key, *af.model, srv.URL)
	}
	if got := agentRouterProbeTimeout("http://192.0.2.9:8080"); got != 2*time.Second {
		t.Fatalf("remote probe timeout = %s, want 2s", got)
	}
	if got := agentRouterProbeTimeout(agentRouterOrigin); got != 150*time.Millisecond {
		t.Fatalf("loopback probe timeout = %s, want 150ms", got)
	}

	// A bad saved key must not fall through to a workspace key, even if that
	// workspace happens to name the same endpoint.
	writeRouterConfig(t, srv.URL+"/v1", "unproved-workspace-key")
	if err := nodeWriteCfg(nodeCfg{URL: srv.URL, Key: "wrong-paired-key"}); err != nil {
		t.Fatalf("nodeWriteCfg wrong key: %v", err)
	}
	if got := resolveRouterAPIKey("", false, true, srv.URL+"/v1"); got != "" {
		t.Fatal("unproved paired key fell through to a workspace credential")
	}
	if err := nodeWriteCfg(nodeCfg{URL: srv.URL}); err != nil {
		t.Fatalf("nodeWriteCfg missing key: %v", err)
	}
	if got := resolveRouterAPIKey("", false, true, srv.URL+"/v1"); got != "" {
		t.Fatal("missing paired key fell through to a workspace credential")
	}
	if _, paired := pairedNodeRouterAPIKey(srv.URL + "-other"); paired {
		t.Fatal("a different origin matched the saved paired node")
	}
}

// The live fak router's /healthz names no model and its /v1/models requires a
// bearer, so the keyless probe discovers nothing. Once the saved key is proven,
// the agent must list models WITH that key and adopt the first served id;
// otherwise it keeps the hard-coded default, which no router rung serves.
func TestAgentEndpointResolverDiscoversModelWithProvenKey(t *testing.T) {
	isolateAgentEndpointEnv(t)
	const key = "paired-gateway-key"
	var keylessModelsHits int
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/healthz":
			if challenge := r.Header.Get(routerAuthChallengeHeader); challenge != "" {
				nonce, err := base64.StdEncoding.DecodeString(challenge)
				if err != nil || len(nonce) != 32 { //boundarylint:ignore CHANGE_DETECTOR_TEST router auth challenge nonce is a fixed 32-byte protocol width
					http.Error(w, "invalid challenge", http.StatusBadRequest)
					return
				}
				mac := hmac.New(sha256.New, []byte(key))
				_, _ = mac.Write([]byte(routerAuthProofDomain))
				_, _ = mac.Write(nonce)
				w.Header().Set(routerAuthProofHeader, base64.StdEncoding.EncodeToString(mac.Sum(nil)))
			}
			w.Header().Set("Content-Type", "application/json")
			_, _ = io.WriteString(w, `{"ready":true,"route_id":"local-engine"}`)
		case "/v1/models":
			if r.Header.Get("Authorization") != "Bearer "+key {
				keylessModelsHits++
				http.Error(w, "invalid gateway key", http.StatusUnauthorized)
				return
			}
			w.Header().Set("Content-Type", "application/json")
			_, _ = io.WriteString(w, `{"object":"list","data":[{"id":"qwen/qwen3.8-27b"},{"id":"other/not-served"}]}`)
		default:
			http.NotFound(w, r)
		}
	}))
	defer srv.Close()
	if err := nodeWriteCfg(nodeCfg{URL: srv.URL, Key: key}); err != nil {
		t.Fatalf("nodeWriteCfg: %v", err)
	}

	fs, af := newAgentFlagSet()
	if err := fs.Parse(nil); err != nil {
		t.Fatalf("Parse: %v", err)
	}
	ep := agentEndpointResolver(af, false, false, false, io.Discard)
	if ep.baseURL != srv.URL+"/v1" || ep.routerKey != key {
		t.Fatalf("baseURL = %q, key verified = %t; want %s/v1, true", ep.baseURL, ep.routerKey == key, srv.URL)
	}
	if *af.model != "qwen/qwen3.8-27b" {
		t.Fatalf("model = %q, want the first id the router serves to the proven key", *af.model)
	}
	if keylessModelsHits == 0 {
		t.Fatal("fixture never saw the keyless probe; the test no longer reproduces the live router")
	}

	// An explicit --model is never overridden by authenticated discovery.
	fs, af = newAgentFlagSet()
	if err := fs.Parse([]string{"--model", "my-model"}); err != nil {
		t.Fatalf("Parse: %v", err)
	}
	_ = agentEndpointResolver(af, false, false, true, io.Discard)
	if *af.model != "my-model" {
		t.Fatalf("model = %q, want the explicit flag preserved", *af.model)
	}
}

func TestRouterModelsWithKeyRefusesRedirect(t *testing.T) {
	var leaked bool
	sink := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("Authorization") != "" {
			leaked = true
		}
		_, _ = io.WriteString(w, `{"data":[{"id":"sink-model"}]}`)
	}))
	defer sink.Close()
	redirecting := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		http.Redirect(w, r, sink.URL+"/v1/models", http.StatusTemporaryRedirect)
	}))
	defer redirecting.Close()
	if got := routerModelWithKey(redirecting.URL+"/v1", "secret"); got != "" {
		t.Fatalf("routerModelWithKey followed a redirect and returned %q", got)
	}
	if leaked {
		t.Fatal("the router key was forwarded through a redirect")
	}
	if got := routerModelWithKey(redirecting.URL+"/v1", ""); got != "" {
		t.Fatalf("routerModelWithKey with no key = %q, want empty (no keyless retry)", got)
	}
}

func TestAgentPairedNodePrecedenceAndDown(t *testing.T) {
	isolateAgentEndpointEnv(t)
	const paired = "http://127.0.0.1:0"
	if err := nodeWriteCfg(nodeCfg{URL: paired, Key: "paired-key"}); err != nil {
		t.Fatalf("nodeWriteCfg: %v", err)
	}
	if got := routerOrigin(); got != paired {
		t.Fatalf("paired router origin = %q, want %q", got, paired)
	}
	if origin, _, ok := probeLocalRouterOrigin(); ok {
		t.Fatalf("down paired node silently fell back to %q", origin)
	}
	var guidance strings.Builder
	agentNoEndpointGuidance(&guidance, true)
	if !strings.Contains(guidance.String(), paired) || strings.Contains(guidance.String(), agentRouterOrigin) {
		t.Fatalf("down-node guidance named the wrong router: %s", guidance.String())
	}
	t.Setenv("FAK_AGENT_ROUTER_ORIGIN", "http://127.0.0.1:2")
	if got := routerOrigin(); got != "http://127.0.0.1:2" {
		t.Fatalf("explicit router origin = %q, want env override", got)
	}
	t.Setenv("OPENAI_BASE_URL", "http://127.0.0.1:0/v1")
	fs, af := newAgentFlagSet()
	if err := fs.Parse(nil); err != nil {
		t.Fatalf("Parse: %v", err)
	}
	if ep := agentEndpointResolver(af, false, false, false, io.Discard); ep.baseURL != "http://127.0.0.1:0/v1" || ep.routerProbed {
		t.Fatalf("provider base URL did not override paired node and router env: baseURL=%q routerProbed=%t", ep.baseURL, ep.routerProbed)
	}
}

// A saved IPv4 loopback node may answer only on IPv6. The actual localhost
// fallback must receive the paired key after proving possession, while an
// unrelated origin must never inherit that pairing.
func TestAgentPairedNodeKeyOnLoopbackFamilyFallback(t *testing.T) {
	isolateAgentEndpointEnv(t)
	ln, err := net.Listen("tcp6", "[::1]:0")
	if err != nil {
		t.Skipf("IPv6 loopback is unavailable: %v", err)
	}
	const key = "family-fallback-key"
	srv := httptest.NewUnstartedServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/healthz" {
			http.NotFound(w, r)
			return
		}
		if challenge := r.Header.Get(routerAuthChallengeHeader); challenge != "" {
			nonce, err := base64.StdEncoding.DecodeString(challenge)
			if err != nil || len(nonce) != 32 { //boundarylint:ignore CHANGE_DETECTOR_TEST router auth challenge nonce is a fixed 32-byte protocol width
				http.Error(w, "invalid challenge", http.StatusBadRequest)
				return
			}
			mac := hmac.New(sha256.New, []byte(key))
			_, _ = mac.Write([]byte(routerAuthProofDomain))
			_, _ = mac.Write(nonce)
			w.Header().Set(routerAuthProofHeader, base64.StdEncoding.EncodeToString(mac.Sum(nil)))
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, `{"ok":true,"model":"ipv6-model"}`)
	}))
	srv.Listener = ln
	srv.Start()
	defer srv.Close()
	_, port, err := net.SplitHostPort(ln.Addr().String())
	if err != nil {
		t.Fatalf("listener address: %v", err)
	}
	pairedOrigin := "http://127.0.0.1:" + port
	fallbackOrigin := "http://localhost:" + port
	if _, ok := probeGatewayOnce(agentRouterProbeClient(fallbackOrigin), fallbackOrigin); !ok {
		t.Skip("localhost does not resolve to the available IPv6 loopback listener")
	}
	if err := nodeWriteCfg(nodeCfg{URL: pairedOrigin, Key: key}); err != nil {
		t.Fatalf("nodeWriteCfg: %v", err)
	}
	if origin, model, ok := probeLocalRouterOrigin(); !ok || origin != fallbackOrigin || model != "ipv6-model" {
		t.Fatalf("fallback probe = (%q, %q, %t), want (%q, ipv6-model, true)", origin, model, ok, fallbackOrigin)
	}
	if got, paired := pairedNodeRouterAPIKey(fallbackOrigin); !paired || got != key {
		t.Fatalf("fallback credential = (paired=%t, verified=%t), want (true, true)", paired, got == key)
	}
	if _, paired := pairedNodeRouterAPIKey("http://example.invalid:" + port); paired {
		t.Fatal("an unrelated host inherited the loopback pairing")
	}

	// If a different server later answers the selected IPv4 origin, that
	// server must not borrow the still-running IPv6 gateway's valid proof.
	wrong, err := net.Listen("tcp4", "127.0.0.1:"+port)
	if err != nil {
		t.Logf("cannot bind the paired IPv4 address beside IPv6: %v", err)
		return
	}
	wrongServer := httptest.NewUnstartedServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/healthz" {
			http.NotFound(w, r)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, `{"ok":true,"model":"wrong-model"}`)
	}))
	wrongServer.Listener = wrong
	wrongServer.Start()
	defer wrongServer.Close()
	if origin, model, ok := probeLocalRouterOrigin(); !ok || origin != pairedOrigin || model != "wrong-model" {
		t.Fatalf("selected origin = (%q, %q, %t), want unproved IPv4 server", origin, model, ok)
	}
	if got, paired := pairedNodeRouterAPIKey(pairedOrigin); !paired || got != "" {
		t.Fatalf("unproved selected origin borrowed another loopback gateway's key: paired=%t released=%t", paired, got != "")
	}
}

// A redirecting selected origin must not borrow another gateway's health proof
// and then receive the paired bearer on its own inference path.
func TestAgentPairedNodeRejectsRedirectedProof(t *testing.T) {
	isolateAgentEndpointEnv(t)
	const key = "real-gateway-key"
	real := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/healthz" {
			http.NotFound(w, r)
			return
		}
		if challenge := r.Header.Get(routerAuthChallengeHeader); challenge != "" {
			nonce, err := base64.StdEncoding.DecodeString(challenge)
			if err != nil || len(nonce) != 32 { //boundarylint:ignore CHANGE_DETECTOR_TEST router auth challenge nonce is a fixed 32-byte protocol width
				http.Error(w, "invalid challenge", http.StatusBadRequest)
				return
			}
			mac := hmac.New(sha256.New, []byte(key))
			_, _ = mac.Write([]byte(routerAuthProofDomain))
			_, _ = mac.Write(nonce)
			w.Header().Set(routerAuthProofHeader, base64.StdEncoding.EncodeToString(mac.Sum(nil)))
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, `{"ok":true,"model":"real-model"}`)
	}))
	defer real.Close()
	redirecting := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		http.Redirect(w, r, real.URL+r.URL.Path, http.StatusTemporaryRedirect)
	}))
	defer redirecting.Close()
	if err := nodeWriteCfg(nodeCfg{URL: redirecting.URL, Key: key}); err != nil {
		t.Fatalf("nodeWriteCfg: %v", err)
	}
	if got, paired := pairedNodeRouterAPIKey(redirecting.URL); !paired || got != "" {
		t.Fatalf("redirected origin released paired key: paired=%t keyReleased=%t", paired, got != "")
	}
	if origin, _, ok := probeLocalRouterOrigin(); ok {
		t.Fatalf("redirected origin was accepted as live: %q", origin)
	}
}

// TestAgentEndpointResolverExplicitEmptyBaseURLNeverFallsThrough pins the
// explicit-but-empty --base-url refusal: presence, not value, marks the flag
// explicit, so `--provider openai --base-url ""` must not fall through to the
// OPENAI_BASE_URL env var or the hosted provider default, and must not probe.
func TestAgentEndpointResolverExplicitEmptyBaseURLNeverFallsThrough(t *testing.T) {
	t.Run("env_set_is_not_dialed", func(t *testing.T) {
		hit := false
		stubAgentRouterProbe(t, "should-not-matter", true, &hit)
		t.Setenv(dropin.EnvVar("openai", ""), "http://127.0.0.1:1/v1")
		fs, af := newAgentFlagSet()
		if err := fs.Parse([]string{"--provider", "openai", "--base-url", ""}); err != nil {
			t.Fatalf("Parse: %v", err)
		}
		var stderr strings.Builder
		ep := agentEndpointResolver(af, true, true, false, &stderr)
		if ep.baseURL != "" {
			t.Fatalf("explicit empty --base-url resolved to %q, want no endpoint", ep.baseURL)
		}
		if hit {
			t.Fatal("the router probe ran despite an explicit empty --base-url")
		}
		if !strings.Contains(stderr.String(), "missing_explicit_base_url") {
			t.Fatalf("refusal lacks the typed reason; stderr=%q", stderr.String())
		}
	})
	t.Run("no_env_no_hosted_default", func(t *testing.T) {
		hit := false
		stubAgentRouterProbe(t, "should-not-matter", true, &hit)
		fs, af := newAgentFlagSet()
		if err := fs.Parse([]string{"--provider", "openai", "--base-url", ""}); err != nil {
			t.Fatalf("Parse: %v", err)
		}
		ep := agentEndpointResolver(af, true, true, false, io.Discard)
		if ep.baseURL != "" || strings.Contains(ep.baseURL, "api.openai.com") {
			t.Fatalf("explicit empty --base-url resolved to hosted default %q", ep.baseURL)
		}
		if hit {
			t.Fatal("the router probe ran despite an explicit empty --base-url")
		}
	})
}

// TestAgentEndpointResolverLogsEnvSourceWhenEnvWins pins that a base URL taken
// from the provider env var names its source on stderr.
func TestAgentEndpointResolverLogsEnvSourceWhenEnvWins(t *testing.T) {
	stubAgentRouterProbe(t, "should-not-matter", true, nil)
	t.Setenv(dropin.EnvVar("openai", ""), "http://127.0.0.1:1/v1")
	fs, af := newAgentFlagSet()
	if err := fs.Parse([]string{"--provider", "openai"}); err != nil {
		t.Fatalf("Parse: %v", err)
	}
	var stderr strings.Builder
	ep := agentEndpointResolver(af, false, true, false, &stderr)
	if ep.baseURL != "http://127.0.0.1:1/v1" {
		t.Fatalf("baseURL = %q, want the env value", ep.baseURL)
	}
	if !strings.Contains(stderr.String(), dropin.EnvVar("openai", "")) {
		t.Fatalf("env-sourced base URL not attributed on stderr; stderr=%q", stderr.String())
	}
}

// TestAgentEmptyBaseURLHelper is the subprocess body for
// TestAgentExplicitEmptyBaseURLExitsTyped; it runs only under that test's env.
func TestAgentEmptyBaseURLHelper(t *testing.T) {
	if os.Getenv("FAK_TEST_AGENT_EMPTY_BASE") != "1" {
		if got := explicitEmptyBaseURLRefusal(true, ""); got != "missing_explicit_base_url" {
			t.Fatalf("explicitEmptyBaseURLRefusal(true, \"\") = %q, want missing_explicit_base_url", got)
		}
		if got := explicitEmptyBaseURLRefusal(false, ""); got != "" {
			t.Fatalf("explicitEmptyBaseURLRefusal(false, \"\") = %q, want empty", got)
		}
		return
	}
	cmdAgent([]string{"--task", "say hello", "--provider", "openai", "--base-url", ""})
}

// TestAgentExplicitEmptyBaseURLExitsTyped runs `fak agent --provider openai
// --base-url ""` in a child with a refused-port env base URL: the run must exit
// non-zero with the typed reason and never dial the env or a hosted host.
func TestAgentExplicitEmptyBaseURLExitsTyped(t *testing.T) {
	isolateAgentEndpointEnv(t)
	t.Setenv(dropin.EnvVar("openai", ""), "http://127.0.0.1:1/v1")
	cmd := exec.Command(os.Args[0], "-test.run=^TestAgentEmptyBaseURLHelper$")
	cmd.Env = append(os.Environ(), "FAK_TEST_AGENT_EMPTY_BASE=1")
	out, err := cmd.CombinedOutput()
	var exitErr *exec.ExitError
	if !errors.As(err, &exitErr) || exitErr.ExitCode() != 2 {
		t.Fatalf("explicit empty --base-url exit = %v, want code 2:\n%s", err, out)
	}
	if !strings.Contains(string(out), "missing_explicit_base_url") {
		t.Fatalf("missing typed refusal reason:\n%s", out)
	}
	if strings.Contains(string(out), "127.0.0.1:1") {
		t.Fatalf("explicit empty --base-url dialed the env base URL:\n%s", out)
	}
}
