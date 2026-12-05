package gateway

import (
	"context"
	"crypto/tls"
	"encoding/json"
	"io"
	"net"
	"net/http"
	"net/url"
	"strings"
	"testing"
	"time"
)

var a2aPlaceholderHosts = []string{"example.com", "example.org", "example.net", "example.edu"}

func scanNoPlaceholderHost(t *testing.T, what string, raw []byte) {
	t.Helper()
	body := string(raw)
	for _, ph := range a2aPlaceholderHosts {
		if strings.Contains(body, ph) {
			t.Errorf("%s contains placeholder host %q — a served descriptor must name this process:\n%s", what, ph, body)
		}
	}
}

func TestA2AAgentCardEndpointIsLive(t *testing.T) {
	srv := newTestServer(t) // EngineID "test"

	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatalf("bind ephemeral port: %v", err)
	}
	listenAddr := ln.Addr().String()
	base := "http://" + listenAddr

	ctx, cancel := context.WithCancel(context.Background())
	served := make(chan error, 1)
	go func() { served <- srv.Serve(ctx, ln) }()
	t.Cleanup(func() {
		cancel()
		select {
		case err := <-served:
			if err != nil && err != http.ErrServerClosed {
				t.Errorf("Serve returned unexpected error on shutdown: %v", err)
			}
		case <-time.After(6 * time.Second):
			t.Error("Serve did not return within 6s of ctx cancel")
		}
	})

	client := &http.Client{Timeout: 5 * time.Second}
	waitServing(t, client, base+"/healthz")

	code, raw := a2aGetRaw(t, client, base+"/a2a/v1/agent-card")
	if code != http.StatusOK {
		t.Fatalf("GET /a2a/v1/agent-card = %d, want 200 (body %s)", code, raw)
	}
	scanNoPlaceholderHost(t, "agent card", raw)

	var card struct {
		ID       string `json:"id"`
		Name     string `json:"name"`
		Endpoint string `json:"endpoint"`
	}
	if err := json.Unmarshal(raw, &card); err != nil {
		t.Fatalf("decode agent card: %v (body %s)", err, raw)
	}

	if got := mustURLHost(t, "card endpoint", card.Endpoint); got != listenAddr {
		t.Errorf("card endpoint host = %q, want the serving listener %q (endpoint %q)", got, listenAddr, card.Endpoint)
	}

	if card.ID != "fleet-fak-test" {
		t.Errorf("card id = %q, want %q (engine id must reach the card)", card.ID, "fleet-fak-test")
	}
	if !strings.Contains(card.Name, "test") {
		t.Errorf("card name = %q, want it to name the configured engine", card.Name)
	}

	if code, body := a2aGetRaw(t, client, card.Endpoint+"/agent-card"); code != http.StatusOK {
		t.Fatalf("dialing the advertised endpoint %q/agent-card = %d, want 200 (body %s)", card.Endpoint, code, body)
	}

	taskID := a2aCreateTask(t, client, base)
	code, raw = a2aGetRaw(t, client, base+"/a2a/v1/tasks/"+taskID)
	if code != http.StatusOK {
		t.Fatalf("GET /a2a/v1/tasks/%s = %d, want 200 (body %s)", taskID, code, raw)
	}
	scanNoPlaceholderHost(t, "task record", raw)

	var task struct {
		AgentCardURL string `json:"agent_card_url"`
	}
	if err := json.Unmarshal(raw, &task); err != nil {
		t.Fatalf("decode task: %v (body %s)", err, raw)
	}
	if got := mustURLHost(t, "task agent_card_url", task.AgentCardURL); got != listenAddr {
		t.Errorf("task agent_card_url host = %q, want the serving listener %q (url %q)", got, listenAddr, task.AgentCardURL)
	}
	if code, body := a2aGetRaw(t, client, task.AgentCardURL); code != http.StatusOK {
		t.Fatalf("dialing the task's agent_card_url %q = %d, want 200 (body %s)", task.AgentCardURL, code, body)
	}
}

func TestA2ASelfBaseURLPrecedence(t *testing.T) {
	bound := func(addr string) *Server {
		s := &Server{}
		if addr != "" {
			a := addr
			s.boundAddr.Store(&a)
		}
		return s
	}
	req := func(host string, overTLS bool) *http.Request {
		r, err := http.NewRequest(http.MethodGet, "/a2a/v1/agent-card", nil)
		if err != nil {
			t.Fatalf("build request: %v", err)
		}
		r.Host = host
		if overTLS {
			r.TLS = &tls.ConnectionState{}
		}
		return r
	}

	cases := []struct {
		name  string
		srv   *Server
		r     *http.Request
		want  string
		about string
	}{
		{"request host wins", bound("127.0.0.1:9999"), req("gw.internal:8080", false), "http://gw.internal:8080",
			"the authority the caller dialed beats the bound socket"},
		{"tls implies https", bound(""), req("gw.internal:8443", true), "https://gw.internal:8443",
			"scheme comes from the connection, never a guess"},
		{"empty host falls back to listener", bound("127.0.0.1:9999"), req("", false), "http://127.0.0.1:9999",
			"an HTTP/1.0 client may omit Host; http:/// is not a descriptor"},
		{"wildcard bind becomes loopback", bound("[::]:8080"), req("", false), "http://127.0.0.1:8080",
			"a wildcard names no reachable host"},
		{"zero bind becomes loopback", bound("0.0.0.0:8080"), req("", false), "http://127.0.0.1:8080",
			"same, in IPv4 spelling"},
		{"hostile host rejected", bound("127.0.0.1:9999"), req("evil/../x", false), "http://127.0.0.1:9999",
			"a Host header is attacker-supplied; a malformed authority must not splice into the URL"},
		{"no host and no listener", bound(""), req("", false), "http://127.0.0.1",
			"loopback is true of every live process; an empty authority is true of none"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if got := tc.srv.a2aSelfBaseURL(tc.r); got != tc.want {
				t.Errorf("a2aSelfBaseURL = %q, want %q (%s)", got, tc.want, tc.about)
			}
		})
	}

	spoofed := req("gw.internal:8080", false)
	spoofed.Header.Set("X-Forwarded-Host", "attacker.invalid")
	spoofed.Header.Set("X-Forwarded-Proto", "https")
	if got := bound("").a2aSelfBaseURL(spoofed); got != "http://gw.internal:8080" {
		t.Errorf("a2aSelfBaseURL honored a forwarded header: got %q, want %q", got, "http://gw.internal:8080")
	}
}

func TestA2AIdentityFallsBackWhenUnconfigured(t *testing.T) {
	id, name := (&Server{}).a2aIdentity()
	if id != "fleet-fak" || name != "Fleet fak Agent" {
		t.Errorf("unconfigured identity = (%q, %q), want the historical (%q, %q)", id, name, "fleet-fak", "Fleet fak Agent")
	}
	withEngine := &Server{engineID: "gpu-0"}
	if id, _ := withEngine.a2aIdentity(); id != "fleet-fak-gpu-0" {
		t.Errorf("configured identity id = %q, want %q", id, "fleet-fak-gpu-0")
	}
}

func a2aGetRaw(t *testing.T, client *http.Client, target string) (int, []byte) {
	t.Helper()
	req, err := http.NewRequest(http.MethodGet, target, nil)
	if err != nil {
		t.Fatalf("build GET %s: %v", target, err)
	}
	req.Header.Set("X-Caller-ID", "peer-under-test")
	resp, err := client.Do(req)
	if err != nil {
		t.Fatalf("GET %s: %v (an unreachable advertised host fails HERE)", target, err)
	}
	defer resp.Body.Close()
	raw, err := io.ReadAll(resp.Body)
	if err != nil {
		t.Fatalf("read body of %s: %v", target, err)
	}
	return resp.StatusCode, raw
}

func a2aCreateTask(t *testing.T, client *http.Client, base string) string {
	t.Helper()
	body := `{"message_id":"msg-5642","from":"peer-under-test","to":"fleet-agent","content":{"method":"agent.ping"}}`
	req, err := http.NewRequest(http.MethodPost, base+"/a2a/v1/messages", strings.NewReader(body))
	if err != nil {
		t.Fatalf("build POST: %v", err)
	}
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("X-Caller-ID", "peer-under-test")
	resp, err := client.Do(req)
	if err != nil {
		t.Fatalf("POST /a2a/v1/messages: %v", err)
	}
	defer resp.Body.Close()
	raw, _ := io.ReadAll(resp.Body)
	if resp.StatusCode != http.StatusCreated {
		t.Fatalf("POST /a2a/v1/messages = %d, want 201 (body %s)", resp.StatusCode, raw)
	}
	var created struct {
		TaskID string `json:"task_id"`
	}
	if err := json.Unmarshal(raw, &created); err != nil || created.TaskID == "" {
		t.Fatalf("decode created task: %v (body %s)", err, raw)
	}
	return created.TaskID
}

func mustURLHost(t *testing.T, what, raw string) string {
	t.Helper()
	u, err := url.Parse(raw)
	if err != nil {
		t.Fatalf("%s %q is not a parseable URL: %v", what, raw, err)
	}
	if u.Scheme == "" || u.Host == "" {
		t.Fatalf("%s %q is not an absolute URL a peer could dial", what, raw)
	}
	return u.Host
}
