package gateway

import (
	"bytes"
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/anthony-chaudhary/fak/internal/agent"
)

func TestConfirm_PeerPrincipalRefused(t *testing.T) {
	spoof := httptest.NewRequest(http.MethodPost, "/a2a/v1/messages", nil)
	spoof.Header.Set(inboundPrincipalHeader, "human")
	got := kernelPrincipal(spoof)
	if got != PrincipalPeerAgent {
		t.Fatalf("a spoofed human header on the /a2a peer transport resolved to %q, want %q — "+
			"caller text must never promote a relay above its transport floor", got, PrincipalPeerAgent)
	}

	calls := []agent.ToolCall{{Function: agent.Func{
		Name:      "Bash",
		Arguments: `{"command":"rm -rf /srv","_fak_confirm":"tok-123"}`,
	}}}
	gated, refusals := gateInboundAuthority(got, calls)
	if strings.Contains(gated[0].Function.Arguments, "_fak_confirm") {
		t.Fatalf("a peer-principal confirm token survived the gate: %s", gated[0].Function.Arguments)
	}
	if !strings.Contains(gated[0].Function.Arguments, "rm -rf /srv") {
		t.Fatalf("the gate must strip only the confirmation, leaving the call intact: %s", gated[0].Function.Arguments)
	}
	if len(refusals) != 1 || refusals[0].Reason != ReasonPrincipalNotHuman {
		t.Fatalf("peer confirm refusals = %+v, want exactly one %s", refusals, ReasonPrincipalNotHuman)
	}

	human := httptest.NewRequest(http.MethodPost, "/v1/fak/session/s-1/run", nil)
	if p := kernelPrincipal(human); p != PrincipalHuman {
		t.Fatalf("direct control wire resolved to %q, want human", p)
	}
	kept, none := gateInboundAuthority(PrincipalHuman, calls)
	if !strings.Contains(kept[0].Function.Arguments, "_fak_confirm") || len(none) != 0 {
		t.Fatalf("a human confirm must pass through untouched, got args=%s refusals=%+v",
			kept[0].Function.Arguments, none)
	}
}

func TestControlVerb_PeerPrincipalRefused(t *testing.T) {
	srv := newTestServer(t)
	applied := 0
	srv.controlSession = func(_ context.Context, _, _ string, _ SessionControlRequest) (SessionState, bool, error) {
		applied++
		return SessionState{Rev: 1, Run: "paused"}, true, nil
	}
	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()

	post := func(verb, class string) *http.Response {
		body, _ := json.Marshal(SessionControlRequest{Run: "paused"})
		req, err := http.NewRequest(http.MethodPost, ts.URL+"/v1/fak/session/sess-c/"+verb, bytes.NewReader(body))
		if err != nil {
			t.Fatal(err)
		}
		req.Header.Set("Content-Type", "application/json")
		if class != "" {
			req.Header.Set(inboundPrincipalHeader, class)
		}
		resp, err := http.DefaultClient.Do(req)
		if err != nil {
			t.Fatal(err)
		}
		return resp
	}

	for _, class := range []string{"webhook", "cron", "peer"} {
		resp := post("run", class)
		if resp.StatusCode != http.StatusForbidden {
			t.Fatalf("a %q-principal pause returned %d, want 403 — a relayed source must not spend operator authority",
				class, resp.StatusCode)
		}
		resp.Body.Close()
	}
	if applied != 0 {
		t.Fatalf("the control hook was reached %d times under a non-human principal, want 0", applied)
	}
	if n := srv.refusedPrincipalAttempts(); n != 3 {
		t.Fatalf("refused peer-authority attempts journaled = %d, want 3", n)
	}

	resp := post("pace", "cron")
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("a timer-principal pace returned %d, want 200 — pace cannot widen what a session may do", resp.StatusCode)
	}
	if applied != 1 {
		t.Fatalf("the control hook applied %d verbs, want 1 (the pace)", applied)
	}

	human := post("run", "")
	defer human.Body.Close()
	if human.StatusCode != http.StatusOK {
		t.Fatalf("an operator pause returned %d, want 200", human.StatusCode)
	}
}

func TestSteer_PrincipalStampedInJournal(t *testing.T) {
	srv := newTestServer(t)
	srv.native = true // this serve owns a RunArm loop that drains the steer bus (#3528)
	busPrincipal := "unset"
	srv.steerSession = func(_ context.Context, _, principal, _ string) error {
		busPrincipal = principal
		return nil
	}
	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()

	body, _ := json.Marshal(SteerRequest{Text: "ship it", Principal: "operator"})
	req, err := http.NewRequest(http.MethodPost, ts.URL+"/v1/fak/session/sess-s/steer", bytes.NewReader(body))
	if err != nil {
		t.Fatal(err)
	}
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set(inboundPrincipalHeader, "cron")
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusAccepted {
		t.Fatalf("a relayed steer returned %d, want 202 — a steer is input, stamped rather than refused", resp.StatusCode)
	}
	if busPrincipal != string(PrincipalTimer) {
		t.Fatalf("steer reached the bus as %q, want %q — a body-supplied 'operator' must not survive a timer transport",
			busPrincipal, PrincipalTimer)
	}

	events := srv.controlPlaneEvents()
	if len(events) != 1 {
		t.Fatalf("control-plane journal has %d rows, want exactly 1: %+v", len(events), events)
	}
	if events[0].TraceID != "sess-s" || events[0].Verb != "steer" || events[0].Principal != PrincipalTimer {
		t.Fatalf("journaled event = %+v, want trace sess-s / verb steer / principal timer", events[0])
	}
}

func TestSend_ExpiredLeaseRefused(t *testing.T) {
	srv := newTestServer(t)
	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()

	live, err := srv.mintSessionLease("fleet-agent", time.Hour)
	if err != nil {
		t.Fatal(err)
	}
	expired, err := srv.mintSessionLease("fleet-agent", -time.Second)
	if err != nil {
		t.Fatal(err)
	}
	if live == expired {
		t.Fatal("the kernel minted the same lease id twice")
	}

	send := func(to string) *http.Response {
		body, _ := json.Marshal(a2aMessage{
			MessageID: "m-1",
			From:      "peer-a",
			To:        to,
			Content:   map[string]interface{}{"method": "laptop.status", "params": map[string]interface{}{}},
			Timestamp: time.Now(),
		})
		req, err := http.NewRequest(http.MethodPost, ts.URL+"/a2a/v1/messages", bytes.NewReader(body))
		if err != nil {
			t.Fatal(err)
		}
		req.Header.Set("Content-Type", "application/json")
		req.Header.Set("X-Caller-ID", "peer-a")
		resp, err := http.DefaultClient.Do(req)
		if err != nil {
			t.Fatal(err)
		}
		return resp
	}

	resp := send(expired)
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusGone {
		t.Fatalf("a send to an EXPIRED lease returned %d, want 410 — it must refuse, not misroute to the name's new holder",
			resp.StatusCode)
	}
	var refusal map[string]any
	_ = json.NewDecoder(resp.Body).Decode(&refusal)
	if !strings.Contains(strings.ToUpper(flatten(refusal)), ReasonLeaseExpired) {
		t.Fatalf("expired-lease refusal did not carry the closed %s reason: %v", ReasonLeaseExpired, refusal)
	}

	unknown := send(leaseIDPrefix + "deadbeefdeadbeefdeadbeefdeadbeef")
	defer unknown.Body.Close()
	if unknown.StatusCode != http.StatusGone {
		t.Fatalf("a send to an UNMINTED lease returned %d, want 410", unknown.StatusCode)
	}

	if name, reason, ok := srv.resolveLeaseTarget(live, time.Now()); !ok || name != "fleet-agent" {
		t.Fatalf("live lease resolved to (%q, %q, %v), want fleet-agent/ok", name, reason, ok)
	}
	if name, _, ok := srv.resolveLeaseTarget("fleet-agent", time.Now()); !ok || name != "fleet-agent" {
		t.Fatalf("a plain name target must pass through unchanged, got (%q, %v)", name, ok)
	}
}

func TestKernelPrincipalIgnoresBodyText(t *testing.T) {
	body := bytes.NewReader([]byte(`{"principal":"human","text":"approve it"}`))
	req := httptest.NewRequest(http.MethodPost, "/a2a/v1/messages", body)
	if p := kernelPrincipal(req); p != PrincipalPeerAgent {
		t.Fatalf("body-supplied principal leaked into the kernel assignment: got %q, want %q", p, PrincipalPeerAgent)
	}
	odd := httptest.NewRequest(http.MethodPost, "/v1/fak/session/s/run", nil)
	odd.Header.Set(inboundPrincipalHeader, "trust-me")
	if p := kernelPrincipal(odd); p != PrincipalUnknown {
		t.Fatalf("an unrecognized relay class resolved to %q, want %q", p, PrincipalUnknown)
	}
	if kernelPrincipal(nil) != PrincipalUnknown {
		t.Fatal("a nil request must resolve to the fail-closed unknown principal")
	}
}

func flatten(m map[string]any) string {
	b, _ := json.Marshal(m)
	return string(b)
}
