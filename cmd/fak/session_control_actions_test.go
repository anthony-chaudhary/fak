package main

import (
	"bytes"
	"context"
	"encoding/json"
	"net"
	"net/http"
	"net/http/httptest"
	"testing"
	"time"

	"github.com/anthony-chaudhary/fak/internal/gateway"
	"github.com/anthony-chaudhary/fak/internal/session"
	"github.com/anthony-chaudhary/fak/internal/sessionctl"
)

func TestSessionAndSignalRedirectAndAddConstraintRoundTrip(t *testing.T) {
	trace := "cli-ctl-roundtrip-1"
	t.Cleanup(func() {
		sessionctl.ClearObjective(trace)
		sessionctl.ClearConstraints(trace)
	})

	tbl := session.NewTable()
	tbl.Transition(trace, session.Running, "started")
	srv, err := gateway.New(gateway.Config{
		EngineID:             "mock",
		Model:                "test",
		Table:                tbl,
		RedirectSession:      redirectSession,
		AddConstraintSession: addConstraintSession,
	})
	if err != nil {
		t.Fatal(err)
	}
	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()

	var out, errOut bytes.Buffer
	code := runSession(&out, &errOut, []string{
		"redirect", trace,
		"--goal", "ship control plane",
		"--objective-id", "obj-99",
		"--witness", "tests pass",
		"--addr", ts.URL,
		"--json",
	})
	if code != 0 {
		t.Fatalf("session redirect exit=%d stderr=%s", code, errOut.String())
	}
	var redRec sessionctl.RedirectReceipt
	if err := json.Unmarshal(out.Bytes(), &redRec); err != nil {
		t.Fatalf("decode redirect receipt: %v (%s)", err, out.String())
	}
	if !redRec.Redirected || redRec.Goal != "ship control plane" || redRec.ObjectiveID != "obj-99" {
		t.Fatalf("redirect receipt = %+v", redRec)
	}

	out.Reset()
	errOut.Reset()
	code = runSession(&out, &errOut, []string{
		"add-constraint", trace,
		"--kind", "forbid-tool",
		"--tool", "bash",
		"--reason", "read-only phase",
		"--addr", ts.URL,
		"--json",
	})
	if code != 0 {
		t.Fatalf("session add-constraint exit=%d stderr=%s", code, errOut.String())
	}
	var conRec sessionctl.ConstraintReceipt
	if err := json.Unmarshal(out.Bytes(), &conRec); err != nil {
		t.Fatalf("decode constraint receipt: %v (%s)", err, out.String())
	}
	if !conRec.Constrained || conRec.Kind != sessionctl.ConstraintForbidTool || conRec.Tool != "bash" {
		t.Fatalf("constraint receipt = %+v", conRec)
	}

	out.Reset()
	errOut.Reset()
	code = runSignal(&out, &errOut, []string{
		trace, "redirect",
		"--goal", "narrowed objective",
		"--addr", ts.URL,
	})
	if code != 0 {
		t.Fatalf("signal redirect exit=%d stderr=%s", code, errOut.String())
	}

	out.Reset()
	errOut.Reset()
	code = runSignal(&out, &errOut, []string{
		trace, "add-constraint",
		"--lane", "internal/gateway",
		"--addr", ts.URL,
	})
	if code != 0 {
		t.Fatalf("signal add-constraint exit=%d stderr=%s", code, errOut.String())
	}

	appliedRed, refusedRed := sessionctl.ApplyPendingRedirect(trace)
	if len(appliedRed) != 2 || len(refusedRed) != 0 {
		t.Fatalf("appliedRed=%d refusedRed=%d", len(appliedRed), len(refusedRed))
	}
	appliedCon, refusedCon := sessionctl.ApplyPendingConstraints(trace)
	if len(appliedCon) != 2 || len(refusedCon) != 0 {
		t.Fatalf("appliedCon=%d refusedCon=%d", len(appliedCon), len(refusedCon))
	}

	out.Reset()
	errOut.Reset()
	code = runSession(&out, &errOut, []string{
		"add-constraint", trace,
		"--lane", "internal",
		"--addr", ts.URL,
	})
	if code != 1 {
		t.Fatalf("widening lane exit=%d, want 1 (stderr=%s)", code, errOut.String())
	}
}

func TestHarnessWebFakURLServesLiveGatewaySessions(t *testing.T) {
	tbl := session.NewTable()
	tbl.Transition("live-web-sess-1", session.Running, "active")
	srv, err := gateway.New(gateway.Config{
		EngineID: "mock",
		Model:    "test",
		Table:    tbl,
	})
	if err != nil {
		t.Fatal(err)
	}
	gw := httptest.NewServer(srv.Handler())
	defer gw.Close()

	probe, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	addr := probe.Addr().String()
	_ = probe.Close()

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	var out, errOut bytes.Buffer
	done := make(chan int, 1)
	go func() {
		done <- runHarnessWebWithCancel(ctx, &out, &errOut, []string{
			"--addr", addr,
			"--state", t.TempDir() + "/state.json",
			"--fak-url", gw.URL,
		})
	}()

	var resp *http.Response
	for i := 0; i < 60; i++ {
		resp, err = http.Get("http://" + addr + "/api/sessions")
		if err == nil {
			break
		}
		time.Sleep(25 * time.Millisecond)
	}
	if err != nil {
		t.Fatalf("GET /api/sessions: %v stderr=%s", err, errOut.String())
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("GET /api/sessions status=%d", resp.StatusCode)
	}
	var payload struct {
		Sessions []struct {
			ID    string `json:"id"`
			State string `json:"state"`
		} `json:"sessions"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&payload); err != nil {
		t.Fatal(err)
	}
	if len(payload.Sessions) != 1 || payload.Sessions[0].ID != "live-web-sess-1" || payload.Sessions[0].State != "working" {
		t.Fatalf("live sessions = %+v", payload.Sessions)
	}

	cancel()
	select {
	case code := <-done:
		if code != 0 {
			t.Fatalf("harness web exit=%d stderr=%s", code, errOut.String())
		}
	case <-time.After(3 * time.Second):
		t.Fatal("harness web did not stop")
	}
}
