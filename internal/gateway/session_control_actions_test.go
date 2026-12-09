package gateway

import (
	"bytes"
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/sessionctl"
)

func TestGatewayRedirectRouteRoundTripAndRefusals(t *testing.T) {
	trace := "gw-redirect-trace-1"
	t.Cleanup(func() { sessionctl.ClearObjective(trace) })

	srv := newTestServer(t)
	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()

	body, _ := json.Marshal(RedirectRequest{
		ObjectiveID: "obj-1",
		Goal:        "ship operator control spine",
		Witness:     "go test green",
	})
	resp, err := http.Post(ts.URL+"/v1/fak/session/"+trace+"/redirect", "application/json", bytes.NewReader(body))
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusAccepted {
		t.Fatalf("redirect status = %d, want 202", resp.StatusCode)
	}
	var rec sessionctl.RedirectReceipt
	if err := json.NewDecoder(resp.Body).Decode(&rec); err != nil {
		t.Fatal(err)
	}
	if !rec.Redirected || rec.TraceID != trace || rec.Pending != 1 || rec.Goal != "ship operator control spine" {
		t.Fatalf("receipt = %+v", rec)
	}

	applied, refused := sessionctl.ApplyPendingRedirect(trace)
	if len(applied) != 1 || len(refused) != 0 {
		t.Fatalf("applied=%d refused=%d", len(applied), len(refused))
	}

	badBody, _ := json.Marshal(RedirectRequest{Goal: "   "})
	badResp, err := http.Post(ts.URL+"/v1/fak/session/"+trace+"/redirect", "application/json", bytes.NewReader(badBody))
	if err != nil {
		t.Fatal(err)
	}
	defer badResp.Body.Close()
	if badResp.StatusCode != http.StatusBadRequest {
		t.Fatalf("empty goal status = %d, want 400", badResp.StatusCode)
	}

	sessionctl.SetObjective(trace, sessionctl.Objective{Goal: "done", Status: sessionctl.ObjectiveMet})
	termResp, err := http.Post(ts.URL+"/v1/fak/session/"+trace+"/redirect", "application/json", bytes.NewReader(body))
	if err != nil {
		t.Fatal(err)
	}
	defer termResp.Body.Close()
	if termResp.StatusCode != http.StatusConflict {
		t.Fatalf("terminal redirect status = %d, want 409", termResp.StatusCode)
	}

	req, _ := http.NewRequest(http.MethodPost, ts.URL+"/v1/fak/session/"+trace+"/redirect", bytes.NewReader(body))
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set(inboundPrincipalHeader, "webhook")
	nonHumanResp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	defer nonHumanResp.Body.Close()
	if nonHumanResp.StatusCode != http.StatusForbidden {
		t.Fatalf("non-human redirect status = %d, want 403", nonHumanResp.StatusCode)
	}
}

func TestGatewayAddConstraintRouteRoundTripAndRefusals(t *testing.T) {
	trace := "gw-constraint-trace-1"
	t.Cleanup(func() { sessionctl.ClearConstraints(trace) })

	srv := newTestServer(t)
	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()

	body, _ := json.Marshal(AddConstraintRequest{
		Kind:   string(sessionctl.ConstraintNarrowLane),
		Lane:   "internal/gateway",
		Reason: "scoped edit",
	})
	resp, err := http.Post(ts.URL+"/v1/fak/session/"+trace+"/add-constraint", "application/json", bytes.NewReader(body))
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusAccepted {
		t.Fatalf("add-constraint status = %d, want 202", resp.StatusCode)
	}
	var rec sessionctl.ConstraintReceipt
	if err := json.NewDecoder(resp.Body).Decode(&rec); err != nil {
		t.Fatal(err)
	}
	if !rec.Constrained || rec.TraceID != trace || rec.Pending != 1 || rec.Lane != "internal/gateway" {
		t.Fatalf("receipt = %+v", rec)
	}

	applied, refused := sessionctl.ApplyPendingConstraints(trace)
	if len(applied) != 1 || len(refused) != 0 {
		t.Fatalf("applied=%d refused=%d", len(applied), len(refused))
	}

	widenBody, _ := json.Marshal(AddConstraintRequest{
		Kind: string(sessionctl.ConstraintNarrowLane),
		Lane: "internal",
	})
	widenResp, err := http.Post(ts.URL+"/v1/fak/session/"+trace+"/add-constraint", "application/json", bytes.NewReader(widenBody))
	if err != nil {
		t.Fatal(err)
	}
	defer widenResp.Body.Close()
	if widenResp.StatusCode != http.StatusConflict {
		t.Fatalf("widen constraint status = %d, want 409", widenResp.StatusCode)
	}

	badBody, _ := json.Marshal(AddConstraintRequest{Kind: "bogus"})
	badResp, err := http.Post(ts.URL+"/v1/fak/session/"+trace+"/add-constraint", "application/json", bytes.NewReader(badBody))
	if err != nil {
		t.Fatal(err)
	}
	defer badResp.Body.Close()
	if badResp.StatusCode != http.StatusBadRequest {
		t.Fatalf("malformed constraint status = %d, want 400", badResp.StatusCode)
	}

	req, _ := http.NewRequest(http.MethodPost, ts.URL+"/v1/fak/session/"+trace+"/add-constraint", bytes.NewReader(body))
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set(inboundPrincipalHeader, "cron")
	nonHumanResp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	defer nonHumanResp.Body.Close()
	if nonHumanResp.StatusCode != http.StatusForbidden {
		t.Fatalf("non-human add-constraint status = %d, want 403", nonHumanResp.StatusCode)
	}
}

func TestGatewayRedirectAndConstraintCustomHooks(t *testing.T) {
	srv := newTestServer(t)
	var gotRedirect RedirectRequest
	var gotConstraint AddConstraintRequest
	srv.redirectSession = func(_ context.Context, _ string, req RedirectRequest) error {
		gotRedirect = req
		return nil
	}
	srv.addConstraintSession = func(_ context.Context, _ string, req AddConstraintRequest) error {
		gotConstraint = req
		return nil
	}
	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()

	rBody, _ := json.Marshal(RedirectRequest{Goal: "custom hook goal"})
	rResp, err := http.Post(ts.URL+"/v1/fak/session/sess-h/redirect", "application/json", bytes.NewReader(rBody))
	if err != nil {
		t.Fatal(err)
	}
	defer rResp.Body.Close()
	if rResp.StatusCode != http.StatusAccepted || gotRedirect.Goal != "custom hook goal" {
		t.Fatalf("redirect hook status=%d req=%+v", rResp.StatusCode, gotRedirect)
	}

	cBody, _ := json.Marshal(AddConstraintRequest{Kind: "forbid-tool", Tool: "bash"})
	cResp, err := http.Post(ts.URL+"/v1/fak/session/sess-h/add-constraint", "application/json", bytes.NewReader(cBody))
	if err != nil {
		t.Fatal(err)
	}
	defer cResp.Body.Close()
	if cResp.StatusCode != http.StatusAccepted || gotConstraint.Tool != "bash" {
		t.Fatalf("constraint hook status=%d req=%+v", cResp.StatusCode, gotConstraint)
	}
}
