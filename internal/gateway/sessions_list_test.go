package gateway

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"testing"
)

func TestSessionsListRouteReturnsSnapshot(t *testing.T) {
	srv := newTestServer(t)
	srv.listSessions = func(context.Context) []SessionState {
		return []SessionState{
			{TraceID: "urgent", Run: "running", Priority: 0, Rev: 2},
			{TraceID: "background", Run: "throttled", Priority: 5, Reason: "operator-throttle", Rev: 7},
		}
	}
	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()

	r, err := http.Get(ts.URL + "/v1/fak/sessions")
	if err != nil {
		t.Fatal(err)
	}
	defer r.Body.Close()
	if r.StatusCode != http.StatusOK {
		t.Fatalf("sessions list status = %d, want 200", r.StatusCode)
	}
	var resp SessionListResponse
	if err := json.NewDecoder(r.Body).Decode(&resp); err != nil {
		t.Fatalf("decode response: %v", err)
	}
	if resp.Count != 2 || len(resp.Sessions) != 2 {
		t.Fatalf("count=%d sessions=%d, want 2/2", resp.Count, len(resp.Sessions))
	}
	if resp.Sessions[0].TraceID != "urgent" || resp.Sessions[1].TraceID != "background" ||
		resp.Sessions[1].Reason != "operator-throttle" {
		t.Fatalf("sessions = %+v, want urgent then background (with reason)", resp.Sessions)
	}
}

func TestSessionsListRouteDisabledAndMethod(t *testing.T) {
	srv := newTestServer(t)
	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()

	r, err := http.Get(ts.URL + "/v1/fak/sessions")
	if err != nil {
		t.Fatal(err)
	}
	r.Body.Close()
	if r.StatusCode != http.StatusNotFound {
		t.Fatalf("disabled list status = %d, want 404", r.StatusCode)
	}

	srv.listSessions = func(context.Context) []SessionState { return nil }
	r, err = http.Post(ts.URL+"/v1/fak/sessions", "application/json", nil)
	if err != nil {
		t.Fatal(err)
	}
	r.Body.Close()
	if r.StatusCode != http.StatusMethodNotAllowed {
		t.Fatalf("POST list status = %d, want 405", r.StatusCode)
	}
}
