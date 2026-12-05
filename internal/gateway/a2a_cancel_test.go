package gateway

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/session"
)

func tableControlSession(tbl *session.Table) SessionControlFunc {
	return func(_ context.Context, traceID, verb string, req SessionControlRequest) (SessionState, bool, error) {
		if verb != "run" {
			return SessionState{}, false, fmt.Errorf("unexpected control verb %q", verb)
		}
		run, ok := session.ParseRunState(req.Run)
		if !ok {
			return SessionState{}, false, fmt.Errorf("unknown run-state %q", req.Run)
		}
		st, applied := tbl.Transition(traceID, run, req.Reason)
		return SessionState{TraceID: st.TraceID, Run: st.Run.String(), Reason: st.Reason, Rev: st.Rev}, applied, nil
	}
}

func a2aSendSessionBound(t *testing.T, h http.Handler, trace string) (taskID, state string) {
	t.Helper()
	body := fmt.Sprintf(`{"message_id":"m-%s","from":"peer-agent","content":{"method":"laptop.check","session_id":%q}}`, trace, trace)
	req := httptest.NewRequest(http.MethodPost, "/a2a/v1/messages", strings.NewReader(body))
	w := httptest.NewRecorder()
	h.ServeHTTP(w, req)
	if w.Code != http.StatusCreated {
		t.Fatalf("send-message: status %d, body %s", w.Code, w.Body.String())
	}
	var resp struct {
		TaskID string `json:"task_id"`
		State  string `json:"state"`
	}
	if err := json.Unmarshal(w.Body.Bytes(), &resp); err != nil {
		t.Fatalf("send-message response: %v", err)
	}
	return resp.TaskID, resp.State
}

func TestA2ACancelStopsRealSession(t *testing.T) {
	const trace = "sess-2758-a2a-cancel"
	tbl := session.NewTable()
	tbl.Decide(trace) // seed a live Running record — the run a peer will cancel

	srv := newTestServer(t)
	srv.controlSession = tableControlSession(tbl)
	h := srv.Handler()

	taskID, state := a2aSendSessionBound(t, h, trace)
	if state != "running" {
		t.Fatalf("session-bound task state at create = %q, want %q (a bound task must not simulate completion)", state, "running")
	}
	if st := tbl.Get(trace); st.Run != session.Running {
		t.Fatalf("send-message moved the session to %v — only cancel may drive the run", st.Run)
	}

	req := httptest.NewRequest(http.MethodPost, "/a2a/v1/tasks/"+taskID+"/cancel", nil)
	w := httptest.NewRecorder()
	h.ServeHTTP(w, req)
	if w.Code != http.StatusOK {
		t.Fatalf("cancel: status %d, body %s", w.Code, w.Body.String())
	}

	if st := tbl.Get(trace); st.Run != session.Draining {
		t.Fatalf("post-cancel session run-state = %v, want Draining (the A2A cancel did not reach the real session)", st.Run)
	}

	getReq := httptest.NewRequest(http.MethodGet, "/a2a/v1/tasks/"+taskID, nil)
	gw := httptest.NewRecorder()
	h.ServeHTTP(gw, getReq)
	var got struct {
		State string `json:"state"`
	}
	if err := json.Unmarshal(gw.Body.Bytes(), &got); err != nil {
		t.Fatalf("get-task response: %v", err)
	}
	if got.State != "canceled" {
		t.Fatalf("task state after real cancel = %q, want %q", got.State, "canceled")
	}
}

func TestA2ACancelFailsClosed(t *testing.T) {
	t.Run("terminal session refuses; task record unchanged", func(t *testing.T) {
		const trace = "sess-2758-a2a-terminal"
		tbl := session.NewTable()
		tbl.Decide(trace)
		srv := newTestServer(t)
		srv.controlSession = tableControlSession(tbl)
		h := srv.Handler()

		taskID, _ := a2aSendSessionBound(t, h, trace)
		if _, ok := tbl.Transition(trace, session.Stopped, "done"); !ok {
			t.Fatal("arranging terminal state refused")
		}

		req := httptest.NewRequest(http.MethodPost, "/a2a/v1/tasks/"+taskID+"/cancel", nil)
		w := httptest.NewRecorder()
		h.ServeHTTP(w, req)
		if w.Code != http.StatusConflict {
			t.Fatalf("cancel of a terminal-session task: status %d, want 409; body %s", w.Code, w.Body.String())
		}
		gw := httptest.NewRecorder()
		h.ServeHTTP(gw, httptest.NewRequest(http.MethodGet, "/a2a/v1/tasks/"+taskID, nil))
		var got struct {
			State string `json:"state"`
		}
		if err := json.Unmarshal(gw.Body.Bytes(), &got); err != nil {
			t.Fatalf("get-task response: %v", err)
		}
		if got.State == "canceled" {
			t.Fatal("task record flipped to canceled although the real session cancel was refused — that is the simulation this path must not perform")
		}
	})

	t.Run("no control seam wired refuses; task record unchanged", func(t *testing.T) {
		const trace = "sess-2758-a2a-unwired"
		srv := newTestServer(t) // no ControlSession wired
		h := srv.Handler()

		taskID, _ := a2aSendSessionBound(t, h, trace)
		req := httptest.NewRequest(http.MethodPost, "/a2a/v1/tasks/"+taskID+"/cancel", nil)
		w := httptest.NewRecorder()
		h.ServeHTTP(w, req)
		if w.Code != http.StatusConflict {
			t.Fatalf("cancel of a bound task without a control seam: status %d, want 409; body %s", w.Code, w.Body.String())
		}
		gw := httptest.NewRecorder()
		h.ServeHTTP(gw, httptest.NewRequest(http.MethodGet, "/a2a/v1/tasks/"+taskID, nil))
		var got struct {
			State string `json:"state"`
		}
		if err := json.Unmarshal(gw.Body.Bytes(), &got); err != nil {
			t.Fatalf("get-task response: %v", err)
		}
		if got.State == "canceled" {
			t.Fatal("task record flipped to canceled with no session control wired — a record-only cancel of a bound task is the forbidden simulation")
		}
	})
}
