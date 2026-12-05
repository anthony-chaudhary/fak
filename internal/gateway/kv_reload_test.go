package gateway

import (
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
)

type stubKVReloader struct {
	mu      sync.Mutex
	status  KVReloadStatus
	lastReq KVReloadRequest
	err     error
}

func (s *stubKVReloader) Reload(_ context.Context, req KVReloadRequest) (KVReloadStatus, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.lastReq = req
	if s.err != nil {
		s.status.Rejects++
		s.status.LastError = s.err.Error()
		return s.status, s.err
	}
	s.status.Generation++
	s.status.Reloads++
	s.status.LastError = ""
	if req.PromptSetPath != "" {
		s.status.PromptSetPath = req.PromptSetPath
	}
	return s.status, nil
}

func (s *stubKVReloader) Status() KVReloadStatus {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.status
}

func TestKVReloadDisabledWithoutReloader(t *testing.T) {
	srv := newTestServer(t)
	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()

	for _, method := range []string{http.MethodGet, http.MethodPost} {
		req, err := http.NewRequest(method, ts.URL+"/v1/fak/kv/reload", nil)
		if err != nil {
			t.Fatal(err)
		}
		resp, err := http.DefaultClient.Do(req)
		if err != nil {
			t.Fatal(err)
		}
		resp.Body.Close()
		if resp.StatusCode != http.StatusNotFound {
			t.Fatalf("%s status = %d, want 404", method, resp.StatusCode)
		}
	}
}

func TestKVReloadGetStatusAndMethodNotAllowed(t *testing.T) {
	srv := newTestServer(t)
	reloader := &stubKVReloader{
		status: KVReloadStatus{
			Configured:    true,
			Generation:    3,
			Reloads:       2,
			PromptSetPath: "/tmp/prompts.json",
		},
	}
	srv.SetKVReloader(reloader)
	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()

	resp, err := http.Get(ts.URL + "/v1/fak/kv/reload")
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("GET status = %d, want 200", resp.StatusCode)
	}
	var got KVReloadStatus
	if err := json.NewDecoder(resp.Body).Decode(&got); err != nil {
		t.Fatalf("decode: %v", err)
	}
	if !got.Configured || got.Generation != 3 || got.Reloads != 2 || got.PromptSetPath != "/tmp/prompts.json" {
		t.Fatalf("status = %+v", got)
	}

	putReq, err := http.NewRequest(http.MethodPut, ts.URL+"/v1/fak/kv/reload", nil)
	if err != nil {
		t.Fatal(err)
	}
	putResp, err := http.DefaultClient.Do(putReq)
	if err != nil {
		t.Fatal(err)
	}
	putResp.Body.Close()
	if putResp.StatusCode != http.StatusMethodNotAllowed {
		t.Fatalf("PUT status = %d, want 405", putResp.StatusCode)
	}
}

func TestKVReloadPostVariants(t *testing.T) {
	t.Run("empty body defaults mode to all", func(t *testing.T) {
		srv := newTestServer(t)
		reloader := &stubKVReloader{status: KVReloadStatus{Configured: true}}
		srv.SetKVReloader(reloader)
		ts := httptest.NewServer(srv.Handler())
		defer ts.Close()

		resp, err := http.Post(ts.URL+"/v1/fak/kv/reload", "application/json", nil)
		if err != nil {
			t.Fatal(err)
		}
		defer resp.Body.Close()
		if resp.StatusCode != http.StatusOK {
			t.Fatalf("status = %d, want 200", resp.StatusCode)
		}
		if reloader.lastReq.Mode != "all" {
			t.Fatalf("mode = %q, want all", reloader.lastReq.Mode)
		}
	})

	t.Run("explicit payload forwarded", func(t *testing.T) {
		srv := newTestServer(t)
		reloader := &stubKVReloader{status: KVReloadStatus{Configured: true}}
		srv.SetKVReloader(reloader)
		ts := httptest.NewServer(srv.Handler())
		defer ts.Close()

		body := `{"mode":"prompt_set","prompt_set_path":"/etc/fak/prompts.json","entries":[{"id":"e1","tenant":"t1","instructions":"hi","include_default_tools":true,"priority":5,"fresh":true}]}`
		resp, err := http.Post(ts.URL+"/v1/fak/kv/reload", "application/json", strings.NewReader(body))
		if err != nil {
			t.Fatal(err)
		}
		defer resp.Body.Close()
		if resp.StatusCode != http.StatusOK {
			t.Fatalf("status = %d, want 200", resp.StatusCode)
		}
		if reloader.lastReq.Mode != "prompt_set" || len(reloader.lastReq.Entries) != 1 || reloader.lastReq.Entries[0].ID != "e1" {
			t.Fatalf("lastReq = %+v", reloader.lastReq)
		}
	})

	t.Run("invalid json returns 400", func(t *testing.T) {
		srv := newTestServer(t)
		reloader := &stubKVReloader{status: KVReloadStatus{Configured: true}}
		srv.SetKVReloader(reloader)
		ts := httptest.NewServer(srv.Handler())
		defer ts.Close()

		resp, err := http.Post(ts.URL+"/v1/fak/kv/reload", "application/json", strings.NewReader("{bad"))
		if err != nil {
			t.Fatal(err)
		}
		resp.Body.Close()
		if resp.StatusCode != http.StatusBadRequest {
			t.Fatalf("status = %d, want 400", resp.StatusCode)
		}
	})

	t.Run("reloader error returns 422 with status", func(t *testing.T) {
		srv := newTestServer(t)
		reloader := &stubKVReloader{
			status: KVReloadStatus{Configured: true, Generation: 4},
			err:    errors.New("bad prompt set"),
		}
		srv.SetKVReloader(reloader)
		ts := httptest.NewServer(srv.Handler())
		defer ts.Close()

		resp, err := http.Post(ts.URL+"/v1/fak/kv/reload", "application/json", strings.NewReader(`{"mode":"all"}`))
		if err != nil {
			t.Fatal(err)
		}
		defer resp.Body.Close()
		if resp.StatusCode != http.StatusUnprocessableEntity {
			t.Fatalf("status = %d, want 422", resp.StatusCode)
		}
		var got KVReloadStatus
		if err := json.NewDecoder(resp.Body).Decode(&got); err != nil {
			t.Fatalf("decode: %v", err)
		}
		if got.Generation != 4 || got.Rejects != 1 || got.LastError != "bad prompt set" {
			t.Fatalf("status = %+v", got)
		}
	})
}

func TestKVReloadOperatorScopeRequired(t *testing.T) {
	srv := newTenantScopeServer(t)
	srv.SetKVReloader(&stubKVReloader{status: KVReloadStatus{Configured: true}})

	code, body := tenantScopeRequest(t, srv, http.MethodPost, "/v1/fak/kv/reload", "tenant-key")
	if code != http.StatusForbidden || !strings.Contains(body, "scope_forbidden") {
		t.Fatalf("tenant POST status=%d body=%s, want 403 scope_forbidden", code, body)
	}

	opCode, _ := tenantScopeRequest(t, srv, http.MethodPost, "/v1/fak/kv/reload", "op-key")
	if opCode != http.StatusOK {
		t.Fatalf("operator POST status=%d, want 200", opCode)
	}
}
