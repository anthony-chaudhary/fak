package agent

import (
	"context"
	"io"
	"net/http"
	"net/http/httptest"
	"sync/atomic"
	"testing"
)

func TestCompleteStreamDrainsBodyAfterDone(t *testing.T) {
	var ctxCanceled atomic.Bool
	var connReused atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("Connection") != "close" && connReused.Add(1) > 1 {
			// Second request arrived on the same server; we also check r.Context().Err() after flushing [DONE].
		}
		w.Header().Set("Content-Type", "text/event-stream")
		w.WriteHeader(http.StatusOK)
		fl, _ := w.(http.Flusher)
		_, _ = io.WriteString(w, "data: {\"id\":\"1\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"ok\"},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":1,\"completion_tokens\":1,\"total_tokens\":2}}\n\n")
		_, _ = io.WriteString(w, "data: [DONE]\n\n")
		if fl != nil {
			fl.Flush()
		}
		if r.Context().Err() != nil {
			ctxCanceled.Store(true)
		}
	}))
	defer srv.Close()

	p := NewHTTPPlanner(srv.URL+"/v1", "test-model", "")
	for i := 0; i < 2; i++ {
		comp, err := p.CompleteStream(context.Background(), nil, []Message{{Role: RoleUser, Content: "hi"}}, nil)
		if err != nil {
			t.Fatalf("turn %d: CompleteStream error: %v", i+1, err)
		}
		if comp.Message.Content != "ok" {
			t.Fatalf("turn %d: content = %q, want ok", i+1, comp.Message.Content)
		}
	}
	if ctxCanceled.Load() {
		t.Fatal("server observed canceled request context on completed SSE stream")
	}
}
