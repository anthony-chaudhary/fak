package engine

import (
	"errors"
	"net/http"
	"net/http/httptest"
	"sync/atomic"
	"testing"
)

func TestHotPathNext100Bug124_BuildOpenAIRequestNilCall(t *testing.T) {
	t.Run("buildOpenAIRequest_nil_call", func(t *testing.T) {
		endpoint, kind, body, err := buildOpenAIRequest(t.Context(), "http://localhost:8000/v1", "m", nil)
		if !errors.Is(err, ErrNilRequest) {
			t.Fatalf("buildOpenAIRequest error = %v, want ErrNilRequest", err)
		}
		if endpoint != "" || kind != "" || body != nil {
			t.Fatalf("unexpected non-zero response on nil call: endpoint=%q kind=%q body=%q", endpoint, kind, body)
		}
	})

	t.Run("VLLMEngine_Admit_and_Complete_nil_call", func(t *testing.T) {
		var hitServer atomic.Bool
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			hitServer.Store(true)
			w.WriteHeader(http.StatusInternalServerError)
		}))
		defer srv.Close()

		e := NewVLLMEngine(VLLMConfig{
			BaseURL: srv.URL + "/v1",
			Model:   "m",
			Client:  srv.Client(),
		})

		req, err := e.Admit(t.Context(), nil)
		if req != nil || !errors.Is(err, ErrNilRequest) {
			t.Fatalf("Admit(nil) = (%v, %v), want (nil, ErrNilRequest)", req, err)
		}
		res, err := e.Complete(t.Context(), nil)
		if res != nil || !errors.Is(err, ErrNilRequest) {
			t.Fatalf("Complete(nil) = (%v, %v), want (nil, ErrNilRequest)", res, err)
		}
		if hitServer.Load() {
			t.Fatal("nil ToolCall unexpectedly triggered an HTTP request")
		}
	})

	t.Run("VLLMEngine_zero_value_Admit_nil_call", func(t *testing.T) {
		var e VLLMEngine
		req, err := e.Admit(t.Context(), nil)
		if req != nil || !errors.Is(err, ErrNilRequest) {
			t.Fatalf("zero VLLMEngine.Admit(nil) = (%v, %v), want (nil, ErrNilRequest)", req, err)
		}
	})
}
