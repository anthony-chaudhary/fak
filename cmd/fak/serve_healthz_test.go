package main

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/appversion"
	"github.com/anthony-chaudhary/fak/internal/binstamp"
	"github.com/anthony-chaudhary/fak/internal/gateway"
)

func TestServeHealthzIncludesEngineCommit(t *testing.T) {
	wantCommit := binstamp.Self().Revision
	if wantCommit == "" {
		const testCommit = "0123456789abcdef0123456789abcdef01234567"
		old := appversion.BuildCommit
		appversion.BuildCommit = testCommit
		t.Cleanup(func() { appversion.BuildCommit = old })
		wantCommit = testCommit
	}

	srv, err := gateway.New(gateway.Config{
		ExposeProfile: "headless",
		Model:         "test-model",
	})
	if err != nil {
		t.Fatalf("gateway.New: %v", err)
	}
	t.Cleanup(srv.Close)

	rec := httptest.NewRecorder()
	srv.Handler().ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/healthz", nil))
	if rec.Code != http.StatusOK {
		t.Fatalf("GET /healthz status = %d, want 200; body=%s", rec.Code, rec.Body.String())
	}

	var body map[string]any
	if err := json.Unmarshal(rec.Body.Bytes(), &body); err != nil {
		t.Fatalf("decode /healthz: %v (body=%s)", err, rec.Body.String())
	}
	got, _ := body["engine_commit"].(string)
	if got != wantCommit {
		t.Fatalf("/healthz engine_commit = %q, want %q", got, wantCommit)
	}
}
