package gateway

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"testing"
)

// fak-test:justify why=contract when=changed:internal/gateway/debug*
// fak-test:runtime fast est=20ms lane=default
func TestDebugVarsV41GroupedPaths(t *testing.T) {
	original := debugV41GroupedPaths
	t.Cleanup(func() { debugV41GroupedPaths = original })
	srv := newTestServer(t)
	want := map[string]int64{"union_chunks": 5, "union_decline_rows_lt2": 1}
	debugV41GroupedPaths = func() map[string]int64 { return want }
	response := httptest.NewRecorder()
	srv.Handler().ServeHTTP(response, httptest.NewRequest(http.MethodGet, "/debug/vars", nil))
	if response.Code != http.StatusOK {
		t.Fatalf("debug vars status=%d", response.Code)
	}
	var body struct {
		Inference struct {
			V41GroupedPaths map[string]int64 `json:"v41_grouped_paths"`
		} `json:"inference"`
	}
	if err := json.Unmarshal(response.Body.Bytes(), &body); err != nil {
		t.Fatal(err)
	}
	if got := body.Inference.V41GroupedPaths; got["union_chunks"] != 5 || got["union_decline_rows_lt2"] != 1 || len(got) != len(want) {
		t.Fatalf("inference.v41_grouped_paths=%v want=%v", got, want)
	}
}

// fak-test:justify why=contract when=changed:internal/gateway/debug*
// fak-test:runtime fast est=20ms lane=default
func TestDebugVarsV41GroupedPathsProductionSourceRenders(t *testing.T) {
	srv := newTestServer(t)
	response := httptest.NewRecorder()
	srv.Handler().ServeHTTP(response, httptest.NewRequest(http.MethodGet, "/debug/vars", nil))
	var body map[string]map[string]json.RawMessage
	if err := json.Unmarshal(response.Body.Bytes(), &body); err != nil {
		t.Fatal(err)
	}
	raw, present := body["inference"]["v41_grouped_paths"]
	var got map[string]int64
	if !present || json.Unmarshal(raw, &got) != nil {
		t.Fatalf("inference.v41_grouped_paths present=%t raw=%s", present, raw)
	}
	for _, key := range []string{"union_projections", "union_chunks", "historical_chunks", "per_row_matmul"} {
		if _, ok := got[key]; !ok {
			t.Fatalf("inference.v41_grouped_paths missing %q in %v", key, got)
		}
	}
}
