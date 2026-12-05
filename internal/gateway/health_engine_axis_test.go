package gateway

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/abi"
	"github.com/anthony-chaudhary/fak/internal/engine"
)

func TestHealthzEngineFieldNamesDispatchAxis(t *testing.T) {
	abi.ResetForTest()
	abi.RegisterRegionBackend(inlineBackend{})
	abi.RegisterEngine("test", echoEngine{})
	abi.RegisterEngine("mock", engine.MockEngine)
	registerTestAdjudicator(t, 0, toolAdj{})
	srv, err := New(Config{
		EngineID: "test",
		Model:    "test-model",
		BaseURL:  "http://127.0.0.1:1",
		VDSO:     true,
	})
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	t.Cleanup(srv.Close)

	rec := httptest.NewRecorder()
	srv.Handler().ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/healthz", nil))
	if rec.Code != http.StatusOK {
		t.Fatalf("/healthz status = %d, want 200; body=%s", rec.Code, rec.Body.String())
	}
	var body map[string]any
	if err := json.Unmarshal(rec.Body.Bytes(), &body); err != nil {
		t.Fatalf("decode /healthz: %v (body=%s)", err, rec.Body.String())
	}

	if body["engine"] != "test" {
		t.Fatalf(`/healthz engine = %v, want the dispatch engine id "test"`, body["engine"])
	}
	if body["planner"] != "proxy" {
		t.Fatalf(`/healthz planner = %v, want "proxy" (serving-mode axis must not regress)`, body["planner"])
	}

	axes, ok := body["axes"].(map[string]any)
	if !ok {
		t.Fatalf(`/healthz "axes" missing or not an object: %#v — the engine/planner axes are unlabeled`, body["axes"])
	}
	engineAxis, _ := axes["engine"].(string)
	plannerAxis, _ := axes["planner"].(string)
	if !strings.Contains(engineAxis, "dispatch") {
		t.Fatalf(`axes.engine = %q, want it to name the dispatch/capability axis`, engineAxis)
	}
	if !strings.Contains(engineAxis, "not a serving mode") && !strings.Contains(engineAxis, "not a serving") {
		t.Fatalf(`axes.engine = %q, want it to state it is NOT a serving mode`, engineAxis)
	}
	if !strings.Contains(plannerAxis, "serving") {
		t.Fatalf(`axes.planner = %q, want it to name the serving-mode axis`, plannerAxis)
	}
	if engineAxis == plannerAxis {
		t.Fatalf("axes.engine and axes.planner are identical (%q); the axes are still collapsed", engineAxis)
	}

	serving, ok := body["serving"].(map[string]any)
	if !ok {
		t.Fatalf(`/healthz "serving" missing or not an object: %#v`, body["serving"])
	}
	if serving["real_model_output"] != true {
		t.Fatalf(`serving.real_model_output = %v, want true for a live "proxy" planner (body=%#v)`, serving["real_model_output"], body)
	}
	if serving["source"] != "planner" {
		t.Fatalf(`serving.source = %v, want "planner" (the serving-mode axis, not the dispatch engine)`, serving["source"])
	}

	mockEngineSrv, err := New(Config{
		EngineID: "mock",
		Model:    "test-model",
		BaseURL:  "http://127.0.0.1:1",
	})
	if err != nil {
		t.Fatalf("New(mock engine id): %v", err)
	}
	t.Cleanup(mockEngineSrv.Close)
	rec2 := httptest.NewRecorder()
	mockEngineSrv.Handler().ServeHTTP(rec2, httptest.NewRequest(http.MethodGet, "/healthz", nil))
	var body2 map[string]any
	if err := json.Unmarshal(rec2.Body.Bytes(), &body2); err != nil {
		t.Fatalf("decode /healthz (mock engine id): %v", err)
	}
	if body2["engine"] != "mock" {
		t.Fatalf(`/healthz engine = %v, want "mock" (dispatch identity passed through)`, body2["engine"])
	}
	serving2, _ := body2["serving"].(map[string]any)
	if serving2 == nil || serving2["real_model_output"] != true {
		t.Fatalf(`engine:"mock" + live proxy must still report real model output; serving = %#v (body=%#v)`,
			body2["serving"], body2)
	}

	metrics := srv.renderMetrics()
	line := buildInfoSeriesLine(metrics)
	if line == "" {
		t.Fatalf("fak_gateway_build_info series missing from /metrics")
	}
	if hasPromLabel(line, "engine") {
		t.Fatalf("fak_gateway_build_info still carries an unlabeled engine= label: %s", line)
	}
	if !hasPromLabelValue(line, "dispatch_engine", "test") || !hasPromLabelValue(line, "planner", "proxy") {
		t.Fatalf("fak_gateway_build_info must label both axes (dispatch_engine=\"test\" + planner=\"proxy\"); got %s", line)
	}
}

func buildInfoSeriesLine(metrics string) string {
	for _, line := range strings.Split(metrics, "\n") {
		if strings.HasPrefix(line, "fak_gateway_build_info{") {
			return line
		}
	}
	return ""
}

func hasPromLabel(line, name string) bool {
	return strings.Contains(line, "{"+name+`="`) || strings.Contains(line, ","+name+`="`)
}

func hasPromLabelValue(line, name, value string) bool {
	return strings.Contains(line, name+`="`+value+`"`)
}

func TestHealthzServingVerdictRefusesUnknownPlanner(t *testing.T) {
	for _, planner := range []string{"unknown", "", "weird"} {
		got := servingModeVerdict(planner)
		if got["real_model_output"] != false {
			t.Errorf("servingModeVerdict(%q).real_model_output = %v, want false", planner, got["real_model_output"])
		}
	}
	if kind := plannerKind(nil); kind != "unknown" {
		t.Fatalf("plannerKind(nil) = %q, want \"unknown\"", kind)
	}
	mock := servingModeVerdict("mock")
	if mock["real_model_output"] != false {
		t.Fatalf("servingModeVerdict(\"mock\").real_model_output = %v, want false", mock["real_model_output"])
	}
	real := servingModeVerdict("proxy")
	if real["real_model_output"] != true {
		t.Fatalf("servingModeVerdict(\"proxy\").real_model_output = %v, want true", real["real_model_output"])
	}
}
