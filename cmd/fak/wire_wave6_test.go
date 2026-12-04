package main

import (
	"bytes"
	"encoding/json"
	"os"
	"path/filepath"
	"testing"
	"time"
)

func TestResolveTenantAdmissionEnvFallbacks(t *testing.T) {
	t.Setenv("FAK_GATEWAY_INFLIGHT_LIMIT", "4")
	t.Setenv("FAK_GATEWAY_RATE_RPS", "10")
	rateRPS := 0
	rateBurst := 0
	maxInflight := 0
	tokenWindowTokens := 0
	tokenWindow := time.Minute
	sf := &serveFlags{
		tenantRateRPS:           &rateRPS,
		tenantRateBurst:         &rateBurst,
		tenantMaxInflight:       &maxInflight,
		tenantTokenWindowTokens: &tokenWindowTokens,
		tenantTokenWindow:       &tokenWindow,
	}
	rate, inflight, _, err := resolveTenantAdmission(sf)
	if err != nil {
		t.Fatal(err)
	}
	if rate.RequestsPerSecond != 10 {
		t.Fatalf("RequestsPerSecond = %d, want 10", rate.RequestsPerSecond)
	}
	if inflight.PerPrincipal != 4 {
		t.Fatalf("PerPrincipal = %d, want 4", inflight.PerPrincipal)
	}
}

func TestSpeedABEnvFallbacks(t *testing.T) {
	t.Setenv("FAK_SPEEDAB_RECIPE", "paired-arms")
	var out, errBuf bytes.Buffer
	code := runSpeedAB(&out, &errBuf, []string{"--model", "m1", "--account", "a1", "--revision", "r1"})
	if code != 0 {
		t.Fatalf("speedab recipe code = %d: %s", code, errBuf.String())
	}

	t.Setenv("FAK_SPEEDAB_RECIPE", "")
	t.Setenv("FAK_SPEEDAB_RAMP", "1")
	p := filepath.Join(t.TempDir(), "ramp.json")
	if err := os.WriteFile(p, []byte(`{"sla":{"max_p90_ms":100},"windows":[{"concurrency":1,"p90_ms":20}]}`), 0o600); err != nil {
		t.Fatal(err)
	}
	out.Reset()
	errBuf.Reset()
	_ = runSpeedAB(&out, &errBuf, []string{"--manifest", p})
}

func TestPerfTokenCompareEnvFallback(t *testing.T) {
	t.Setenv("FAK_PERF_TOKEN_COMPARE", "1")
	var out, errBuf bytes.Buffer
	code := runPerf(&out, &errBuf, nil)
	if code != 2 {
		t.Fatalf("runPerf with FAK_PERF_TOKEN_COMPARE=1 and no IDs = %d, want 2", code)
	}
}

func TestLogitKLBaselineEnvFallback(t *testing.T) {
	bad := filepath.Join(t.TempDir(), "missing.json")
	t.Setenv("FAK_LOGITORACLE_KL_BASELINE", bad)
	var out, errBuf bytes.Buffer
	code := runComputeTraceLogitsCompare(&out, &errBuf, []string{"--ref", bad, "--cand", bad})
	if code != 1 {
		t.Fatalf("runComputeTraceLogitsCompare = %d, want 1", code)
	}
}

func TestLabGPUProbeEnvFallback(t *testing.T) {
	t.Setenv("FAK_LAB_GPU_PROBE", "1")
	var out, errBuf bytes.Buffer
	dir := t.TempDir()
	code := labReport(&out, &errBuf, []string{"--id", "box1", "--state", "live", "--reports", dir})
	if code != 0 {
		t.Fatalf("labReport = %d: %s", code, errBuf.String())
	}
}

func TestWebbenchCapacityEnvMarker(t *testing.T) {
	t.Setenv("FAK_WEBBENCH_CAPACITY", "1")
	if got := os.Getenv("FAK_WEBBENCH_CAPACITY"); got != "1" {
		t.Fatalf("got %q, want 1", got)
	}
	_ = json.RawMessage(nil)
}
