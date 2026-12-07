package devcmd

import (
	"bytes"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/compute"
	"github.com/anthony-chaudhary/fak/internal/compute/mslaudit"
)

func TestMSLAuditCLI(t *testing.T) {
	dir := t.TempDir()

	cleanPath := filepath.Join(dir, "clean.metal")
	cleanSrc := `
#include <metal_stdlib>
using namespace metal;

kernel void k_clean(
    device const float* x [[buffer(0)]],
    device float* y [[buffer(1)]],
    uint tid [[thread_position_in_grid]]) {
    float v = x[tid];
    y[tid] = v * 2.0f;
}
`
	if err := os.WriteFile(cleanPath, []byte(cleanSrc), 0o644); err != nil {
		t.Fatal(err)
	}

	warnDir := t.TempDir()
	warnPath := filepath.Join(warnDir, "warn.metal")
	warnSrc := `
#include <metal_stdlib>
using namespace metal;

struct MatParams {
    int m;
    int n;
};

kernel void k_warn(
    device const MatParams* params [[buffer(0)]],
    device float* out [[buffer(1)]],
    uint tid [[thread_position_in_grid]]) {
    out[tid] = float(params->m);
}
`
	if err := os.WriteFile(warnPath, []byte(warnSrc), 0o644); err != nil {
		t.Fatal(err)
	}

	t.Run("file_json_pass", func(t *testing.T) {
		var stdout, stderr bytes.Buffer
		code := RunMSLAudit(&stdout, &stderr, []string{"--file", cleanPath, "--json"})
		if code != 0 {
			t.Fatalf("code=%d stderr=%q stdout=%q", code, stderr.String(), stdout.String())
		}
		var rep mslaudit.AuditReport
		if err := json.Unmarshal(stdout.Bytes(), &rep); err != nil {
			t.Fatalf("unmarshal: %v", err)
		}
		if rep.SchemaVersion != mslaudit.ReportSchemaVersion || !rep.Passed || rep.ErrorCount != 0 {
			t.Fatalf("unexpected report: %+v", rep)
		}
	})

	t.Run("dir_text_pass", func(t *testing.T) {
		var stdout, stderr bytes.Buffer
		code := RunMSLAudit(&stdout, &stderr, []string{"--dir", dir})
		if code != 0 {
			t.Fatalf("code=%d stderr=%q stdout=%q", code, stderr.String(), stdout.String())
		}
		if !strings.Contains(stdout.String(), "mslaudit PASS:") {
			t.Fatalf("unexpected text output: %q", stdout.String())
		}
	})

	t.Run("strict_warning_fails", func(t *testing.T) {
		var stdout, stderr bytes.Buffer
		code := RunMSLAudit(&stdout, &stderr, []string{"--file", warnPath})
		if code != 0 {
			t.Fatalf("non-strict code=%d want 0 stderr=%q stdout=%q", code, stderr.String(), stdout.String())
		}

		stdout.Reset()
		stderr.Reset()
		code = RunMSLAudit(&stdout, &stderr, []string{"--file", warnPath, "--strict", "--json"})
		if code != 1 {
			t.Fatalf("strict code=%d want 1 stderr=%q stdout=%q", code, stderr.String(), stdout.String())
		}
		var rep mslaudit.AuditReport
		if err := json.Unmarshal(stdout.Bytes(), &rep); err != nil {
			t.Fatalf("unmarshal: %v", err)
		}
		if rep.Passed || rep.WarningCount == 0 {
			t.Fatalf("expected strict failure with warnings, got %+v", rep)
		}
	})

	t.Run("bad_path_exit_2", func(t *testing.T) {
		var stdout, stderr bytes.Buffer
		code := RunMSLAudit(&stdout, &stderr, []string{"--file", filepath.Join(dir, "missing.metal")})
		if code != 2 {
			t.Fatalf("code=%d want 2 stderr=%q", code, stderr.String())
		}
	})
}

func TestAGXOccupancyCLI(t *testing.T) {
	t.Run("list_text_and_json", func(t *testing.T) {
		var stdout, stderr bytes.Buffer
		if code := RunAGXOccupancy(&stdout, &stderr, []string{"--list"}); code != 0 {
			t.Fatalf("code=%d stderr=%q", code, stderr.String())
		}
		if !strings.Contains(stdout.String(), "g15s") || !strings.Contains(stdout.String(), "M3 Pro") {
			t.Fatalf("unexpected list output: %q", stdout.String())
		}

		stdout.Reset()
		stderr.Reset()
		if code := RunAGXOccupancy(&stdout, &stderr, []string{"--list", "--json"}); code != 0 {
			t.Fatalf("json list code=%d stderr=%q", code, stderr.String())
		}
		var arches []agxArchSummary
		if err := json.Unmarshal(stdout.Bytes(), &arches); err != nil {
			t.Fatalf("unmarshal: %v", err)
		}
		if len(arches) != len(compute.KnownAGXArches()) {
			t.Fatalf("len=%d want %d", len(arches), len(compute.KnownAGXArches()))
		}
	})

	t.Run("m3_pro_text_and_json", func(t *testing.T) {
		var stdout, stderr bytes.Buffer
		if code := RunAGXOccupancy(&stdout, &stderr, []string{"--arch", "m3-pro", "--threads", "128", "--gpr32", "32"}); code != 0 {
			t.Fatalf("code=%d stderr=%q", code, stderr.String())
		}
		if !strings.Contains(stdout.String(), "arch=g15s") {
			t.Fatalf("unexpected text output: %q", stdout.String())
		}

		stdout.Reset()
		stderr.Reset()
		if code := RunAGXOccupancy(&stdout, &stderr, []string{"--arch", "m3-pro", "--threads", "128", "--gpr32", "32", "--json"}); code != 0 {
			t.Fatalf("json code=%d stderr=%q", code, stderr.String())
		}
		var occ compute.AGXOccupancy
		if err := json.Unmarshal(stdout.Bytes(), &occ); err != nil {
			t.Fatalf("unmarshal: %v", err)
		}
		if occ.Arch != "g15s" || occ.GPUCores != 18 || occ.SIMDgroupsPerTG != 4 || occ.TheoreticalOcc <= 0 {
			t.Fatalf("unexpected occupancy: %+v", occ)
		}
	})

	t.Run("half16_register_packing", func(t *testing.T) {
		var outPacked, outFull, stderr bytes.Buffer
		if code := RunAGXOccupancy(&outPacked, &stderr, []string{"--arch", "m3-pro", "--threads", "64", "--gpr32", "16", "--half16", "32", "--json"}); code != 0 {
			t.Fatalf("packed code=%d stderr=%q", code, stderr.String())
		}
		if code := RunAGXOccupancy(&outFull, &stderr, []string{"--arch", "m3-pro", "--threads", "64", "--gpr32", "32", "--json"}); code != 0 {
			t.Fatalf("full code=%d stderr=%q", code, stderr.String())
		}
		var packedOcc, fullOcc compute.AGXOccupancy
		if err := json.Unmarshal(outPacked.Bytes(), &packedOcc); err != nil {
			t.Fatalf("unmarshal packed: %v", err)
		}
		if err := json.Unmarshal(outFull.Bytes(), &fullOcc); err != nil {
			t.Fatalf("unmarshal full: %v", err)
		}
		if packedOcc.TGsPerCore != fullOcc.TGsPerCore || packedOcc.TheoreticalOcc != fullOcc.TheoreticalOcc {
			t.Fatalf("half16 packing mismatch: packed=%+v full=%+v", packedOcc, fullOcc)
		}
	})

	t.Run("unknown_arch_exit_2", func(t *testing.T) {
		var stdout, stderr bytes.Buffer
		if code := RunAGXOccupancy(&stdout, &stderr, []string{"--arch", "unknown-gpu"}); code != 2 {
			t.Fatalf("code=%d want 2 stderr=%q", code, stderr.String())
		}
		if !strings.Contains(stderr.String(), "unknown AGX architecture") {
			t.Fatalf("unexpected stderr: %q", stderr.String())
		}
	})
}
