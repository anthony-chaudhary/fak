package main

import (
	"bytes"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func writeHotpathFixture(t *testing.T, root, cuh, cudaGo, pleGo string) {
	t.Helper()
	files := map[string]string{
		filepath.Join("internal", "compute", "cuda", "hotreload_ptx.cuh"):      cuh,
		filepath.Join("internal", "compute", "cuda_hotreload_cuda.go"):         cudaGo,
		filepath.Join("internal", "compute", "cuda_qwen4exp_ple_hash_cuda.go"): pleGo,
	}
	for rel, body := range files {
		full := filepath.Join(root, rel)
		if err := os.MkdirAll(filepath.Dir(full), 0o755); err != nil {
			t.Fatalf("mkdir %s: %v", rel, err)
		}
		if err := os.WriteFile(full, []byte(body), 0o644); err != nil {
			t.Fatalf("write %s: %v", rel, err)
		}
	}
}

const validHotreloadCUH = `#ifdef __linux__
static inline int fcuda_hotreload_try_rmsnorm(const float *dX) {
  if (__builtin_expect((g_hr_active_mask & (1u << FCUDA_HR_RMSNORM)) == 0, 1)) return 0;
  fcuda_hr_slot *s = &g_hr_slots[FCUDA_HR_RMSNORM];
  if (!s->fn) return 0;
  fcuda_hr_result_t rc = g_hr_api.launch_kernel(s->fn);
  if (rc != 0) {
    if (!g_capture_open) {
      fprintf(stderr, "fail %d\n", rc);
    }
    return 0;
  }
  return 1;
}
#else
static inline int fcuda_hotreload_try_rmsnorm(const float *dX) { return 0; }
#endif
`

const validCudaGo = `//go:build cuda && cgo

package compute

import "C"

func loadPTXIntoSlot(slot int, ptx []byte, symbol string, blockDim, sharedMem int) error {
	rc := C.fcuda_hotreload_load_ptx(C.int(slot))
	if rc != 0 {
		return nil
	}
	C.fcuda_graph_reset()
	return nil
}
`

const validPLEGo = `//go:build cuda && cgo

package compute

import "C"

func dispatchPLE() int {
	if isCUDAHotReloadSlotActive(cudaHRSlotPLEHash) {
		return int(C.fcuda_hotreload_try_ple_hash())
	}
	return 0
}
`

func TestHotpathCheckPassAndJSON(t *testing.T) {
	root := t.TempDir()
	writeHotpathFixture(t, root, validHotreloadCUH, validCudaGo, validPLEGo)

	var out, errBuf bytes.Buffer
	code := runHotpathCheck(&out, &errBuf, []string{"--root", root, "--json"})
	if code != 0 {
		t.Fatalf("runHotpathCheck exit=%d stderr=%s stdout=%s", code, errBuf.String(), out.String())
	}
	var rep hotpathCheckReport
	if err := json.Unmarshal(out.Bytes(), &rep); err != nil {
		t.Fatalf("decode json: %v", err)
	}
	if !rep.Passed || len(rep.Violations) != 0 {
		t.Fatalf("expected passed report, got %+v", rep)
	}
	if len(rep.Checks) != 5 { //boundarylint:ignore CHANGE_DETECTOR_TEST the five static hotpath rules are the fixed runStaticHotpathChecks list
		t.Fatalf("expected 5 checks, got %d", len(rep.Checks))
	}
}

func TestHotpathCheckViolations(t *testing.T) {
	cases := []struct {
		name     string
		cuh      string
		cudaGo   string
		pleGo    string
		wantRule string
	}{
		{
			name: "missing active mask guard",
			cuh: `#ifdef __linux__
static inline int fcuda_hotreload_try_add(float *dDst) {
  fcuda_hr_slot *s = &g_hr_slots[FCUDA_HR_ADD];
  if (!s->fn) return 0;
  return 1;
}
#endif
`,
			cudaGo:   validCudaGo,
			pleGo:    validPLEGo,
			wantRule: ruleCUDAHRActiveMaskRequired,
		},
		{
			name: "unguarded fprintf stderr",
			cuh: `#ifdef __linux__
static inline int fcuda_hotreload_try_add(float *dDst) {
  if (__builtin_expect((g_hr_active_mask & (1u << FCUDA_HR_ADD)) == 0, 1)) return 0;
  fcuda_hr_slot *s = &g_hr_slots[FCUDA_HR_ADD];
  fcuda_hr_result_t rc = g_hr_api.launch_kernel(s->fn);
  if (rc != 0) {
    fprintf(stderr, "boom %d\n", rc);
    return 0;
  }
  return 1;
}
#endif
`,
			cudaGo:   validCudaGo,
			pleGo:    validPLEGo,
			wantRule: ruleCUDAHRNoStderrInCapture,
		},
		{
			name: "graph reset before load",
			cuh:  validHotreloadCUH,
			cudaGo: `//go:build cuda && cgo

package compute

import "C"

func loadPTXIntoSlot(slot int) error {
	C.fcuda_graph_reset()
	_ = C.fcuda_hotreload_load_ptx(C.int(slot))
	return nil
}
`,
			pleGo:    validPLEGo,
			wantRule: ruleCUDAHRGraphResetAfterLoad,
		},
		{
			name:   "go caller missing active mask gate",
			cuh:    validHotreloadCUH,
			cudaGo: validCudaGo,
			pleGo: `//go:build cuda && cgo

package compute

import "C"

func dispatchPLE() int {
	return int(C.fcuda_hotreload_try_ple_hash())
}
`,
			wantRule: ruleCUDAHRGoActiveMaskGate,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			root := t.TempDir()
			writeHotpathFixture(t, root, tc.cuh, tc.cudaGo, tc.pleGo)

			var out, errBuf bytes.Buffer
			code := runHotpathCheck(&out, &errBuf, []string{"--root", root})
			if code != 1 {
				t.Fatalf("expected exit 1, got %d (stdout=%s stderr=%s)", code, out.String(), errBuf.String())
			}
			if !strings.Contains(errBuf.String(), tc.wantRule) {
				t.Fatalf("expected rule %s in stderr %q", tc.wantRule, errBuf.String())
			}
		})
	}
}

func TestHotpathCheckUsage(t *testing.T) {
	var out, errBuf bytes.Buffer
	code := runHotpathCheck(&out, &errBuf, []string{"unexpected-arg"})
	if code != 2 {
		t.Fatalf("expected exit 2, got %d", code)
	}
}

func TestHotpathCheckBoolVarGatePass(t *testing.T) {
	root := t.TempDir()
	pleGo := `//go:build cuda && cgo

package compute

import "C"

func dispatchPLE() int {
	hrActive := isCUDAHotReloadSlotActive(cudaHRSlotPLEHash)
	if hrActive {
		return int(C.fcuda_hotreload_try_ple_hash())
	}
	return 0
}
`
	writeHotpathFixture(t, root, validHotreloadCUH, validCudaGo, pleGo)

	var out, errBuf bytes.Buffer
	code := runHotpathCheck(&out, &errBuf, []string{"--root", root})
	if code != 0 {
		t.Fatalf("expected exit 0, got %d (stderr=%s)", code, errBuf.String())
	}
}

func TestHotpathCheckGraphGenerationGuard(t *testing.T) {
	t.Run("violation when GraphLaunch lacks tracker", func(t *testing.T) {
		root := t.TempDir()
		writeHotpathFixture(t, root, validHotreloadCUH, validCudaGo, validPLEGo)
		loopPath := filepath.Join(root, "internal", "ggufload", "loop.go")
		if err := os.MkdirAll(filepath.Dir(loopPath), 0o755); err != nil {
			t.Fatal(err)
		}
		body := `package ggufload

func step(dev interface{ Ink2GraphLaunch() error }) error {
	return dev.Ink2GraphLaunch()
}
`
		if err := os.WriteFile(loopPath, []byte(body), 0o644); err != nil {
			t.Fatal(err)
		}

		var out, errBuf bytes.Buffer
		code := runHotpathCheck(&out, &errBuf, []string{"--root", root})
		if code != 1 {
			t.Fatalf("expected exit 1, got %d (stdout=%s stderr=%s)", code, out.String(), errBuf.String())
		}
		if !strings.Contains(errBuf.String(), ruleCUDAHRGraphGenerationGuard) {
			t.Fatalf("expected %s in stderr %q", ruleCUDAHRGraphGenerationGuard, errBuf.String())
		}
	})

	t.Run("pass when GraphGenerationTracker is wired", func(t *testing.T) {
		root := t.TempDir()
		writeHotpathFixture(t, root, validHotreloadCUH, validCudaGo, validPLEGo)
		loopDir := filepath.Join(root, "internal", "ggufload")
		if err := os.MkdirAll(loopDir, 0o755); err != nil {
			t.Fatal(err)
		}
		fwd := `package ggufload

func step(dev interface{ Ink2GraphLaunch() error }) error {
	return dev.Ink2GraphLaunch()
}
`
		res := `package ggufload

type resident struct {
	tracker GraphGenerationTracker
}
`
		if err := os.WriteFile(filepath.Join(loopDir, "forward.go"), []byte(fwd), 0o644); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(loopDir, "resident.go"), []byte(res), 0o644); err != nil {
			t.Fatal(err)
		}

		var out, errBuf bytes.Buffer
		code := runHotpathCheck(&out, &errBuf, []string{"--root", root})
		if code != 0 {
			t.Fatalf("expected exit 0, got %d (stderr=%s)", code, errBuf.String())
		}
	})
}
