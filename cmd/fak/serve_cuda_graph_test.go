package main

import (
	"context"
	"strconv"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/compute"
	"github.com/anthony-chaudhary/fak/internal/model"
)

type serveCUDAGraphTestBackend struct{ compute.Backend }

func (serveCUDAGraphTestBackend) GraphBegin() bool { return false }
func (serveCUDAGraphTestBackend) GraphEndLaunch()  {}
func (serveCUDAGraphTestBackend) GraphAbort()      {}

// fak-test:runtime fast est=1s
func TestServeCUDAGraphKVCapacityEveryEnablePath(t *testing.T) {
	dense := model.Config{NumLayers: 2, NumHeads: 4, NumKVHeads: 2, HeadDim: 8, HiddenSize: 32, IntermediateSize: 64, VocabSize: 64}
	be := serveCUDAGraphTestBackend{compute.Pick("cpu-ref")}
	env := func(v string) func(string) string {
		return func(k string) string {
			if k == "FAK_CUDA_GRAPH" {
				return v
			}
			return ""
		}
	}
	for _, tc := range []struct {
		name     string
		flag     bool
		env      string
		resolved int
		want     int
		on       bool
		source   string
	}{
		{"flag", true, "", 32768, 32768, true, "--cuda-graph"},
		{"env var", false, "1", 32768, 32768, true, "FAK_CUDA_GRAPH=1"},
		{"flag below default", true, "", 512, compute.GraphKVDefaultPositions, true, "--cuda-graph"},
		{"env off", false, "0", 32768, 0, false, ""},
		{"neither", false, "", 32768, 0, false, ""},
	} {
		t.Run(tc.name, func(t *testing.T) {
			capacity, msg, on := serveCUDAGraphKV(tc.flag, env(tc.env), be, &dense, tc.resolved)
			if on != tc.on || capacity != tc.want {
				t.Fatalf("capacity=%d on=%v, want %d %v", capacity, on, tc.want, tc.on)
			}
			if !on {
				return
			}
			if capacity <= compute.GraphKVDefaultPositions && tc.resolved > compute.GraphKVDefaultPositions {
				t.Fatalf("capacity %d would refuse a %d-position prompt", capacity, tc.resolved)
			}
			want := compute.GraphKVPreallocBytes(compute.KVConfig{NumLayers: 2, NumKVHeads: 2, HeadDim: 8}, capacity)
			if !strings.Contains(msg, tc.source) || !strings.Contains(msg, "prealloc="+strconv.FormatInt(want, 10)+" bytes per session") {
				t.Fatalf("startup message %q does not name source %q and prealloc %d bytes", msg, tc.source, want)
			}
		})
	}
}

// fak-test:runtime fast est=1s
func TestServeCUDAGraphKVReportsIneligibleSessions(t *testing.T) {
	dense := model.Config{NumLayers: 2, NumHeads: 4, NumKVHeads: 2, HeadDim: 8, HiddenSize: 32, IntermediateSize: 64, VocabSize: 64}
	_, msg, on := serveCUDAGraphKV(true, func(string) string { return "" }, compute.Pick("cpu-ref"), &dense, 4096)
	if !on || !strings.Contains(msg, "ineligible ("+model.CUDAGraphNoCaptureBackend+")") {
		t.Fatalf("message %q (on=%v) does not report the ineligible backend", msg, on)
	}
	capacity, msg, on := serveCUDAGraphKV(false, func(string) string { return "1" }, compute.Pick("cpu-ref"), nil, 4096)
	if !on || capacity != 4096 || !strings.Contains(msg, "geometry not read") {
		t.Fatalf("capacity=%d message %q (on=%v), want 4096 with unknown geometry", capacity, msg, on)
	}
}

func newBlackwellMockBackend(tier string) b300MockCUDABackend {
	return b300MockCUDABackend{
		Backend:    compute.Pick("cpu-ref"),
		tier:       tier,
		deviceName: "NVIDIA Blackwell " + tier,
		freeBytes:  int64(96) << 30,
	}
}

// fak-test:runtime fast est=1s
func TestServeCUDABlackwellAutoGraphExplicitFlagAndEnv(t *testing.T) {
	dense := model.Config{NumLayers: 2, NumHeads: 4, NumKVHeads: 2, HeadDim: 8, HiddenSize: 32, IntermediateSize: 64, VocabSize: 64}
	be120 := newBlackwellMockBackend("sm_120")
	be103 := newBlackwellMockBackend("sm_103")
	be100 := newBlackwellMockBackend("sm_100")
	be90 := newBlackwellMockBackend("sm_90")
	envMap := func(vals map[string]string) func(string) string {
		return func(k string) string { return vals[k] }
	}
	for _, tc := range []struct {
		name         string
		be           compute.Backend
		flagExplicit bool
		flagVal      bool
		env          map[string]string
		wantAuto     bool
		wantAutoSrc  string
		wantOn       bool
		wantSrc      string
	}{
		{
			name:         "explicit-false-unset-env-sm120",
			be:           be120,
			flagExplicit: true,
			flagVal:      false,
			wantAuto:     false,
			wantOn:       false,
		},
		{
			name:         "explicit-false-overrides-env-1-sm120",
			be:           be120,
			flagExplicit: true,
			flagVal:      false,
			env:          map[string]string{"FAK_CUDA_GRAPH": "1"},
			wantAuto:     false,
			wantOn:       false,
		},
		{
			name:         "explicit-false-sm103",
			be:           be103,
			flagExplicit: true,
			flagVal:      false,
			wantAuto:     false,
			wantOn:       false,
		},
		{
			name:         "explicit-true-unset-env-sm120",
			be:           be120,
			flagExplicit: true,
			flagVal:      true,
			wantAuto:     true,
			wantAutoSrc:  "sm_120 SOTA default",
			wantOn:       true,
			wantSrc:      "--cuda-graph",
		},
		{
			name:         "explicit-true-overrides-env-0-sm120",
			be:           be120,
			flagExplicit: true,
			flagVal:      true,
			env:          map[string]string{"FAK_CUDA_GRAPH": "0"},
			wantAuto:     false,
			wantOn:       true,
			wantSrc:      "--cuda-graph",
		},
		{
			name:         "env-0-disables-auto-sm120",
			be:           be120,
			flagExplicit: false,
			flagVal:      false,
			env:          map[string]string{"FAK_CUDA_GRAPH": "0"},
			wantAuto:     false,
			wantOn:       false,
		},
		{
			name:         "sota-defaults-0-disables-auto-sm120",
			be:           be120,
			flagExplicit: false,
			flagVal:      false,
			env:          map[string]string{"FAK_CUDA_SOTA_DEFAULTS": "0"},
			wantAuto:     false,
			wantOn:       false,
		},
		{
			name:         "unset-flag-unset-env-auto-sm120",
			be:           be120,
			flagExplicit: false,
			flagVal:      false,
			wantAuto:     true,
			wantAutoSrc:  "sm_120 SOTA default",
			wantOn:       true,
			wantSrc:      "sm_120 SOTA default",
		},
		{
			name:         "unset-flag-unset-env-auto-sm100",
			be:           be100,
			flagExplicit: false,
			flagVal:      false,
			wantAuto:     true,
			wantAutoSrc:  "sm_100 SOTA default",
			wantOn:       true,
			wantSrc:      "sm_100 SOTA default",
		},
		{
			name:         "unset-flag-unset-env-non-blackwell-sm90",
			be:           be90,
			flagExplicit: false,
			flagVal:      false,
			wantAuto:     false,
			wantOn:       false,
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			getenv := envMap(tc.env)
			autoSrc, autoOn := serveCUDABlackwellAutoGraph(tc.flagExplicit, tc.flagVal, getenv, tc.be)
			if autoOn != tc.wantAuto || autoSrc != tc.wantAutoSrc {
				t.Fatalf("serveCUDABlackwellAutoGraph=(%q, %v), want (%q, %v)", autoSrc, autoOn, tc.wantAutoSrc, tc.wantAuto)
			}
			src, on := serveCUDAGraphEnabled(tc.flagExplicit, tc.flagVal, getenv, tc.be)
			if on != tc.wantOn || src != tc.wantSrc {
				t.Fatalf("serveCUDAGraphEnabled=(%q, %v), want (%q, %v)", src, on, tc.wantSrc, tc.wantOn)
			}
			capacity, msg, kvOn := serveCUDAGraphKVWithExplicit(tc.flagExplicit, tc.flagVal, getenv, tc.be, &dense, 32768)
			if kvOn != tc.wantOn {
				t.Fatalf("serveCUDAGraphKVWithExplicit on=%v (cap=%d msg=%q), want %v", kvOn, capacity, msg, tc.wantOn)
			}
			if tc.wantOn && (capacity != 32768 || !strings.Contains(msg, tc.wantSrc)) {
				t.Fatalf("serveCUDAGraphKVWithExplicit cap=%d msg=%q, want 32768 with %q", capacity, msg, tc.wantSrc)
			}
		})
	}
}

// fak-test:runtime fast est=1s
func TestServeCUDAGraphCLIFlagExplicitnessAndWarmup(t *testing.T) {
	be120 := newBlackwellMockBackend("sm_120")
	for _, tc := range []struct {
		name     string
		args     []string
		envVal   string
		wantAuto bool
		wantOn   bool
		wantSrc  string
	}{
		{"cli-explicit-false", []string{"--cuda-graph=false"}, "", false, false, ""},
		{"cli-explicit-true", []string{"--cuda-graph=true"}, "0", false, true, "--cuda-graph"},
		{"cli-unset-env-0", nil, "0", false, false, ""},
		{"cli-unset-env-unset", nil, "", true, true, "sm_120 SOTA default"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Setenv("FAK_CUDA_GRAPH", tc.envVal)
			t.Setenv("FAK_CUDA_SOTA_DEFAULTS", "")
			fs, sf := newServeFlagSet()
			if err := fs.Parse(tc.args); err != nil {
				t.Fatalf("parse %v: %v", tc.args, err)
			}
			collectServeExplicitFlags(fs, sf, tc.args)
			explicit := sf.isExplicitFlag("cuda-graph")
			getenv := func(k string) string {
				if k == "FAK_CUDA_GRAPH" {
					return tc.envVal
				}
				return ""
			}
			_, autoOn := serveCUDABlackwellAutoGraph(explicit, *sf.cudaGraph, getenv, be120)
			if autoOn != tc.wantAuto {
				t.Fatalf("autoOn=%v, want %v", autoOn, tc.wantAuto)
			}
			src, on := serveCUDAGraphEnabled(explicit, *sf.cudaGraph, getenv, be120)
			if on != tc.wantOn || src != tc.wantSrc {
				t.Fatalf("enabled=(%q, %v), want (%q, %v)", src, on, tc.wantSrc, tc.wantOn)
			}
			rt := &serveRuntime{chatBackend: be120}
			w := startServeDeferredCUDAGraphWarmup(context.Background(), sf, rt, nil)
			defer w.Close()
			if err := w.Wait(context.Background()); err != nil {
				t.Fatalf("warmup wait: %v", err)
			}
			wantState := cudaGraphStateDisabled
			if tc.wantOn {
				wantState = cudaGraphStateReady
			}
			if w.State() != wantState {
				t.Fatalf("warmup state=%v, want %v", w.State(), wantState)
			}
		})
	}
}
