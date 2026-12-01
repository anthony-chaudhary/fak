package main

import (
	"errors"
	"math"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/agent"
	"github.com/anthony-chaudhary/fak/internal/compute"
	"github.com/anthony-chaudhary/fak/internal/ggufload"
	fakmodel "github.com/anthony-chaudhary/fak/internal/model"
)

// serve_ncpumoe_graded_test.go — the graded --n-cpu-moe load seam is opt-in. With no grade (or a
// grade that does not parse) the streamed cpu-offload load must resolve nothing and touch nothing, so
// every ungraded serve keeps its option list and placement byte-for-byte.

// TestNCPUMoEGradedUngradedIsNoop: with no grade set, serveNCPUMoEGraded returns no plan and no load
// options, and it does not open the checkpoint (the path here does not exist).
func TestNCPUMoEGradedUngradedIsNoop(t *testing.T) {
	t.Setenv(agent.ExpertSpillEnv, "")
	plan, opts, err := serveNCPUMoEGraded("does-not-exist.gguf", compute.Default(), 1, 4096, serveFitBudget{}, nil)
	if err != nil {
		t.Fatalf("ungraded serve must not error, got %v", err)
	}
	if plan != nil || len(opts) != 0 {
		t.Fatalf("ungraded serve resolved a plan (%v) or %d options; want none", plan != nil, len(opts))
	}
}

// TestNCPUMoEGradedMalformedGradeIsUngraded: a grade the planner's env door refuses is served
// ungraded here too, so a typo can never half-grade a load.
func TestNCPUMoEGradedMalformedGradeIsUngraded(t *testing.T) {
	t.Setenv(agent.ExpertSpillEnv, "atuo")
	plan, opts, err := serveNCPUMoEGraded("does-not-exist.gguf", compute.Default(), 1, 4096, serveFitBudget{}, nil)
	if err != nil || plan != nil || len(opts) != 0 {
		t.Fatalf("malformed grade = (plan=%v opts=%d err=%v), want the ungraded no-op", plan != nil, len(opts), err)
	}
}

// TestNCPUMoEGradedExplicitZeroIsGradedNotUngraded: an explicit N=0 is a grade, not an absent flag, so
// it is not short-circuited. With no device budget here it must refuse on the device requirement
// rather than silently serve the ungraded path.
func TestNCPUMoEGradedExplicitZeroIsGradedNotUngraded(t *testing.T) {
	t.Setenv(agent.ExpertSpillEnv, "0")
	plan, _, err := serveNCPUMoEGraded("does-not-exist.gguf", nil, 1, 4096, serveFitBudget{}, nil)
	if err == nil || plan != nil {
		t.Fatalf("explicit N=0 with no device backend = (plan=%v err=%v), want a refusal", plan != nil, err)
	}
}

// TestServeNCPUMoEGradedLoadOptionsRealizePlacement: the option list a resolved placement realizes
// spills exactly the first N MoE ordinals, charges the host pool for their bytes, rings the resident
// remainder, and carries a positive bounded dense working set. AUTO resolves to the minimal N.
func TestServeNCPUMoEGradedLoadOptionsRealizePlacement(t *testing.T) {
	layers := []int{3, 4, 5, 6}
	bytes := []int64{100, 100, 100, 100}
	for name, tc := range map[string]struct {
		base, budget int64
		n            int
		wantSpill    string
		wantHost     int64
		wantRing     int64
	}{
		"explicit N=2": {base: 50, budget: 250, n: 2, wantSpill: "3,4", wantHost: 200, wantRing: 200},
		"auto minimal": {base: 50, budget: 250, n: -1, wantSpill: "3,4", wantHost: 200, wantRing: 200},
		"explicit N=0": {base: 50, budget: 1000, n: 0, wantSpill: "", wantHost: 0, wantRing: 400},
		"explicit N=4": {base: 50, budget: 1000, n: 4, wantSpill: "3,4,5,6", wantHost: 400, wantRing: 0},
	} {
		t.Run(name, func(t *testing.T) {
			p, err := fakmodel.NewGradedExpertSpillPlacement(layers, bytes, tc.base, tc.budget, tc.n)
			if err != nil {
				t.Fatalf("placement: %v", err)
			}
			const dense = int64(1 << 20)
			eff := ggufload.ApplyQ4KLoadOptions(serveNCPUMoEGradedLoadOptions(p, dense))
			if !eff.StreamedExperts || eff.StreamedExpertBytes != tc.wantHost {
				t.Fatalf("host pool = %v/%d, want streamed experts charged %d", eff.StreamedExperts, eff.StreamedExpertBytes, tc.wantHost)
			}
			if eff.StreamedExpertDeviceRing != tc.wantRing {
				t.Fatalf("device ring = %d, want %d (the resident remainder)", eff.StreamedExpertDeviceRing, tc.wantRing)
			}
			if eff.SpilledExpertLayers != tc.wantSpill {
				t.Fatalf("spilled layers = %q, want %q", eff.SpilledExpertLayers, tc.wantSpill)
			}
			if !eff.StreamedDenseBounded || eff.StreamedDenseBytes != dense {
				t.Fatalf("dense working set bounded=%v bytes=%d, want bounded %d", eff.StreamedDenseBounded, eff.StreamedDenseBytes, dense)
			}
		})
	}
}

// TestServeNCPUMoEGradedHostPeakChargesSpilledBytes: the streamed host-peak estimate of a graded load
// rises with the number of spilled layers by exactly each layer's bytes, and admission is fail-closed
// at that peak: one byte short of peak+margin is refused, the exact boundary is admitted.
func TestServeNCPUMoEGradedHostPeakChargesSpilledBytes(t *testing.T) {
	path := writeServeStreamedSynthGGUF(t, "ncpumoe-host-peak.gguf")
	stubServeMemoryLimit(t, math.MaxInt64, false)
	const perLayer = int64(64 << 20)
	layers := []int{0, 1, 2, 3}
	layerBytes := []int64{perLayer, perLayer, perLayer, perLayer}
	env := hostPeakTestEnv(nil)
	margin := serveHostPeakMarginBytes(env)
	var base, prev int64
	for n := 0; n <= len(layers); n++ {
		p, err := fakmodel.NewGradedExpertSpillPlacement(layers, layerBytes, 0, 1<<40, n)
		if err != nil {
			t.Fatalf("N=%d placement: %v", n, err)
		}
		opts := serveNCPUMoEGradedLoadOptions(p, 1<<20)
		peak, err := estimateServeNativeHostLoadPeak(path, false, opts)
		if err != nil {
			t.Fatalf("N=%d host peak estimate: %v", n, err)
		}
		if n == 0 {
			base = peak.PeakAnonBytes
		} else if peak.PeakAnonBytes <= prev {
			t.Fatalf("N=%d peak %d did not rise over N=%d peak %d", n, peak.PeakAnonBytes, n-1, prev)
		}
		if want := base + int64(n)*perLayer; peak.PeakAnonBytes != want {
			t.Fatalf("N=%d peak = %d, want base %d + %d spilled layers = %d", n, peak.PeakAnonBytes, base, n, want)
		}
		prev = peak.PeakAnonBytes
		if _, err := serveNativeHostLoadPeakDecision(peak, nil, peak.PeakAnonBytes+margin-1, true, env, opts...); !errors.Is(err, ggufload.ErrHostLoadPeakTooBig) {
			t.Fatalf("N=%d one byte under peak+margin: error=%v, want fail-closed ErrHostLoadPeakTooBig", n, err)
		}
		if _, err := serveNativeHostLoadPeakDecision(peak, nil, peak.PeakAnonBytes+margin, true, env, opts...); err != nil {
			t.Fatalf("N=%d at peak+margin: error=%v, want admitted", n, err)
		}
	}
}
