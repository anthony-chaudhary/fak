package model

// DS4.1 prefill panel routing witness (ticket ds41-prefill-gemm-20261202, step 4).
//
// Mirrors the CUDA qualifier contract: V41PrefillExpertPanelQualified answers
// true only under FAK_V41_PREFILL_EXPERT_PANEL=1. With the gate unset the seam
// must not bind the panel and the grouped ubatch must fall back to the per-row
// stream with zero batched dispatches, bit-identical to the per-pick arm. With
// the gate set, the same ubatch must route through three batched projections
// per chunk and remain bit-identical. Software-only: every backend here
// forwards to cpu-ref, so no device qualification is claimed.

import (
	"math"
	"os"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

// v41EnvQualifiedPanelFake is the qualified fake with the CUDA qualifier's env
// contract: it qualifies only when FAK_V41_PREFILL_EXPERT_PANEL=1.
type v41EnvQualifiedPanelFake struct {
	*v41PrefillPanelFake
}

func (b v41EnvQualifiedPanelFake) V41PrefillExpertPanelQualified() bool {
	return os.Getenv("FAK_V41_PREFILL_EXPERT_PANEL") == "1"
}

// fak-test:runtime medium est=5s lane=default
func TestV41PrefillPanelEnvGateRoutesOrFallsBack(t *testing.T) {
	setQ4KSDOTForTest(false)
	t.Cleanup(func() { setQ4KSDOTForTest(true) })

	m := v41PinnedSlateFixture(t, false)
	H := m.Cfg.HiddenSize
	picks, _ := v41PanelE2EPicks()
	inputs := make([][]float32, len(picks))
	for token := range inputs {
		inputs[token] = make([]float32, H)
		for lane := range inputs[token] {
			inputs[token][lane] = float32((token*17+lane*3)%11-5) / 8
		}
	}
	totalRows := 0
	for _, p := range picks {
		totalRows += len(p)
	}

	// Reference: the per-pick arm, no panel callback.
	rowBe := &v41HalSeamBackend{Backend: compute.Default()}
	rowSess := &Session{M: m, Backend: rowBe, halW: map[string]compute.Tensor{}}
	want := make([][]float32, len(picks))
	if err := m.v41ContractRoutedGrouped(0, inputs, picks, &v41ProjScratch{}, m.Cfg, want, rowSess.v41State()); err != nil {
		t.Fatalf("per-pick contraction: %v", err)
	}

	cases := []struct {
		name     string
		gate     string
		present  bool
		wantBind bool
	}{
		{name: "gate_unset_falls_back", present: false, wantBind: false},
		{name: "gate_zero_falls_back", gate: "0", present: true, wantBind: false},
		{name: "gate_one_routes_panel", gate: "1", present: true, wantBind: true},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			v41PanelTestEnv(t, "FAK_V41_PREFILL_EXPERT_PANEL", tc.gate, tc.present)
			fake := v41EnvQualifiedPanelFake{newV41PrefillPanelFake()}
			sess := &Session{M: m, Backend: fake, halW: map[string]compute.Tensor{}}
			bound := sess.v41ExpertPanelFunc() != nil
			if bound != tc.wantBind {
				t.Fatalf("panel bound=%v, want %v", bound, tc.wantBind)
			}
			got := make([][]float32, len(picks))
			if err := m.v41ContractRoutedGrouped(0, inputs, picks, &v41ProjScratch{}, m.Cfg, got, sess.v41State()); err != nil {
				t.Fatalf("grouped contraction: %v", err)
			}
			if tc.wantBind {
				if fake.dispatches != 3*8 {
					t.Fatalf("routed panel issued %d batched projections, want 24 (three per chunk over 8 chunks)", fake.dispatches)
				}
			} else {
				if fake.dispatches != 0 {
					t.Fatalf("gated-off ubatch issued %d batched projections, want 0", fake.dispatches)
				}
				if fake.v41HalSeamBackend.matmuls != 3*totalRows {
					t.Fatalf("fallback MatMul count=%d, want %d (per-row stream)", fake.v41HalSeamBackend.matmuls, 3*totalRows)
				}
			}
			for token := range want {
				for i := range want[token] {
					if math.Float32bits(got[token][i]) != math.Float32bits(want[token][i]) {
						t.Fatalf("token %d component %d: got %g != per-pick %g", token, i, got[token][i], want[token][i])
					}
				}
			}
		})
	}
}
