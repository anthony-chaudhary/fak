package model

import (
	"testing"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

// fak-test:runtime fast est=10ms lane=default
func TestV41PrefillPanelUbatchLadderCoversEveryRow(t *testing.T) {
	cap := compute.V41PrefillExpertPanelMaxRows
	for _, ubatch := range []int{512, 1024, 2048, 4096} {
		rows := make([]v41ExpertRow, ubatch)
		for i := range rows {
			rows[i] = v41ExpertRow{Token: i, Slot: 0}
		}
		chunks := v41PlanPrefillExpertPanelChunks(rows, cap)
		next := 0
		for i, chunk := range chunks {
			if len(chunk) < 2 || len(chunk) > cap {
				t.Fatalf("ubatch %d chunk %d holds %d rows outside 2..%d", ubatch, i, len(chunk), cap)
			}
			for _, r := range chunk {
				if r.Token != next {
					t.Fatalf("ubatch %d: row %d offered out of order (got token %d)", ubatch, next, r.Token)
				}
				next++
			}
		}
		if next != ubatch {
			t.Fatalf("ubatch %d: planned %d rows, want every row offered exactly once", ubatch, next)
		}
		if ubatch <= cap && len(chunks) != 1 {
			t.Fatalf("ubatch %d within cap %d planned %d panels, want one whole-group panel", ubatch, cap, len(chunks))
		}
		if ubatch == 4096 && len(chunks) != 2 {
			t.Fatalf("ubatch 4096 planned %d panels, want two panels of %d rows", len(chunks), cap)
		}
	}
}

// fak-test:runtime fast est=1ms lane=default
func TestV41PrefillPanelQualifiedDeclinesWithoutBackendQualification(t *testing.T) {
	if v41PrefillExpertPanelQualified(nil) {
		t.Fatal("nil backend qualified the prefill expert panel")
	}
	if v41PrefillExpertPanelQualified(v41PanelUnqualifiedCUDAStub{}) {
		t.Fatal("unqualified CUDA backend qualified the prefill expert panel")
	}
}

type v41PanelUnqualifiedCUDAStub struct{ compute.Backend }

func (v41PanelUnqualifiedCUDAStub) Name() string { return "cuda" }
