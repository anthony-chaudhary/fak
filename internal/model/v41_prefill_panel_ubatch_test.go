package model

import (
	"testing"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

// fak-test:runtime fast est=10ms lane=default
//
// TestV41PrefillPanelUbatchLadderCoversEveryRow checks the per-layer panel
// offer over the prefill ubatch ladder (512, 1024, 2048, 4096). One expert
// receiving a full ubatch of rows (the worst case for a single expert group in
// one layer) must plan bounded chunks that cover every row exactly once in
// original order, and a ubatch at or under the admission ceiling must offer the
// whole group as one panel.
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
//
// TestV41PrefillPanelQualifiedDeclinesWithoutBackendQualification checks the
// fallback gate: a nil backend and a CUDA backend that has not explicitly
// qualified the batched panel both decline, so the caller keeps the per-row
// stream byte-for-byte.
func TestV41PrefillPanelQualifiedDeclinesWithoutBackendQualification(t *testing.T) {
	if v41PrefillExpertPanelQualified(nil) {
		t.Fatal("nil backend qualified the prefill expert panel")
	}
	if v41PrefillExpertPanelQualified(v41PanelUnqualifiedCUDAStub{}) {
		t.Fatal("unqualified CUDA backend qualified the prefill expert panel")
	}
}

// v41PanelUnqualifiedCUDAStub stands in for a CUDA backend that has acquired
// the panel methods during development but has not qualified them for serving.
type v41PanelUnqualifiedCUDAStub struct{ compute.Backend }

func (v41PanelUnqualifiedCUDAStub) Name() string { return "cuda" }
