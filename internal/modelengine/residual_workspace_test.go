package modelengine

import (
	"math"
	"testing"
)

func TestResidualWorkspaceContiguousAndPipeline(t *testing.T) {
	ws, err := NewResidualWorkspace(ResidualWorkspaceConfig{
		HiddenElems:        4,
		AttnOutElems:       4,
		ProjOutElems:       4,
		MoEOutElems:        4,
		NormOutElems:       4,
		RouterScratchElems: 4,
		AlignElems:         8,
	})
	if err != nil {
		t.Fatalf("NewResidualWorkspace failed: %v", err)
	}
	if ws.BackingLen() != 5*8+4 {
		t.Fatalf("unexpected aligned backing length %d", ws.BackingLen())
	}

	// Mutating one stage view must not alias any other stage view.
	for i := range ws.Hidden {
		ws.Hidden[i] = float32(i + 1)
	}
	for i := range ws.MoEOut {
		if ws.MoEOut[i] != 0 {
			t.Fatalf("unexpected aliasing into MoEOut[%d]=%v", i, ws.MoEOut[i])
		}
	}

	receipt, err := RunDecodeLayerPipeline(ws, DecodeLayerHooks{
		Attention: func(w *ResidualWorkspace) error {
			for i := range w.AttnOut {
				w.AttnOut[i] = 1.0
			}
			return nil
		},
		Router: func(w *ResidualWorkspace) error {
			for i := range w.RouterScratch {
				w.RouterScratch[i] = 0.5
			}
			return nil
		},
		Projections: func(w *ResidualWorkspace) error {
			for i := range w.ProjOut {
				w.ProjOut[i] = w.AttnOut[i] * 2.0
			}
			return nil
		},
		MoE: func(w *ResidualWorkspace) error {
			for i := range w.MoEOut {
				w.MoEOut[i] = w.ProjOut[i] * w.RouterScratch[i]
			}
			return nil
		},
		NormWeight: []float32{1, 1, 1, 1},
		NormEps:    1e-6,
	})
	if err != nil {
		t.Fatalf("RunDecodeLayerPipeline failed: %v", err)
	}
	if !receipt.RouterOverlapped || !receipt.BarrierSynced || !receipt.FusedNormApplied {
		t.Fatalf("unexpected pipeline receipt: %+v", receipt)
	}

	// Hidden was [1,2,3,4], MoEOut was [1,1,1,1] -> fused sum [2,3,4,5].
	// RMS = sqrt((4+9+16+25)/4 + 1e-6) = sqrt(13.500001).
	wantRMS := math.Sqrt(13.5 + 1e-6)
	for i, wantVal := range []float64{2, 3, 4, 5} {
		want := float32(wantVal / wantRMS)
		if math.Abs(float64(ws.NormOut[i]-want)) > 1e-5 {
			t.Fatalf("NormOut[%d] = %v, want %v", i, ws.NormOut[i], want)
		}
	}
}
