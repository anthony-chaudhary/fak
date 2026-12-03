package quantmatrix

import (
	"math"
	"testing"
)

func TestModelOptimizer19ExternalDraftVocabSwap(t *testing.T) {
	draftEmbed := [][]float64{
		{1.0, 2.0}, // 0: BOS in draft
		{3.0, 4.0}, // 1: EOS in draft
		{5.0, 6.0}, // 2: token A
		{7.0, 8.0}, // 3: unmapped
	}
	// Map token A (draft 2) -> target 1; leave BOS/EOS unmapped in draftToTarget so specials retarget them.
	draftToTarget := []int{-1, -1, 1, -1}
	draftSpecials := map[string]int{"bos": 0, "eos": 1}
	targetSpecials := map[string]int{"bos": 0, "eos": 4}

	aligned, report, err := AlignDraftVocab(draftEmbed, draftToTarget, 6, draftSpecials, targetSpecials, 42)
	if err != nil {
		t.Fatalf("AlignDraftVocab failed: %v", err)
	}
	if len(aligned) != 6 {
		t.Fatalf("expected 6 target rows, got %d", len(aligned))
	}
	if report.CopiedRows != 1 || report.RetargetedSpecials != 2 || report.StatisticFilledRows != 3 {
		t.Fatalf("unexpected report: %+v", report)
	}
	// Check copied row 1 <- draft 2.
	if aligned[1][0] != 5.0 || aligned[1][1] != 6.0 {
		t.Fatalf("unexpected copied row 1: %v", aligned[1])
	}
	// Check retargeted specials: bos -> 0, eos -> 4.
	if aligned[0][0] != 1.0 || aligned[0][1] != 2.0 {
		t.Fatalf("unexpected bos row 0: %v", aligned[0])
	}
	if aligned[4][0] != 3.0 || aligned[4][1] != 4.0 {
		t.Fatalf("unexpected eos row 4: %v", aligned[4])
	}
	// Check statistic-filled rows are finite and deterministic with the same seed.
	aligned2, _, err := AlignDraftVocab(draftEmbed, draftToTarget, 6, draftSpecials, targetSpecials, 42)
	if err != nil {
		t.Fatalf("second AlignDraftVocab failed: %v", err)
	}
	for _, idx := range []int{2, 3, 5} {
		for d := 0; d < 2; d++ {
			if math.IsNaN(aligned[idx][d]) || math.IsInf(aligned[idx][d], 0) {
				t.Fatalf("non-finite statistic-filled value at [%d][%d]", idx, d)
			}
			if aligned[idx][d] != aligned2[idx][d] {
				t.Fatalf("non-deterministic fill at [%d][%d]", idx, d)
			}
		}
	}
}

func TestModelOptimizer19VocabSwapErrors(t *testing.T) {
	if _, _, err := AlignDraftVocab(nil, nil, 4, nil, nil, 1); err == nil {
		t.Fatal("expected error for empty draftEmbed")
	}
	if _, _, err := AlignDraftVocab([][]float64{{1, 2}}, []int{0}, 2, map[string]int{"bos": 0}, map[string]int{"bos": 9}, 1); err == nil {
		t.Fatal("expected error for out-of-range target special")
	}
}
