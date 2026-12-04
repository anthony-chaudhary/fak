package model

import (
	"math"
	"testing"
)

func TestMiniMaxM4DSparkTapFuse(t *testing.T) {
	taps := [][]float32{
		{0.5, -1.25, 2.0, 0.75, -0.5, 1.5, -2.0, 0.25},
		{-0.25, 0.75, -1.5, 1.25, 0.5, -0.75, 1.0, 0.5},
		{1.0, 0.5, 0.25, -0.5, 1.25, -0.25, 0.5, -1.0},
		{0.125, -0.375, 0.625, 0.25, -0.75, 0.5, -0.125, 0.875},
	}
	alphas := []float32{0.4, 0.3, 0.2, 0.1}
	normWeight := []float32{1.1, 0.9, 1.2, 0.8, 1.05, 0.95, 1.15, 0.85}
	eps := float32(1e-6)

	refFuse := func(gain1p bool) []float64 {
		n := len(normWeight)
		fused := make([]float64, n)
		var ss float64
		for i := 0; i < n; i++ {
			var v float64
			for ti := range taps {
				v += float64(alphas[ti]) * float64(taps[ti][i])
			}
			fused[i] = v
			ss += v * v
		}
		invRMS := 1.0 / math.Sqrt(ss/float64(n)+float64(eps))
		out := make([]float64, n)
		for i := 0; i < n; i++ {
			w := float64(normWeight[i])
			if gain1p {
				w = 1.0 + w
			}
			out[i] = fused[i] * invRMS * w
		}
		return out
	}

	for _, gain1p := range []bool{false, true} {
		got := FuseDSparkTaps(taps, alphas, normWeight, eps, gain1p)
		want := refFuse(gain1p)
		if len(got) != len(want) {
			t.Fatalf("gain1p=%v len=%d want=%d", gain1p, len(got), len(want))
		}
		var maxAbsDiff float64
		for i := range got {
			diff := math.Abs(float64(got[i]) - want[i])
			if diff > maxAbsDiff {
				maxAbsDiff = diff
			}
		}
		if maxAbsDiff >= 1e-6 {
			t.Fatalf("gain1p=%v maxAbsDiff=%g >= 1e-6", gain1p, maxAbsDiff)
		}
	}
}

func TestMiniMaxM4DSparkLosslessVerify(t *testing.T) {
	if NumDraftLayers != 5 {
		t.Fatalf("NumDraftLayers=%d want=5", NumDraftLayers)
	}

	d := NewM4DSparkDraft()
	if d.NumLayers != 5 {
		t.Fatalf("d.NumLayers=%d want=5", d.NumLayers)
	}

	vocab := 8
	makeLogits := func(winner int) []float32 {
		l := make([]float32, vocab)
		for i := range l {
			l[i] = -1.0
		}
		l[winner] = 5.0
		return l
	}

	ctxHidden := [][]float32{{0.1, 0.2}, {0.3, 0.4}}

	t.Run("full_accept", func(t *testing.T) {
		targetSeq := []int{3, 1, 6, 2}
		draft := d.Propose(ctxHidden, 3, func(pos int, prevTok int) []float32 {
			return makeLogits(targetSeq[pos-len(ctxHidden)])
		})
		accepted, bonusTok, acceptCount := d.VerifyDSparkDraft(draft, func(tokens []int) [][]float32 {
			out := make([][]float32, len(tokens)+1)
			for i := range out {
				out[i] = makeLogits(targetSeq[i])
			}
			return out
		})
		if acceptCount != 3 || len(accepted) != 3 || bonusTok != targetSeq[3] {
			t.Fatalf("full_accept got (%v, %d, %d) want (%v, %d, 3)", accepted, bonusTok, acceptCount, targetSeq[:3], targetSeq[3])
		}
		got := append(append([]int{}, accepted...), bonusTok)
		for i := range targetSeq {
			if got[i] != targetSeq[i] {
				t.Fatalf("full_accept token[%d]=%d want=%d", i, got[i], targetSeq[i])
			}
		}
	})

	t.Run("partial_accept", func(t *testing.T) {
		draftSeq := []int{4, 7, 2, 5}
		targetSeq := []int{4, 7, 0, 5, 1}
		draft := d.Propose(ctxHidden, 4, func(pos int, prevTok int) []float32 {
			return makeLogits(draftSeq[pos-len(ctxHidden)])
		})
		accepted, bonusTok, acceptCount := d.VerifyDSparkDraft(draft, func(tokens []int) [][]float32 {
			out := make([][]float32, len(tokens)+1)
			for i := range out {
				out[i] = makeLogits(targetSeq[i])
			}
			return out
		})
		if acceptCount != 2 || len(accepted) != 2 || bonusTok != 0 {
			t.Fatalf("partial_accept got (%v, %d, %d) want ([4 7], 0, 2)", accepted, bonusTok, acceptCount)
		}
		got := append(append([]int{}, accepted...), bonusTok)
		for i := range got {
			if got[i] != targetSeq[i] {
				t.Fatalf("partial_accept token[%d]=%d want=%d", i, got[i], targetSeq[i])
			}
		}
	})

	t.Run("zero_accept", func(t *testing.T) {
		draftSeq := []int{1, 2, 3}
		targetSeq := []int{6, 2, 3, 4}
		draft := d.Propose(ctxHidden, 3, func(pos int, prevTok int) []float32 {
			return makeLogits(draftSeq[pos-len(ctxHidden)])
		})
		accepted, bonusTok, acceptCount := d.VerifyDSparkDraft(draft, func(tokens []int) [][]float32 {
			out := make([][]float32, len(tokens)+1)
			for i := range out {
				out[i] = makeLogits(targetSeq[i])
			}
			return out
		})
		if acceptCount != 0 || len(accepted) != 0 || bonusTok != 6 {
			t.Fatalf("zero_accept got (%v, %d, %d) want ([], 6, 0)", accepted, bonusTok, acceptCount)
		}
	})

	wantRate := 5.0 / 10.0
	if d.Stats.Proposals != 3 || d.Stats.Drafted != 10 || d.Stats.Accepted != 5 {
		t.Fatalf("stats=%+v want Proposals=3 Drafted=10 Accepted=5", d.Stats)
	}
	if math.Abs(d.Stats.AcceptanceRate()-wantRate) > 1e-12 {
		t.Fatalf("AcceptanceRate=%g want=%g", d.Stats.AcceptanceRate(), wantRate)
	}
}
