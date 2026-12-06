package compute

import (
	"fmt"
	"math"
	"math/rand"
	"slices"
	"sort"
	"testing"
)

func referenceDFly2TopK(logits []float32, keyLen, topK int) []int32 {
	queryLen := len(logits) / keyLen
	out := make([]int32, queryLen*topK)
	for i := range out {
		out[i] = -1
	}
	type scoredKey struct {
		idx   int
		score float32
	}
	negInf := float32(math.Inf(-1))
	for qi := 0; qi < queryLen; qi++ {
		var cands []scoredKey
		row := logits[qi*keyLen : (qi+1)*keyLen]
		for ki, v := range row {
			if v > negInf && !math.IsNaN(float64(v)) {
				cands = append(cands, scoredKey{idx: ki, score: v})
			}
		}
		sort.Slice(cands, func(i, j int) bool {
			if cands[i].score != cands[j].score {
				return cands[i].score > cands[j].score
			}
			return cands[i].idx < cands[j].idx
		})
		limit := min(topK, len(cands))
		for j := 0; j < limit; j++ {
			out[qi*topK+j] = int32(cands[j].idx)
		}
	}
	return out
}

func TestDFly2TopKFromIndexerLogitsParity(t *testing.T) {
	rng := rand.New(rand.NewSource(12345))
	cases := []struct {
		qLen   int
		keyLen int
		topK   int
	}{
		{4, 64, 8},
		{4, 64, 32},
		{4, 64, 80},
		{3, 257, 16},
		{2, 17, 5},
		{2, 1, 1},
	}
	negInf := float32(math.Inf(-1))
	nan32 := float32(math.NaN())
	for _, tc := range cases {
		t.Run(fmt.Sprintf("Q%d_K%d_T%d", tc.qLen, tc.keyLen, tc.topK), func(t *testing.T) {
			logits := make([]float32, tc.qLen*tc.keyLen)
			for i := range logits {
				r := rng.Intn(20)
				switch r {
				case 0:
					logits[i] = negInf
				case 1:
					logits[i] = nan32
				case 2, 3, 4:
					logits[i] = float32(rng.Intn(5))
				default:
					logits[i] = float32(rng.Float64()*20 - 10)
				}
			}
			got, err := DFly2TopKFromIndexerLogits(logits, tc.keyLen, tc.topK)
			if err != nil {
				t.Fatalf("DFly2TopKFromIndexerLogits error: %v", err)
			}
			want := referenceDFly2TopK(logits, tc.keyLen, tc.topK)
			if !slices.Equal(got, want) {
				t.Fatalf("mismatch:\ngot:  %v\nwant: %v", got, want)
			}
		})
	}
}

func BenchmarkDFly2TopKFromIndexerLogits(b *testing.B) {
	sizes := []int{256, 2048, 16384}
	const qLen = 8
	const topK = 16
	for _, kSeq := range sizes {
		b.Run(fmt.Sprintf("K_%d", kSeq), func(b *testing.B) {
			rng := rand.New(rand.NewSource(42))
			logits := make([]float32, qLen*kSeq)
			for i := range logits {
				logits[i] = float32(rng.Float64()*20 - 10)
			}
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				out, err := DFly2TopKFromIndexerLogits(logits, kSeq, topK)
				if err != nil || len(out) != qLen*topK {
					b.Fatalf("unexpected err=%v len=%d", err, len(out))
				}
			}
		})
	}
}
