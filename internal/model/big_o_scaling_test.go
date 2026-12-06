package model

import (
	"fmt"
	"math"
	"math/rand"
	"slices"
	"sort"
	"testing"
)

func referenceDSATopKIndices(scores [][]float64, queryPositions, keyPositions []int, topK int) ([][]int, bool) {
	if topK <= 0 || len(scores) != len(queryPositions) || len(keyPositions) == 0 {
		return nil, false
	}
	out := make([][]int, len(scores))
	for qi, row := range scores {
		if len(row) != len(keyPositions) {
			return nil, false
		}
		type candidate struct {
			keyPos int
			score  float64
		}
		candidates := make([]candidate, 0, len(keyPositions))
		for ki, keyPos := range keyPositions {
			if keyPos > queryPositions[qi] {
				continue
			}
			score := row[ki]
			if math.IsNaN(score) {
				continue
			}
			candidates = append(candidates, candidate{keyPos: keyPos, score: score})
		}
		if len(candidates) == 0 {
			return nil, false
		}
		sort.SliceStable(candidates, func(i, j int) bool {
			if candidates[i].score == candidates[j].score {
				return candidates[i].keyPos < candidates[j].keyPos
			}
			return candidates[i].score > candidates[j].score
		})
		n := min(topK, len(candidates))
		out[qi] = make([]int, n)
		for i := 0; i < n; i++ {
			out[qi][i] = candidates[i].keyPos
		}
	}
	return out, true
}

func TestDSATopKIndicesParity(t *testing.T) {
	rng := rand.New(rand.NewSource(98765))
	cases := []struct {
		qLen int
		kSeq int
		topK int
	}{
		{6, 64, 8},
		{6, 64, 32},
		{6, 64, 80},
		{4, 257, 16},
		{3, 19, 5},
	}
	for _, tc := range cases {
		t.Run(fmt.Sprintf("Q%d_K%d_T%d", tc.qLen, tc.kSeq, tc.topK), func(t *testing.T) {
			keyPositions := make([]int, tc.kSeq)
			for i := range keyPositions {
				keyPositions[i] = i * 2
			}
			rng.Shuffle(len(keyPositions), func(i, j int) {
				keyPositions[i], keyPositions[j] = keyPositions[j], keyPositions[i]
			})
			queryPositions := make([]int, tc.qLen)
			scores := make([][]float64, tc.qLen)
			for qi := 0; qi < tc.qLen; qi++ {
				queryPositions[qi] = (tc.kSeq/2 + qi*10) * 2
				row := make([]float64, tc.kSeq)
				for ki := 0; ki < tc.kSeq; ki++ {
					switch rng.Intn(16) {
					case 0:
						row[ki] = math.NaN()
					case 1, 2, 3:
						row[ki] = float64(rng.Intn(4))
					default:
						row[ki] = rng.Float64()*20 - 10
					}
				}
				scores[qi] = row
			}
			got, gotOK := dsaTopKIndices(scores, queryPositions, keyPositions, tc.topK)
			want, wantOK := referenceDSATopKIndices(scores, queryPositions, keyPositions, tc.topK)
			if gotOK != wantOK {
				t.Fatalf("ok mismatch: got=%v want=%v", gotOK, wantOK)
			}
			for qi := range want {
				if !slices.Equal(got[qi], want[qi]) {
					t.Fatalf("row %d mismatch:\ngot:  %v\nwant: %v", qi, got[qi], want[qi])
				}
			}
		})
	}
}

func referenceInkling2TopK(v []float32, k int) []int {
	if k <= 0 || len(v) == 0 {
		return nil
	}
	if k > len(v) {
		k = len(v)
	}
	idx := make([]int, 0, k)
	used := make([]bool, len(v))
	for n := 0; n < k; n++ {
		best := -1
		for i, x := range v {
			if !used[i] && (best < 0 || x > v[best]) {
				best = i
			}
		}
		if best < 0 {
			break
		}
		used[best] = true
		idx = append(idx, best)
	}
	return idx
}

func TestInkling2TopKParity(t *testing.T) {
	rng := rand.New(rand.NewSource(54321))
	for _, tc := range []struct{ n, k int }{{64, 4}, {64, 32}, {64, 80}, {257, 16}, {1, 1}} {
		t.Run(fmt.Sprintf("N%d_K%d", tc.n, tc.k), func(t *testing.T) {
			v := make([]float32, tc.n)
			for i := range v {
				if rng.Intn(5) == 0 {
					v[i] = float32(rng.Intn(4))
				} else {
					v[i] = float32(rng.Float64()*20 - 10)
				}
			}
			got := inkling2TopK(v, tc.k)
			want := referenceInkling2TopK(v, tc.k)
			if !slices.Equal(got, want) {
				t.Fatalf("got %v want %v", got, want)
			}
		})
	}
}

func TestParseV4ExpertIdentityParity(t *testing.T) {
	valid := []struct {
		name  string
		layer int
		exp   int
	}{
		{"model.layers.0.mlp.experts.3.gate_proj.weight", 0, 3},
		{"layers.12.ffn.experts.45.up_proj.weight", 12, 45},
		{"model.layers.7.ffn.experts.0.down_proj.scale", 7, 0},
	}
	for _, tc := range valid {
		l, e, err := parseV4ExpertIdentity(tc.name)
		if err != nil || l != tc.layer || e != tc.exp {
			t.Fatalf("parseV4ExpertIdentity(%q) = (%d, %d, %v), want (%d, %d, nil)", tc.name, l, e, err, tc.layer, tc.exp)
		}
	}
	invalid := []string{
		"",
		"model.layers.0.mlp.experts.3.weight",
		"model.layers.-1.mlp.experts.3.gate_proj.weight",
		"model.layers.0.mlp.experts.-1.gate_proj.weight",
		"model.layers.abc.mlp.experts.3.gate_proj.weight",
		"model.layers.0.attn.experts.3.gate_proj.weight",
		"layers.0.mlp.experts..gate_proj.weight",
	}
	for _, name := range invalid {
		if _, _, err := parseV4ExpertIdentity(name); err == nil {
			t.Fatalf("parseV4ExpertIdentity(%q) succeeded, want error", name)
		}
	}
}

func BenchmarkDSATopKIndices(b *testing.B) {
	sizes := []int{256, 2048, 16384}
	const qLen = 8
	const topK = 16
	for _, kSeq := range sizes {
		b.Run(fmt.Sprintf("K_%d", kSeq), func(b *testing.B) {
			rng := rand.New(rand.NewSource(42))
			keyPositions := make([]int, kSeq)
			for i := range keyPositions {
				keyPositions[i] = i
			}
			queryPositions := make([]int, qLen)
			scores := make([][]float64, qLen)
			for qi := 0; qi < qLen; qi++ {
				queryPositions[qi] = kSeq - 1
				row := make([]float64, kSeq)
				for ki := 0; ki < kSeq; ki++ {
					row[ki] = rng.Float64()*20 - 10
				}
				scores[qi] = row
			}
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				out, ok := dsaTopKIndices(scores, queryPositions, keyPositions, topK)
				if !ok || len(out) != qLen {
					b.Fatalf("unexpected failure")
				}
			}
		})
	}
}

func BenchmarkInkling2TopK(b *testing.B) {
	sizes := []int{256, 2048, 16384}
	const topK = 16
	for _, vLen := range sizes {
		b.Run(fmt.Sprintf("V_%d", vLen), func(b *testing.B) {
			rng := rand.New(rand.NewSource(42))
			logits := make([]float32, vLen)
			for i := range logits {
				logits[i] = float32(rng.Float64()*20 - 10)
			}
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				out := inkling2TopK(logits, topK)
				if len(out) != topK {
					b.Fatalf("unexpected len %d", len(out))
				}
			}
		})
	}
}

func BenchmarkPlanV4ExpertBatch(b *testing.B) {
	sizes := []int{16, 64, 256}
	for _, numExperts := range sizes {
		b.Run(fmt.Sprintf("E_%d", numExperts), func(b *testing.B) {
			entries := make(map[string]stEntry, numExperts*3*4)
			for l := 0; l < 4; l++ {
				for e := 0; e < numExperts; e++ {
					for _, proj := range []string{"gate_proj", "up_proj", "down_proj"} {
						name := fmt.Sprintf("model.layers.%d.mlp.experts.%d.%s.weight", l, e, proj)
						entries[name] = stEntry{
							Dtype:       "BF16",
							Shape:       []int{4, 4},
							DataOffsets: []int{0, 32},
						}
					}
				}
			}
			src := &v4ExpertSource{
				file:    &safetensorsFile{dataBase: 0, size: 1024},
				entries: entries,
			}
			selected := []int{0, numExperts / 4, numExperts / 2, numExperts - 1}
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				plan, err := src.planV4ExpertBatch(2, selected, 1<<30)
				if err != nil || len(plan.Groups) != len(selected) {
					b.Fatalf("unexpected plan err=%v", err)
				}
			}
		})
	}
}
