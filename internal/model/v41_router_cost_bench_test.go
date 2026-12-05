package model

import (
	"encoding/json"
	"math/rand"
	"reflect"
	"testing"
)

func v41RouterPartialTopKIndices(choice []float32, k int) []int {
	return v4PartialTopKIndices(choice, k)
}

func TestV41RouterCostTopKSetEquality(t *testing.T) {
	if v4BitonicTopKEnabled() {
		t.Fatal("reference arm must run with the bitonic top-k seam undeclared")
	}

	rng := rand.New(rand.NewSource(12992))
	fixtures := map[string][]float32{}
	for sample := 0; sample < 8; sample++ {
		choice := make([]float32, V41RouterExperts)
		for i := range choice {
			choice[i] = rng.Float32()
		}
		fixtures["seeded_uniform_"+string(rune('a'+sample))] = choice
	}

	allEqual := make([]float32, V41RouterExperts)
	for i := range allEqual {
		allEqual[i] = 2.5
	}
	fixtures["all_equal"] = allEqual

	twoTier := make([]float32, V41RouterExperts)
	for i := range twoTier {
		if i%3 == 0 {
			twoTier[i] = 7
		} else {
			twoTier[i] = 1
		}
	}
	fixtures["two_tier_repeats"] = twoTier

	boundaryTie := make([]float32, V41RouterExperts)
	for i := range boundaryTie {
		boundaryTie[i] = float32(i % 5)
	}
	fixtures["mod5_repeats"] = boundaryTie

	for name, choice := range fixtures {
		t.Run(name, func(t *testing.T) {
			ref := v4TopKIndices(choice, V41RouterTopK)[:V41RouterTopK]
			got := v41RouterPartialTopKIndices(choice, V41RouterTopK)
			if !reflect.DeepEqual(got, ref) {
				t.Fatalf("partial-select order %v != reference top-k %v", got, ref)
			}
		})
	}

	small := []float32{3, 1, 3, 2}
	for _, k := range []int{0, -1, len(small) + 4} {
		ref := v4TopKIndices(small, k)
		got := v41RouterPartialTopKIndices(small, k)
		if !reflect.DeepEqual(got, ref) {
			t.Fatalf("degenerate k=%d partial %v != reference %v", k, got, ref)
		}
	}
}

type v41RouterCostReceipt struct {
	Schema          string  `json:"schema"`
	Experts         int     `json:"experts"`
	TopK            int     `json:"topk"`
	FullSortNs      int64   `json:"full_sort_ns"`
	PartialSelectNs int64   `json:"partial_select_ns"`
	Ratio           float64 `json:"ratio"`
}

func v41RouterCostReceiptFrom(fullSortNs, partialSelectNs int64) v41RouterCostReceipt {
	receipt := v41RouterCostReceipt{
		Schema:          "fak/router-cost-ab/1",
		Experts:         V41RouterExperts,
		TopK:            V41RouterTopK,
		FullSortNs:      fullSortNs,
		PartialSelectNs: partialSelectNs,
	}
	if fullSortNs > 0 {
		receipt.Ratio = float64(partialSelectNs) / float64(fullSortNs)
	}
	return receipt
}

func BenchmarkV41RouterTopKCostE384(b *testing.B) {
	const E, K = V41RouterExperts, V41RouterTopK
	rng := rand.New(rand.NewSource(12992))
	choice := make([]float32, E)
	for i := range choice {
		choice[i] = rng.Float32()
	}

	var fullNs, partialNs int64
	b.Run("reference_full_sort", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			_ = v4TopKIndices(choice, K)
		}
		if b.N > 0 {
			fullNs = b.Elapsed().Nanoseconds() / int64(b.N)
		}
	})
	b.Run("partial_select", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			_ = v41RouterPartialTopKIndices(choice, K)
		}
		if b.N > 0 {
			partialNs = b.Elapsed().Nanoseconds() / int64(b.N)
		}
	})

	if receipt, err := json.Marshal(v41RouterCostReceiptFrom(fullNs, partialNs)); err == nil {
		b.Logf("%s", receipt)
	}
}
