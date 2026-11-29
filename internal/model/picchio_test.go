// SPDX-License-Identifier: Apache-2.0

package model

import (
	"math"
	"slices"
	"testing"
)

func TestPicchioI3GS64RoundTripAndMatMul(t *testing.T) {
	const rows, cols = 2, 64
	w := make([]float32, rows*cols)
	x := make([]float32, cols)
	for i := 0; i < cols; i++ {
		w[i] = float32((i%7)-3) * 0.5
		w[cols+i] = float32((i%5)-2) * 0.25
		x[i] = 0.5
	}

	planes, scales, err := QuantizeI3GS64(w, rows, cols)
	if err != nil {
		t.Fatalf("QuantizeI3GS64: %v", err)
	}
	if len(planes) != rows*PicchioI3GroupBytes || len(scales) != rows {
		t.Fatalf("unexpected quantized sizes planes=%d scales=%d", len(planes), len(scales))
	}

	got, err := MatMulI3GS64(planes, scales, x, rows, cols)
	if err != nil {
		t.Fatalf("MatMulI3GS64: %v", err)
	}
	deq, err := DequantizeI3GS64(planes, scales, rows, cols)
	if err != nil {
		t.Fatalf("DequantizeI3GS64: %v", err)
	}
	for r := 0; r < rows; r++ {
		var ref float32
		for c := 0; c < cols; c++ {
			ref += deq[r*cols+c] * x[c]
		}
		if math.Abs(float64(got[r]-ref)) > 1e-4 {
			t.Fatalf("row %d matmul got=%v want=%v", r, got[r], ref)
		}
	}
}

func TestPicchioBatchPlanPrefetchAndGroupedTeams(t *testing.T) {
	plan, err := PlanExpertStreamingBatch(
		[]int{2, 5, 6},
		map[int]bool{1: true, 2: true, 3: true, 4: true},
		map[int]bool{1: true}, // 1 is loading -> cannot evict
		[]int{1, 3, 4, 2},
		4,
	)
	if err != nil {
		t.Fatalf("PlanExpertStreamingBatch: %v", err)
	}
	if !slices.Equal(plan.Hits, []int{2}) || !slices.Equal(plan.Misses, []int{5, 6}) || !slices.Equal(plan.Victims, []int{3, 4}) {
		t.Fatalf("unexpected batch plan: %+v", plan)
	}

	gate := NextLayerPrefetchGate{MinAccuracy: 0.70}
	if !gate.ShouldPrefetch() {
		t.Fatal("expected prefetch enabled during warmup")
	}
	gate.Observe([]int{1, 2, 3, 4}, []int{1, 9, 8, 7}) // 1/4 = 0.25 < 0.70
	if gate.ShouldPrefetch() {
		t.Fatal("expected prefetch disabled below MinAccuracy")
	}

	teams, err := PlanGroupedDecodeTeams([]int{7, 3, 7, 1, 5}, 2)
	if err != nil {
		t.Fatalf("PlanGroupedDecodeTeams: %v", err)
	}
	if !slices.Equal(teams[0].ExpertIDs, []int{1, 5}) || !slices.Equal(teams[1].ExpertIDs, []int{3, 7}) {
		t.Fatalf("unexpected teams: %+v", teams)
	}
}

func TestPicchioFlatIndexAndDirectIOPolicy(t *testing.T) {
	idx, err := NewFlatExpertIndex([]FlatExpertLoc{
		{Layer: 0, ExpertID: 3, Offset: 4096, Len: 3000, PaddedLen: 4096, Hash: 0xabc},
	})
	if err != nil {
		t.Fatalf("NewFlatExpertIndex: %v", err)
	}
	if loc, ok := idx.Lookup(0, 3); !ok || loc.Offset != 4096 {
		t.Fatalf("Lookup failed: ok=%v loc=%+v", ok, loc)
	}

	pol := DirectIOPolicy{PreferDirect: true, SectorBytes: 4096}
	if direct, err := pol.SelectReadMode(4096, 8192); err != nil || !direct {
		t.Fatalf("expected direct I/O for aligned read, got (%v, %v)", direct, err)
	}
	if direct, err := pol.SelectReadMode(512, 4096); err != nil || direct {
		t.Fatalf("expected buffered fallback for unaligned read, got (%v, %v)", direct, err)
	}
}
