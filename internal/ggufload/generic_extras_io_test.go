package ggufload

import (
	"context"
	"errors"
	"math"
	"strings"
	"testing"
)

func TestParWeightUploaderMultiModel(t *testing.T) {
	families := []struct {
		name      string
		workers   int
		ringSlots int
		items     int
		chunk     int
	}{
		{name: "qwen3.8-27b", workers: 2, ringSlots: 2, items: 5, chunk: 16},
		{name: "deepseek-v4.1", workers: 4, ringSlots: 4, items: 7, chunk: 32},
	}

	for _, fam := range families {
		t.Run(fam.name, func(t *testing.T) {
			shardData := make([]byte, 256)
			for i := range shardData {
				shardData[i] = byte(i)
			}
			cfg := ParWeightUploadConfig{
				Workers:          fam.workers,
				RingSlots:        fam.ringSlots,
				ChunkBytes:       fam.chunk,
				MaxInflightBytes: 128,
				Advise:           func([][]byte) {},
				Populate:         func([]byte) error { return nil },
			}
			u := NewParWeightUploader([]MappedWeightShard{{Data: shardData}}, cfg)

			items := make([]ParWeightUploadItem, fam.items)
			for i := range items {
				start := i * 16
				items[i] = ParWeightUploadItem{
					Raw:        shardData[start : start+16],
					HeapCharge: 32,
				}
			}

			var order []int
			err := u.Run(
				context.Background(),
				items,
				func(_ context.Context, idx int, raw []byte) (any, error) {
					return idx*10 + int(raw[0]), nil
				},
				func(idx int, prepared any) error {
					want := idx*10 + idx*16
					if prepared.(int) != want {
						t.Fatalf("idx %d: got %v want %d", idx, prepared, want)
					}
					order = append(order, idx)
					return nil
				},
			)
			if err != nil {
				t.Fatalf("Run failed: %v", err)
			}
			if len(order) != fam.items {
				t.Fatalf("consumed %d items, want %d", len(order), fam.items)
			}
			for i, got := range order {
				if got != i {
					t.Fatalf("order[%d]=%d, want %d", i, got, i)
				}
			}

			var uploaded int
			if err := u.PrefetchAndUpload(context.Background(), items, func(int) error {
				uploaded++
				return nil
			}); err != nil {
				t.Fatalf("PrefetchAndUpload failed: %v", err)
			}
			if uploaded != fam.items {
				t.Fatalf("uploaded=%d want %d", uploaded, fam.items)
			}
		})
	}
}

func TestMmapReadaheadCursorMultiModel(t *testing.T) {
	families := []struct {
		name   string
		sizes  []int
		window int64
		chunk  int
	}{
		{name: "qwen3.8-sharded", sizes: []int{32, 48}, window: 32, chunk: 16},
		{name: "minimax-m4-single", sizes: []int{96}, window: 48, chunk: 24},
	}

	for _, fam := range families {
		t.Run(fam.name, func(t *testing.T) {
			payloads := make([][]byte, len(fam.sizes))
			total := 0
			for i, sz := range fam.sizes {
				payloads[i] = make([]byte, sz)
				total += sz
			}
			cur := NewMmapReadaheadCursor(payloads, fam.window, fam.chunk)
			if cur.Window() != fam.window {
				t.Fatalf("window=%d want %d", cur.Window(), fam.window)
			}
			due := cur.Due(0)
			if len(due) == 0 {
				t.Fatalf("expected initial due spans")
			}
			var gotBytes int
			for _, sp := range due {
				gotBytes += len(sp)
			}
			for !cur.Exhausted() {
				sp := cur.Take(int64(gotBytes))
				if sp == nil {
					t.Fatalf("expected next span at consumed=%d", gotBytes)
				}
				gotBytes += len(sp)
			}
			if gotBytes != total {
				t.Fatalf("total bytes=%d want %d", gotBytes, total)
			}
		})
	}
}

func TestDevicePlacementPlanMultiModel(t *testing.T) {
	families := []struct {
		name       string
		env        string
		dense      int64
		layerBytes []int64
		budget     int64
		wantRes    int
		wantCold   int
	}{
		{
			name:       "inkling2-mini",
			env:        "FAK_INKLING2_VRAM_BUDGET_BYTES",
			dense:      100,
			layerBytes: []int64{40, 40, 40, 40},
			budget:     190,
			wantRes:    2,
			wantCold:   2,
		},
		{
			name:       "minimax-m4",
			env:        "FAK_M4_VRAM_BUDGET_BYTES",
			dense:      200,
			layerBytes: []int64{50, 50, 50},
			budget:     350,
			wantRes:    3,
			wantCold:   0,
		},
	}

	for _, fam := range families {
		t.Run(fam.name, func(t *testing.T) {
			order := make([]int, len(fam.layerBytes))
			for i := range order {
				order[i] = i
			}
			spec := DeviceBudgetSpec{ModelFamily: fam.name, BudgetEnv: fam.env}
			resident, plan, err := PlanDevicePlacement(order, fam.layerBytes, fam.dense, fam.budget, spec)
			if err != nil {
				t.Fatalf("PlanDevicePlacement failed: %v", err)
			}
			if plan.ResidentLayers != fam.wantRes || plan.ColdLayers != fam.wantCold {
				t.Fatalf("got resident=%d cold=%d, want %d/%d", plan.ResidentLayers, plan.ColdLayers, fam.wantRes, fam.wantCold)
			}
			if len(resident) != len(fam.layerBytes) {
				t.Fatalf("resident len=%d want %d", len(resident), len(fam.layerBytes))
			}
			if !strings.Contains(plan.String(), fam.name+" placement:") {
				t.Fatalf("unexpected String(): %q", plan.String())
			}

			_, _, overErr := PlanDevicePlacement(order, fam.layerBytes, fam.dense, fam.dense-1, spec)
			var denseErr *DenseOverBudgetError
			if !errors.As(overErr, &denseErr) {
				t.Fatalf("expected DenseOverBudgetError, got %v", overErr)
			}
			if !strings.Contains(denseErr.Error(), fam.env) {
				t.Fatalf("expected env %q in error %q", fam.env, denseErr.Error())
			}

			resolved, err := ResolveDeviceBudget(nil, spec, func(k string) (string, bool) {
				if k == fam.env {
					return "512", true
				}
				return "", false
			})
			if err != nil || resolved != 512 {
				t.Fatalf("ResolveDeviceBudget=(%d, %v), want (512, nil)", resolved, err)
			}
		})
	}
}

func TestMoEPrefillPruneAndWindowsMultiModel(t *testing.T) {
	families := []struct {
		name        string
		numExperts  int
		topK        int
		windowSlots int
		tau         float64
		minK        int
	}{
		{name: "inkling2-256e-k8", numExperts: 256, topK: 8, windowSlots: 32, tau: 0.85, minK: 2},
		{name: "qwen3.8-flash-64e-k4", numExperts: 64, topK: 4, windowSlots: 16, tau: 0.80, minK: 2},
	}

	for _, fam := range families {
		t.Run(fam.name, func(t *testing.T) {
			tokens := 3
			ids := make([]int32, tokens*fam.topK)
			wts := make([]float32, tokens*fam.topK)
			for tok := 0; tok < tokens; tok++ {
				for j := 0; j < fam.topK; j++ {
					ids[tok*fam.topK+j] = int32((tok*17 + j*7) % fam.numExperts)
					wts[tok*fam.topK+j] = float32(math.Pow(0.25, float64(j)))
				}
			}
			beforeSum := make([]float64, tokens)
			for tok := 0; tok < tokens; tok++ {
				for j := 0; j < fam.topK; j++ {
					beforeSum[tok] += float64(wts[tok*fam.topK+j])
				}
			}

			kept, total := PruneMoEExpertsByMass(ids, wts, tokens, fam.topK, fam.tau, fam.minK)
			if total != tokens*fam.topK {
				t.Fatalf("total=%d want %d", total, tokens*fam.topK)
			}
			if kept < tokens*fam.minK || kept >= total {
				t.Fatalf("kept=%d out of expected range [%d, %d)", kept, tokens*fam.minK, total)
			}
			for tok := 0; tok < tokens; tok++ {
				var after float64
				for j := 0; j < fam.topK; j++ {
					after += float64(wts[tok*fam.topK+j])
				}
				if math.Abs(after-beforeSum[tok]) > 1e-4 {
					t.Fatalf("tok %d weight sum mismatch: got %f want %f", tok, after, beforeSum[tok])
				}
			}

			var liveIDs []int32
			for _, id := range ids {
				if id >= 0 {
					liveIDs = append(liveIDs, id)
				}
			}
			windows, maxPairs, err := PlanExpertWindows(liveIDs, fam.numExperts, fam.windowSlots)
			if err != nil {
				t.Fatalf("PlanExpertWindows failed: %v", err)
			}
			if len(windows) == 0 || maxPairs == 0 {
				t.Fatalf("expected non-empty windows, got %d maxPairs=%d", len(windows), maxPairs)
			}
			counted := 0
			for _, w := range windows {
				counted += len(w.Pairs)
				for _, eid := range w.IDs {
					if int(eid) < w.StartExp || int(eid) >= w.EndExp {
						t.Fatalf("expert %d outside window [%d,%d)", eid, w.StartExp, w.EndExp)
					}
				}
			}
			if counted != len(liveIDs) {
				t.Fatalf("counted=%d want %d", counted, len(liveIDs))
			}

			if _, _, err := PlanExpertWindows([]int32{int32(fam.numExperts)}, fam.numExperts, fam.windowSlots); err == nil {
				t.Fatalf("expected out-of-range error")
			}
		})
	}
}
