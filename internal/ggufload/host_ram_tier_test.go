package ggufload

import (
	"bytes"
	"errors"
	"sync/atomic"
	"testing"
)

func TestHostRAMKVTierMultiModelFamilies(t *testing.T) {
	const gib = int64(1) << 30
	families := []struct {
		name           string
		budgetEnv      string
		modelTag       string
		order          []int
		resident       []bool
		hostLayerBytes []int64
		total          int64
		avail          int64
		wantRAMLayers  int
		wantNVMeLayers int
	}{
		{
			name:           "inkling2-looped-moe",
			budgetEnv:      "FAK_INKLING2_RAM_BUDGET_BYTES",
			modelTag:       "inkling2",
			order:          []int{0, 1, 2, 3},
			resident:       []bool{true, false, false, false},
			hostLayerBytes: []int64{4 * gib, 4 * gib, 4 * gib, 4 * gib},
			total:          20 * gib,
			avail:          13 * gib,
			wantRAMLayers:  2,
			wantNVMeLayers: 1,
		},
		{
			name:           "qwen38-gqa-moe",
			budgetEnv:      "FAK_QWEN38_RAM_BUDGET_BYTES",
			modelTag:       "qwen38",
			order:          []int{3, 2, 1, 0},
			resident:       []bool{false, false, true, false},
			hostLayerBytes: []int64{3 * gib, 5 * gib, 3 * gib, 3 * gib},
			total:          20 * gib,
			avail:          12 * gib,
			wantRAMLayers:  2,
			wantNVMeLayers: 1,
		},
	}

	for _, tc := range families {
		t.Run(tc.name, func(t *testing.T) {
			tier := HostRAMKVTier{
				Config: HostRAMConfig{
					BudgetEnv:   tc.budgetEnv,
					ModelTag:    tc.modelTag,
					HeadroomMin: HostRAMHeadroomMin,
					HeadroomPct: HostRAMHeadroomPct,
					Probe:       func() (int64, int64, bool) { return tc.total, tc.avail, true },
					Lookup:      func(string) (string, bool) { return "", false },
				},
			}
			info, err := tier.Budget()
			if err != nil {
				t.Fatalf("Budget: %v", err)
			}
			pl := tier.Plan(tc.order, tc.resident, tc.hostLayerBytes, info)
			if pl.RAMLayers != tc.wantRAMLayers || pl.NVMeLayers != tc.wantNVMeLayers {
				t.Fatalf("Plan = %+v, want RAMLayers=%d NVMeLayers=%d", pl, tc.wantRAMLayers, tc.wantNVMeLayers)
			}
			if pl.RAMBytes > info.Budget {
				t.Fatalf("RAMBytes %d exceeds budget %d", pl.RAMBytes, info.Budget)
			}
			if pl.RAMNeededForAllBytes <= 0 {
				t.Fatalf("RAMNeededForAllBytes = %d, want > 0", pl.RAMNeededForAllBytes)
			}
			clamped := ApplyHostRAMCgroupClamp(info, true, HostRAMHeadroomMin, HostRAMHeadroomPct)
			if !clamped.CgroupClamped || clamped.Total != tc.avail {
				t.Fatalf("ApplyHostRAMCgroupClamp = %+v", clamped)
			}
		})
	}
}

func TestHostRAMPrefetcherLifecycle(t *testing.T) {
	var sink atomic.Uint64
	var log bytes.Buffer
	closed := false
	regions := [][]byte{make([]byte, 8192), make([]byte, 4096)}
	regions[0][0] = 7
	regions[1][0] = 9
	pf := StartHostRAMPrefetch(
		regions,
		true,
		&log,
		"qwen38",
		"FAK_HOST_RAM_MLOCK",
		nil,
		func([]byte) error { return errors.New("eperm") },
		&sink,
		closerFunc(func() error { closed = true; return nil }),
	)
	if err := pf.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}
	if !closed {
		t.Fatalf("expected underlying closer to be closed")
	}
	if pf.TouchedBytes() < 0 {
		t.Fatalf("TouchedBytes = %d, want >= 0", pf.TouchedBytes())
	}
}

type closerFunc func() error

func (f closerFunc) Close() error { return f() }
