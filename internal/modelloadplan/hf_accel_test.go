// SPDX-License-Identifier: Apache-2.0

package modelloadplan

import (
	"errors"
	"fmt"
	"slices"
	"testing"
)

func TestHFAccelBatchSearchAndOOMClassifier(t *testing.T) {
	if !ShouldReduceBatchSize(fmt.Errorf("alloc failed: %w", ErrOutOfMemory)) {
		t.Fatal("expected wrapped ErrOutOfMemory to trigger batch reduction")
	}
	if ShouldReduceBatchSize(errors.New("bad tensor shape")) {
		t.Fatal("non-OOM error must not trigger batch reduction")
	}

	releases := 0
	receipt, err := FindExecutableBatchSize(BatchSearchConfig{
		StartingBatchSize: 32,
		MinBatchSize:      4,
		MaxTrials:         8,
		ShrinkFactor:      0.9,
		ReleaseMemory:     func() { releases++ },
	}, func(bs int) error {
		if bs > 25 {
			return fmt.Errorf("kv arena: %w", ErrOutOfMemory)
		}
		return nil
	})
	if err != nil {
		t.Fatalf("FindExecutableBatchSize: %v", err)
	}
	if receipt.SelectedBatchSize != 25 || receipt.OOMCount != 2 || releases != 2 {
		t.Fatalf("unexpected receipt: %+v releases=%d", receipt, releases)
	}
	if !slices.Equal(receipt.TriedSizes, []int{32, 28, 25}) {
		t.Fatalf("unexpected tried sizes: %v", receipt.TriedSizes)
	}

	_, err = FindExecutableBatchSize(BatchSearchConfig{
		StartingBatchSize: 16,
		MinBatchSize:      8,
		MaxTrials:         2,
	}, func(int) error {
		return ErrOutOfMemory
	})
	if !errors.Is(err, ErrBatchSearchExhausted) {
		t.Fatalf("expected ErrBatchSearchExhausted, got %v", err)
	}
}

func TestHFAccelDeviceMapAndTiedWeightDedup(t *testing.T) {
	devices := []DeviceBudget{
		{ID: "gpu0", MaxBytes: 100},
		{ID: "gpu1", MaxBytes: 120},
	}
	units := []ModuleUnit{
		{Name: "embed", Bytes: 60, NoSplit: true, TiedGroupID: "tok_embed"},
		{Name: "layer0", Bytes: 50, NoSplit: true},
		{Name: "layer1", Bytes: 60, NoSplit: true},
		{Name: "lm_head", Bytes: 60, NoSplit: true, TiedGroupID: "tok_embed"},
	}

	got, err := InferAutoDeviceMap(devices, units)
	if err != nil {
		t.Fatalf("InferAutoDeviceMap: %v", err)
	}
	if len(got) != 4 {
		t.Fatalf("got %d assignments, want 4", len(got))
	}
	if got[0].DeviceID != "gpu0" || got[0].Deduplicated {
		t.Fatalf("embed assignment unexpected: %+v", got[0])
	}
	if got[1].DeviceID != "gpu1" || got[2].DeviceID != "gpu1" {
		t.Fatalf("expected layer0 and layer1 on gpu1, got %+v %+v", got[1], got[2])
	}
	if got[3].DeviceID != "gpu0" || !got[3].Deduplicated || got[3].ChargedBytes != 0 {
		t.Fatalf("expected lm_head tied dedup onto gpu0 with 0 bytes, got %+v", got[3])
	}
}

type recordHook struct {
	name string
	log  *[]string
}

func (r recordHook) Name() string { return r.name }
func (r recordHook) PreForward(unit string) error {
	*r.log = append(*r.log, "pre:"+r.name+":"+unit)
	return nil
}
func (r recordHook) PostForward(unit string) error {
	*r.log = append(*r.log, "post:"+r.name+":"+unit)
	return nil
}

func TestHFAccelPlacementHooksAndRestoreBookkeeping(t *testing.T) {
	var order []string
	bk, err := NewOnloadOffloadBookkeeper("gpu0", map[string]string{
		"blk0": "cpu",
		"blk1": "gpu0",
	})
	if err != nil {
		t.Fatalf("NewOnloadOffloadBookkeeper: %v", err)
	}

	seq := NewSequentialPlacementHook(
		recordHook{name: "audit", log: &order},
		bk,
	)
	if err := seq.PreForward("blk0"); err != nil {
		t.Fatalf("PreForward: %v", err)
	}
	if tier, _ := bk.CurrentTier("blk0"); tier != "gpu0" {
		t.Fatalf("expected blk0 onloaded to gpu0, got %q", tier)
	}
	if err := seq.PostForward("blk0"); err != nil {
		t.Fatalf("PostForward: %v", err)
	}
	if tier, _ := bk.CurrentTier("blk0"); tier != "cpu" {
		t.Fatalf("expected blk0 offloaded back to cpu, got %q", tier)
	}
	if !slices.Equal(order, []string{"pre:audit:blk0", "post:audit:blk0"}) {
		t.Fatalf("unexpected hook order: %v", order)
	}

	if err := bk.PreForward("blk0"); err != nil {
		t.Fatalf("PreForward: %v", err)
	}
	if restored := bk.Teardown(); restored != 1 {
		t.Fatalf("expected 1 unit restored on teardown, got %d", restored)
	}
	if len(bk.Transitions()) != 4 {
		t.Fatalf("expected 4 transitions, got %v", bk.Transitions())
	}
}
