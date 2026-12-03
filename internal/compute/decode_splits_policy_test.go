package compute

import "testing"

func TestCoreProportionalDecodeSplits(t *testing.T) {
	t.Run("short_context_stays_single_split", func(t *testing.T) {
		plan := ComputeCoreProportionalDecodeSplits(DecodeSplitPolicyInput{
			NumCores:      128,
			NumQueryHeads: 24,
			NumKVHeads:    8,
			HistoryLen:    48,
		})
		if plan.Splits != 1 {
			t.Fatalf("Splits = %d, want 1", plan.Splits)
		}
		if plan.Reason != "short_context_single_split" {
			t.Fatalf("Reason = %q, want short_context_single_split", plan.Reason)
		}
		if !plan.ByKVHead || plan.TotalBlocks != 8 {
			t.Fatalf("unexpected plan: %+v", plan)
		}
	})

	t.Run("scales_with_core_count_at_long_context", func(t *testing.T) {
		smallGPU := ComputeCoreProportionalDecodeSplits(DecodeSplitPolicyInput{
			NumCores:      24,
			NumQueryHeads: 24,
			NumKVHeads:    8,
			HistoryLen:    16384,
			PageSize:      16,
		})
		largeGPU := ComputeCoreProportionalDecodeSplits(DecodeSplitPolicyInput{
			NumCores:      188,
			NumQueryHeads: 24,
			NumKVHeads:    8,
			HistoryLen:    16384,
			PageSize:      16,
		})
		if largeGPU.Splits <= smallGPU.Splits {
			t.Fatalf("expected largeGPU.Splits (%d) > smallGPU.Splits (%d)", largeGPU.Splits, smallGPU.Splits)
		}
		if largeGPU.TotalBlocks < 188 {
			t.Fatalf("expected largeGPU.TotalBlocks (%d) >= NumCores (188)", largeGPU.TotalBlocks)
		}
	})

	t.Run("respects_max_splits_and_page_alignment", func(t *testing.T) {
		plan := ComputeCoreProportionalDecodeSplits(DecodeSplitPolicyInput{
			NumCores:        256,
			NumQueryHeads:   16,
			NumKVHeads:      4,
			HistoryLen:      8192,
			PageSize:        32,
			MinKeysPerSplit: 64,
			MaxSplits:       12,
		})
		if plan.Splits != 12 {
			t.Fatalf("Splits = %d, want 12 (MaxSplits)", plan.Splits)
		}
		if plan.KeysPerSplit%32 != 0 {
			t.Fatalf("KeysPerSplit = %d, want multiple of PageSize=32", plan.KeysPerSplit)
		}
	})

	t.Run("zero_inputs_are_safe", func(t *testing.T) {
		plan := ComputeCoreProportionalDecodeSplits(DecodeSplitPolicyInput{})
		if plan.Splits != 1 || plan.TotalBlocks != 1 {
			t.Fatalf("unexpected plan for zero input: %+v", plan)
		}
	})
}
