// Package strix implements the hardware profile, memory bandwidth physics,
// compute HAL, and unified memory pipeline for AMD Strix Halo (Ryzen AI Max+ 395).
package strix

import (
	"errors"

	"testing"
)

// TestGQAKVPackingUnalignedInput verifies defensive validation and structured error
// handling when unaligned memory or invalid geometry configurations are provided.
func TestGQAKVPackingUnalignedInput(t *testing.T) {
	t.Run("Unaligned_HostPtr_Rejection", func(t *testing.T) {
		cfg := DefaultGQAPackerConfig()
		packer, err := NewGQAPacker(cfg)
		if err != nil {
			t.Fatalf("NewGQAPacker failed: %v", err)
		}
		defer packer.Close()

		// Construct block with deliberately unaligned HostPtr (0x1001, not multiple of 128)
		unalignedBlock := &GQAPackedBlock{
			BlockID:      999,
			LayerIdx:     0,
			HeadGroupIdx: 0,
			TokenStart:   0,
			NumTokens:    1,
			Data:         make([]byte, cfg.BlockSizeBytes()),
			HostPtr:      0x1001,
			DevicePtr:    0x1001,
		}

		if unalignedBlock.IsAligned128() {
			t.Fatal("expected unaligned HostPtr to fail IsAligned128()")
		}

		err = packer.RegisterBlock(unalignedBlock)
		if !errors.Is(err, ErrUnalignedKVMemory) {
			t.Fatalf("expected ErrUnalignedKVMemory, got: %v", err)
		}

		err = packer.ValidateBlock(unalignedBlock)
		if !errors.Is(err, ErrUnalignedKVMemory) {
			t.Fatalf("expected ErrUnalignedKVMemory from ValidateBlock, got: %v", err)
		}
	})

	t.Run("Unaligned_DevicePtr_Rejection", func(t *testing.T) {
		block := &GQAPackedBlock{
			BlockID:      998,
			HostPtr:      0x2000, // 128-byte aligned (0x2000 % 128 == 0)
			DevicePtr:    0x2001, // unaligned
			Data:         make([]byte, 16384),
			LayerIdx:     0,
			HeadGroupIdx: 0,
		}

		if block.IsAligned128() {
			t.Fatal("expected unaligned DevicePtr to fail IsAligned128()")
		}
	})

	t.Run("Zero_HostPtr_Rejection", func(t *testing.T) {
		block := &GQAPackedBlock{
			BlockID:   997,
			HostPtr:   0,
			DevicePtr: 0,
		}

		if block.IsAligned128() {
			t.Fatal("expected zero HostPtr to fail IsAligned128()")
		}
	})

	t.Run("Invalid_GQAGeometry_Rejection", func(t *testing.T) {
		// Non-divisible query heads (65 Q heads, 8 KV heads)
		invalidConfig := GQAPackerConfig{
			LayerCount:     32,
			NumQHeads:      65,
			NumKVHeads:     8,
			HeadDim:        128,
			TokenBlockSize: 16,
		}
		_, err := NewGQAPacker(invalidConfig)
		if !errors.Is(err, ErrInvalidGQAGeometry) {
			t.Fatalf("expected ErrInvalidGQAGeometry for non-divisible heads, got: %v", err)
		}

		// Zero KV heads
		zeroKVConfig := GQAPackerConfig{
			LayerCount:     32,
			NumQHeads:      64,
			NumKVHeads:     0,
			HeadDim:        128,
			TokenBlockSize: 16,
		}
		_, err = NewGQAPacker(zeroKVConfig)
		if !errors.Is(err, ErrInvalidGQAGeometry) {
			t.Fatalf("expected ErrInvalidGQAGeometry for zero KV heads, got: %v", err)
		}

		// Zero HeadDim
		zeroDimConfig := GQAPackerConfig{
			LayerCount:     32,
			NumQHeads:      64,
			NumKVHeads:     8,
			HeadDim:        0,
			TokenBlockSize: 16,
		}
		_, err = NewGQAPacker(zeroDimConfig)
		if !errors.Is(err, ErrInvalidGQAGeometry) {
			t.Fatalf("expected ErrInvalidGQAGeometry for zero HeadDim, got: %v", err)
		}
	})

	t.Run("Boundary_And_Dimension_Method_Errors", func(t *testing.T) {
		cfg := DefaultGQAPackerConfig()
		cfg.LayerCount = 2
		packer, err := NewGQAPacker(cfg)
		if err != nil {
			t.Fatalf("NewGQAPacker failed: %v", err)
		}
		defer packer.Close()

		validVec := make([]float32, cfg.HeadDim)
		invalidVec := make([]float32, cfg.HeadDim-1)

		// Layer out of bounds
		if err := packer.PackToken(-1, 0, 0, validVec, validVec); !errors.Is(err, ErrInvalidGQAGeometry) {
			t.Fatalf("expected ErrInvalidGQAGeometry for layer -1, got: %v", err)
		}
		if err := packer.PackToken(2, 0, 0, validVec, validVec); !errors.Is(err, ErrInvalidGQAGeometry) {
			t.Fatalf("expected ErrInvalidGQAGeometry for layer 2, got: %v", err)
		}

		// KVHead out of bounds
		if err := packer.PackToken(0, -1, 0, validVec, validVec); !errors.Is(err, ErrInvalidGQAGeometry) {
			t.Fatalf("expected ErrInvalidGQAGeometry for kvHead -1, got: %v", err)
		}
		if err := packer.PackToken(0, 8, 0, validVec, validVec); !errors.Is(err, ErrInvalidGQAGeometry) {
			t.Fatalf("expected ErrInvalidGQAGeometry for kvHead 8, got: %v", err)
		}

		// Vector dimension mismatch
		if err := packer.PackToken(0, 0, 0, invalidVec, validVec); !errors.Is(err, ErrInvalidGQAGeometry) {
			t.Fatalf("expected ErrInvalidGQAGeometry for wrong vector length, got: %v", err)
		}

		// Attention group dimension mismatch
		wrongQGroup := make([]float32, cfg.QueryRatio()*cfg.HeadDim-1)
		_, err = packer.ComputeAttentionGroup(0, 0, wrongQGroup, 0, 16)
		if !errors.Is(err, ErrInvalidGQAGeometry) {
			t.Fatalf("expected ErrInvalidGQAGeometry for wrong qGroup length, got: %v", err)
		}
	})
}

// TestGQAKVPackingBandwidthModel verifies that:
// 1. All memory access transactions are coalesced into single 128-byte DRAM bursts (CoalescingRatio = 1.0).
// 2. Sustained memory read bandwidth reaches >= 218.44 GB/s (80% roofline target on AMD Strix Halo).
// 3. Unpacked strided layout fails the roofline ceiling due to non-coalesced burst stalls.
func TestGQAKVPackingBandwidthModel(t *testing.T) {
	cfg := DefaultGQAPackerConfig()
	packer, err := NewGQAPacker(cfg)
	if err != nil {
		t.Fatalf("NewGQAPacker failed: %v", err)
	}
	defer packer.Close()

	const (
		subagents = 12   // 12-subagent decode workload matching TICKET-19
		seqLen    = 1024 // 1,024 context tokens
	)

	// Evaluate packed layout
	metrics := packer.EvaluateBandwidthModel(subagents, seqLen)

	t.Logf("Packed GQA Bandwidth Model (subagents=%d, seqLen=%d):", subagents, seqLen)
	t.Logf("  Total Access Bytes:       %d (%.2f MB)", metrics.TotalAccessBytes, float64(metrics.TotalAccessBytes)/(1024*1024))
	t.Logf("  Burst Count:              %d bursts (%d bytes/burst)", metrics.BurstCount, metrics.BytesPerBurst)
	t.Logf("  Coalesced Bursts:         %d", metrics.CoalescedBursts)
	t.Logf("  Uncoalesced Bursts:       %d", metrics.UncoalescedBursts)
	t.Logf("  Burst Coalescing Ratio:   %.4f (100%% coalescing)", metrics.CoalescingRatio)
	t.Logf("  Sustained Bandwidth:      %.2f GB/s (Target: >= %.2f GB/s)", metrics.SustainedBandwidthGBs, Target80PercentBandwidthGBps)
	t.Logf("  Roofline Attained:        %v", metrics.RooflineAttained)
	t.Logf("  Speedup vs Unpacked:      %.2fx", metrics.SpeedupVsUnpacked)

	// Verification 1: 100% burst coalescing
	if metrics.CoalescingRatio != 1.0 {
		t.Fatalf("expected CoalescingRatio == 1.0, got %.4f", metrics.CoalescingRatio)
	}
	if metrics.UncoalescedBursts != 0 {
		t.Fatalf("expected 0 uncoalesced bursts, got %d", metrics.UncoalescedBursts)
	}
	if metrics.BytesPerBurst != LPDDR5XBurstBytes {
		t.Fatalf("expected burst size %d bytes, got %d", LPDDR5XBurstBytes, metrics.BytesPerBurst)
	}

	// Verification 2: Sustained memory read bandwidth reaches >= 218.44 GB/s
	if metrics.SustainedBandwidthGBs < Target80PercentBandwidthGBps {
		t.Fatalf("sustained bandwidth %.2f GB/s < target %.2f GB/s",
			metrics.SustainedBandwidthGBs, Target80PercentBandwidthGBps)
	}
	if !metrics.RooflineAttained {
		t.Fatalf("expected RooflineAttained == true")
	}
	if metrics.SpeedupVsUnpacked < 1.40 {
		t.Fatalf("expected speedup vs unpacked >= 1.40x, got %.2fx", metrics.SpeedupVsUnpacked)
	}

	// Verification 3: Unpacked baseline comparison
	unpacked := EvaluateUnpackedBandwidthModel(subagents, seqLen, cfg.NumKVHeads, cfg.HeadDim)
	t.Logf("Unpacked Strided Baseline Bandwidth Model:")
	t.Logf("  Burst Coalescing Ratio:   %.4f", unpacked.CoalescingRatio)
	t.Logf("  Uncoalesced Bursts:       %d", unpacked.UncoalescedBursts)
	t.Logf("  Sustained Bandwidth:      %.2f GB/s", unpacked.SustainedBandwidthGBs)
	t.Logf("  Roofline Attained:        %v", unpacked.RooflineAttained)

	if unpacked.CoalescingRatio >= 1.0 {
		t.Fatalf("unpacked baseline should not have 1.0 coalescing ratio")
	}
	if unpacked.UncoalescedBursts <= 0 {
		t.Fatalf("unpacked baseline should have positive uncoalesced bursts")
	}
	if unpacked.RooflineAttained {
		t.Fatalf("unpacked baseline should not attain 80%% roofline target")
	}
}
