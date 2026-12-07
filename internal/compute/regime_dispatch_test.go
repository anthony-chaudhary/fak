package compute

import (
	"errors"
	"testing"
	"time"
)

// fak-test:runtime fast est=1s lane=default
func TestKernelRegimeTableSwitchesByBatchAndSeqLen(t *testing.T) {
	if got := BucketPowerOfTwo(0); got != 1 {
		t.Fatalf("BucketPowerOfTwo(0) = %d, want 1", got)
	}
	if got := BucketPowerOfTwo(1); got != 1 {
		t.Fatalf("BucketPowerOfTwo(1) = %d, want 1", got)
	}
	if got := BucketPowerOfTwo(3); got != 4 {
		t.Fatalf("BucketPowerOfTwo(3) = %d, want 4", got)
	}
	if got := BucketPowerOfTwo(32); got != 32 {
		t.Fatalf("BucketPowerOfTwo(32) = %d, want 32", got)
	}
	if got := BucketPowerOfTwo(128); got != 128 {
		t.Fatalf("BucketPowerOfTwo(128) = %d, want 128", got)
	}
	if got := BucketPowerOfTwo(8192); got != 8192 {
		t.Fatalf("BucketPowerOfTwo(8192) = %d, want 8192", got)
	}

	now := time.Date(2026, 12, 7, 0, 0, 0, 0, time.UTC)
	tbl := NewKernelRegimeTable(KernelRegimeConfig{
		EWMAAlpha:  0.25,
		MinSamples: 4,
		MinSpeedup: 1.05,
		Cooldown:   5 * time.Second,
		Now:        func() time.Time { return now },
	})

	decodeM1 := NewKernelRegimeKey("q4k_gemm", "q4_k", "sm_120", 1, 128)
	prefillM32 := NewKernelRegimeKey("q4k_gemm", "q4_k", "sm_120", 32, 128)
	attnShort := NewKernelRegimeKey("flash_attn", "f16", "sm_120", 1, 128)
	attnLong := NewKernelRegimeKey("flash_attn", "f16", "sm_120", 1, 8192)

	tbl.RegisterControl(decodeM1, "gemv_dp4a_ctrl")
	tbl.RegisterCandidate(decodeM1, "gemv_warp_split")
	tbl.RegisterControl(prefillM32, "mmq_tile16_ctrl")
	tbl.RegisterCandidate(prefillM32, "mmq_tc_mma_m32")

	tbl.RegisterControl(attnShort, "attn_single_pass_ctrl")
	tbl.RegisterCandidate(attnShort, "attn_splitk_long")
	tbl.RegisterControl(attnLong, "attn_single_pass_ctrl")
	tbl.RegisterCandidate(attnLong, "attn_splitk_long")

	for i := 0; i < 6; i++ {
		tbl.ObserveLatency(decodeM1, "gemv_dp4a_ctrl", 200*time.Microsecond)
		tbl.ObserveLatency(decodeM1, "gemv_warp_split", 140*time.Microsecond)

		tbl.ObserveLatency(prefillM32, "mmq_tile16_ctrl", 900*time.Microsecond)
		tbl.ObserveLatency(prefillM32, "mmq_tc_mma_m32", 420*time.Microsecond)

		tbl.ObserveLatency(attnShort, "attn_single_pass_ctrl", 110*time.Microsecond)
		tbl.ObserveLatency(attnShort, "attn_splitk_long", 150*time.Microsecond)

		tbl.ObserveLatency(attnLong, "attn_single_pass_ctrl", 1800*time.Microsecond)
		tbl.ObserveLatency(attnLong, "attn_splitk_long", 750*time.Microsecond)
	}

	dM1 := tbl.Select(KernelRegimeKey{Op: "q4k_gemm", Quant: "q4_k", Arch: "sm_120", BatchBucket: 1, SeqBucket: 128})
	dM32 := tbl.Select(KernelRegimeKey{Op: "q4k_gemm", Quant: "q4_k", Arch: "sm_120", BatchBucket: 32, SeqBucket: 128})
	if dM1.Variant != "gemv_warp_split" || !dM1.Promoted {
		t.Fatalf("M=1 decision = %+v, want gemv_warp_split promoted", dM1)
	}
	if dM32.Variant != "mmq_tc_mma_m32" || !dM32.Promoted {
		t.Fatalf("M=32 decision = %+v, want mmq_tc_mma_m32 promoted", dM32)
	}
	if dM1.Variant == dM32.Variant {
		t.Fatalf("expected distinct variants for M=1 vs M=32, both got %q", dM1.Variant)
	}

	dShort := tbl.Select(KernelRegimeKey{Op: "flash_attn", Quant: "f16", Arch: "sm_120", BatchBucket: 1, SeqBucket: 128})
	dLong := tbl.Select(KernelRegimeKey{Op: "flash_attn", Quant: "f16", Arch: "sm_120", BatchBucket: 1, SeqBucket: 8192})
	if dShort.Variant != "attn_single_pass_ctrl" || dShort.Promoted {
		t.Fatalf("L=128 decision = %+v, want attn_single_pass_ctrl (unpromoted)", dShort)
	}
	if dLong.Variant != "attn_splitk_long" || !dLong.Promoted {
		t.Fatalf("L=8192 decision = %+v, want attn_splitk_long promoted", dLong)
	}
	if dShort.Variant == dLong.Variant {
		t.Fatalf("expected distinct variants for L=128 vs L=8192, both got %q", dShort.Variant)
	}

	snap := tbl.Snapshot()
	if snap.Regimes != 4 || snap.Promoted != 3 || snap.Quarantined != 0 || snap.Reverts != 0 {
		t.Fatalf("unexpected snapshot summary: %+v", snap)
	}
}

// fak-test:runtime fast est=1s lane=default
func TestKernelRegimeTableOnlineTelemetryPromotionAndFailClosedRevert(t *testing.T) {
	now := time.Date(2026, 12, 7, 0, 0, 0, 0, time.UTC)
	tbl := NewKernelRegimeTable(KernelRegimeConfig{
		EWMAAlpha:  0.3,
		MinSamples: 5,
		MinSpeedup: 1.05,
		Cooldown:   10 * time.Second,
		Now:        func() time.Time { return now },
	})

	key := NewKernelRegimeKey("q4k_mmq", "q4_k", "sm_120", 16, 2048)
	tbl.RegisterControl(key, "ctrl_v1")
	tbl.RegisterCandidate(key, "noisy_v2")
	tbl.RegisterCandidate(key, "fast_v3")

	for i := 0; i < 4; i++ {
		tbl.ObserveLatency(key, "ctrl_v1", 1000*time.Microsecond)
		tbl.ObserveLatency(key, "fast_v3", 600*time.Microsecond)
	}
	if d := tbl.Select(key); d.Variant != "ctrl_v1" || d.Promoted {
		t.Fatalf("promoted before MinSamples reached: %+v", d)
	}

	for i := 0; i < 6; i++ {
		tbl.ObserveLatency(key, "ctrl_v1", 1000*time.Microsecond)
		if i%2 == 0 {
			tbl.ObserveLatency(key, "noisy_v2", 970*time.Microsecond)
		} else {
			tbl.ObserveLatency(key, "noisy_v2", 1010*time.Microsecond)
		}
	}
	if d := tbl.Select(key); d.Variant != "ctrl_v1" || d.Promoted {
		t.Fatalf("noisy_v2 should not promote under MinSpeedup hysteresis: %+v", d)
	}

	tbl.ObserveLatency(key, "fast_v3", 600*time.Microsecond)
	dProm := tbl.Select(key)
	if dProm.Variant != "fast_v3" || !dProm.Promoted || dProm.Reason != "promoted" || dProm.Speedup < 1.5 {
		t.Fatalf("expected fast_v3 promotion, got %+v", dProm)
	}

	now = now.Add(2 * time.Second)
	for i := 0; i < 6; i++ {
		tbl.ObserveLatency(key, "fast_v3", 1400*time.Microsecond)
	}
	if d := tbl.Select(key); d.Variant != "fast_v3" {
		t.Fatalf("cooldown should prevent noisy flap before cooldown elapses, got %+v", d)
	}

	tbl.RecordFailure(key, "fast_v3", errors.New("parity mismatch max_abs=0.12"))
	dRev := tbl.Select(key)
	if dRev.Variant != "ctrl_v1" || dRev.Promoted || dRev.IsCandidate || dRev.Reason != "reverted_fail_closed" {
		t.Fatalf("expected immediate fail-closed revert to ctrl_v1, got %+v", dRev)
	}

	now = now.Add(30 * time.Second)
	for i := 0; i < 10; i++ {
		tbl.ObserveLatency(key, "fast_v3", 100*time.Microsecond)
	}
	if d := tbl.Select(key); d.Variant != "ctrl_v1" || d.Promoted {
		t.Fatalf("quarantined candidate must never re-promote, got %+v", d)
	}

	snap := tbl.Snapshot()
	if snap.Regimes != 1 || snap.Promoted != 0 || snap.Quarantined != 1 || snap.Reverts != 1 {
		t.Fatalf("unexpected snapshot after fail-closed revert: %+v", snap)
	}
	if len(snap.Entries) != 1 || snap.Entries[0].Promotions != 1 || snap.Entries[0].Reverts != 1 {
		t.Fatalf("unexpected entry snapshot: %+v", snap.Entries)
	}
}
