package compute

import (
	"bytes"
	"testing"
)

func TestPinnedUploadRingConfigB300DefaultsAndOverrides(t *testing.T) {
	cfg := ResolveCUDAPinnedRingConfig(103, func(string) string { return "" })
	if cfg.Slots != 8 || cfg.SlotCapBytes != 64<<20 || cfg.Streams != 2 || cfg.MaxTotal != 512<<20 {
		t.Fatalf("unexpected B300 default config: %+v", cfg)
	}
	if total := int64(cfg.Slots) * int64(cfg.SlotCapBytes); total != 512<<20 {
		t.Fatalf("total ring = %d, want 512 MiB", total)
	}

	env := map[string]string{
		"FAK_CUDA_PINNED_SLOTS":       "16",
		"FAK_CUDA_PINNED_SLOT_CAP_MB": "64",
		"FAK_CUDA_COPY_STREAMS":       "4",
	}
	over := ResolveCUDAPinnedRingConfig(103, func(k string) string { return env[k] })
	if int64(over.Slots)*int64(over.SlotCapBytes) > MaxPinnedRingBytes {
		t.Fatalf("exceeded 512 MiB cap: %+v", over)
	}
	if over.Slots != 8 || over.Streams != 4 {
		t.Fatalf("unexpected clamped override config: %+v", over)
	}
}

func TestPinnedUploadSlotRingZeroCopyAcquireFillSubmitRecycle(t *testing.T) {
	ring := NewPinnedSlotRing(CUDAPinnedRingConfig{
		Slots:        2,
		SlotCapBytes: 4 << 20,
		Streams:      2,
		MaxTotal:     8 << 20,
	})

	s0, g0, buf0, err := ring.Acquire(1024)
	if err != nil {
		t.Fatalf("acquire 0: %v", err)
	}
	copy(buf0, bytes.Repeat([]byte{0xAA}, 1024))
	st0, err := ring.Submit(s0, g0)
	if err != nil {
		t.Fatalf("submit 0: %v", err)
	}

	s1, g1, buf1, err := ring.Acquire(2048)
	if err != nil {
		t.Fatalf("acquire 1: %v", err)
	}
	copy(buf1, bytes.Repeat([]byte{0xBB}, 2048))
	st1, err := ring.Submit(s1, g1)
	if err != nil {
		t.Fatalf("submit 1: %v", err)
	}
	if st0 == st1 {
		t.Fatalf("expected round-robin across copy streams, both got %d", st0)
	}

	if _, _, _, err := ring.Acquire(512); err != ErrPinnedRingBusy {
		t.Fatalf("expected ErrPinnedRingBusy, got %v", err)
	}

	if err := ring.Complete(s0, g0); err != nil {
		t.Fatalf("complete 0: %v", err)
	}
	s2, g2, buf2, err := ring.Acquire(1024)
	if err != nil {
		t.Fatalf("re-acquire after recycle: %v", err)
	}
	if s2 != s0 {
		t.Fatalf("expected recycled slot %d, got %d", s0, s2)
	}
	if &buf2[0] != &buf0[0] {
		t.Fatalf("expected zero-alloc slot reuse")
	}
	if err := ring.Release(s2, g2); err != nil {
		t.Fatalf("release aborted slot: %v", err)
	}
	s3, g3, _, err := ring.Acquire(1024)
	if err != nil || s3 != s0 {
		t.Fatalf("re-acquire after release failed: slot=%d err=%v", s3, err)
	}
	if _, err := ring.Submit(s3, g3); err != nil {
		t.Fatalf("submit 3: %v", err)
	}
	_ = ring.Complete(s1, g1)
	_ = ring.Complete(s3, g3)

	pinned, issued, recycled := ring.Stats()
	if pinned != 2<<20 || issued != 3 || recycled != 3 {
		t.Fatalf("unexpected stats pinned=%d issued=%d recycled=%d", pinned, issued, recycled)
	}
}

func TestCUDAAsyncUploadFastBootDefaultsAndOptOuts(t *testing.T) {
	empty := func(string) string { return "" }
	if !CUDAFastBootEnabled(empty) || !CUDAPinnedRingEnabled(empty) || !CUDAWeightArenaEnabled(empty) {
		t.Fatal("expected CUDA fast-boot, pinned ring, and weight arena enabled by default")
	}
	if CUDAFastBootEnabled(func(k string) string {
		if k == "FAK_CUDA_FAST_BOOT" {
			return "0"
		}
		return ""
	}) {
		t.Fatal("expected FAK_CUDA_FAST_BOOT=0 to disable fast boot")
	}
	if CUDAPinnedRingEnabled(func(k string) string {
		if k == "FAK_CUDA_PINNED_RING" {
			return "false"
		}
		return ""
	}) {
		t.Fatal("expected FAK_CUDA_PINNED_RING=false to disable pinned ring")
	}
	if CUDAWeightArenaEnabled(func(k string) string {
		if k == "FAK_CUDA_WEIGHT_ARENA" {
			return "off"
		}
		return ""
	}) {
		t.Fatal("expected FAK_CUDA_WEIGHT_ARENA=off to disable weight arena")
	}

	prevPinned := IsCUDAPinnedRingEnabled()
	prevArena := IsCUDAWeightArenaEnabled()
	t.Cleanup(func() {
		SetCUDAPinnedRingEnabled(prevPinned)
		SetCUDAWeightArenaEnabled(prevArena)
	})
	SetCUDAPinnedRingEnabled(false)
	if IsCUDAPinnedRingEnabled() {
		t.Fatal("expected IsCUDAPinnedRingEnabled=false after toggle")
	}
	SetCUDAPinnedRingEnabled(true)
	if !IsCUDAPinnedRingEnabled() {
		t.Fatal("expected IsCUDAPinnedRingEnabled=true after restore")
	}
	SetCUDAWeightArenaEnabled(false)
	if IsCUDAWeightArenaEnabled() {
		t.Fatal("expected IsCUDAWeightArenaEnabled=false after toggle")
	}
	SetCUDAWeightArenaEnabled(true)
	if !IsCUDAWeightArenaEnabled() {
		t.Fatal("expected IsCUDAWeightArenaEnabled=true after restore")
	}
}
