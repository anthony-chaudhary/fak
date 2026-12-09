package ggufload

import (
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/compute"
	"github.com/anthony-chaudhary/fak/internal/model"
)

type ink2OverflowCadenceDev struct {
	*fakeInk2OverflowBackend
	overflowReads int
	overflowRef   ink2Ref
}

func (d *ink2OverflowCadenceDev) Ink2ReadInts(src compute.Ink2Ref, n int) ([]int32, error) {
	if src.T.Buf() == d.overflowRef.T.Buf() && src.Off == d.overflowRef.Off {
		d.overflowReads++
	}
	return d.fakeInk2OverflowBackend.Ink2ReadInts(src, n)
}

func TestInkling2KVOverflowShouldCheck(t *testing.T) {
	cases := []struct {
		name  string
		pos   int
		ctx   int
		every int
		want  bool
	}{
		{"disabled", 63, 128, 0, false},
		{"off_cadence", 0, 128, 64, false},
		{"on_cadence", 63, 128, 64, true},
		{"ctx_boundary", 19, 20, 64, true},
		{"every_1", 0, 128, 1, true},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if got := inkling2ShouldCheckKVOverflow(tc.pos, tc.ctx, tc.every); got != tc.want {
				t.Fatalf("inkling2ShouldCheckKVOverflow(%d,%d,%d) = %v, want %v", tc.pos, tc.ctx, tc.every, got, tc.want)
			}
		})
	}
}

func TestInkling2KVOverflowCadenceNonBlocking(t *testing.T) {
	prev := inkling2KVOverflowCheckInterval
	inkling2KVOverflowCheckInterval = 8
	t.Cleanup(func() { inkling2KVOverflowCheckInterval = prev })

	base := &fakeInk2OverflowBackend{fakeInk2Budget: newFakeInk2Budget(1 << 26), overflowFlag: 0}
	dev := &ink2OverflowCadenceDev{fakeInk2OverflowBackend: base}
	s := &inkling2Resident{
		hp:    model.Inkling2LoopHParams{Hidden: 64, Layers: 1, Heads: 4, KVHeads: 2, HeadDim: 16},
		be:    dev,
		dev:   dev,
		ctx:   20,
		kvFP8: true,
	}
	s.kvOverflow = s.alloc(1)
	dev.overflowRef = s.kvOverflow
	defer s.close()

	for pos := 0; pos < 20; pos++ {
		s.pos = pos
		if err := s.maybeCheckKVOverflowOnStep(); err != nil {
			t.Fatalf("pos=%d unexpected err: %v", pos, err)
		}
	}
	if dev.overflowReads != 3 {
		t.Fatalf("overflowReads across 20 tokens (every=8, ctx=20) = %d, want 3", dev.overflowReads)
	}

	base.overflowFlag = 1
	s.pos = 0
	if err := s.maybeCheckKVOverflowOnStep(); err != nil {
		t.Fatalf("pos=0 off-cadence returned err: %v", err)
	}
	s.pos = 7
	if err := s.maybeCheckKVOverflowOnStep(); !errors.Is(err, ErrInkling2FP8ScaleOverflow) {
		t.Fatalf("pos=7 on-cadence err = %v, want %v", err, ErrInkling2FP8ScaleOverflow)
	}
	s.kvFP8 = false
	s.kvNVFP4 = true
	if err := s.checkKVOverflowErr(); !errors.Is(err, ErrInkling2NVFP4ScaleOverflow) {
		t.Fatalf("checkKVOverflowErr nvfp4 = %v, want %v", err, ErrInkling2NVFP4ScaleOverflow)
	}

	inkling2KVOverflowCheckInterval = 0
	readsBefore := dev.overflowReads
	s.pos = 7
	if err := s.maybeCheckKVOverflowOnStep(); err != nil {
		t.Fatalf("every=0 unexpected err: %v", err)
	}
	if dev.overflowReads != readsBefore {
		t.Fatalf("every=0 issued D2H read: before=%d after=%d", readsBefore, dev.overflowReads)
	}
}

func TestInkling2CascadeSupportedKVGate(t *testing.T) {
	if !inkling2CascadeSupportedKV(Inkling2KVF16) {
		t.Fatal("f16 should be supported by cascade")
	}
	for _, mode := range []Inkling2KVDType{Inkling2KVF32, Inkling2KVFP8, Inkling2KVNVFP4, Inkling2KVAsym} {
		if inkling2CascadeSupportedKV(mode) {
			t.Fatalf("mode %v must not enable cascade without quantized cascade kernel", mode)
		}
	}
}

func TestInkling2FlashGQADispatchGeneralized(t *testing.T) {
	p := filepath.Join("..", "compute", "cuda", "inkling2_attend_split.cuh")
	raw, err := os.ReadFile(p)
	if err != nil {
		t.Fatalf("read %s: %v", p, err)
	}
	src := string(raw)
	if strings.Contains(src, "heads == kvHeads * 3") {
		t.Fatalf("%s still hardcodes heads == kvHeads * 3", p)
	}
	for _, want := range []string{
		"ink2_flash_gqa_tile(",
		"ink2_launch_flash_gqa_split<T, NVFP4, true>",
		"ink2_launch_flash_gqa_split<T, NVFP4, false>",
		"k_ink2_attend_flash_gqa_split<T, NVFP4, 1, SingleSplit>",
		"k_ink2_attend_flash_gqa_split<T, NVFP4, 2, SingleSplit>",
		"k_ink2_attend_flash_gqa_split<T, NVFP4, 3, SingleSplit>",
		"k_ink2_attend_flash_gqa_split<T, NVFP4, 4, SingleSplit>",
		"k_ink2_attend_flash_gqa_split<T, NVFP4, 6, SingleSplit>",
		"k_ink2_attend_flash_gqa_split<T, NVFP4, 8, SingleSplit>",
	} {
		if !strings.Contains(src, want) {
			t.Fatalf("%s missing %q", p, want)
		}
	}
}
