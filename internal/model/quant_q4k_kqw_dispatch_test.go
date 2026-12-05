package model

import (
	"encoding/binary"
	"testing"
)

func TestQ4KKernelRoutesResidentQ6KToKQuant(t *testing.T) {
	const (
		out = 5   // odd, to exercise the parallel row-split tail
		in  = 512 // 2 Q6_K super-blocks per row
	)
	nblk := in / qkK
	bb := kindQ6K.blockBytes()
	raw := make([]byte, out*nblk*bb)
	lcgBytes(raw, 0x0fedcba987654321)
	for o := 0; o < out; o++ {
		for b := 0; b < nblk; b++ {
			blk := raw[(o*nblk+b)*bb:]
			binary.LittleEndian.PutUint16(blk[q6kBlockBytes-2:], f16One) // d = 1.0 at block end
		}
	}

	m := &Model{
		Cfg:  Config{HiddenSize: in},
		q4kw: map[string]*q4kTensor{}, // intentionally EMPTY for the name
		q8w:  map[string]*q8Tensor{},  // intentionally EMPTY → Q8 fallback would panic
		kqw:  map[string]*kQuantTensor{},
	}
	const name = "model.layers.0.mlp.experts.3.down_proj.weight"
	m.kqw[name] = quantizeKQuantFromRaw(raw, out, in, kindQ6K)

	s := &Session{M: m}
	k := sessionQ4KKernel{s}
	x := make([]float32, in)
	for i := range x {
		x[i] = float32((i*7)%23) - 11
	}

	got := k.mul(name, k.prep(x), out, in)
	if len(got) != out {
		t.Fatalf("dispatch len=%d want %d", len(got), out)
	}

	want := kQuantMatRows(m.kqw[name], x)
	if len(want) != out {
		t.Fatalf("ref len=%d want %d", len(want), out)
	}
	for o := 0; o < out; o++ {
		if got[o] != want[o] {
			t.Fatalf("kqw dispatch not bit-identical to kQuantMatRows at row %d: got=%v want=%v", o, got, want)
		}
	}
}
