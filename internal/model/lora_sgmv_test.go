package model

import (
	"math"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

type spySGMVBackend struct {
	compute.Backend
	sgmv      compute.LoRASGMVBackend
	readCalls int
}

func (s *spySGMVBackend) Read(t compute.Tensor) []float32 {
	s.readCalls++
	return s.Backend.Read(t)
}

func (s *spySGMVBackend) ApplyLoRASGMV(y, x compute.Tensor, segments []compute.SGMVSegment, totalTokens, in, out int) error {
	return s.sgmv.ApplyLoRASGMV(y, x, segments, totalTokens, in, out)
}

func TestApplyLoRADeviceZeroHostReadFence(t *testing.T) {
	t.Parallel()

	base := compute.Default()
	sgmv, ok := base.(compute.LoRASGMVBackend)
	if !ok {
		t.Fatal("Default backend must implement LoRASGMVBackend")
	}
	spy := &spySGMVBackend{Backend: base, sgmv: sgmv}

	const (
		target = "blk.0.attn_q.weight"
		in     = 4
		out    = 3
		tokens = 4
	)

	set := NewLoRASet()
	a1 := &LoRAAdapter{
		Adapter: "math",
		Target:  target,
		In:      in,
		Out:     out,
		Rank:    2,
		Alpha:   2.0,
		A:       []float32{1, 0, -1, 2, 0, 1, 0.5, -1},
		B:       []float32{0.5, -0.25, 1.0, 0.5, -0.5, 1.5},
	}
	a2 := &LoRAAdapter{
		Adapter: "code",
		Target:  target,
		In:      in,
		Out:     out,
		Rank:    1,
		Alpha:   2.0,
		A:       []float32{0.25, -0.5, 1.0, 0.5},
		B:       []float32{2.0, -1.0, 0.5},
	}
	if err := set.Add(a1); err != nil {
		t.Fatal(err)
	}
	if err := set.Add(a2); err != nil {
		t.Fatal(err)
	}

	m := &Model{}
	m.SetLoRA(set)

	xHost := []float32{
		1, 2, -1, 0.5,
		0.5, -1, 2, 1,
		3, 0, -2, 1,
		-1, 1, 1, 2,
	}
	yBase := []float32{
		0.1, 0.2, 0.3,
		-0.4, 0.5, -0.6,
		1.0, 2.0, 3.0,
		0.7, -0.8, 0.9,
	}
	tokenBundles := []string{"math", "math", "", "code"}

	want := append([]float32(nil), yBase...)
	for row, b := range tokenBundles {
		if b == "math" {
			d := a1.Delta(xHost[row*in : (row+1)*in])
			for o := 0; o < out; o++ {
				want[row*out+o] += d[o]
			}
		} else if b == "code" {
			d := a2.Delta(xHost[row*in : (row+1)*in])
			for o := 0; o < out; o++ {
				want[row*out+o] += d[o]
			}
		}
	}

	y := spy.Upload(compute.NewF32(spy, []int{tokens, out}, append([]float32(nil), yBase...)), compute.F32)
	x := spy.Upload(compute.NewF32(spy, []int{tokens, in}, xHost), compute.F32)

	applied, err := m.ApplyLoRADevice(spy, target, y, x, tokenBundles, in, out)
	if err != nil {
		t.Fatalf("ApplyLoRADevice: %v", err)
	}
	if !applied {
		t.Fatal("ApplyLoRADevice returned applied=false, want true")
	}
	if spy.readCalls != 0 {
		t.Fatalf("ApplyLoRADevice triggered %d host Read() calls, want 0", spy.readCalls)
	}

	got := base.Read(y)
	for i := range want {
		if math.Abs(float64(got[i]-want[i])) > 1e-6 {
			t.Fatalf("idx %d: got=%v want=%v", i, got[i], want[i])
		}
	}
}

type noSGMVBackend struct {
	compute.Backend
}

func TestApplyLoRADeviceNoSGMVReturnsFalse(t *testing.T) {
	t.Parallel()

	base := noSGMVBackend{Backend: compute.Default()}
	set := NewLoRASet()
	_ = set.Add(&LoRAAdapter{
		Adapter: "math", Target: "blk.0.attn_q.weight",
		In: 2, Out: 2, Rank: 1, Alpha: 1,
		A: []float32{1, 1}, B: []float32{1, 1},
	})
	m := &Model{}
	m.SetLoRA(set)

	y := base.Upload(compute.NewF32(base, []int{1, 2}, []float32{0, 0}), compute.F32)
	x := base.Upload(compute.NewF32(base, []int{1, 2}, []float32{1, 1}), compute.F32)
	applied, err := m.ApplyLoRADevice(base, "blk.0.attn_q.weight", y, x, []string{"math"}, 2, 2)
	if err != nil {
		t.Fatalf("unexpected err: %v", err)
	}
	if applied {
		t.Fatal("expected applied=false when backend does not implement LoRASGMVBackend")
	}
}
