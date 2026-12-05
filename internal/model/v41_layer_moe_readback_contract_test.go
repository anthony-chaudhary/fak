package model

import (
	"math"
	"testing"
)

// fak-test:runtime fast est=300ms lane=default
func TestV41LayerMoEReadbackContract(t *testing.T) {
	m := v41RawFullFlattenedMHC(t)
	H := m.Cfg.HiddenSize
	const rows = 3
	checkBits := func(t *testing.T, got, want [][]float32) {
		t.Helper()
		if len(got) != len(want) {
			t.Fatalf("row count %d != %d", len(got), len(want))
		}
		for h := range want {
			if len(got[h]) != len(want[h]) {
				t.Fatalf("row %d width differs", h)
			}
			for d := range want[h] {
				if math.Float32bits(got[h][d]) != math.Float32bits(want[h][d]) {
					t.Fatalf("row %d coordinate %d differs: %g != %g", h, d, got[h][d], want[h][d])
				}
			}
		}
	}
	post := []float32{.6, -.5, .4, .7}
	comb := make([]float32, 16)
	for i := range comb {
		comb[i] = float32(i%5-2) / 11
	}
	in := v41LayerMoEInput{full: true, H: H, routeCfg: v41DefaultRouterConfig(),
		x: make([][]float32, rows), streams: make([][][]float32, rows),
		attnOut: make([][]float32, rows), hcByPos: make([]v41MHCMix, rows),
		scratch: &v41ProjScratch{mhcCarry: newV41MHCCarry(rows)}}
	for row := 0; row < rows; row++ {
		in.x[row] = make([]float32, H)
		in.attnOut[row] = make([]float32, H)
		for d := range in.x[row] {
			in.x[row][d] = float32((row*7+d)%11+1) / 19
			in.attnOut[row][d] = float32((d*3-row)%7-3) / 23
		}
		var err error
		in.streams[row], err = v41FullInitialStreams(in.x[row])
		if err != nil {
			t.Fatal(err)
		}
		in.hcByPos[row] = v41MHCMix{pre: []float32{.3, .3, .2, .2}, post: post, comb: comb}
	}
	panel, err := m.v41LayerFFNInputs(in)
	if err != nil {
		t.Fatalf("FFN panel: %v", err)
	}
	routed := make([][]float32, rows)
	for row := range routed {
		routed[row] = make([]float32, H)
		for d := range routed[row] {
			routed[row][d] = float32((row*13+d*5)%17-8) / 29
		}
	}
	snapResidual := make([][][]float32, rows)
	snapMixes := make([]v41MHCMix, rows)
	for row := range snapResidual {
		snapResidual[row] = make([][]float32, len(panel.residual[row]))
		for h := range panel.residual[row] {
			snapResidual[row][h] = append([]float32(nil), panel.residual[row][h]...)
		}
		snapMixes[row] = panel.mixes[row]
	}
	wantNext := make([][][]float32, rows)
	for row := range wantNext {
		shared, e := m.v41SharedExpertSwiGLU(0, panel.inputs[row], m.Cfg)
		if e != nil {
			t.Fatal(e)
		}
		moe, e := v41SharedExpertAdd(routed[row], shared, in.routeCfg)
		if e != nil {
			t.Fatal(e)
		}
		wantNext[row], e = v41MHCPostBF16On(nil, 0, moe, snapResidual[row], snapMixes[row])
		if e != nil {
			t.Fatal(e)
		}
	}
	originalCarryNext := in.scratch.mhcCarry.nextLayer
	err = m.v41LayerSharedExpertAndPost(in, panel, routed)
	if err != nil {
		t.Fatalf("epilogue: %v", err)
	}
	if in.scratch.mhcCarry.nextLayer != originalCarryNext+1 {
		t.Fatalf("carry advanced to %d, want %d", in.scratch.mhcCarry.nextLayer, originalCarryNext+1)
	}
	for row := range wantNext {
		checkBits(t, in.streams[row], wantNext[row])
	}
	control := make([][][]float32, rows)
	for row := range control {
		next, e := v41MHCPostBF16On(nil, 0, routed[row], snapResidual[row], snapMixes[row])
		if e != nil {
			t.Fatal(e)
		}
		control[row] = next
	}
	for row := range control {
		same := true
		for h := range control[row] {
			for d := range control[row][h] {
				if math.Float32bits(in.streams[row][h][d]) == math.Float32bits(control[row][h][d]) {
					continue
				}
				same = false
			}
		}
		if same {
			t.Fatalf("row %d: shared expert had no effect on the published streams", row)
		}
	}
}
