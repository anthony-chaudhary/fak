//go:build darwin && arm64 && cgo

package model

import (
	"testing"

	"github.com/anthony-chaudhary/fak/internal/metalgemm"
)

func TestMetalDecodeResidentMatchesCPU(t *testing.T) {
	if !metalgemm.Available() {
		t.Skip("no Metal device available")
	}
	defer func() { metalgemm.ResetQ8(); metalgemm.DecodeReset() }()

	cfg := syntheticDecodeCfg()
	m := NewSynthetic(cfg)
	m.Quantize()
	if !m.metalDecodeConfig() {
		t.Fatal("metalDecodeConfig declined for the dense synthetic model — resident path would not engage")
	}
	prompt := []int{3, 7, 11, 5, 17, 19, 23, 29, 31, 37, 41, 43}

	cpu := m.NewSession()
	cpu.Quant = true
	lgC := cpu.Prefill(prompt)
	gpu := m.NewSession()
	gpu.Quant = true
	lgG := gpu.Prefill(prompt) // CPU prefill (s.Metal still false)
	gpu.Metal = true           // resident decode for the Step calls below

	if argmaxF(lgC) != argmaxF(lgG) {
		t.Fatalf("CPU prefill diverged between sessions: %d vs %d", argmaxF(lgC), argmaxF(lgG))
	}
	tok := argmaxF(lgC)
	cStep := cpu.Step(tok)
	gStep := gpu.Step(tok)
	cos, maxRel := cosineAndMaxRel(cStep, gStep)
	if argmaxF(cStep) != argmaxF(gStep) || cos < 0.999 {
		t.Errorf("resident decode step: cpu argmax=%d gpu argmax=%d cos=%.6f maxRel=%.4g (want same argmax, cos>=0.999)\n  cpu[:6]=%v\n  gpu[:6]=%v",
			argmaxF(cStep), argmaxF(gStep), cos, maxRel, head6(cStep), head6(gStep))
	} else {
		t.Logf("resident decode step: argmax=%d cos=%.6f maxRel=%.4g OK", argmaxF(gStep), cos, maxRel)
	}

	greedy := func(metal bool) []int {
		s := m.NewSession()
		s.Quant = true
		lg := s.Prefill(prompt)
		s.Metal = metal
		var seq []int
		for i := 0; i < 8; i++ {
			n := argmaxF(lg)
			seq = append(seq, n)
			lg = s.Step(n)
		}
		return seq
	}
	cpuSeq := greedy(false)
	gpuSeq := greedy(true)
	for i := range cpuSeq {
		if cpuSeq[i] != gpuSeq[i] {
			t.Errorf("greedy decode diverged at token %d: cpu=%d gpu=%d\n  cpu=%v\n  gpu=%v", i, cpuSeq[i], gpuSeq[i], cpuSeq, gpuSeq)
			return
		}
	}
	t.Logf("resident decode greedy sequence matches CPU = %v", gpuSeq)
}

func head6(v []float32) []float32 {
	if len(v) < 6 {
		return v
	}
	return v[:6]
}
