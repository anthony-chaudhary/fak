//go:build darwin && arm64 && cgo

package model

import (
	"sync/atomic"

	"github.com/anthony-chaudhary/fak/internal/metalgemm"
)

var denseQ4KPrefillGraphOff atomic.Bool

func SetDenseQ4KPrefillGraph(on bool) { denseQ4KPrefillGraphOff.Store(!on) }

var denseQ4KGraphFailSegmentForTest = -1

const denseQ4KPrefillGraphMaxRows = 1024

func (s *Session) denseQ4KPrefillGraphEligible() bool {
	if denseQ4KPrefillGraphOff.Load() || s == nil || !s.MetalQ4K || !metalgemm.Available() {
		return false
	}
	m := s.M
	cfg := m.Cfg
	if m.prism != nil || cfg.IsMoE() || cfg.LayerNorm || cfg.NormGain1p || !siluGatedMLP(cfg) || cfg.HiddenSize%32 != 0 {
		return false
	}
	for l := 0; l < cfg.NumLayers; l++ {
		lp := func(str string) string { return layerName(l, str) }
		if m.has(lp("self_attn.o_proj.bias")) || !m.biasFreeGatedMLP(lp("mlp.gate_proj.bias"), lp("mlp.up_proj.bias"), lp("mlp.down_proj.bias")) {
			return false
		}
		for _, name := range denseProjectionNames(lp) {
			if !qwen35MetalMTPProjectionReady(m, name) {
				return false
			}
		}
	}
	return true
}

func (s *Session) denseQ4KGraphSegment(prev int, attn []float32, next int, X []float32, P int) (q, k, v []float32, receipt metalgemm.GraphReceipt, ok bool) {
	m, cfg := s.M, s.M.Cfg
	H := cfg.HiddenSize
	eps := float32(cfg.RMSNormEps)
	head := next
	if head < 0 {
		head = cfg.NumLayers
	}
	if head == denseQ4KGraphFailSegmentForTest {
		return nil, nil, nil, receipt, false
	}
	g, err := metalgemm.BeginProjectionGraph(X, nil, nil, P, H)
	if err != nil {
		return nil, nil, nil, receipt, false
	}
	defer g.Free()
	g.SetQ4KGEMMMode(metalgemm.Q4KGEMMModeForPrompt(P))
	g.SetQ6KGEMMMode(metalgemm.Q6KGEMMModeForPrompt(P))
	s.observeQ4KPrefillGEMM(q4kPrefillGEMMExecutionLabel(
		metalgemm.Q4KGEMMIdentityForMode(P, g.Q4KGEMMMode(), metalgemm.Q4KGEMMNotExecuted).Requested))
	x, err := g.Input(H)
	if err != nil {
		return nil, nil, nil, receipt, false
	}
	quantized := map[*metalgemm.GraphResult]*metalgemm.QuantizedGraphResult{}
	if prev >= 0 {
		lp := func(str string) string { return layerName(prev, str) }
		a, err := g.Upload(attn, cfg.NumHeads*cfg.HeadDim)
		if err != nil {
			return nil, nil, nil, receipt, false
		}
		o, err := qwen35GraphProjection(g, s, lp("self_attn.o_proj.weight"), a, quantized)
		if err != nil || g.AddInPlace(x, o) != nil {
			return nil, nil, nil, receipt, false
		}
		xn2, err := g.RMSNorm(x, m.tensor(lp("post_attention_layernorm.weight")), eps, false)
		if err != nil {
			return nil, nil, nil, receipt, false
		}
		gu, err := qwen35GraphProjections(g, s, []string{lp("mlp.gate_proj.weight"), lp("mlp.up_proj.weight")}, xn2, quantized)
		if err != nil || g.SwiGLUInPlace(gu[0], gu[1]) != nil {
			return nil, nil, nil, receipt, false
		}
		down, err := qwen35GraphProjection(g, s, lp("mlp.down_proj.weight"), gu[0], quantized)
		if err != nil || g.AddInPlace(x, down) != nil {
			return nil, nil, nil, receipt, false
		}
	}
	terminal := []*metalgemm.GraphResult{x}
	if next >= 0 {
		lp := func(str string) string { return layerName(next, str) }
		xn, err := g.RMSNorm(x, m.tensor(lp("input_layernorm.weight")), eps, false)
		if err != nil {
			return nil, nil, nil, receipt, false
		}
		qkv, err := qwen35GraphProjections(g, s, []string{lp("self_attn.q_proj.weight"), lp("self_attn.k_proj.weight"), lp("self_attn.v_proj.weight")}, xn, quantized)
		if err != nil {
			return nil, nil, nil, receipt, false
		}
		terminal = append(terminal, qkv...)
	}
	outs, receipt, err := g.FinishRead(terminal...)
	if err != nil || !receipt.Committed || !receipt.CompletedWait {
		return nil, nil, nil, receipt, false
	}
	s.countMetalGraphCommandBuffer(1)
	copy(X, outs[0])
	if next >= 0 {
		q, k, v = outs[1], outs[2], outs[3]
	}
	return q, k, v, receipt, true
}
