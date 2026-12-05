package model

// prefill_q4k.go — the resident-Q4_K PREFILL lane: a BATCHED prefill that is the structural
// twin of prefillBatchedQ (quant_forward.go), differing in exactly ONE way — each per-layer
// projection GEMM dispatches by resident format, exactly as the per-token sessionQ4KKernel
// does for decode:
//
//   - the q4_k_m majority (self_attn.v_proj/o_proj, mlp.gate/up/down — every identity-
//     normalized matmul weight the loader held raw) runs q4kGemmDispatch, the batched Q4_K
//     GEMM, on the f32 activation: the CPU q4kGemm by default, and under -tags fakmetal with
//     s.MetalQ4K the Metal q4_k dequant-GEMM on the GPU — the same GPU route decode's GEMV
//     already took, so the resident-Q4_K prefill stops running the slow CPU GEMM that timed
//     out real prompts (#1071). Each weight super-block is dequantized ONCE and reused across
//     all P prompt tokens, instead of re-streaming the whole weight matrix P times as the
//     per-token GEMV prefill does. Prefill is compute-bound, so amortizing the dequant +
//     weight bandwidth across the P free axes is what closes the gap to llama.cpp-Metal on
//     the q4_k_m artifact (QWEN36-NATIVE-PERF-PLAN-2026-06-19.md P3).
//   - the resident K-quant minority (kqw: Q5_K/Q6_K weights such as v_proj or down_proj
//     in mixed-quant artifacts) runs kQuantGemmDispatch on the f32 activation.
//   - the normalize-sensitive / Q8 minority (self_attn.q_proj/k_proj always, plus any Q8
//     weight or un-quantized f32 manifest tensor) runs q8GemmDispatch against the
//     q8w store — CPU qGemm8 by default, Metal Q8 GEMM when MetalQ4K is enabled — on a
//     Q8-quantized activation panel.
//
// Everything else — RMSNorm, RoPE, the causal GQA attention over the f32 KV cache, SwiGLU,
// the residuals — is the identical f32 math prefillBatchedQ runs. The cache it builds is the
// same f32 object (Kraw pre-RoPE, K post-RoPE, V, pos), so Evict/Clone and the proven KV
// rungs are unaffected.
//
// Correctness contract vs the per-token Q4K decode path (tokenHiddenQ via sessionQ4KKernel):
//   - For a Q4_K-resident projection, q4kGemm[o,t] is BIT-IDENTICAL to q4kMatRows(row o,
//     activation t) — same per-super-block dequant, same 4-accumulator dot, same super-block
//     order (TestQ4KGemmMatchesMatRows). So the q4_k_m majority produces byte-for-byte the
//     same projection as the proven per-token Q4K path.
//   - For a Q8-minority projection, qGemm8 is the SAME register-blocked tile kernel
//     prefillBatchedQ uses; its relationship to the per-token Q8 GEMV (qMatRows/qdot8) is
//     the documented deferred-reduction / single-rounded-FMA drift already covered by the
//     Q8 path's own gate (argmax-exact vs the oracle, logit-cosine-tight) — NOT a new
//     numerical surface introduced here.
// The end-to-end Q4_K correctness gate is unchanged: greedy-continuation agreement with the
// llama.cpp q4_k_m artifact + first-token id parity (248068), the standard the plan holds
// the whole Q4_K lane to.

import (
	"fmt"
	"os"
	"sync/atomic"
	"time"
)

// qprofMetalGPUNanos / qprofMetalWaitNanos accumulate, under FAK_QPROFILE, the on-GPU execute
// window and the host wait of every observed Metal command buffer (fak#13692 step 1). The prefill
// walk reads their deltas around each projection so the [q4kprof] gemm bucket — host wall-clock that
// also covers commit, the bounded wait and the activation/result memcpy — can be split into
// kernel-only GPU time and host-side overhead instead of crediting the whole bucket to the kernel.
// The counters are process-wide: under FAK_QPROFILE profile one prefill at a time, or concurrent
// sessions' command buffers land in each other's deltas.
var qprofMetalGPUNanos, qprofMetalWaitNanos atomic.Int64

func qprofAddMetal(gpuMS, waitMS float64) {
	qprofMetalGPUNanos.Add(int64(gpuMS * 1e6))
	qprofMetalWaitNanos.Add(int64(waitMS * 1e6))
}

// prefillBatchedQ4K ingests `ids` as a batch through the resident-Q4_K path, appending P
// positions to the cache and returning the LAST token's post-final-norm hidden (caller
// applies the head). It assumes the q4k-hybrid load: every matmul weight is resident in
// EITHER q4kw (raw Q4_K majority) or q8w (Q8 minority); the per-projection dispatch picks
// the right one. Fills the same f32 KV cache the per-token / f32 / Q8 paths build.
func (s *Session) prefillBatchedQ4K(ids []int) []float32 {
	// The dense layer graph bounds one command buffer's panel; walk a longer prompt in
	// panels. Each panel appends its positions before the next reads them as prefix, so the
	// causal result is the single-pass result.
	useGraph := s.denseQ4KPrefillGraphEligible()
	if useGraph && len(ids) > denseQ4KPrefillGraphMaxRows {
		var last []float32
		for lo := 0; lo < len(ids); lo += denseQ4KPrefillGraphMaxRows {
			last = s.prefillBatchedQ4KPanel(ids[lo:min(lo+denseQ4KPrefillGraphMaxRows, len(ids))], true)
		}
		return last
	}
	return s.prefillBatchedQ4KPanel(ids, useGraph)
}

// prefillBatchedQ4KPanel is one batched pass over ids. useGraph admits the dense layer graph
// (metal_dense_prefill_graph.go): each layer boundary — o_proj, residual, post-norm, MLP,
// residual, next layer's input norm and q/k/v — runs as ONE command buffer, with the host
// attention between graphs. A declined segment falls back, for the rest of the panel, to the
// per-projection host route, which is the reference this route is gated against.
type lazyQ8Panel struct {
	X     []float32
	width int
	p     *q8Panel
}

type q4kPrefillRunner struct {
	s                            *Session
	P, H, hd, nH, nKV, w         int
	eps                          float32
	dispatchWorkers              int
	moe                          bool
	scratch                      *q8Panel
	X, normPanel                 []float32
	tQuant, tGemm, tAttn, tGraph time.Duration
	graphGPUms                   float64
	graphCBs                     int
	gemmGPUNanos, gemmWaitNanos  int64
	gemmMACs, gemmUnobservedMACs float64
}

func (r *q4kPrefillRunner) tic() time.Time {
	if qprofOn {
		return time.Now()
	}
	return time.Time{}
}

func (r *q4kPrefillRunner) toc(d *time.Duration, t time.Time) {
	if qprofOn {
		*d += time.Since(t)
	}
}

func (r *q4kPrefillRunner) panel(lz *lazyQ8Panel) *q8Panel {
	if lz.p == nil {
		t := r.tic()
		quantizeBatchPanelInto(r.scratch, lz.X, r.P, lz.width)
		r.toc(&r.tQuant, t)
		lz.p = r.scratch
	}
	return lz.p
}

func (r *q4kPrefillRunner) proj(name string, lz *lazyQ8Panel) []float32 {
	m := r.s.M
	q8Path := m.q4kw[name] == nil && m.kqw[name] == nil && m.q2w[name] == nil
	if q8Path && (m.prism == nil || m.prism.weightWidth[name] == 0) {
		r.panel(lz)
	}
	t := r.tic()
	gpu0, wait0 := qprofMetalGPUNanos.Load(), qprofMetalWaitNanos.Load()
	var out []float32
	Xf := lz.X
	Xrot := m.prismProjectPanel(name, Xf, r.P)
	if qt := m.q4kw[name]; qt != nil {
		out = r.s.q4kGemmDispatch(name, qt, Xrot, r.P)
	} else if qt := m.kqw[name]; qt != nil {
		out = r.s.kQuantGemmDispatch(name, qt, Xrot, r.P)
	} else if qt := m.q2w[name]; qt != nil {
		out = q2MatRowsBatch(qt, Xrot, r.P)
	} else {
		var Xq *q8Panel
		if m.prism != nil && m.prism.weightWidth[name] != 0 {
			Xq = &q8Panel{}
			quantizeBatchPanelInto(Xq, Xrot, r.P, m.prism.weightWidth[name])
		} else {
			Xq = r.panel(lz)
		}
		out = r.s.q8GemmDispatch(name, m.q8(name), Xq)
	}
	r.toc(&r.tGemm, t)
	if qprofOn {
		dGPU := qprofMetalGPUNanos.Load() - gpu0
		r.gemmGPUNanos += dGPU
		r.gemmWaitNanos += qprofMetalWaitNanos.Load() - wait0
		if macs := float64(len(out)) * float64(len(Xf)/r.P); dGPU > 0 {
			r.gemmMACs += macs
		} else {
			r.gemmUnobservedMACs += macs
		}
	}
	return out
}

func (r *q4kPrefillRunner) projGroup(names []string, lz *lazyQ8Panel) [][]float32 {
	m := r.s.M
	out := make([][]float32, len(names))
	q8Members := 0
	for _, name := range names {
		if m.q4kw[name] == nil && m.kqw[name] == nil && m.q2w[name] == nil && m.q8w[name] != nil {
			q8Members++
		}
	}
	var Xq *q8Panel
	cpuGroup := !qprofOn && qgemmGroup && r.P > 1 && r.P <= qgemmGroupMaxP &&
		qgemmMode != qgemmModeLegacy && qgemmMode != qgemmModeAccel
	if q8Members >= 2 && m.prism == nil && (r.s.MetalQ4K || cpuGroup) {
		Xq = r.panel(lz)
	}
	t := r.tic()
	if Xq != nil {
		for i, res := range r.s.q8GemmGroupDispatchDirect(names, Xq, r.P) {
			out[i] = res
		}
	}
	for i, res := range r.s.q4kGemmGroupDispatch(names, lz.X, r.P) {
		if res != nil {
			out[i] = res
		}
	}
	r.toc(&r.tGemm, t)
	for i, name := range names {
		if out[i] == nil {
			out[i] = r.proj(name, lz)
		}
	}
	return out
}

func (r *q4kPrefillRunner) hostLayerIn(l int) (Q, K, V []float32) {
	m, cfg := r.s.M, r.s.M.Cfg
	lp := func(str string) string { return layerName(l, str) }
	Xn := r.normPanel
	parForWork(r.P, r.dispatchWorkers, r.H, func(lo, hi int) {
		wIn := m.tensor(lp("input_layernorm.weight"))
		bIn := m.tensorOptional(lp("input_layernorm.bias"))
		for t := lo; t < hi; t++ {
			switch {
			case cfg.NormGain1p || cfg.LayerNorm:
				copy(Xn[t*r.H:(t+1)*r.H], normCfg(r.X[t*r.H:(t+1)*r.H], wIn, bIn, r.eps, cfg))
			case r.moe:
				prefillNormIntoDisjoint(Xn[t*r.H:(t+1)*r.H], r.X[t*r.H:(t+1)*r.H], wIn, bIn, r.eps, cfg)
			default:
				rmsnormInto(Xn[t*r.H:(t+1)*r.H], r.X[t*r.H:(t+1)*r.H], wIn, r.eps)
			}
		}
	})
	qkv := r.projGroup([]string{lp("self_attn.q_proj.weight"), lp("self_attn.k_proj.weight"), lp("self_attn.v_proj.weight")}, &lazyQ8Panel{X: Xn, width: r.H})
	return qkv[0], qkv[1], qkv[2]
}

func (r *q4kPrefillRunner) hostLayerOut(l int, attnOut []float32) {
	m, cfg := r.s.M, r.s.M.Cfg
	lp := func(str string) string { return layerName(l, str) }
	O := r.proj(lp("self_attn.o_proj.weight"), &lazyQ8Panel{X: attnOut, width: r.nH * r.hd})
	for t := 0; t < r.P; t++ {
		m.addBiasIfPresent(O[t*r.H:(t+1)*r.H], lp("self_attn.o_proj.bias"))
	}
	parForWork(len(r.X), r.dispatchWorkers, 1, func(lo, hi int) {
		for i := lo; i < hi; i++ {
			r.X[i] += O[i]
		}
	})
	if r.moe {
		m.prefillRowFFN(l, r.X, r.P, r.H, r.eps, cfg, r.s.tokenHiddenQKernel())
		return
	}
	Xn2 := r.normPanel
	parForWork(r.P, r.dispatchWorkers, r.H, func(lo, hi int) {
		wPost := m.tensor(lp("post_attention_layernorm.weight"))
		bPost := m.tensorOptional(lp("post_attention_layernorm.bias"))
		for t := lo; t < hi; t++ {
			if cfg.NormGain1p || cfg.LayerNorm {
				copy(Xn2[t*r.H:(t+1)*r.H], normCfg(r.X[t*r.H:(t+1)*r.H], wPost, bPost, r.eps, cfg))
			} else {
				rmsnormInto(Xn2[t*r.H:(t+1)*r.H], r.X[t*r.H:(t+1)*r.H], wPost, r.eps)
			}
		}
	})
	I := cfg.IntermediateSize
	gu := r.projGroup([]string{lp("mlp.gate_proj.weight"), lp("mlp.up_proj.weight")}, &lazyQ8Panel{X: Xn2, width: r.H})
	G, U := gu[0], gu[1]
	for t := 0; t < r.P; t++ {
		m.addBiasIfPresent(G[t*I:(t+1)*I], lp("mlp.gate_proj.bias"))
		m.addBiasIfPresent(U[t*I:(t+1)*I], lp("mlp.up_proj.bias"))
	}
	parForWork(len(G), r.dispatchWorkers, 1, func(lo, hi int) {
		for i := lo; i < hi; i++ {
			G[i] = act(G[i], cfg) * U[i]
		}
	})
	Down := r.proj(lp("mlp.down_proj.weight"), &lazyQ8Panel{X: G, width: I})
	for t := 0; t < r.P; t++ {
		m.addBiasIfPresent(Down[t*r.H:(t+1)*r.H], lp("mlp.down_proj.bias"))
	}
	parForWork(len(r.X), r.dispatchWorkers, 1, func(lo, hi int) {
		for i := lo; i < hi; i++ {
			r.X[i] += Down[i]
		}
	})
}

func (r *q4kPrefillRunner) logProfile(t0 time.Time) {
	if !qprofOn {
		return
	}
	total := time.Since(t0)
	rest := total - r.tGemm - r.tAttn - r.tQuant - r.tGraph
	ms := func(d time.Duration) float64 { return float64(d.Nanoseconds()) / 1e6 }
	fmt.Fprintf(os.Stderr, "[q4kprof P=%d] total=%.1f  gemm=%.1f  attn=%.1f  quant=%.1f  rest(norm/rope/resid)=%.1f  graph=%.1f (gpu=%.1f cbs=%d) ms\n",
		r.P, ms(total), ms(r.tGemm), ms(r.tAttn), ms(r.tQuant), ms(rest), ms(r.tGraph), r.graphGPUms, r.graphCBs)
	gpuMS, waitMS := float64(r.gemmGPUNanos)/1e6, float64(r.gemmWaitNanos)/1e6
	tflops := func(msv float64) float64 {
		if msv <= 0 {
			return 0
		}
		return 2 * r.gemmMACs / (msv * 1e9)
	}
	wallTFLOPs := 0.0
	if ms(r.tGemm) > 0 {
		wallTFLOPs = 2 * (r.gemmMACs + r.gemmUnobservedMACs) / (ms(r.tGemm) * 1e9)
	}
	fmt.Fprintf(os.Stderr, "[q4kprof P=%d] gemm_gpu=%.1f  gemm_wait=%.1f  gemm_host_other=%.1f ms  gemm_macs=%.3e  unobserved_macs=%.3e  tflops_gpu=%.2f  tflops_wall=%.2f\n",
		r.P, gpuMS, waitMS, ms(r.tGemm)-waitMS, r.gemmMACs, r.gemmUnobservedMACs, tflops(gpuMS), wallTFLOPs)
}

func (s *Session) prefillBatchedQ4KPanel(ids []int, useGraph bool) []float32 {
	m, cfg := s.M, s.M.Cfg
	H, hd := cfg.HiddenSize, cfg.HeadDim
	nH, nKV := cfg.NumHeads, cfg.NumKVHeads
	P := len(ids)
	base := s.Cache.Len()
	t0 := time.Now()

	X := make([]float32, P*H)
	if m.Q2KEmbedding != nil {
		scale := cfg.embedScale()
		for t, id := range ids {
			if err := m.Q2KEmbedding.GatherRow(id, X[t*H:(t+1)*H], scale); err != nil {
				panic(err)
			}
		}
	} else {
		embed := m.embedRows()
		for t, id := range ids {
			copy(X[t*H:(t+1)*H], embed[id*H:(id+1)*H])
			m.prismInverseEmbeddingRow("model.embed_tokens.weight", X[t*H:(t+1)*H])
			scaleEmbedInPlace(X[t*H:(t+1)*H], cfg)
		}
	}

	cosP := make([][]float32, P)
	sinP := make([][]float32, P)
	for t := 0; t < P; t++ {
		cosP[t], sinP[t] = ropeRow(cfg, base+t)
	}
	if s.MetalQ4K {
		m.metalQ4KWeights()
		m.metalQ8Weights()
	}

	r := &q4kPrefillRunner{
		s: s, P: P, H: H, hd: hd, nH: nH, nKV: nKV, w: nKV * hd,
		eps: float32(cfg.RMSNormEps), dispatchWorkers: currentWorkerCount(),
		moe: cfg.IsMoE(), scratch: &q8Panel{}, X: X, normPanel: make([]float32, P*H),
	}

	graphStep := func(prev int, attnOut []float32, next int) (Q, K, V []float32, ok bool) {
		t := r.tic()
		Q, K, V, receipt, ok := s.denseQ4KGraphSegment(prev, attnOut, next, r.X, P)
		r.toc(&r.tGraph, t)
		if !ok {
			useGraph = false
			s.recordMetalFallback(MetalFallbackDensePrefillGraphHost)
			return nil, nil, nil, false
		}
		r.graphCBs++
		r.graphGPUms += receipt.GPUMilliseconds
		return Q, K, V, true
	}

	grp := cfg.GroupSize()
	scale := cfg.attnScale()
	attnCap := float32(cfg.AttnSoftcap)
	var pending []float32
	for l := 0; l < cfg.NumLayers; l++ {
		var Q, K, V []float32
		viaGraph := false
		if useGraph {
			Q, K, V, viaGraph = graphStep(l-1, pending, l)
		}
		if !viaGraph {
			if l > 0 {
				r.hostLayerOut(l-1, pending)
			}
			Q, K, V = r.hostLayerIn(l)
		}
		for t := 0; t < P; t++ {
			m.applyProjBias(l, Q[t*nH*hd:(t+1)*nH*hd], K[t*r.w:(t+1)*r.w], V[t*r.w:(t+1)*r.w])
			m.applyLayerQKNorm(l, Q[t*nH*hd:(t+1)*nH*hd], K[t*r.w:(t+1)*r.w])
		}
		s.Cache.Kraw[l] = append(s.Cache.Kraw[l], K...)
		parForWork(P, r.dispatchWorkers, (nH+nKV)*hd, func(lo, hi int) {
			for t := lo; t < hi; t++ {
				ropeRowQKInto(Q[t*nH*hd:(t+1)*nH*hd], K[t*r.w:(t+1)*r.w], cosP[t], sinP[t], hd, nH, nKV)
			}
		})
		s.Cache.appendBatchedKV(l, K, V, P, r.w)
		Kl, Vl := s.Cache.attentionRows(l)

		attnOut := make([]float32, P*nH*hd)
		tA := r.tic()
		s.attnPrefillDispatch(s.MetalQ4K, attnOut, Q, Kl, Vl, P, base, nH, hd, r.w, grp, cfg.windowForLayer(l), l, scale, attnCap, fdot, nil)
		r.toc(&r.tAttn, tA)
		pending = attnOut
	}
	viaGraph := false
	if useGraph {
		_, _, _, viaGraph = graphStep(cfg.NumLayers-1, pending, -1)
	}
	if !viaGraph {
		r.hostLayerOut(cfg.NumLayers-1, pending)
	}

	for t := 0; t < P; t++ {
		s.Cache.appendPosition(base+t, ids[t])
	}
	r.logProfile(t0)
	return m.finalNorm(r.X[(P-1)*H : P*H])
}
