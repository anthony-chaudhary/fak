package model

import (
	"fmt"
	"math"
	"sort"

	"github.com/anthony-chaudhary/fak/internal/model/ffn"
	"github.com/anthony-chaudhary/fak/internal/model/softmax"
)

// MoE (Mixture-of-Experts) FFN — the rank-7 structural axis of MODEL-ARCH-SEAM.
//
// The FFN sub-layer is the ONLY thing MoE changes. It is KV-orthogonal: the
// attention block, the KV cache (Cache.K/V/Kraw), Evict, and Clone are untouched,
// because every cache append lives in the attention section and the FFN writes
// only the residual delta. So kvmmu / R2 / R14 are entirely MoE-agnostic.
//
// Two FFN forms share one seam (ffnKind):
//
//   - DenseSwiGLU (Llama default): one gate/up/down SwiGLU. The math here is the
//     VERBATIM dense FFN — same matmul kernel, same loop order — so a dense config
//     (NumExperts==0) is Float32bits-identical to the inline FFN it replaces.
//   - MoE (Mixtral / Qwen3-MoE): a router (gate matmul -> softmax over ALL experts
//     -> top-k select -> optional renorm of the k gates) + per-expert SwiGLU over
//     the routed token + gate-weighted sum into the residual delta.
//
// The dispatch returns the residual DELTA (the value added to x), never mutating
// x — keeping the residual-add at the single FFN call site, exactly as the dense
// inline code did.

// ffnKind is the FFN sub-layer interface: given the post-attention-normed hidden
// xn for one position, return the residual delta to add to x. The mat kernel is
// the layer's f32 matmul (matRows / parMatRows) so the FFN shares the exact
// reduction order of the rest of the block.
type ffnKind interface {
	apply(m *Model, layer int, xn any, mat matKernel) []float32
}

// ffnFor selects the FFN form for the model. Dense is the default; an MoE config
// (NumExperts>0) selects the router path. Derived per call from Config so no extra
// state threads through Session.
func ffnFor(cfg Config) ffnKind {
	if cfg.IsMoE() {
		return moeFFN{}
	}
	if cfg.DenseMLP {
		return denseActivationMLP{}
	}
	return denseSwiGLU{}
}

// ffnForLayer keeps the old config-level default, but lets hybrid MoE checkpoints
// use dense SwiGLU on layers whose manifest carries dense MLP tensors instead of a
// router. Qwen3-MoE tiny fixtures use this pattern: dense layer 0, sparse layer 1.
func (m *Model) ffnForLayer(layer int) ffnKind {
	if !m.Cfg.IsMoE() {
		return ffnFor(m.Cfg)
	}
	// GLM-MoE-DSA: the first FirstKDenseReplace layers are DENSE (a plain SwiGLU MLP with
	// ffn_gate/up/down -> mlp.{gate,up,down}_proj), and only the layers after them carry a routed
	// MoE block (ffn_gate_inp -> the mlp.gate.weight router). Gate on BOTH the per-layer router
	// presence AND the dense-prefix count: a dense layer must never reach glmMoeFFN (whose router
	// mul would panic in glmDsaWeightHAL for a router weight that does not exist on that layer).
	// hasWeight (not m.has): on the quantized serve the router/dense-MLP weights live in
	// q8w/q4kw, not the f32 manifest, so keying dispatch on m.has would mis-route every layer
	// — a dense first-k GLM layer would fall through to moeFFN whose router mul panics in
	// glmDsaWeightHAL ("missing resident weight …mlp.gate.weight" — the dense layer has none).
	if m.Cfg.usesMLAMoELayout() && layer >= m.Cfg.FirstKDenseReplace && m.hasWeight(routerName(layer)) {
		// Expert-parallel dispatch (#971): when a serve requested EP (epRanks > 1) and the
		// expert tiling is valid for this config, route the routed-expert delta through the
		// EP twin instead of the monolith. ExpertParallelPlan fails closed (ranks must be in
		// [1,NumExperts]); on any plan error keep the proven monolith — the no-op default for
		// epRanks 0/1 and the safe fallback for a degenerate rank count. The reduction runs
		// through the Collective the serve wired (expertParallelCollective): the device NCCL
		// CollectiveBackend on a multi-GPU box, else the single-box LocalCollective — so the
		// decode all-reduce crosses the GPUs serve.go required Caps().Collective for, instead
		// of a hardcoded host-side reduce.
		if m.epRanks > 1 {
			if plan, err := ExpertParallelPlan(m.Cfg.NumExperts, m.epRanks); err == nil {
				// A sharded rank (epRankSet — this process loaded only its band) takes the
				// rank-local path: compute only plan.Shards[epRank] and reduce across the process
				// group. Otherwise the single-process all-band path (every existing serve / test).
				if rank, ok := m.expertParallelRankLocal(); ok {
					return glmMoeEPFFN{plan: plan, coll: m.expertParallelCollective(), rankLocal: true, rank: rank}
				}
				return glmMoeEPFFN{plan: plan, coll: m.expertParallelCollective()}
			}
		}
		return glmMoeFFN{}
	}
	if m.Cfg.isMiniMaxM4() {
		if m.hasWeight(routerName(layer)) {
			return glmMoeFFN{}
		}
		if m.hasWeight(layerName(layer, "mlp.gate_proj.weight")) {
			return minimaxM4DenseFFN{}
		}
	}
	if m.Cfg.isMiniMaxSparseAttn() {
		if m.hasWeight(routerName(layer)) {
			return minimaxMoeFFN{}
		}
		// A first-k DENSE MiniMax layer (no router) is an OAI MLP at DenseIntermediateSize,
		// not the generic plain-SiLU denseSwiGLU — see minimaxDenseFFN.
		if m.hasWeight(layerName(layer, "mlp.gate_proj.weight")) {
			return minimaxDenseFFN{}
		}
	}
	if m.hasWeight(routerName(layer)) {
		return moeFFN{}
	}
	if m.hasWeight(layerName(layer, "mlp.gate_proj.weight")) {
		if m.Cfg.DenseMLP {
			return denseActivationMLP{}
		}
		return denseSwiGLU{}
	}
	return moeFFN{}
}

// The shared model-local admission for the fused on-GPU gated-FFN fast path is the
// conjunction of two allocation-free predicates: siluGatedMLP (the activation policy) and
// biasFreeGatedMLP (the projection triple carries no bias). The dense, routed-expert (HAL
// and Metal) and Qwen shared-expert adapters all express this same SiLU-only, bias-free
// requirement; centralizing it keeps the policy consistent while each caller retains its
// own backend/session gating, residency checks, kernel calls, fallback order and counters.
//
// They are two predicates rather than one because Go evaluates call arguments eagerly:
// the activation policy is the FIRST conjunct at each call site, so on a GELU model the
// bias-name arguments are never built and the original short-circuit (and its allocation
// profile) is preserved exactly. Each caller keeps its own lookup order for the biases.

// siluGatedMLP reports the plain-SiLU activation policy (neither GELU flag).
func siluGatedMLP(cfg Config) bool { return !cfg.ActGeluTanh && !cfg.ActGeluErf }

// biasFreeGatedMLP reports whether the gate/up/down projections carry no bias, probing
// the three names in caller-supplied order and short-circuiting like the inline checks.
func (m *Model) biasFreeGatedMLP(gateBias, upBias, downBias string) bool {
	return !m.has(gateBias) && !m.has(upBias) && !m.has(downBias)
}

// denseSwiGLU is the verbatim dense FFN: g=gate(xn); u=up(xn); g=silu(g)*u;
// delta=down(g). Identical kernel and loop order to the inline SwiGLU it replaces,
// so the dense path stays bit-identical (the load-bearing no-op gate).
type denseSwiGLU struct{}

func (denseSwiGLU) apply(m *Model, layer int, xn any, mat matKernel) []float32 {
	cfg := m.Cfg
	H, I := cfg.HiddenSize, cfg.IntermediateSize
	p := func(s string) string { return layerName(layer, s) }
	// Fused on-GPU MLP fast path: when the resident-Q4_K Metal kernel is active, the activation is
	// silu (no GELU), and the MLP carries no bias, run gate→silu·up→down in ONE command buffer with
	// the I-wide intermediate resident on the GPU (the per-token decode lever, #67). Falls through to
	// the per-matmul path otherwise (bit-identical up to GPU float-order; pinned by the decode parity
	// gate). _ = I keeps the dims referenced when this returns early.
	if siluGatedMLP(cfg) && m.biasFreeGatedMLP(p("mlp.gate_proj.bias"), p("mlp.up_proj.bias"), p("mlp.down_proj.bias")) {
		if sk, ok := mat.(sessionQ4KKernel); ok {
			if xf, ok2 := xn.([]float32); ok2 {
				if out := sk.s.q4kFusedMLP(p("mlp.gate_proj.weight"), p("mlp.up_proj.weight"), p("mlp.down_proj.weight"), xf); out != nil {
					return out
				}
			}
		}
	}
	// gate and up share the same normed input xn — run them as one group so the resident-Q4_K
	// Metal kernel issues both in a single command buffer (the per-token decode lever, #67).
	gu := mulGroup(mat, []string{p("mlp.gate_proj.weight"), p("mlp.up_proj.weight")}, xn, []int{I, I}, H)
	g, u := gu[0], gu[1]
	m.addBiasIfPresent(g, p("mlp.gate_proj.bias"))
	m.addBiasIfPresent(u, p("mlp.up_proj.bias"))
	out, err := ffn.Gated(g, u, func(v float32) float32 { return act(v, cfg) }, func(activated []float32) ([]float32, error) {
		return mat.mul(p("mlp.down_proj.weight"), mat.prep(activated), H, I), nil
	})
	if err != nil {
		panic(err)
	}
	m.addBiasIfPresent(out, p("mlp.down_proj.bias"))
	return out
}

type denseActivationMLP struct{}

func (denseActivationMLP) apply(m *Model, layer int, xn any, mat matKernel) []float32 {
	cfg := m.Cfg
	H, I := cfg.HiddenSize, cfg.IntermediateSize
	p := func(s string) string { return layerName(layer, s) }
	h := mat.mul(p("mlp.gate_proj.weight"), xn, I, H)
	m.addBiasIfPresent(h, p("mlp.gate_proj.bias"))
	for i := 0; i < I; i++ {
		h[i] = act(h[i], cfg)
	}
	out := mat.mul(p("mlp.down_proj.weight"), mat.prep(h), H, I)
	m.addBiasIfPresent(out, p("mlp.down_proj.bias"))
	return out
}

// expertIntermediate is the per-ROUTED-EXPERT FFN width. It differs from the dense
// IntermediateSize on models whose experts are narrower than the dense MLP (GLM-5.2:
// expert_feed_forward_length=2048 vs the dense ffn ~12288). Falls back to IntermediateSize
// when MoEIntermediateSize is unset (Mixtral / Qwen3-MoE GGUFs do not carry the key), so
// those models are byte-for-byte unchanged.
func (c Config) expertIntermediate() int {
	if c.MoEIntermediateSize > 0 {
		return c.MoEIntermediateSize
	}
	return c.IntermediateSize
}

// ScratchFFNWidth is the per-token FFN width transient-scratch estimators price. The dense
// IntermediateSize wins when declared; an MoE-only width declaration (real DeepSeek-V4
// checkpoints declare only moe_intermediate_size) falls back to the expert width so the
// estimate does not degenerate to zero or one row. Unlike expertIntermediate, a declared
// dense width keeps precedence: it is the conservative (wider) transient.
func (c Config) ScratchFFNWidth() int {
	if c.IntermediateSize <= 0 && c.MoEIntermediateSize > 0 {
		return c.MoEIntermediateSize
	}
	return c.IntermediateSize
}

// routedExpertKQuantActive reports whether mat is backed by a session whose
// backend explicitly supports resident routed k-quant experts. Such a backend
// must reach the per-expert loop: the older host-batched GLM shortcut otherwise
// consumes the same Q4_K tensors first and silently bypasses device execution.
// Keying on the session CAPABILITY (not the concrete kernel type) is what makes
// the live glm_moe_dsa decode reachable: decodeBandGLMDsa builds backendKernel,
// never sessionQ4KKernel, so the old type-assert always missed the device routed
// path and the host scalar batch always won (#5111). splitKernel and
// residentKernel expose no session here (nil) — under --cpu-offload-experts the
// experts are host-pinned by design — and non-capable backends (cpu-ref, Metal)
// return false, so their paths stay byte-identical. supportsRoutedExpertKQuant is
// nil-safe on a nil receiver.
func routedExpertKQuantActive(mat matKernel) bool {
	var sess *Session
	switch mk := mat.(type) {
	case sessionQ4KKernel:
		sess = mk.s
	case backendKernel:
		sess = mk.s
	}
	return sess.supportsRoutedExpertKQuant()
}

// expertSwiGLU runs one expert's dense SwiGLU over xn and returns its [H] output.
// It is the per-expert primitive the MoE weighted sum reuses — the same SwiGLU
// arithmetic as the dense path, just over an expert-indexed weight set.
func expertSwiGLU(m *Model, layer, expert int, xn any, mat matKernel) []float32 {
	cfg := m.Cfg
	H, I := cfg.HiddenSize, cfg.expertIntermediate()
	gn := expertName(layer, expert, "gate_proj.weight")
	un := expertName(layer, expert, "up_proj.weight")
	dn := expertName(layer, expert, "down_proj.weight")
	// The session behind mat, when it has one. Admit sessionQ4KKernel (the generic
	// blockStep kernel) and backendKernel (what decodeBandGLMDsa actually builds).
	// residentKernel carries none, and splitKernel is deliberately NOT admitted here:
	// under --n-cpu-moe the experts are HOST-routed by design, so resolving a session
	// from the split would re-arm the pre-existing expertSwiGLUHAL route below and upload
	// host-offloaded expert bytes to device memory — exactly the residency the operator's
	// --n-cpu-moe did NOT budget. The #13128 engine choice on the split resolves its OWN
	// session inside splitDeviceExpertInput, so this seam can move the COMPUTE without
	// touching residency.
	var sess *Session
	switch mk := mat.(type) {
	case sessionQ4KKernel:
		sess = mk.s
	case backendKernel:
		sess = mk.s
	}
	// CUDA/device HAL route: keep all three expert projections and SwiGLU on the
	// backend. The helper admits only bias-free SiLU experts whose gate/up/down
	// weights all have an honest resident Q4_K or staged F16 k-quant representation.
	if siluGatedMLP(cfg) &&
		m.biasFreeGatedMLP(expertName(layer, expert, "gate_proj.bias"), expertName(layer, expert, "up_proj.bias"), expertName(layer, expert, "down_proj.bias")) {
		// expertSwiGLUHAL itself gates on supportsRoutedExpertKQuant + halW, so a
		// non-capable backend returns ok=false and falls through unchanged (#5111).
		if sess != nil {
			if xf, ok := xn.([]float32); ok {
				if out, ok := sess.expertSwiGLUHAL(gn, un, dn, xf); ok {
					sess.recordRoutedExpertDeviceHAL(1)
					return out
				}
			}
		}
		// #13128 engine selection on the --n-cpu-moe split: the split routes a routed
		// expert's BYTES to host RAM (hostOffloadWeight), and until now that pinned its
		// COMPUTE to the host CPU for the life of the session. On a unified-memory device
		// residency and engine are independent: when a device kernel exists for this
		// expert's encoding, run gate/up + SwiGLU on the device (it reads the same pool),
		// even though the bytes remain host-resident. The same bias/SiLU guard as the HAL
		// route above applies, and q4kExpertInputHAL declines cleanly for any encoding or
		// session the device kernel cannot serve, leaving the host arm byte-for-byte.
		if sk, ok := mat.(splitKernel); ok {
			if _, ok := xn.([]float32); ok {
				if ds, out, ok := sk.splitDeviceExpertInput(layer, expert, xn); ok {
					// Gate/up + SwiGLU ran device-side; the host-CPU down projection below
					// (mat.mul(dn, ...) on the split's host side) finishes the expert exactly
					// as the host arm does, so the result matches within the device's f32
					// reduction-order tolerance (pinned by the parity witness).
					out2 := mat.mul(dn, mat.prep(out), H, I)
					m.addBiasIfPresent(out2, expertName(layer, expert, "down_proj.bias"))
					ds.recordRoutedExpertDeviceHAL(1)
					return out2
				}
			}
		}
	}
	// Past the device-HAL route, so this expert runs somewhere else: the Metal fused MLP
	// below, the host k-quant GEMV, or the generic mulGroup dispatch. Recording it here —
	// the single point every non-HAL route flows through — is what lets a hardware
	// witness PROVE the device path executed rather than infer it from throughput, the
	// gap that hid #4843's unreachable device path for three weeks (#5111).
	sess.recordRoutedExpertOffHAL(1)
	q6Down := false
	if dq := m.kqw[dn]; dq != nil && dq.kind == kindQ6K {
		q6Down = true
	}
	// Fused on-GPU expert MLP fast path: when the resident-Q4_K Metal kernel is active, the
	// activation is silu (no GELU), and this expert carries no bias, run gate→silu·up→down for the
	// ONE fired expert in a single command buffer with the I-wide intermediate resident — the same
	// per-token decode lever the dense MLP already uses (q4kFusedMLP, #67), now applied to each of
	// the top-k routed experts (which are the FFN-dominant work on a Qwen3.6-27B q4_k serve). Falls
	// through to the per-matmul mulGroup path otherwise, bit-identical up to GPU float-order.
	if siluGatedMLP(cfg) &&
		m.biasFreeGatedMLP(expertName(layer, expert, "gate_proj.bias"), expertName(layer, expert, "up_proj.bias"), expertName(layer, expert, "down_proj.bias")) {
		if sk, ok := mat.(sessionQ4KKernel); ok {
			if xf, ok2 := xn.([]float32); ok2 {
				if out := sk.s.q4kFusedMLP(gn, un, dn, xf); out != nil {
					if q6Down {
						sk.s.recordMetalFusedQ6KDownExperts(1, false)
					}
					return out
				}
				if q6Down {
					sk.s.recordMetalFusedQ6KDownFallback(1)
				}
			}
		}
	}
	// CUDA and other HAL device backends already have a native resident Q4_K MatMul and SwiGLU,
	// but the legacy sessionQ4KKernel below otherwise dispatches these expert projections through
	// q4kMatRowsDispatch, whose non-Metal implementation is the host scalar path. Keep gate/up and
	// their I-wide activation on the backend when possible.
	//
	// The Q5_K/Q6_K DOWN device kernels now exist (#13129), so try the full gate/up/down seam first:
	// when the down weight resolves to a device kernel it runs there too and the fused intermediate
	// never crosses back to host. Only when that declines does the narrow gate/up seam run and read
	// back the intermediate for the still-host down projection, byte-for-byte as before.
	if sk, ok := mat.(sessionQ4KKernel); ok {
		if out, ok := q4kExpertGateUpDownHAL(sk.s, gn, un, dn, xn, I, H); ok {
			return out
		}
	}
	g, residentInput := q4kExpertInputHAL(func() *Session { sk, _ := mat.(sessionQ4KKernel); return sk.s }(), gn, un, xn, I, H)
	var out []float32
	if !residentInput {
		// gate+up share the same activation xn, so dispatch them as ONE group: a Q4_K session kernel
		// quantizes xn once and runs both output sets under a single goroutine barrier (the same
		// fused-dispatch the dense FFN already uses via mulGroup), and every other kernel falls back
		// to the identical two separate muls. Bit-for-bit equal to the prior gate-then-up calls.
		gu := mulGroup(mat, []string{gn, un}, xn, []int{I, I}, H)
		var u []float32
		g, u = gu[0], gu[1]
		m.addBiasIfPresent(g, expertName(layer, expert, "gate_proj.bias"))
		m.addBiasIfPresent(u, expertName(layer, expert, "up_proj.bias"))
		// Delegate the ordered host gating and the single down projection to the shared
		// ffn.Gated component (fak#13449), as denseSwiGLU and qwen35SharedExpert already do.
		// The gate/up projection kernel, the bias order, and the residentInput arm above are
		// untouched; Gated fuses act(g)*u in increasing index order (ffn.ApplyInPlace) and
		// projects the activated row through the same host mat.mul once.
		fused, err := ffn.Gated(g, u, func(v float32) float32 { return act(v, cfg) }, func(activated []float32) ([]float32, error) {
			return mat.mul(dn, mat.prep(activated), H, I), nil
		})
		if err != nil {
			panic(err)
		}
		out = fused
	} else {
		out = mat.mul(dn, mat.prep(g), H, I)
	}
	m.addBiasIfPresent(out, expertName(layer, expert, "down_proj.bias"))
	return out
}

func expertGPTOSS(m *Model, layer, expert int, xn any, mat matKernel) []float32 {
	cfg := m.Cfg
	H, I := cfg.HiddenSize, cfg.IntermediateSize
	g := mat.mul(expertName(layer, expert, "gate_proj.weight"), xn, I, H)
	u := mat.mul(expertName(layer, expert, "up_proj.weight"), xn, I, H)
	m.addBiasIfPresent(g, expertName(layer, expert, "gate_proj.bias"))
	m.addBiasIfPresent(u, expertName(layer, expert, "up_proj.bias"))
	for i := 0; i < I; i++ {
		gate := g[i]
		if gate > 7 {
			gate = 7
		}
		up := u[i]
		if up > 7 {
			up = 7
		} else if up < -7 {
			up = -7
		}
		glu := gate * sigmoid(1.702*gate)
		g[i] = (up + 1) * glu
	}
	out := mat.mul(expertName(layer, expert, "down_proj.weight"), mat.prep(g), H, I)
	m.addBiasIfPresent(out, expertName(layer, expert, "down_proj.bias"))
	return out
}

// routerName / expertName resolve the MoE tensor names. Mixtral/Qwen3-MoE place
// the router at mlp.gate.weight and each expert's projections at
// mlp.experts.<e>.{gate,up,down}_proj.weight under the model.layers.<l>. prefix.
func routerName(layer int) string {
	return layerName(layer, "mlp.gate.weight")
}

func routerBiasName(layer int) string {
	return layerName(layer, "mlp.gate.bias")
}

func expertName(layer, expert int, suffix string) string {
	return expertNameArch("", layer, expert, suffix)
}

// expertNameArch is the arch-aware per-expert canonical-name composer, mirroring
// ggufload.batchedExpertCanonicalName EXACTLY so the loader's emitted per-expert
// names and the names this package asks for cannot drift. For arch "deepseek41"
// it maps the GGUF projection onto the native non-MLA V4.1 leaves
// (gate_proj->w1, up_proj->w3, down_proj->w2) under the ffn.experts prefix:
// model.layers.<layer>.ffn.experts.<expert>.<w>.weight. Every other arch, and the
// empty arch, keeps the historical deepseek2/GLM spelling
// model.layers.<layer>.mlp.experts.<expert>.<suffix>, byte-identical, so
// expertName stays the default-arch wrapper and every existing caller is
// unchanged. suffix is the projection segment plus any leaf suffix (e.g.
// "gate_proj.weight"); only the projection segment is remapped, and a suffix that
// is not a known routed projection falls through to the GLM spelling.
func expertNameArch(arch string, layer, expert int, suffix string) string {
	if arch == "deepseek41" {
		if leaf, ok := v41ExpertLeaf(suffix); ok {
			return layerName(layer, "ffn.experts."+itoa(expert)+"."+leaf)
		}
	}
	return layerName(layer, "mlp.experts."+itoa(expert)+"."+suffix)
}

// v41ExpertLeaf maps a routed-expert projection suffix (the historical GLM
// spelling, e.g. "gate_proj.weight") onto the native V4.1 ffn leaf (w1/w3/w2),
// returning ok=false when suffix names no routed projection, in which case the
// caller keeps the historical spelling. The projection is matched as a whole
// segment so a non-projection suffix that merely shares a prefix cannot be
// rewritten.
func v41ExpertLeaf(suffix string) (string, bool) {
	for proj, leaf := range v41ExpertLeafMap {
		if suffix == proj {
			return leaf, true
		}
		if len(suffix) > len(proj) && suffix[:len(proj)] == proj && suffix[len(proj)] == '.' {
			return leaf + suffix[len(proj):], true
		}
	}
	return "", false
}

// v41ExpertLeafMap is the single projection->leaf mapping for the native V4.1
// routed experts. Keep it in lockstep with ggufload.batchedExpertCanonicalName.
var v41ExpertLeafMap = map[string]string{
	"gate_proj": "w1",
	"up_proj":   "w3",
	"down_proj": "w2",
}

// routePick is one selected (expert, gate-weight) pair from the router.
type routePick struct {
	expert int
	weight float32
}

// route runs the router for one position and returns the top-k (expert, weight)
// picks in HF order.
//
// HF Mixtral/Qwen3-MoE order, pinned exactly:
//  1. logits = router(xn)                         // [NumExperts]
//  2. probs  = softmax(logits) over ALL experts   // dim over all experts
//  3. top-k  = the k experts with the largest probs
//  4. if NormTopKProb: divide the k gate weights by their sum
//
// The top-k tie-break matches torch.topk: largest value first; on equal values,
// the lower expert index wins (stable). Selecting AFTER the full-width softmax (not
// before) is the load-bearing accumulation-order detail an HF oracle pins.
func route(m *Model, layer int, xn any, mat matKernel) []routePick {
	cfg := m.Cfg
	E, K := cfg.NumExperts, cfg.NumExpertsPerTok
	logits := mat.mul(routerName(layer), xn, E, cfg.HiddenSize)
	m.addBiasIfPresent(logits, routerBiasName(layer))
	if cfg.isGPTOSS() {
		picks := routeTopKSoftmax(logits, K)
		m.emitExpertRoute(layer, picks)
		m.emitRouteObserved(layer, picks)
		return picks
	}
	probs := softmaxOf(logits)

	// Index list sorted by (prob desc, index asc) — torch.topk's stable order.
	idx := make([]int, E)
	for e := range idx {
		idx[e] = e
	}
	sort.SliceStable(idx, func(a, b int) bool {
		return probs[idx[a]] > probs[idx[b]]
	})

	picks := make([]routePick, K)
	var sum float32
	for i := 0; i < K; i++ {
		e := idx[i]
		picks[i] = routePick{expert: e, weight: probs[e]}
		sum += probs[e]
	}
	if cfg.NormTopKProb && sum != 0 {
		for i := range picks {
			picks[i].weight /= sum
		}
	}
	m.emitExpertRoute(layer, picks)
	m.emitRouteObserved(layer, picks)
	return picks
}

func routeTopKSoftmax(logits []float32, k int) []routePick {
	idx := make([]int, len(logits))
	for e := range idx {
		idx[e] = e
	}
	sort.SliceStable(idx, func(a, b int) bool {
		return logits[idx[a]] > logits[idx[b]]
	})
	if k > len(idx) {
		k = len(idx)
	}
	picks := make([]routePick, k)
	top := make([]float32, k)
	for i := 0; i < k; i++ {
		top[i] = logits[idx[i]]
	}
	probs := softmaxOf(top)
	for i := 0; i < k; i++ {
		picks[i] = routePick{expert: idx[i], weight: probs[i]}
	}
	return picks
}

// softmaxOf delegates to the shared softmax leaf. It is the allocating half of
// the leaf (softmax.InPlace is the in-place half), used by the router; the
// arithmetic and the fresh-allocation contract are owned by
// internal/model/softmax. Max-subtracted for numerical stability, matching
// HF's F.softmax in f32.
func softmaxOf(z []float32) []float32 { return softmax.Copy(z) }

func sigmoid(z float32) float32 {
	return 1 / (1 + float32(math.Exp(float64(-z))))
}

// moeHybridRoutedDelta runs the static hybrid host or device Q8 routed path when enabled and
// installed for this layer, copying the routed sum into delta and returning true. Returns false
// when static placement is off or the layer falls back to the standard MoE dispatch.
func (m *Model) moeHybridRoutedDelta(layer int, xf, delta []float32, picks []routePick) bool {
	if out, handled, err := m.v41HybridHostRouted(layer, xf, picks); handled {
		if err != nil {
			panic(fmt.Sprintf("model: moe hybrid routed failed at layer %d: %v", layer, err))
		}
		copy(delta, out)
		return true
	}
	if out, handled, err := m.v41HybridDeviceRouted(layer, xf, picks); handled {
		if err != nil {
			panic(fmt.Sprintf("model: moe hybrid routed failed at layer %d: %v", layer, err))
		}
		copy(delta, out)
		return true
	}
	return false
}

// moeFFN is the Mixture-of-Experts FFN: route to top-k experts, run each selected
// expert's SwiGLU over xn, and accumulate the gate-weighted outputs into the
// residual delta.
type moeFFN struct{}

func (moeFFN) apply(m *Model, layer int, xn any, mat matKernel) []float32 {
	H := m.Cfg.HiddenSize
	delta := make([]float32, H)
	picks := route(m, layer, xn, mat)
	if sk, ok := mat.(sessionQ4KKernel); ok {
		sk.s.recordQ4KExpertRoute(len(picks))
	}
	// R3/#5614: the router has just named this layer's whole activated set, so stage the prefix of
	// it the ring budget can hold before any expert GEMM runs, instead of discovering each expert one
	// GEMM too late. Inert without a routed-expert ring, which is the default.
	prefetchActivatedExperts(m, layer, picks, mat)
	crossLayerGatePrefetch(m, layer, picks, xn, mat)
	// Batched-expert decode lever (#1382): the top-k routed experts of a Qwen3.6-27B q4_k_m MoE
	// layer are the dominant decode cost (mlp_decode, ~32-54% — the MAC-QWEN36 diagnosis), and the
	// per-expert loop below fires ONE command buffer / parFor per expert. Two batched paths collapse
	// that to one submit per layer, each declining cleanly (nil/false) to the proven loop when its
	// residency does not hold, and each accumulating the gate-weighted sum in the SAME route order —
	// so delta is bit-identical to the loop (TestMoEFFNBatchedMatchesLoop / the Metal parity gate).
	// GPT-OSS is excluded (its expertGPTOSS clamp is not the plain SwiGLU these paths model).
	batched := false
	if !m.Cfg.isGPTOSS() {
		if xf, ok := xn.([]float32); ok {
			batched = m.moeHybridRoutedDelta(layer, xf, delta, picks)
			if !batched {
				switch k := mat.(type) {
				case sessionQ4KKernel:
					// The live Qwen3.6 Metal-Q4_K decode kernel: run all top-k experts' fused
					// gate→silu·up→down in ONE Metal command buffer (q4kFusedMLPBatch) instead of k.
					batched = m.batchedMetalExperts(k.s, layer, xf, delta, picks)
				case residentKernel:
					// The host resident forward (GLM/EP/prefill): batch the experts' GEMVs into one
					// parFor per projection (the same hostBatchedGLMExperts primitive glmMoeFFN uses).
					batched = m.hostBatchedGLMExperts(layer, xf, delta, picks)
				case splitKernel:
					// The --n-cpu-moe hybrid: a splitKernel whose host side is a residentKernel is not
					// matchable by the two concrete arms above, so without this arm a host-offloaded
					// layer falls through to the per-expert loop even though every pick is host-resident
					// (#12972). splitHostResidentExperts admits ONLY an all-host routed pick set, so a
					// graded split with device-kept experts declines (batched stays false) and takes the
					// loop. A sessionQ4KKernel never reaches this arm (matched above), so the Metal
					// batched path is untouched. The default arm below stays "unknown kernel -> loop".
					if splitHostResidentExperts(mat, layer, picks) {
						batched = m.hostBatchedGLMExperts(layer, xf, delta, picks)
					}
				default:
					// Unknown kernel: no batched host primitive models it, so take the proven loop.
				}
			}
		}
	}
	// Accumulate in selection order (highest gate weight first) so the reduction
	// order is fixed and reproducible across runs.
	if !batched {
		for _, pk := range picks {
			var out []float32
			if m.Cfg.isGPTOSS() {
				out = expertGPTOSS(m, layer, pk.expert, xn, mat)
			} else {
				out = expertSwiGLU(m, layer, pk.expert, xn, mat)
			}
			// delta and out are both H-wide by construction, so the shared
			// accumulation cannot fail; the reduction order is preserved.
			_ = ffn.AddScaled(delta, out, pk.weight)
		}
	}
	// Qwen3.5-MoE (Ornith-1.0-35B/397B) adds an always-on, sigmoid-GATED shared expert
	// on top of the routed sum: delta += sigmoid(shared_expert_gate(x)) * shared_expert(x)
	// (HF Qwen3NextSparseMoeBlock.forward). Its tensors are the SINGULAR mlp.shared_expert.*
	// / mlp.shared_expert_gate.weight — distinct from GLM's un-gated PLURAL mlp.shared_experts.*
	// handled by glmMoeFFN. Presence-guard on the singular gate so Mixtral / Qwen3-MoE
	// (no shared expert) stay byte-for-byte unchanged.
	if m.has(qwen35SharedExpertName(layer, "gate.weight")) {
		shared := qwen35SharedExpert(m, layer, xn, mat)
		for i := 0; i < H; i++ {
			delta[i] += shared[i]
		}
	}
	return delta
}

// qwen35SharedExpertName resolves the singular-named qwen3_5_moe shared-expert tensors.
// suffix "gate.weight" -> mlp.shared_expert_gate.weight (the hidden->1 sigmoid gate);
// any other suffix -> mlp.shared_expert.<suffix> (the shared FFN's gate/up/down proj).
func qwen35SharedExpertName(layer int, suffix string) string {
	if suffix == "gate.weight" {
		return layerName(layer, "mlp.shared_expert_gate.weight")
	}
	return layerName(layer, "mlp.shared_expert."+suffix)
}

// qwen35SharedExpert computes the gated shared-expert contribution for a qwen3_5_moe
// layer: a plain-SiLU SwiGLU at the shared-expert FFN width, scaled by the scalar
// sigmoid(shared_expert_gate · x). The width is SharedIntermediateSize (populated from
// the config's shared_expert_intermediate_size by deriveConfigAxes), falling back to the
// routed-expert intermediate width when unset.
func qwen35SharedExpert(m *Model, layer int, xn any, mat matKernel) []float32 {
	cfg := m.Cfg
	H := cfg.HiddenSize
	I := cfg.SharedIntermediateSize
	if I == 0 {
		I = cfg.expertIntermediate()
	}
	gn := qwen35SharedExpertName(layer, "gate_proj.weight")
	un := qwen35SharedExpertName(layer, "up_proj.weight")
	dn := qwen35SharedExpertName(layer, "down_proj.weight")
	if siluGatedMLP(cfg) &&
		m.biasFreeGatedMLP(qwen35SharedExpertName(layer, "gate_proj.bias"), qwen35SharedExpertName(layer, "up_proj.bias"), qwen35SharedExpertName(layer, "down_proj.bias")) {
		if sk, ok := mat.(sessionQ4KKernel); ok {
			if xf, ok2 := xn.([]float32); ok2 {
				if out := sk.s.q4kFusedMLP(gn, un, dn, xf); out != nil {
					gate := sigmoid(mat.mul(qwen35SharedExpertName(layer, "gate.weight"), xn, 1, H)[0])
					for i := 0; i < H; i++ {
						out[i] *= gate
					}
					return out
				}
			}
		}
	}
	g := mat.mul(gn, xn, I, H)
	u := mat.mul(un, xn, I, H)
	// Delegate the ordered gated activation (act(g)*u) and the single down
	// projection to the shared ffn.Gated component (fak#13448); the caller keeps
	// ownership of the gate/up projection kernel, the width fallback, and the
	// post-down scalar sigmoid output gate below.
	out, err := ffn.Gated(g, u, func(v float32) float32 { return act(v, cfg) }, func(activated []float32) ([]float32, error) {
		return mat.mul(dn, mat.prep(activated), H, I), nil
	})
	if err != nil {
		panic(err)
	}
	// Scalar sigmoid gate: shared_expert_gate is a hidden->1 projection.
	gate := sigmoid(mat.mul(qwen35SharedExpertName(layer, "gate.weight"), xn, 1, H)[0])
	for i := 0; i < H; i++ {
		out[i] *= gate
	}
	return out
}

type glmMoeFFN struct{}

func (glmMoeFFN) apply(m *Model, layer int, xn any, mat matKernel) []float32 {
	cfg := m.Cfg
	H := cfg.HiddenSize
	delta := make([]float32, H)
	picks := glmRoute(m, layer, xn, mat)
	// R3/#5614: same-step activated-set prefetch — see moeFFN.apply. Inert without a ring.
	prefetchActivatedExperts(m, layer, picks, mat)
	crossLayerGatePrefetch(m, layer, picks, xn, mat)
	if shared, ok := m.overlapGLMSharedExpert(layer, xn, picks, mat); ok {
		return shared
	}
	// Lever 2: on the pure-CPU resident path, batch the routed experts' GEMVs into ONE parFor
	// per projection instead of ~3 per expert (moe_host_batch.go) — bit-identical to the loop
	// below (TestBatchedExpertDeltaMatchesLoop). Any config the fast path does not model
	// (non-resident expert shape, per-expert bias, active LoRA) declines it (writes nothing,
	// returns false) and falls through to the proven per-expert loop.
	//
	// The --n-cpu-moe hybrid reaches this seam as splitKernel{host: residentKernel, ...}: the host
	// side is a residentKernel but the concrete type is NOT, so the bare assertion below alone would
	// miss it and run the ~3*K-dispatch per-expert loop. splitHostResidentExperts admits the split
	// ONLY when every pick is host-routed, so a GRADED split with device-kept experts declines to the
	// loop rather than stealing them to the host (#12972).
	batched := false
	if xf, ok := xn.([]float32); ok {
		batched = m.moeHybridRoutedDelta(layer, xf, delta, picks)
		if !batched {
			if _, host := mat.(residentKernel); host {
				batched = m.hostBatchedGLMExperts(layer, xf, delta, picks)
			} else if splitHostResidentExperts(mat, layer, picks) {
				batched = m.hostBatchedGLMExperts(layer, xf, delta, picks)
			}
		}
	}
	if !batched {
		for _, pk := range picks {
			out := expertSwiGLU(m, layer, pk.expert, xn, mat)
			for i := 0; i < H; i++ {
				delta[i] += pk.weight * out[i]
			}
		}
	}
	if cfg.NSharedExperts > 0 && m.hasWeight(layerName(layer, "mlp.shared_experts.gate_proj.weight")) {
		shared := glmSharedExperts(m, layer, xn, mat)
		for i := 0; i < H; i++ {
			delta[i] += shared[i]
		}
	}
	return delta
}

// glmMoeEPFFN is the expert-parallel twin of glmMoeFFN dispatched into the LIVE per-token
// decode path (mlpBody -> ffnForLayer) when a serve requests expert parallelism (Model.epRanks
// > 1). It runs the SAME router (glmRoute is replicated across ranks per the EP contract — every
// rank picks the same top-k) and reduces the routed-expert residual through expertParallelGLMMoEDelta:
// each rank contributes only the picks whose expert it owns (plan.Shards[r]), and the per-rank [H]
// partials are summed by one coll.AllReduceSum, with the always-on GLM shared expert added once
// after the reduce — the identical routed-then-shared order glmMoeFFN uses. So it is bit-exact vs
// glmMoeFFN at ranks=1 (TestGlmMoeEPFFNMatchesMonolith), and at ranks>1 the only difference is the
// reassociation round-off of the reduction (~1e-6), never the expert math.
//
// The Collective is whatever the serve wires: LocalCollective today (single-box, bit-exact) — so
// at ranks=1 this changes NO output and the existing serve, which leaves epRanks 0, never reaches
// it. A real multi-GPU resident-expert reduction needs the device NCCL CollectiveBackend rung; the
// serve flag gates ranks>1 until that lands, so this ffnKind is the proven host seam those ranks
// flow through, not a claim that experts are resident across GPUs yet.
//
// It FAILS CLOSED to the monolith: any plan/wrapper error (a degenerate ExpertParallelPlan, the
// qwen3.5 singular gated shared expert expertParallelGLMMoEDelta refuses) falls back to
// glmMoeFFN{}.apply for this token rather than dropping a term — the routed result stays correct.
//
// rankLocal switches this between the two EP topologies. FALSE (the default) is the single-process
// all-band path: this process holds the full expert set and computes every band's partial locally
// (expertParallelGLMMoEDelta), reducing through coll — bit-exact, but no residency win, and the
// path every existing serve and bit-exact test takes. TRUE is the SHARDED (multi-process) path:
// this process holds ONLY plan.Shards[rank]'s experts and computes only that band
// (expertParallelRankLocalGLMMoEDelta), reducing its single part across the process group through
// coll (a distCommCollective) — the residency the A100 fleet needs (#971). rank is this process's
// rank; it is meaningful only when rankLocal.
type glmMoeEPFFN struct {
	plan      TPPlan
	coll      Collective
	rankLocal bool
	rank      int
}

func (k glmMoeEPFFN) apply(m *Model, layer int, xn any, mat matKernel) []float32 {
	picks := glmRoute(m, layer, xn, mat)
	if k.rankLocal {
		// Sharded rank: compute ONLY this rank's band and reduce across the process group. It must
		// NOT fall back to the monolith on error — this process holds only its band, so glmMoeFFN
		// (and the all-band expertParallelGLMMoEDelta) would call expertSwiGLU on peer experts it
		// does not hold and panic. Surface the error WITH context instead of silently mis-serving;
		// a correct sharded serve never hits it (the load admitted exactly this band).
		delta, err := m.expertParallelRankLocalGLMMoEDelta(layer, xn, mat, picks, k.plan, k.rank, k.coll)
		if err != nil {
			panic(fmt.Sprintf("model: rank-local EP forward failed at layer %d rank %d: %v", layer, k.rank, err))
		}
		return delta
	}
	delta, err := m.expertParallelGLMMoEDelta(layer, xn, mat, picks, k.plan, k.coll)
	if err != nil {
		// Fail closed to the proven monolith rather than mis-serve (e.g. the qwen3.5 singular
		// gated shared expert this EP wrapper does not add). Same routed-then-shared math. Safe
		// only on the all-band path, where this process holds every expert.
		return glmMoeFFN{}.apply(m, layer, xn, mat)
	}
	return delta
}

func glmRoute(m *Model, layer int, xn any, mat matKernel) []routePick {
	cfg := m.Cfg
	E, K := cfg.NumExperts, cfg.NumExpertsPerTok
	logits := mat.mul(routerName(layer), xn, E, cfg.HiddenSize)
	rawWeights := make([]float32, E)
	choice := make([]float32, E)
	correction := m.tensorOptional(layerName(layer, "mlp.gate.e_score_correction_bias"))
	for e, z := range logits {
		w := sigmoid(z)
		rawWeights[e] = w
		choice[e] = w
		if correction != nil {
			choice[e] += correction[e]
		}
	}

	nGroup := cfg.NGroup
	if nGroup <= 0 {
		nGroup = 1
	}
	if nGroup > E {
		nGroup = E
	}
	perGroup := E / nGroup
	topKGroup := cfg.TopKGroup
	if topKGroup <= 0 || topKGroup > nGroup {
		topKGroup = nGroup
	}
	groupScores := make([]float32, nGroup)
	for g := 0; g < nGroup; g++ {
		start := g * perGroup
		end := start + perGroup
		if g == nGroup-1 {
			end = E
		}
		groupScores[g] = sumTopK(choice[start:end], 2)
	}
	groups := make([]int, nGroup)
	for g := range groups {
		groups[g] = g
	}
	sort.SliceStable(groups, func(i, j int) bool {
		return groupScores[groups[i]] > groupScores[groups[j]]
	})
	allowedGroup := make([]bool, nGroup)
	for i := 0; i < topKGroup; i++ {
		allowedGroup[groups[i]] = true
	}

	candidates := make([]int, 0, E)
	for e := 0; e < E; e++ {
		g := e / perGroup
		if g >= nGroup {
			g = nGroup - 1
		}
		if allowedGroup[g] {
			candidates = append(candidates, e)
		}
	}
	sort.SliceStable(candidates, func(i, j int) bool {
		return choice[candidates[i]] > choice[candidates[j]]
	})
	if K > len(candidates) {
		K = len(candidates)
	}
	picks := make([]routePick, K)
	var sum float32
	for i := 0; i < K; i++ {
		e := candidates[i]
		picks[i] = routePick{expert: e, weight: rawWeights[e]}
		sum += picks[i].weight
	}
	if cfg.NormTopKProb && sum != 0 {
		for i := range picks {
			picks[i].weight /= sum
		}
	}
	scale := float32(cfg.RoutedScalingFactor)
	if scale == 0 {
		scale = 1
	}
	for i := range picks {
		picks[i].weight *= scale
	}
	sort.SliceStable(picks, func(i, j int) bool {
		return picks[i].expert < picks[j].expert
	})
	m.emitExpertRoute(layer, picks)
	m.emitRouteObserved(layer, picks)
	return picks
}

func sumTopK(xs []float32, k int) float32 {
	if k > len(xs) {
		k = len(xs)
	}
	idx := make([]int, len(xs))
	for i := range idx {
		idx[i] = i
	}
	sort.SliceStable(idx, func(i, j int) bool {
		return xs[idx[i]] > xs[idx[j]]
	})
	var sum float32
	for i := 0; i < k; i++ {
		sum += xs[idx[i]]
	}
	return sum
}

func glmSharedExperts(m *Model, layer int, xn any, mat matKernel) []float32 {
	cfg := m.Cfg
	H := cfg.HiddenSize
	I := cfg.MoEIntermediateSize * cfg.NSharedExperts
	if I == 0 {
		I = cfg.IntermediateSize
	}
	prefix := layerName(layer, "mlp.shared_experts.")
	g := mat.mul(prefix+"gate_proj.weight", xn, I, H)
	u := mat.mul(prefix+"up_proj.weight", xn, I, H)
	// Delegate the ordered gated activation + down projection to the shared
	// ffn.Gated component (fak#13447); the caller keeps ownership of the
	// gate/up projection kernel and the prepared down input.
	out, err := ffn.Gated(g, u, func(v float32) float32 { return act(v, cfg) }, func(activated []float32) ([]float32, error) {
		return mat.mul(prefix+"down_proj.weight", mat.prep(activated), H, I), nil
	})
	if err != nil {
		panic(err)
	}
	return out
}
