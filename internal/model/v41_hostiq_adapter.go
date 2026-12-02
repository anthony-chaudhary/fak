package model

import (
	"fmt"
	"os"

	"github.com/anthony-chaudhary/fak/internal/compute/hostiq"
)

// The hostiq adapter lets a checkpoint-tier k-quant tensor use the hostiq CPU
// kernels in place of kQuantPackedRowsInto. It is not wired into the packed host
// path. That wiring waits for the peer device-order lane (ticket
// 20261201-ncpumoe-host-gemv-device-order) to land, because the exact mode must be
// rebased onto that lane's device accumulation order before it can replace the
// packed GEMV by default. Until then only tests call this adapter.
//
// The exact mode reproduces kQuantPackedRowsInto bit for bit for IQ1_M and IQ2_XS
// (tested). IQ2_XXS packed rows use the device kernel's order (commit 8e81b440c6),
// so exact IQ2_XXS is pinned to hostiq.RefExactRow instead. The q8_K
// mode is an opt-in fast path, enabled only by FAK_V41_HOSTIQ_Q8=1, and it needs
// the agreement gate in hostiq.CompareLogits before any default use.
//
// TODO(ds41-hostiq-wiring): the call site is kQuantPackedRowsInto in
// internal/model/v41_host_expert_packed.go, reached from the graded spill path in
// cmd/fak/serve_load_helpers.go. Wire kQuantHostIQRowsInto there only after the
// peer device-order lane lands. Until then kQuantHostIQRowsInto has no production
// caller.

// hostiqEnvQ8 is the opt-in environment flag for the q8_K activation mode.
const hostiqEnvQ8 = "FAK_V41_HOSTIQ_Q8"

// hostiqFormatOf maps the k-quant kinds that hostiq covers. ok is false for every
// other kind, which keeps the existing packed path.
func hostiqFormatOf(kind kQuantKind) (hostiq.Format, bool) {
	switch kind {
	case kindIQ2XXS:
		return hostiq.IQ2XXS, true
	case kindIQ2XS:
		return hostiq.IQ2XS, true
	case kindIQ1M:
		return hostiq.IQ1M, true
	}
	return 0, false
}

// hostiqModeFromEnv returns ModeQ8K only when FAK_V41_HOSTIQ_Q8=1, else ModeExact.
func hostiqModeFromEnv() hostiq.Mode {
	if os.Getenv(hostiqEnvQ8) == "1" {
		return hostiq.ModeQ8K
	}
	return hostiq.ModeExact
}

// kQuantHostIQRowsInto computes y[o] = dot(row o of q, x) with the hostiq kernels,
// in place of kQuantPackedRowsInto. ok is false, with no work done, when q is not
// an IQ1_M, IQ2_XXS or IQ2_XS tensor. p may be nil, which means the default pool.
func kQuantHostIQRowsInto(q *kQuantTensor, x, y []float32, p *hostiq.Pool, mode hostiq.Mode) (ok bool, err error) {
	format, covered := hostiqFormatOf(q.kind)
	if !covered {
		return false, nil
	}
	q.ensureRawCPU("hostiq adapter")
	if len(x) != q.in || len(y) != q.out {
		return true, fmt.Errorf("model: hostiq shape: x=%d y=%d want in=%d out=%d", len(x), len(y), q.in, q.out)
	}
	m := hostiq.Matrix{
		Format: format,
		Rows:   q.out,
		Cols:   q.in,
		Raw:    q.raw[:q.out*q.rowBytes()],
	}
	return true, hostiq.MatVec(p, mode, m, x, y)
}

// hostiqLayerScratch holds the per-call buffers of hostiqLayerForward. A zero value
// is ready to use. Reusing one scratch across calls of the same shape avoids the
// per-call allocations; the decode path keeps one per layer.
type hostiqLayerScratch struct {
	h1, h2, r []float32
	qx, qa    []hostiq.Q8KBlock
}

// hostiqLayerForward is the grouped routed-expert forward for one hybrid host layer.
// Contract and signature: internal/compute/hostiq/CONTRACT.md section 4.
//
// For each token t and slot j, with e = ids[t*k+j] and w = weights[t*k+j]:
//
//	h1 = gate[e] . q8(x_t);  h2 = up[e] . q8(x_t)
//	a  = silu(h1) * h2       (f32, model silu from forward.go)
//	r  = down[e] . q8(a)
//	out_t += w * r           (slots accumulated in ascending j, f32)
//
// gate[e] and up[e] are [ffn][d_model]; down[e] is [d_model][ffn]. ids and weights
// have tokens*k entries, x and out have tokens*d_model, and the intermediate
// buffers are sized internally. out is overwritten. The q8 path uses mode
// hostiq.ModeQ8K; ModeExact uses f32 activations. Errors come from hostiq.MulMatID.
func hostiqLayerForward(p *hostiq.Pool, mode hostiq.Mode, gate, up, down []hostiq.Matrix,
	ids []int32, weights, x []float32, tokens, k int, out []float32) error {
	return hostiqLayerForwardScratch(nil, p, mode, gate, up, down, ids, weights, x, tokens, k, out)
}

// hostiqLayerForwardScratch is hostiqLayerForward with caller-owned buffers. A nil
// scratch allocates per call. Results do not depend on the scratch contents.
//
// In ModeQ8K each token's x is quantized once and shared by gate and up; each
// (token, slot) pair's activation a is quantized once for down.
func hostiqLayerForwardScratch(s *hostiqLayerScratch, p *hostiq.Pool, mode hostiq.Mode,
	gate, up, down []hostiq.Matrix, ids []int32, weights, x []float32, tokens, k int, out []float32) error {
	return hostiqLayerForwardLimitScratch(s, 0, p, mode, gate, up, down, ids, weights, x, tokens, k, out)
}

// hostiqLayerForwardLimitScratch is hostiqLayerForwardScratch with the model's
// swiglu_limit. limit > 0 clamps the gate to limit and the up branch to ±limit before
// the activation, as the device k_v41q8c_gate_up does. limit <= 0 is no clamp.
// DS4.1 sets limit = 10. Without the clamp the host and device expert outputs differ
// whenever a gate or up value exceeds the limit.
func hostiqLayerForwardLimitScratch(s *hostiqLayerScratch, swigluLimit float32, p *hostiq.Pool, mode hostiq.Mode,
	gate, up, down []hostiq.Matrix, ids []int32, weights, x []float32, tokens, k int, out []float32) error {
	if len(gate) == 0 || len(gate) != len(up) || len(gate) != len(down) {
		return fmt.Errorf("model: hostiq layer needs equal non-empty gate/up/down expert lists (%d/%d/%d)", len(gate), len(up), len(down))
	}
	if tokens < 0 || k < 0 || len(weights) != tokens*k || len(ids) != tokens*k {
		return fmt.Errorf("model: hostiq layer picks ids=%d weights=%d want %d", len(ids), len(weights), tokens*k)
	}
	if len(out) != len(x) {
		return fmt.Errorf("model: hostiq layer out=%d x=%d must match", len(out), len(x))
	}
	if tokens == 0 || k == 0 {
		clear(out)
		return nil
	}
	dModel := gate[0].Cols
	ffn := gate[0].Rows
	if down[0].Rows != dModel || down[0].Cols != ffn {
		return fmt.Errorf("model: hostiq down shape %dx%d want %dx%d", down[0].Rows, down[0].Cols, dModel, ffn)
	}
	if s == nil {
		s = &hostiqLayerScratch{}
	}
	pairs := tokens * k
	s.h1 = grownF32(s.h1, pairs*ffn)
	s.h2 = grownF32(s.h2, pairs*ffn)
	s.r = grownF32(s.r, pairs*dModel)
	h1, h2, r := s.h1, s.h2, s.r
	if mode == hostiq.ModeQ8K {
		var err error
		if s.qx, err = hostiq.QuantizeTokensInto(s.qx, x, tokens, dModel); err != nil {
			return err
		}
		if err := hostiq.MulMatIDQ8(p, gate, ids, s.qx, tokens, k, h1); err != nil {
			return err
		}
		if err := hostiq.MulMatIDQ8(p, up, ids, s.qx, tokens, k, h2); err != nil {
			return err
		}
		// q8 contract SwiGLU: the device expf definition, with the device clamp first.
		for i := range h1 {
			h1[i] = hostiq.SwiGLUClamped(h1[i], h2[i], swigluLimit)
		}
		// Each (t, j) pair owns its activation row, so the down pass is one token per pair with k=1.
		if s.qa, err = hostiq.QuantizeTokensInto(s.qa, h1, pairs, ffn); err != nil {
			return err
		}
		if err := hostiq.MulMatIDQ8(p, down, ids, s.qa, pairs, 1, r); err != nil {
			return err
		}
	} else {
		if err := hostiq.MulMatID(p, mode, gate, ids, x, tokens, k, h1); err != nil {
			return err
		}
		if err := hostiq.MulMatID(p, mode, up, ids, x, tokens, k, h2); err != nil {
			return err
		}
		for i := range h1 {
			g, u := hostiq.ClampSwiGLU(h1[i], h2[i], swigluLimit)
			h1[i] = silu(g) * u
		}
		if err := hostiq.MulMatID(p, mode, down, ids, h1, pairs, 1, r); err != nil {
			return err
		}
	}
	clear(out)
	for t := 0; t < tokens; t++ {
		row := out[t*dModel : (t+1)*dModel]
		for j := 0; j < k; j++ {
			pi := t*k + j
			w := weights[pi]
			rr := r[pi*dModel : (pi+1)*dModel]
			for i := range row {
				row[i] += float32(w * rr[i])
			}
		}
	}
	return nil
}

// grownF32 returns s resliced to n, reallocating only when capacity is short.
func grownF32(s []float32, n int) []float32 {
	if cap(s) < n {
		return make([]float32, n)
	}
	return s[:n]
}
