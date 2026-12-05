package model

import (
	"fmt"
	"os"

	"github.com/anthony-chaudhary/fak/internal/compute/hostiq"
)

// TODO(ds41-hostiq-wiring): the call site is kQuantPackedRowsInto in

// hostiqEnvQ8 is the opt-in environment flag for the q8_K activation mode.
const hostiqEnvQ8 = "FAK_V41_HOSTIQ_Q8"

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

type hostiqLayerScratch struct {
	h1, h2, r []float32
	qx, qa    []hostiq.Q8KBlock
}

func hostiqLayerForward(p *hostiq.Pool, mode hostiq.Mode, gate, up, down []hostiq.Matrix,
	ids []int32, weights, x []float32, tokens, k int, out []float32) error {
	return hostiqLayerForwardScratch(nil, p, mode, gate, up, down, ids, weights, x, tokens, k, out)
}

func hostiqLayerForwardScratch(s *hostiqLayerScratch, p *hostiq.Pool, mode hostiq.Mode,
	gate, up, down []hostiq.Matrix, ids []int32, weights, x []float32, tokens, k int, out []float32) error {
	return hostiqLayerForwardLimitScratch(s, 0, p, mode, gate, up, down, ids, weights, x, tokens, k, out)
}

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
