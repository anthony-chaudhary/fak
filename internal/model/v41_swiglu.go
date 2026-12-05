package model

import (
	"sync/atomic"

	"github.com/anthony-chaudhary/fak/internal/model/ffn"
)

func (m *Model) v41SharedExpertSwiGLU(l int, xn []float32, cfg Config) ([]float32, error) {
	return m.v41SharedExpertSwiGLUWithProjection(l, xn, cfg, nil)
}

func (m *Model) v41SharedExpertSwiGLUWithProjection(l int, xn []float32, cfg Config, project v41DenseProjectionFunc) ([]float32, error) {
	return m.v41SharedExpertSwiGLUWithActivation(l, xn, cfg, project, nil)
}

func (m *Model) v41SharedExpertSwiGLUWithActivation(l int, xn []float32, cfg Config, project v41DenseProjectionFunc, activate v41SharedActivationFunc) ([]float32, error) {
	return m.v41SharedExpertSwiGLUWithPublish(l, xn, cfg, project, activate, nil)
}

func (m *Model) v41SharedExpertSwiGLUWithPublish(l int, xn []float32, cfg Config, project v41DenseProjectionFunc, activate v41SharedActivationFunc, publish v41BF16BoundaryFunc) ([]float32, error) {
	full, err := v41ForwardGeometry(cfg)
	if err != nil {
		return nil, err
	}
	if full {
		return m.v41FullSharedExpertSwiGLU(l, xn, cfg, project, activate, publish)
	}
	I, H := cfg.MoEIntermediateSize, cfg.HiddenSize
	h1, err := m.v41ProjMatRowsWithProjection(l, "ffn.shared_experts.w1.weight", xn, I, H, project)
	if err != nil {
		return nil, err
	}
	h3, err := m.v41ProjMatRowsWithProjection(l, "ffn.shared_experts.w3.weight", xn, I, H, project)
	if err != nil {
		return nil, err
	}
	if activate != nil && !cfg.ActGeluTanh && !cfg.ActGeluErf {
		values, outcome, err := activate(l, h1, h3, float32(cfg.SwigluLimit))
		switch outcome {
		case v41ProjectionHandled:
			if err == nil && len(values) != I {
				err = errV41ProjectionResult
			}
			if err == nil {
				for _, v := range values {
					if !finite32(v) {
						err = errV41ProjectionResult
						break
					}
				}
			}
			if err != nil {
				return nil, v41ProjectionOperationErr(l, "ffn.shared_experts.activation", err)
			}
			return m.v41ProjMatRowsWithProjection(l, "ffn.shared_experts.w2.weight", values, H, I, project)
		case v41ProjectionError:
			return nil, v41ProjectionOperationErr(l, "ffn.shared_experts.activation", err)
		case v41ProjectionDeclined:
		default:
			return nil, v41ProjectionOperationErr(l, "ffn.shared_experts.activation", errV41ProjectionResult)
		}
	}
	clampSwiGLUProjections(h1, h3, float32(cfg.SwigluLimit))
	return ffn.Gated(h1, h3, func(v float32) float32 { return act(v, cfg) }, func(activated []float32) ([]float32, error) {
		return m.v41ProjMatRowsWithProjection(l, "ffn.shared_experts.w2.weight", activated, H, I, project)
	})
}

var (
	v41SwiGLUParallelCalls int64
	v41SwiGLUWitnessOn     bool
)

func enableV41SwiGLUWitness() {
	v41SwiGLUWitnessOn = true
	atomic.StoreInt64(&v41SwiGLUParallelCalls, 0)
}

func v41SwiGLUDispatches() int64 { return atomic.LoadInt64(&v41SwiGLUParallelCalls) }

var (
	v41ExpertTripleRetentions int64
	v41RetentionWitnessOn     bool
)

func enableV41RetentionWitness() {
	v41RetentionWitnessOn = true
	atomic.StoreInt64(&v41ExpertTripleRetentions, 0)
}

func v41Retentions() int64 { return atomic.LoadInt64(&v41ExpertTripleRetentions) }

func v41NoteExpertTripleRetention() {
	if v41RetentionWitnessOn {
		atomic.AddInt64(&v41ExpertTripleRetentions, 1)
	}
}

func v41SwiGLU(w1, w3, w2, xn []float32, I, H int, cfg Config) []float32 {
	h1 := matRows(w1, xn, I, H)
	h3 := matRows(w3, xn, I, H)
	clampSwiGLUProjections(h1, h3, float32(cfg.SwigluLimit))
	y, err := ffn.Gated(h1, h3, func(v float32) float32 { return act(v, cfg) }, func(activated []float32) ([]float32, error) {
		return matRows(w2, activated, H, I), nil
	})
	if err != nil {
		panic(err)
	}
	return y
}

func v41SwiGLUParallel(w1, w3, w2, xn []float32, I, H int, cfg Config) []float32 {
	proj := matRows
	if I*H >= parThreshold {
		if v41SwiGLUWitnessOn {
			atomic.AddInt64(&v41SwiGLUParallelCalls, 1)
		}
		proj = parMatRows
	}
	h1 := proj(w1, xn, I, H)
	h3 := proj(w3, xn, I, H)
	clampSwiGLUProjections(h1, h3, float32(cfg.SwigluLimit))
	y, err := ffn.Gated(h1, h3, func(v float32) float32 { return act(v, cfg) }, func(activated []float32) ([]float32, error) {
		return proj(w2, activated, H, I), nil
	})
	if err != nil {
		panic(err)
	}
	return y
}

func (m *Model) v41FullSharedExpertSwiGLU(l int, xn []float32, cfg Config, project v41DenseProjectionFunc, activate v41SharedActivationFunc, publish v41BF16BoundaryFunc) ([]float32, error) {
	I, H := cfg.MoEIntermediateSize, cfg.HiddenSize
	const gateLeaf = "ffn.shared_experts.w1.weight"
	const upLeaf = "ffn.shared_experts.w3.weight"
	const downLeaf = "ffn.shared_experts.w2.weight"
	const activationLeaf = "ffn.shared_experts.activation"
	if len(xn) != H {
		return nil, v41ProjectionOperationErr(l, gateLeaf, errV41ProjectionResult)
	}
	input, err := v41LatentNormBF16Publish(l, gateLeaf, "input", xn, publish)
	if err != nil {
		return nil, err
	}
	projectBF16 := func(leaf string, input []float32, rows, cols int) ([]float32, error) {
		values, err := m.v41ProjMatRowsWithProjection(l, leaf, input, rows, cols, project)
		if err != nil {
			return nil, err
		}
		if len(values) != rows {
			return nil, v41ProjectionOperationErr(l, leaf, errV41ProjectionResult)
		}
		return v41LatentNormBF16Publish(l, leaf, "projection", values, publish)
	}
	gate, err := projectBF16(gateLeaf, input, I, H)
	if err != nil {
		return nil, err
	}
	up, err := projectBF16(upLeaf, input, I, H)
	if err != nil {
		return nil, err
	}
	var intermediate []float32
	if activate != nil {
		values, outcome, err := activate(l, gate, up, float32(cfg.SwigluLimit))
		switch outcome {
		case v41ProjectionHandled:
			if err == nil && len(values) != I {
				err = errV41ProjectionResult
			}
			if err != nil {
				return nil, v41ProjectionOperationErr(l, activationLeaf, err)
			}
			intermediate, err = v41LatentNormBF16Publish(l, activationLeaf, "down input", values, publish)
			if err != nil {
				return nil, err
			}
		case v41ProjectionError:
			return nil, v41ProjectionOperationErr(l, activationLeaf, err)
		case v41ProjectionDeclined:
		default:
			return nil, v41ProjectionOperationErr(l, activationLeaf, errV41ProjectionResult)
		}
	}
	if intermediate == nil {
		clampSwiGLUProjections(gate, up, float32(cfg.SwigluLimit))
		// Full V4.1 is SwiGLU, independent of generic GELU configuration flags.
		values := make([]float32, I)
		for i := range values {
			values[i] = silu(gate[i]) * up[i]
		}
		intermediate, err = v41LatentNormBF16Publish(l, activationLeaf, "down input", values, publish)
		if err != nil {
			return nil, err
		}
	}
	return projectBF16(downLeaf, intermediate, H, I)
}
