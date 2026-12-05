package model

import (
	"fmt"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

type ModelWeightSource struct {
	m  *Model
	be compute.Backend
}

func (m *Model) WeightSource(be compute.Backend) *ModelWeightSource {
	if be == nil {
		be = compute.Default()
	}
	return &ModelWeightSource{m: m, be: be}
}

func (s *ModelWeightSource) Weight(name string, want compute.Dtype) (compute.Tensor, error) {
	m := s.m
	switch want {
	case compute.Q8_0:
		if qt, ok := m.q8w[name]; ok {
			return s.q8Tensor(qt), nil
		}
		if meta, ok := m.manifest[name]; ok {
			if len(meta.Shape) != 2 {
				return compute.Tensor{}, fmt.Errorf("model: weight %s is not 2-D, cannot quantize to Q8_0", name)
			}
			qt := quantizeQ8(m.tensor(name), meta.Shape[0], meta.Shape[1])
			return s.q8Tensor(qt), nil
		}
		return compute.Tensor{}, fmt.Errorf("model: weight %s not found", name)
	case compute.F32, compute.F16, compute.BF16:
		if meta, ok := m.manifest[name]; ok {
			return compute.NewF32(s.be, append([]int(nil), meta.Shape...), m.tensor(name)), nil
		}
		if _, ok := m.q8w[name]; ok {
			return compute.Tensor{}, fmt.Errorf("model: weight %s is Q8_0-only (f32 dropped at quant-on-load); request want=Q8_0", name)
		}
		return compute.Tensor{}, fmt.Errorf("model: weight %s not found", name)
	default:
		return compute.Tensor{}, fmt.Errorf("model: WeightSource cannot serve weight %s as dtype %s", name, want)
	}
}

func (s *ModelWeightSource) q8Tensor(qt *q8Tensor) compute.Tensor {
	return compute.NewQ8(s.be, []int{qt.out, qt.in}, qt.q, qt.d, qBlk)
}

// static assertion: *ModelWeightSource satisfies the compute.WeightSource seam.
var _ compute.WeightSource = (*ModelWeightSource)(nil)
