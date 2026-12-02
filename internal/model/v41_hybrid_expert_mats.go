package model

import (
	"fmt"

	"github.com/anthony-chaudhary/fak/internal/compute/hostiq"
)

// v41_hybrid_expert_mats.go: the production host expert matrix provider for the static hybrid
// placement (ticket ds41-hybrid-serve-20261202, lane P2 fix W1). It hands hostiqExpertQ8Kernel
// hostiq.Matrix views over the routed expert bytes the model already holds in host memory:
// the resident k-quant store (m.kqw) first, then the checkpoint tier's faulted slabs. A view
// aliases the loader's raw bytes at the expert's offset; nothing is copied or requantized.
// Only the IQ2_XXS, IQ2_XS and IQ1_M GGUF formats are admitted. Any other kind refuses with
// ErrV41HybridRouting, so the host path never silently reads Q2_K or Q3_K bytes as IQ bytes.
// Gated by FAK_V41_STATIC_PLACEMENT through the decode hook; nothing here runs with the flag unset.

// v41HybridHostFormat maps a resident k-quant kind to its hostiq format.
func v41HybridHostFormat(k kQuantKind) (hostiq.Format, bool) {
	switch k {
	case kindIQ2XXS:
		return hostiq.IQ2XXS, true
	case kindIQ2XS:
		return hostiq.IQ2XS, true
	case kindIQ1M:
		return hostiq.IQ1M, true
	}
	return 0, false
}

// v41HybridExpertTensor resolves one routed expert projection to its raw k-quant tensor. The
// resident store wins; otherwise the checkpoint tier faults the projection in. The faulted slab
// is immutable checkpoint data retained by the tier, so the returned raw bytes stay valid.
func (m *Model) v41HybridExpertTensor(name string) (*kQuantTensor, error) {
	if qt := m.kqw[name]; qt != nil {
		return qt, nil
	}
	if m.expertCheckpoint.Has(name) {
		ew, err := m.expertCheckpoint.fault(name)
		if err != nil {
			return nil, fmt.Errorf("%w: fault %s: %w", ErrV41HybridRouting, name, err)
		}
		if ew.kq != nil {
			return ew.kq, nil
		}
	}
	return nil, fmt.Errorf("%w: no resident expert bytes for %s", ErrV41HybridRouting, name)
}

// v41HybridExpertMatrix views one resolved k-quant tensor as a hostiq matrix without copying.
func v41HybridExpertMatrix(name string, qt *kQuantTensor) (hostiq.Matrix, error) {
	f, ok := v41HybridHostFormat(qt.kind)
	if !ok {
		return hostiq.Matrix{}, fmt.Errorf("%w: %s kind %d is not an admitted host expert format", ErrV41HybridRouting, name, qt.kind)
	}
	mt := hostiq.Matrix{Format: f, Rows: qt.out, Cols: qt.in, Raw: qt.raw}
	if err := mt.Validate(); err != nil {
		return hostiq.Matrix{}, fmt.Errorf("%w: %s: %w", ErrV41HybridRouting, name, err)
	}
	return mt, nil
}

// v41HybridExpertMats returns the host expert matrix provider for this model. The returned
// function resolves the gate (w1), up (w3) and down (w2) projections of one routed expert of
// one layer, in the order hostiqExpertQ8Kernel expects.
func (m *Model) v41HybridExpertMats() v41HostExpertMatsFunc {
	return func(layer, expert int) (hostiq.Matrix, hostiq.Matrix, hostiq.Matrix, error) {
		names := m.v41ExpertStemNames(layer, "ffn.experts."+itoa(expert))
		var mats [3]hostiq.Matrix
		for i, name := range names {
			qt, err := m.v41HybridExpertTensor(name)
			if err != nil {
				return hostiq.Matrix{}, hostiq.Matrix{}, hostiq.Matrix{}, err
			}
			mt, err := v41HybridExpertMatrix(name, qt)
			if err != nil {
				return hostiq.Matrix{}, hostiq.Matrix{}, hostiq.Matrix{}, err
			}
			mats[i] = mt
		}
		return mats[0], mats[1], mats[2], nil
	}
}

// v41HybridHostKernel is the production host expert kernel for this model: the hostiq q8
// contract over the model's own expert bytes, with the model's swiglu_limit clamp.
func (m *Model) v41HybridHostKernel() v41HostQ8ExpertKernel {
	return &hostiqExpertQ8Kernel{mats: m.v41HybridExpertMats(), swigluLimit: float32(m.Cfg.SwigluLimit)}
}
