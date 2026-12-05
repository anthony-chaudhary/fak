package model

import (
	"fmt"

	"github.com/anthony-chaudhary/fak/internal/compute/hostiq"
)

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

func (m *Model) moeExpertProjectionNames(layer, expert int) [3]string {
	if m != nil && m.Cfg.IsDeepSeekV41() {
		return m.v41ExpertStemNames(layer, "ffn.experts."+itoa(expert))
	}
	arch := ""
	if m != nil {
		arch = m.Cfg.ModelType
	}
	std := [3]string{
		expertNameArch(arch, layer, expert, "gate_proj.weight"),
		expertNameArch(arch, layer, expert, "up_proj.weight"),
		expertNameArch(arch, layer, expert, "down_proj.weight"),
	}
	if m != nil && m.kqw[std[0]] == nil && !m.expertCheckpoint.Has(std[0]) {
		v41 := m.v41ExpertStemNames(layer, "ffn.experts."+itoa(expert))
		if m.kqw[v41[0]] != nil || m.expertCheckpoint.Has(v41[0]) {
			return v41
		}
	}
	return std
}

func (m *Model) v41HybridExpertMats() v41HostExpertMatsFunc {
	return func(layer, expert int) (hostiq.Matrix, hostiq.Matrix, hostiq.Matrix, error) {
		names := m.moeExpertProjectionNames(layer, expert)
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

func (m *Model) v41HybridHostKernel() v41HostQ8ExpertKernel {
	return &hostiqExpertQ8Kernel{mats: m.v41HybridExpertMats(), swigluLimit: float32(m.Cfg.SwigluLimit)}
}
