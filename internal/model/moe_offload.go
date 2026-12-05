package model

import "strings"

type splitKernel struct {
	host   matKernel         // where onHost(name)==true weights run (the offloaded experts)
	device matKernel         // where everything else runs (dense projections, router, attention)
	onHost func(string) bool // true => keep this weight's GEMM on host RAM
}

// prep is the identity: both sub-kernels accept the raw f32 activation at this seam.
func (k splitKernel) prep(x []float32) any { return x }

func (k splitKernel) mul(name string, x any, out, in int) []float32 {
	if k.onHost(name) {
		return k.host.mul(name, x, out, in)
	}
	return k.device.mul(name, x, out, in)
}

func splitHostResidentExperts(mat matKernel, layer int, picks []routePick) bool {
	k, ok := mat.(splitKernel)
	if !ok {
		return false
	}
	if k.onHost == nil {
		return false
	}
	switch k.host.(type) {
	case residentKernel, sessionResidentKernel:
	default:
		return false
	}
	for _, pk := range picks {
		for _, suffix := range [...]string{"gate_proj.weight", "up_proj.weight", "down_proj.weight"} {
			if !k.onHost(expertName(layer, pk.expert, suffix)) {
				return false
			}
		}
	}
	return true
}

type expertEngine int

const (
	expertEngineHost expertEngine = iota
	expertEngineDevice
)

func deviceKernelForExpertEncoding(m *Model, name string) expertEngine {
	if m == nil {
		return expertEngineHost
	}
	if m.q4kw[name] != nil {
		return expertEngineDevice
	}
	if qt := m.kqw[name]; qt != nil && SupportsHALKQuant(qt.kind) {
		return expertEngineDevice
	}
	if ck, ok := m.expertCheckpoint.staging(name); ok && ck != nil && ck.dt != 0 {
		return expertEngineDevice
	}
	return expertEngineHost
}

func expertEngineForWeight(s *Session, name string) expertEngine {
	if s == nil || s.Backend == nil || !s.Backend.Caps().DeviceMemory {
		if s != nil {
			s.refuseHostFallback("routed expert " + name)
		}
		return expertEngineHost
	}
	engine := deviceKernelForExpertEncoding(s.M, name)
	if engine == expertEngineHost {
		s.refuseHostFallback("routed expert " + name)
	}
	return engine
}

func (k splitKernel) splitDeviceExpertInput(layer, expert int, xn any) (*Session, []float32, bool) {
	var s *Session
	switch dk := k.device.(type) {
	case backendKernel:
		s = dk.s
	case sessionQ4KKernel:
		s = dk.s
	default:
		return nil, nil, false
	}
	g := expertName(layer, expert, "gate_proj.weight")
	u := expertName(layer, expert, "up_proj.weight")
	if expertEngineForWeight(s, g) != expertEngineDevice || expertEngineForWeight(s, u) != expertEngineDevice {
		return nil, nil, false
	}
	out, ok := q4kExpertInputHAL(s, g, u, xn, s.M.Cfg.expertIntermediate(), s.M.Cfg.HiddenSize)
	if !ok {
		return nil, nil, false
	}
	return s, out, true
}

func (k splitKernel) sparseAttend(q, selK, selV []float32, nSel, nH, qkHead, vHead int, scale float32) ([]float32, bool) {
	if dk, ok := k.device.(dsaSparseKernel); ok {
		return dk.sparseAttend(q, selK, selV, nSel, nH, qkHead, vHead, scale)
	}
	return nil, false
}

func (k splitKernel) indexSelect(indexQ, indexK, weights []float32, nKeys, nH, indexDim, queryPos, topK int, scale float32) ([]int, bool) {
	if dk, ok := k.device.(dsaIndexKernel); ok {
		return dk.indexSelect(indexQ, indexK, weights, nKeys, nH, indexDim, queryPos, topK, scale)
	}
	return nil, false
}

func isSharedExpertWeight(name string) bool {
	return strings.Contains(name, ".mlp.shared_experts.") || strings.Contains(name, ".ffn.shared_experts.")
}

func isRoutedExpertWeight(name string) bool {
	return (strings.Contains(name, ".mlp.experts.") || strings.Contains(name, ".ffn.experts.")) && !isSharedExpertWeight(name)
}

func isExpertWeight(name string) bool {
	return isRoutedExpertWeight(name) || isSharedExpertWeight(name)
}

func hostOffloadWeight(name string) bool {
	return isRoutedExpertWeight(name)
}

func CPUOffloadExpertWeight(name string) bool {
	return isExpertWeight(name)
}

func (s *Session) glmDsaMatKernel() matKernel {
	host := matKernel(sessionResidentKernel{s})
	device := host
	if s.Backend != nil {
		device = backendKernel{s}
	}
	if s.CPUOffloadExperts {
		return splitKernel{host: host, device: device, onHost: s.expertSpillOnHost()}
	}
	return device
}
