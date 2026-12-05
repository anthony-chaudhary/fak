package model

import "github.com/anthony-chaudhary/fak/internal/compute"

const glmDsaLargeScratchPoolKeepBytes = 1 << 20

type largeScratchTrimmer interface {
	TrimLarge(maxKeepBytes int)
}

func trimLargeScratchPool(be compute.Backend) {
	if t, ok := be.(largeScratchTrimmer); ok {
		t.TrimLarge(glmDsaLargeScratchPoolKeepBytes)
	}
}

type matKernel interface {
	prep(x []float32) any
	// mul applies the named weight (out×in, row-major) to a prepared activation handle.
	mul(name string, x any, out, in int) []float32
}

type f32Kernel struct{ m *Model }

func (k f32Kernel) prep(x []float32) any { return x }
func (k f32Kernel) mul(name string, x any, out, in int) []float32 {
	return parMatRows(k.m.tensor(name), x.([]float32), out, in)
}

type q8Kernel struct{ m *Model }

func (k q8Kernel) prep(x []float32) any { return quantizeVecQ8(x) }
func (k q8Kernel) mul(name string, x any, out, in int) []float32 {
	return qMatRows(k.m.q8(name), x.(q8Vec))
}

type sessionQ8Kernel struct{ s *Session }

func (k sessionQ8Kernel) prep(x []float32) any { return k.s.quantizeVecQ8(x) }
func (k sessionQ8Kernel) mul(name string, x any, out, in int) []float32 {
	k.s.admitHostStage(HostStageHostMatmul)
	return qMatRows(k.s.M.q8(name), x.(q8Vec))
}

type residentKernel struct{ m *Model }

func (k residentKernel) prep(x []float32) any { return x }
func (k residentKernel) mul(name string, x any, out, in int) []float32 {
	return k.m.residentMatRows(name, x.([]float32), out, in)
}

type sessionResidentKernel struct{ s *Session }

func (k sessionResidentKernel) prep(x []float32) any { return x }
func (k sessionResidentKernel) mul(name string, x any, out, in int) []float32 {
	k.s.admitHostStage(HostStageHostMatmul)
	return k.s.M.residentMatRows(name, x.([]float32), out, in)
}

type backendKernel struct{ s *Session }

func (k backendKernel) prep(x []float32) any { return x }
func (k backendKernel) mul(name string, x any, out, in int) []float32 {
	s := k.s
	be := s.Backend
	xf := x.([]float32)
	if len(xf) != in {
		panic("model: backendKernel " + name + " activation length mismatch")
	}
	if qt := s.M.kqw[name]; qt != nil {
		requireResidentShape("resident k-quant", name, qt.out, qt.in, out, in)
		if !s.supportsRoutedExpertKQuant() || !SupportsHALKQuant(qt.kind) {
			s.admitHostStage(HostStageHostMatmul)
			return kQuantMatRows(qt, xf)
		}
	}
	wt := s.glmDsaWeightHAL(name, out, in)
	xt := uploadHostF32Class(be, []int{in}, xf, compute.MemoryActivation, "glm-dsa-activation "+name)
	y := be.Read(be.MatMul(wt, xt))
	glueCensusCountIfDevice(be, name) // FAK_GLUE_CENSUS=1 measured-mode round-trip count
	be.Free(xt)
	if len(y) != out {
		panic("model: backendKernel " + name + " result length mismatch")
	}
	return y
}

type dsaSparseKernel interface {
	sparseAttend(q, selK, selV []float32, nSel, nH, qkHead, vHead int, scale float32) ([]float32, bool)
}

func (k backendKernel) sparseAttend(q, selK, selV []float32, nSel, nH, qkHead, vHead int, scale float32) ([]float32, bool) {
	be := k.s.Backend
	sb, ok := be.(compute.DSASparseBackend)
	if !ok {
		return nil, false
	}
	qt := uploadHostF32Class(be, []int{nH * qkHead}, q, compute.MemoryActivation, "glm-dsa-sparse-query")
	kt := uploadHostF32Class(be, []int{nSel * nH * qkHead}, selK, compute.MemoryActivation, "glm-dsa-sparse-selected-k")
	vt := uploadHostF32Class(be, []int{nSel * nH * vHead}, selV, compute.MemoryActivation, "glm-dsa-sparse-selected-v")
	out := be.Read(sb.DSASparseAttend(qt, kt, vt, nSel, nH, qkHead, vHead, scale))
	glueCensusCountIfDevice(be, "dsa_sparse_attend")
	be.Free(qt)
	be.Free(kt)
	be.Free(vt)
	trimLargeScratchPool(be)
	if len(out) != nH*vHead {
		panic("model: backendKernel sparseAttend result length mismatch")
	}
	return out, true
}

type dsaIndexKernel interface {
	indexSelect(indexQ, indexK, weights []float32, nKeys, nH, indexDim, queryPos, topK int, scale float32) ([]int, bool)
}

func (k backendKernel) indexSelect(indexQ, indexK, weights []float32, nKeys, nH, indexDim, queryPos, topK int, scale float32) ([]int, bool) {
	be := k.s.Backend
	if k.s.executionPolicy == ExecutionPolicyDeviceOnly && (be == nil || !be.Caps().DeviceMemory) {
		k.s.refuseHostFallback("GLM-DSA index selection")
	}
	ib, ok := be.(compute.DSAIndexBackend)
	if !ok {
		k.s.refuseHostFallback("GLM-DSA index selection")
		return nil, false
	}
	if nKeys <= 0 || topK <= 0 || len(indexQ) != nH*indexDim || len(indexK) != nKeys*indexDim || len(weights) != nH {
		k.s.refuseHostFallback("GLM-DSA index selection arguments")
		return nil, false
	}
	qt := uploadHostF32Class(be, []int{nH * indexDim}, indexQ, compute.MemoryActivation, "glm-dsa-index-query")
	kt := uploadHostF32Class(be, []int{nKeys * indexDim}, indexK, compute.MemoryActivation, "glm-dsa-index-keys")
	wt := uploadHostF32Class(be, []int{nH}, weights, compute.MemoryActivation, "glm-dsa-index-weights")
	sel := ib.DSAIndexSelect(qt, kt, wt, nKeys, nH, indexDim, queryPos, topK, scale)
	glueCensusCountIfDevice(be, "dsa_index_select")
	be.Free(qt)
	be.Free(kt)
	be.Free(wt)
	return sel, true
}

func (s *Session) glmDsaWeightHAL(name string, out, in int) compute.Tensor {
	if qt, ok := s.M.q8w[name]; ok {
		return s.weightHALQ8(name, qt)
	}
	if qt, ok := s.M.q4kw[name]; ok {
		return s.weightHALQ4K(name, qt) // raw Q4_K super-blocks -> k_q4k_gemm (cuda) / cpu-ref Q4_K
	}
	if s.M.has(name) {
		return s.weightHAL(name)
	}
	if qt := s.M.kqw[name]; qt != nil {
		if s.supportsRoutedExpertKQuant() {
			return s.weightHALKQuant(name, qt)
		}
		panic("model: glmDsaWeightHAL got resident raw expert-quant weight " + name +
			" on the device upload path; route through the host k-quant fallback or serve with --cpu-offload-experts")
	}
	panic("model: glmDsaWeightHAL missing resident weight " + name + " (no f32/q8/q4_k residency)")
}

func requireResidentShape(store, name string, storedOut, storedIn, out, in int) {
	if storedOut != out || storedIn != in {
		panic("model: " + store + " tensor shape mismatch: " + name +
			" stored=[" + itoa(storedOut) + "," + itoa(storedIn) + "]" +
			" requested=[" + itoa(out) + "," + itoa(in) + "]")
	}
}

func (m *Model) residentMatRows(name string, x []float32, out, in int) []float32 {
	y := m.residentMatRowsBase(name, m.prismProjectInput(name, x), out, in)
	m.loraApply(name, x, y)
	return y
}

func (m *Model) residentMatRowsBase(name string, x []float32, out, in int) []float32 {
	if m.has(name) {
		return matRows(m.tensor(name), x, out, in)
	}
	if qt := m.q8w[name]; qt != nil {
		if qt.out != out || qt.in != in {
			panic("model: q8 tensor shape mismatch: " + name)
		}
		return qMatRows(qt, quantizeVecQ8(x))
	}
	if qt := m.q4w[name]; qt != nil {
		if qt.out != out || qt.in != in {
			panic("model: int4 tensor shape mismatch: " + name)
		}
		return q4MatRows(qt, x)
	}
	if qt := m.q4kw[name]; qt != nil {
		requireResidentShape("resident Q4_K", name, qt.out, qt.in, out, in)
		return q4kMatRows(qt, x)
	}
	if qt := m.kqw[name]; qt != nil {
		requireResidentShape("resident k-quant", name, qt.out, qt.in, out, in)
		return kQuantMatRows(qt, x)
	}
	if qt := m.q2w[name]; qt != nil {
		requireResidentShape("resident Q2_0", name, qt.out, qt.in, out, in)
		return q2MatRows(qt, x)
	}
	if qt := m.gptqw[name]; qt != nil {
		if qt.out != out || qt.in != in {
			panic("model: GPTQ tensor shape mismatch: " + name)
		}
		return gptqMatRows(qt, x)
	}
	if qt := m.nvfp4w[name]; qt != nil {
		requireResidentShape("resident NVFP4", name, qt.out, qt.in, out, in)
		return nvfp4MatRows(name, qt, x)
	}
	panic("model: missing tensor " + name)
}
