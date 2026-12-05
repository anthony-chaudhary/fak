//go:build !(darwin && arm64 && cgo)

package model

import "github.com/anthony-chaudhary/fak/internal/metalgemm"

func (s *Session) q4kGemmDispatch(name string, qt *q4kTensor, Xf []float32, P int) []float32 {
	s.observeQ4KPrefillGEMM(Q4KPrefillGEMMCPU)
	return q4kGemm(qt, Xf, P)
}

// q8GemmDispatch is the Q8-minority prefill twin; pure-Go builds always use the CPU qGemm8.
func (s *Session) q8GemmDispatch(name string, qt *q8Tensor, Xq *q8Panel) []float32 {
	return qGemm8(qt, Xq)
}

func (s *Session) q8GemmGroupDispatch(names []string, Xq *q8Panel, P int) [][]float32 {
	return nil
}

func (s *Session) q8GemmGroupDispatchDirect(names []string, Xq *q8Panel, P int) [][]float32 {
	if s == nil || s.M == nil || s.M.prism != nil || qprofOn || !qgemmGroup ||
		qgemmMode == qgemmModeLegacy || qgemmMode == qgemmModeAccel ||
		P <= 1 || P > qgemmGroupMaxP || Xq == nil || Xq.P != P ||
		Xq.in <= 0 || Xq.in%qBlk != 0 || Xq.nblk != Xq.in/qBlk ||
		P > len(Xq.q)/Xq.in || P > len(Xq.d)/Xq.nblk {
		return nil
	}
	var targets [4]qgemm8Target
	var positions [4]int
	n := 0
	for i, name := range names {
		if s.M.q4kw[name] != nil || s.M.kqw[name] != nil || s.M.q2w[name] != nil {
			continue
		}
		qt := s.M.q8w[name]
		if qt == nil {
			continue // keep on-demand weight creation on the original route
		}
		if n == len(targets) || qt.out <= 0 || qt.in != Xq.in || qt.nblk != Xq.nblk ||
			qt.out > len(qt.q)/qt.in || qt.out > len(qt.d)/qt.nblk ||
			P > int(^uint(0)>>1)/qt.out {
			return nil
		}
		targets[n], positions[n] = qgemm8Target{qt: qt}, i
		n++
	}
	if n < 2 {
		return nil
	}
	out := make([][]float32, len(names))
	for i := 0; i < n; i++ {
		targets[i].Y = make([]float32, P*targets[i].qt.out)
		out[positions[i]] = targets[i].Y
	}
	qGemm8IntoMany(Xq, targets[:n]...)
	return out
}

const denseQ4KPrefillGraphMaxRows = 1024

// SetDenseQ4KPrefillGraph is a no-op in the pure-Go build (no Metal layer graph).
func SetDenseQ4KPrefillGraph(on bool) {}

// denseQ4KPrefillGraphEligible never admits the dense layer graph in the pure-Go build.
func (s *Session) denseQ4KPrefillGraphEligible() bool { return false }

// denseQ4KGraphSegment always declines in the pure-Go build; the caller runs the host route.
func (s *Session) denseQ4KGraphSegment(prev int, attn []float32, next int, X []float32, P int) (q, k, v []float32, receipt metalgemm.GraphReceipt, ok bool) {
	return nil, nil, nil, receipt, false
}

func (s *Session) kQuantGemmDispatch(name string, qt *kQuantTensor, Xf []float32, P int) []float32 {
	Y := make([]float32, P*qt.out)
	kQuantMatRowsIntoBatch(qt, Xf, P, Y)
	return Y
}

func (s *Session) kQuantMatRowsIntoDispatch(name string, qt *kQuantTensor, xf, y []float32) {
	kQuantMatRowsInto(qt, xf, y)
}

// q4kMatRowsDispatch is the decode-GEMV twin: always the CPU q4kMatRows in the pure-Go build.
func (s *Session) q4kMatRowsDispatch(name string, qt *q4kTensor, xf []float32) []float32 {
	return q4kMatRows(qt, xf)
}

// q8MatRowsDispatch is the Q8-minority decode twin; pure-Go builds always use CPU qMatRows.
func (s *Session) q8MatRowsDispatch(name string, qt *q8Tensor, xf []float32) []float32 {
	return qMatRows(qt, s.quantizeVecQ8(xf))
}

func (s *Session) q4kGroupDispatch(names []string, xf []float32, outs []int) [][]float32 {
	return nil
}

func (s *Session) q4kGemmGroupDispatch(names []string, Xf []float32, P int) [][]float32 {
	return s.q4kGemmGroupCPU(names, Xf, P)
}

func (s *Session) q4kFusedMLP(gateName, upName, downName string, x []float32) []float32 {
	return nil
}

func (s *Session) q4kFusedMLPBatch(gate, up, down []string, x []float32) [][]float32 {
	return nil
}

func (m *Model) metalQ4KWeights() map[string]bool {
	return nil
}

// metalQ8Weights is the pure-Go stub for the Q8-minority Metal prefill uploads.
func (m *Model) metalQ8Weights() map[string]bool {
	return nil
}

func (m *Model) releaseMetalQ8Residency() {}

func (m *Model) EagerMetalQ8Residency() error { return nil }

func (m *Model) MetalQ8ResidencyError() (error, bool) { return nil, false }

func liveMetalWeightCounts() (q6k, q8 int) { return 0, 0 }

func (s *Session) recordMetalFallback(route MetalFallbackRoute) {}

// metalQ6KHeadResident is always false without the Metal build: the head runs on the CPU.
func (m *Model) metalQ6KHeadResident(name string) bool { return false }
