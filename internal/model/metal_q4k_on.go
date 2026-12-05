//go:build darwin && arm64 && cgo

package model

import (
	"fmt"
	"os"
	"sort"
	"strconv"
	"strings"
	"sync"

	"github.com/anthony-chaudhary/fak/internal/metalgemm"
)

const (
	q4kMLPOutputSlabMaxTokens = 512
	q4kMLPOutputSlabMaxBytes  = 71_303_168
	q4kMLPOutputSlabMaxFloats = q4kMLPOutputSlabMaxBytes / 4
)

var (
	metalQ4KMu             sync.Mutex
	metalQ4KW              = map[*Model]map[string]*metalgemm.Q4KWeight{}
	metalQ6KW              = map[*Model]map[string]*metalgemm.Q6KWeight{}
	metalQ5KW              = map[*Model]map[string]*metalgemm.Q5KWeight{}
	metalQ2KW              = map[*Model]map[string]*metalgemm.Q2KWeight{}
	metalQ8KW              = map[*Model]map[string]*metalgemm.Q8Weight{}
	metalQ8Budget          = map[*Model]bool{}
	metalQ8Exact           = map[*Model]*metalQ8ExactState{}
	metalQ6Exact           = map[*Model]*metalQ6ExactState{}
	freeCPUCopyAfterUpload = os.Getenv("FAK_Q4K_FREE_CPU") == "1"
	q4kMMOnce              sync.Once
	q4kM5Once              sync.Once
	kquantMulMMOnce        sync.Once
)

type metalQ8ExactState struct {
	names   []string
	handles []*metalgemm.Q8Weight
	err     error
}

type metalQ6ExactState struct {
	names   []string
	handles []*metalgemm.Q6KWeight
	alias   bool
	err     error
}

func init() {
	releaseModelQ4KHandles = releaseMetalQ4KResidency
}

func (s *Session) metalExecution(operation metalgemm.ExecutionOperation, call func(*metalgemm.ExecutionObservation)) {
	observation := metalgemm.NewExecutionObservation(operation)
	call(observation)
	snapshot, err := observation.Snapshot()
	if err == nil {
		s.countMetalCommandBuffer(len(snapshot.Events))
	}
	if s.PhaseProfiler != nil {
		s.PhaseProfiler.recordMetal(snapshot, err)
	}
	if qprofOn && err == nil {
		qprofRecordMetal(snapshot.Events)
	}
	if err == nil {
		s.observeQwen35MetalExecutionSnapshot(snapshot)
	}
}

func qprofRecordMetal(events []metalgemm.ExecutionEvent) {
	for _, e := range events {
		if e.TimingAvailable {
			qprofAddMetal(e.GPUMilliseconds, e.WaitMilliseconds)
		} else {
			qprofAddMetal(0, e.WaitMilliseconds)
		}
	}
}

func (s *Session) recordMetalFallback(route MetalFallbackRoute) {
	if s == nil {
		return
	}
	if s.M != nil {
		s.M.recordMetalFallbackLive(route)
	}
	if s.PhaseProfiler != nil {
		s.PhaseProfiler.recordMetalFallback(route)
	}
}

func (s *Session) q4kGemmDispatch(name string, qt *q4kTensor, Xf []float32, P int) []float32 {
	if !s.MetalQ4K || !metalgemm.Available() {
		s.observeQ4KPrefillGEMM(Q4KPrefillGEMMCPU)
		return q4kGemm(qt, Xf, P)
	}
	Y := make([]float32, P*qt.out)
	var stall error
	var identity metalgemm.Q4KGEMMIdentity
	if !s.M.withMetalQ4K(name, qt, func(w *metalgemm.Q4KWeight) {
		if P == 1 {
			s.metalExecution(metalgemm.ExecutionQ4KGEMV, func(observation *metalgemm.ExecutionObservation) {
				stall = w.GEMVWithEventsErr(Xf, Y, observation)
			})
			return
		}
		s.metalExecution(metalgemm.ExecutionQ4KGEMM, func(observation *metalgemm.ExecutionObservation) {
			identity, stall = w.GEMMWithEventsModeErr(Xf, P, Y, observation, metalgemm.Q4KGEMMModeForPrompt(P))
		})
	}) {
		route := MetalFallbackQ4KGEMMCPU
		if P == 1 {
			route = MetalFallbackQ4KGEMVPanelCPU
		}
		s.recordMetalFallback(route)
		if qt.lazy != nil && len(qt.raw) == 0 {
			panic("model: lazy Q4_K Metal GEMM upload failed: " + name)
		}
		s.observeQ4KPrefillGEMM(Q4KPrefillGEMMCPU)
		return q4kGemm(qt, Xf, P)
	}
	if metalgemm.IsMetalCommandBufferStall(stall) {
		route := MetalFallbackQ4KGEMMCPU
		if P == 1 {
			route = MetalFallbackQ4KGEMVPanelCPU
		}
		s.recordMetalFallback(route)
		s.observeQ4KPrefillGEMM(Q4KPrefillGEMMCPU)
		return q4kGemm(qt, Xf, P)
	}
	if P == 1 {
		s.observeQ4KPrefillGEMM(q4kPrefillGEMMLabelGEMV)
	} else {
		s.observeQ4KPrefillGEMM(q4kPrefillGEMMIdentityLabel(identity))
	}
	return Y
}

// q4kPrefillGEMMLabelGEMV labels a one-row prefill panel served by the decode GEMV.
const q4kPrefillGEMMLabelGEMV = "gemv"

func q4kPrefillGEMMExecutionLabel(e metalgemm.Q4KGEMMExecution) string {
	switch e {
	case metalgemm.Q4KGEMMNotExecuted:
		return "not_executed"
	case metalgemm.Q4KGEMMExecutedScalar:
		return "scalar"
	case metalgemm.Q4KGEMMExecutedMM32:
		return "mm32"
	case metalgemm.Q4KGEMMExecutedM5CooperativeSMEM:
		return "m5"
	}
	if named, ok := any(e).(fmt.Stringer); ok {
		if label := named.String(); label != "" && label != "unknown" {
			return label
		}
	}
	return "exec" + strconv.Itoa(int(e))
}

func q4kPrefillGEMMIdentityLabel(id metalgemm.Q4KGEMMIdentity) string {
	executed := q4kPrefillGEMMExecutionLabel(id.Executed)
	if id.Requested == id.Executed || id.Requested == metalgemm.Q4KGEMMNotExecuted {
		return executed
	}
	return executed + "(req=" + q4kPrefillGEMMExecutionLabel(id.Requested) + ")"
}

func (s *Session) q4kGemmGroupDispatch(names []string, Xf []float32, P int) [][]float32 {
	if s.M.prism != nil {
		return nil // grouped activation omits each member's signed Hadamard
	}
	if !s.MetalQ4K || !metalgemm.Available() || P <= 0 {
		return nil
	}
	n := len(names)
	ws := make([]*metalgemm.Q4KWeight, 0, n)
	pos := make([]int, 0, n) // index in names of each grouped (q4_k-resident, uploaded) member
	for i, name := range names {
		qt := s.M.q4kw[name]
		if qt == nil {
			continue
		}
		w := s.M.metalQ4KWeight(name, qt)
		if w == nil {
			continue
		}
		ws = append(ws, w)
		pos = append(pos, i)
	}
	if len(ws) < 2 {
		return nil // not enough resident members to amortize a command buffer
	}
	var grouped [][]float32
	var stall error
	var groupIdentity metalgemm.Q4KGEMMIdentity
	if P == 1 {
		s.metalExecution(metalgemm.ExecutionQ4KGEMVGroup, func(observation *metalgemm.ExecutionObservation) {
			grouped, stall = metalgemm.GEMVGroupWithEventsErr(ws, Xf, observation)
		})
		if metalgemm.IsMetalCommandBufferStall(stall) {
			s.recordMetalFallback(MetalFallbackQ4KGEMVGroupDispatch)
			return nil
		}
	} else {
		s.metalExecution(metalgemm.ExecutionQ4KGEMMGroup, func(observation *metalgemm.ExecutionObservation) {
			if q4kMLPOutputSlabSelected(s.Q4KGateUpOutputSlab, names, pos, P) {
				need := 0
				for _, w := range ws {
					if w.Out > (q4kMLPOutputSlabMaxFloats-need)/P {
						need = q4kMLPOutputSlabMaxFloats + 1
						break
					}
					need += P * w.Out
				}
				if need <= q4kMLPOutputSlabMaxFloats {
					slab := s.q4kMLPOutputSlab
					allocated := cap(slab) < need
					if allocated {
						slab = make([]float32, need)
					} else {
						slab = slab[:need]
					}
					grouped, groupIdentity, stall = metalgemm.GEMMGroupIntoWithEventsModeErr(ws, Xf, P, slab, observation, metalgemm.Q4KGEMMModeForPrompt(P))
					if grouped != nil {
						s.q4kMLPOutputSlab = slab
						stats := &s.q4kMLPOutputSlabStats
						stats.Calls++
						if allocated {
							stats.Allocations++
						} else {
							stats.Reuses++
						}
						if highWater := uint64(len(slab)) * 4; highWater > stats.HighWaterBytes {
							stats.HighWaterBytes = highWater
						}
					}
					return
				}
			}
			off := 0
			for _, w := range ws {
				off += P * w.Out
			}
			grouped, groupIdentity, stall = metalgemm.GEMMGroupIntoWithEventsModeErr(ws, Xf, P, make([]float32, off), observation, metalgemm.Q4KGEMMModeForPrompt(P))
		})
		if metalgemm.IsMetalCommandBufferStall(stall) {
			s.recordMetalFallback(MetalFallbackQ4KGEMMGroupDispatch)
			return nil
		}
	}
	if grouped == nil {
		route := MetalFallbackQ4KGEMMGroupDispatch
		if P == 1 {
			route = MetalFallbackQ4KGEMVGroupDispatch
		}
		s.recordMetalFallback(route)
		return nil
	}
	if P == 1 {
		s.observeQ4KPrefillGEMM(q4kPrefillGEMMLabelGEMV)
	} else {
		s.observeQ4KPrefillGEMM(q4kPrefillGEMMIdentityLabel(groupIdentity))
	}
	out := make([][]float32, n)
	for j, i := range pos {
		out[i] = grouped[j]
	}
	return out
}

func q4kMLPOutputSlabSelected(enabled bool, names []string, pos []int, P int) bool {
	if !enabled || P <= 1 || P > q4kMLPOutputSlabMaxTokens || len(names) != 2 || len(pos) != 2 || pos[0] != 0 || pos[1] != 1 {
		return false
	}
	const gateSuffix = "mlp.gate_proj.weight"
	const upSuffix = "mlp.up_proj.weight"
	if !strings.HasSuffix(names[0], gateSuffix) || !strings.HasSuffix(names[1], upSuffix) {
		return false
	}
	return strings.TrimSuffix(names[0], gateSuffix) == strings.TrimSuffix(names[1], upSuffix)
}

func (s *Session) q8GemmDispatch(name string, qt *q8Tensor, Xq *q8Panel) []float32 {
	if !s.MetalQ4K || !metalgemm.Available() {
		return qGemm8(qt, Xq)
	}
	w := s.M.metalQ8Weight(name, qt)
	if w == nil {
		s.recordMetalFallback(MetalFallbackQ8GEMMCPU)
		return qGemm8(qt, Xq)
	}
	Y := make([]float32, Xq.P*qt.out)
	s.metalExecution(metalgemm.ExecutionQ8GEMM, func(observation *metalgemm.ExecutionObservation) {
		w.GEMMWithEvents(Xq.q, Xq.d, Xq.P, Y, observation)
	})
	return Y
}

func (s *Session) q8GemmGroupDispatch(names []string, Xq *q8Panel, P int) [][]float32 {
	if os.Getenv("FAK_Q8_GEMM_GROUP") != "1" {
		return nil
	}
	return s.q8GemmGroupDispatchDirect(names, Xq, P)
}

func (s *Session) q8GemmGroupDispatchDirect(names []string, Xq *q8Panel, P int) [][]float32 {
	if s.M.prism != nil {
		return nil // shared Q8 panel was quantized before per-weight rotation
	}
	if !s.MetalQ4K || !metalgemm.Available() || Xq == nil || P <= 0 {
		return nil
	}
	n := len(names)
	ws := make([]*metalgemm.Q8Weight, 0, n)
	pos := make([]int, 0, n)
	for i, name := range names {
		if s.M.q4kw[name] != nil || s.M.kqw[name] != nil {
			continue
		}
		qt := s.M.q8w[name]
		if qt == nil {
			continue
		}
		w := s.M.metalQ8Weight(name, qt)
		if w == nil {
			continue
		}
		ws = append(ws, w)
		pos = append(pos, i)
	}
	if len(ws) < 2 {
		return nil
	}
	var grouped [][]float32
	s.metalExecution(metalgemm.ExecutionQ8GEMMGroup, func(observation *metalgemm.ExecutionObservation) {
		grouped = metalgemm.GEMMGroupQ8WithEvents(ws, Xq.q, Xq.d, P, observation)
	})
	if grouped == nil {
		s.recordMetalFallback(MetalFallbackQ8GEMMGroupDispatch)
		return nil
	}
	out := make([][]float32, n)
	for j, i := range pos {
		out[i] = grouped[j]
	}
	return out
}

func (s *Session) kQuantGemmDispatch(name string, qt *kQuantTensor, Xf []float32, P int) []float32 {
	Y := make([]float32, P*qt.out)
	if !s.MetalQ4K || !metalgemm.Available() {
		kQuantMatRowsIntoBatch(qt, Xf, P, Y)
		return Y
	}
	if qt.kind == kindQ6K {
		w := s.M.metalQ6KWeight(name, qt)
		if w == nil {
			s.recordMetalFallback(MetalFallbackQ6KGEMMCPU)
			kQuantMatRowsIntoBatch(qt, Xf, P, Y)
			return Y
		}
		s.metalExecution(metalgemm.ExecutionQ6KGEMM, func(observation *metalgemm.ExecutionObservation) {
			w.GEMMWithEvents(Xf, P, Y, observation)
		})
		return Y
	}
	if qt.kind == kindQ2K {
		w := s.M.metalQ2KWeight(name, qt)
		if w == nil {
			kQuantMatRowsIntoBatch(qt, Xf, P, Y)
			return Y
		}
		w.GEMM(Xf, P, Y)
		return Y
	}
	kQuantMatRowsIntoBatch(qt, Xf, P, Y)
	return Y
}

func (s *Session) kQuantMatRowsIntoDispatch(name string, qt *kQuantTensor, xf, y []float32) {
	if !s.MetalQ4K || !metalgemm.Available() {
		kQuantMatRowsInto(qt, xf, y)
		return
	}
	if qt.kind == kindQ6K {
		w := s.M.metalQ6KWeight(name, qt)
		if w == nil {
			s.recordMetalFallback(MetalFallbackQ6KGEMVCPU)
			kQuantMatRowsInto(qt, xf, y)
			return
		}
		s.metalExecution(metalgemm.ExecutionQ6KGEMV, func(observation *metalgemm.ExecutionObservation) {
			w.GEMVWithEvents(xf, y, observation)
		})
		return
	}
	if qt.kind == kindQ2K {
		w := s.M.metalQ2KWeight(name, qt)
		if w == nil {
			kQuantMatRowsInto(qt, xf, y)
			return
		}
		w.GEMV(xf, y)
		return
	}
	kQuantMatRowsInto(qt, xf, y)
}

func (s *Session) q4kMatRowsDispatch(name string, qt *q4kTensor, xf []float32) []float32 {
	if !s.MetalQ4K || !metalgemm.Available() {
		return q4kMatRows(qt, xf)
	}
	y := make([]float32, qt.out)
	if !s.M.withMetalQ4K(name, qt, func(w *metalgemm.Q4KWeight) {
		s.metalExecution(metalgemm.ExecutionQ4KGEMV, func(observation *metalgemm.ExecutionObservation) {
			w.GEMVWithEvents(xf, y, observation)
		})
	}) {
		s.recordMetalFallback(MetalFallbackQ4KGEMVCPU)
		if qt.lazy != nil && len(qt.raw) == 0 {
			panic("model: lazy Q4_K Metal GEMV upload failed: " + name)
		}
		return q4kMatRows(qt, xf)
	}
	return y
}

func (s *Session) q8MatRowsDispatch(name string, qt *q8Tensor, xf []float32) []float32 {
	if !s.MetalQ4K || !metalgemm.Available() {
		return qMatRows(qt, s.quantizeVecQ8(xf))
	}
	w := s.M.metalQ8Weight(name, qt)
	if w == nil {
		s.recordMetalFallback(MetalFallbackQ8GEMVCPU)
		return qMatRows(qt, s.quantizeVecQ8(xf))
	}
	qv := s.quantizeVecQ8(xf)
	y := make([]float32, qt.out)
	s.metalExecution(metalgemm.ExecutionQ8GEMV, func(observation *metalgemm.ExecutionObservation) {
		w.GEMVWithEvents(qv.q, qv.d, y, observation)
	})
	return y
}

func (s *Session) q4kGroupDispatch(names []string, xf []float32, outs []int) [][]float32 {
	if s.M.prism != nil {
		return nil
	}
	if !s.MetalQ4K || !metalgemm.Available() {
		return nil
	}
	n := len(names)
	out := make([][]float32, n)
	routed := false

	q4ws := make([]*metalgemm.Q4KWeight, 0, n)
	q4pos := make([]int, 0, n) // index in names of each grouped (q4_k-resident, uploaded) member
	q8ws := make([]*metalgemm.Q8Weight, 0, n)
	q8pos := make([]int, 0, n) // index in names of each grouped (Q8-minority, uploaded) member
	for i, name := range names {
		if qt := s.M.q4kw[name]; qt != nil {
			w := s.M.metalQ4KWeight(name, qt) // uploads once + frees the CPU copy on success
			if w == nil {
				continue
			}
			q4ws = append(q4ws, w)
			q4pos = append(q4pos, i)
			continue
		}
		if s.M.kqw[name] != nil {
			continue // Q5_K/Q6_K stays on the proven k-quant CPU path unless a fused MLP handles it.
		}
		qt := s.M.q8w[name]
		if qt == nil {
			continue
		}
		w := s.M.metalQ8Weight(name, qt)
		if w == nil {
			continue
		}
		q8ws = append(q8ws, w)
		q8pos = append(q8pos, i)
	}

	if len(q4ws) >= 2 {
		var grouped [][]float32
		s.metalExecution(metalgemm.ExecutionQ4KGEMVGroup, func(observation *metalgemm.ExecutionObservation) {
			grouped = metalgemm.GEMVGroupWithEvents(q4ws, xf, observation)
		})
		if grouped != nil {
			for j, i := range q4pos {
				out[i] = grouped[j]
			}
			routed = true
		} else {
			s.recordMetalFallback(MetalFallbackQ4KGEMVGroupDispatch)
		}
	}

	var qv q8Vec
	qvOK := false
	getQ8 := func() q8Vec {
		if !qvOK {
			qv = s.quantizeVecQ8(xf)
			qvOK = true
		}
		return qv
	}
	if len(q8ws) > 0 {
		q := getQ8()
		var grouped [][]float32
		var stall error
		s.metalExecution(metalgemm.ExecutionQ8GEMVGroup, func(observation *metalgemm.ExecutionObservation) {
			grouped, stall = metalgemm.GEMVGroupQ8WithEventsErr(q8ws, q.q, q.d, observation)
		})
		if metalgemm.IsMetalCommandBufferStall(stall) {
			s.recordMetalFallback(MetalFallbackQ8GEMVGroupDispatch)
			return nil
		}
		if grouped != nil {
			for j, i := range q8pos {
				out[i] = grouped[j]
			}
			routed = true
		} else {
			s.recordMetalFallback(MetalFallbackQ8GEMVGroupDispatch)
		}
	}

	if !routed {
		return nil
	}

	// Fill every member not covered by a grouped Metal dispatch, exactly as sessionQ4KKernel.mul.
	for i, name := range names {
		if out[i] != nil {
			continue
		}
		if qt := s.M.q4kw[name]; qt != nil {
			out[i] = s.q4kMatRowsDispatch(name, qt, xf) // GPU upload declined → its own dispatch
		} else if qt := s.M.kqw[name]; qt != nil {
			y := make([]float32, qt.out)
			s.kQuantMatRowsIntoDispatch(name, qt, xf, y)
			out[i] = y
		} else {
			qt := s.M.q8(name)
			q := getQ8()
			s.recordMetalFallback(MetalFallbackQ4KGroupQ8CPU)
			out[i] = qMatRows(qt, q)
		}
	}
	return out
}

func (s *Session) q4kFusedMLP(gateName, upName, downName string, x []float32) []float32 {
	if s.M.prism != nil {
		return nil
	}
	if !s.MetalQ4K || !metalgemm.Available() {
		return nil
	}
	gt, ut := s.M.q4kw[gateName], s.M.q4kw[upName]
	if gt == nil || ut == nil {
		return nil
	}
	gw := s.M.metalQ4KWeight(gateName, gt)
	uw := s.M.metalQ4KWeight(upName, ut)
	if gw == nil || uw == nil {
		return nil
	}
	// Down is Q4_K-resident → the all-Q4_K fused path (unchanged).
	if dt := s.M.q4kw[downName]; dt != nil {
		dw := s.M.metalQ4KWeight(downName, dt)
		if dw == nil {
			return nil
		}
		y := make([]float32, dt.out)
		ok := false
		var stall error
		s.metalExecution(metalgemm.ExecutionQ4KFusedMLP, func(observation *metalgemm.ExecutionObservation) {
			ok, stall = metalgemm.FusedMLPWithEventsErr(gw, uw, dw, x, y, observation)
		})
		if metalgemm.IsMetalCommandBufferStall(stall) || !ok {
			s.recordMetalFallback(MetalFallbackFusedMLPDispatch)
			return nil
		}
		return y
	}
	if dq := s.M.kqw[downName]; dq != nil && dq.kind == kindQ6K {
		dw := s.M.metalQ6KWeight(downName, dq)
		if dw == nil {
			return nil
		}
		y := make([]float32, dq.out)
		ok := false
		s.metalExecution(metalgemm.ExecutionQ4KFusedMLPQ6Down, func(observation *metalgemm.ExecutionObservation) {
			ok = metalgemm.FusedMLPQ6DownWithEvents(gw, uw, dw, x, y, observation)
		})
		if !ok {
			s.recordMetalFallback(MetalFallbackFusedMLPQ6DownDispatch)
			return nil
		}
		return y
	}
	return nil
}

func (s *Session) q4kFusedMLPBatch(gate, up, down []string, x []float32) [][]float32 {
	if s.M.prism != nil {
		return nil
	}
	if !s.MetalQ4K || !metalgemm.Available() {
		return nil
	}
	n := len(gate)
	if n == 0 || len(up) != n || len(down) != n {
		return nil
	}
	gws := make([]*metalgemm.Q4KWeight, n)
	uws := make([]*metalgemm.Q4KWeight, n)
	dws := make([]*metalgemm.Q6KWeight, n)
	var dout int
	for e := 0; e < n; e++ {
		gt, ut := s.M.q4kw[gate[e]], s.M.q4kw[up[e]]
		if gt == nil || ut == nil {
			return nil
		}
		dq := s.M.kqw[down[e]]
		if dq == nil || dq.kind != kindQ6K {
			return nil // a Q4_K-down expert (or missing) — not this fused path's residency
		}
		gws[e] = s.M.metalQ4KWeight(gate[e], gt)
		uws[e] = s.M.metalQ4KWeight(up[e], ut)
		dws[e] = s.M.metalQ6KWeight(down[e], dq)
		if gws[e] == nil || uws[e] == nil || dws[e] == nil {
			return nil
		}
		dout = dq.out
	}
	ycat := make([]float32, n*dout)
	ok := false
	s.metalExecution(metalgemm.ExecutionQ4KFusedMLPQ6DownBatch, func(observation *metalgemm.ExecutionObservation) {
		ok = metalgemm.FusedMLPQ6DownBatchWithEvents(gws, uws, dws, x, ycat, observation)
	})
	if !ok {
		s.recordMetalFallback(MetalFallbackFusedMLPBatchDispatch)
		return nil
	}
	out := make([][]float32, n)
	for e := 0; e < n; e++ {
		out[e] = ycat[e*dout : (e+1)*dout]
	}
	return out
}

func (m *Model) metalQ6KWeight(name string, qt *kQuantTensor) *metalgemm.Q6KWeight {
	metalQ4KMu.Lock()
	defer metalQ4KMu.Unlock()
	tbl := metalQ6KW[m]
	if tbl == nil {
		tbl = map[string]*metalgemm.Q6KWeight{}
		metalQ6KW[m] = tbl
	}
	if w, ok := tbl[name]; ok {
		return w
	}
	for owner, ownerTable := range metalQ6KW {
		if owner == nil || owner.kqw == nil {
			continue
		}
		for ownerName, ownerWeight := range ownerTable {
			if ownerWeight != nil && owner.kqw[ownerName] == qt {
				if shared := ownerWeight.Share(); shared != nil {
					tbl[name] = shared
					return shared
				}
			}
		}
	}
	raw := qt.residentRawSnapshot()
	if !m.metalQ6KUploadAllowedLocked(qt, raw) {
		tbl[name] = nil // cache the decline so a failed admission doesn't retry every token
		return nil
	}
	w := metalgemm.UploadQ6KGoOwned(raw, qt.out, qt.in)
	tbl[name] = w
	return w
}

func (m *Model) metalQ5KWeight(name string, qt *kQuantTensor) *metalgemm.Q5KWeight {
	if qt == nil || qt.kind != kindQ5K {
		return nil
	}
	metalQ4KMu.Lock()
	defer metalQ4KMu.Unlock()
	tbl := metalQ5KW[m]
	if tbl == nil {
		tbl = map[string]*metalgemm.Q5KWeight{}
		metalQ5KW[m] = tbl
	}
	if w, ok := tbl[name]; ok {
		return w
	}
	raw := qt.residentRawSnapshot()
	if raw == nil {
		var err error
		if raw, err = qt.materializeRaw(); err != nil {
			tbl[name] = nil
			return nil
		}
	}
	w := metalgemm.UploadQ5KGoOwned(raw, qt.out, qt.in)
	tbl[name] = w
	return w
}

func (m *Model) metalQ6KUploadAllowedLocked(qt *kQuantTensor, raw []byte) bool {
	deviceTotal := int64(0)
	if total, ok := metalgemm.DeviceMemoryTotal(); ok {
		deviceTotal = int64(total)
	}
	if metalgemm.Q6KCanAlias(raw, qt.out, qt.in) {
		return q6kAliasFits(m.residentStoreReport().TotalResidentBytes, deviceTotal) == nil
	}
	return q6kUploadFits(m.residentStoreReport().TotalResidentBytes, int64(len(raw)), deviceTotal)
}

func (m *Model) q6kRuntimeNames() []string {
	names := make([]string, 0, len(m.kqw))
	for name, qt := range m.kqw {
		if qt != nil && qt.kind == kindQ6K {
			names = append(names, name)
		}
	}
	sort.Strings(names)
	return names
}

func (m *Model) promoteMetalQ6Residency() error {
	names := m.q6kRuntimeNames()
	metalQ4KMu.Lock()
	defer metalQ4KMu.Unlock()
	if state, ok := metalQ6Exact[m]; ok {
		return state.err
	}
	if len(names) == 0 {
		metalQ6Exact[m] = &metalQ6ExactState{}
		return nil
	}
	deviceTotal := int64(0)
	if total, ok := metalgemm.DeviceMemoryTotal(); ok {
		deviceTotal = int64(total)
	}
	allAlias := true
	var copyBytes int64
	rawByName := make(map[string][]byte, len(names))
	for _, name := range names {
		qt := m.kqw[name]
		raw := qt.residentRawSnapshot()
		rawByName[name] = raw
		if metalgemm.Q6KCanAlias(raw, qt.out, qt.in) {
			continue
		}
		allAlias = false
		copyBytes += int64(len(raw))
	}
	r := m.residentStoreReport()
	if allAlias {
		if err := q6kAliasFits(r.TotalResidentBytes, deviceTotal); err != nil {
			metalQ6Exact[m] = &metalQ6ExactState{err: err}
			return err
		}
	} else if !q6kUploadFits(r.TotalResidentBytes, copyBytes, deviceTotal) {
		err := &MetalQ6ResidencyUnavailableError{Reason: fmt.Sprintf(
			"additive Q6_K copy does not fit device budget: resident=%d + copied=%d > %.2f*deviceTotal=%d (some payloads are not page-aligned Go-owned storage)",
			r.TotalResidentBytes, copyBytes, metalQ8UploadFraction, int64(metalQ8UploadFraction*float64(deviceTotal)))}
		metalQ6Exact[m] = &metalQ6ExactState{err: err}
		return err
	}
	handles, err := buildAllOrNothing(names, func(name string) (*metalgemm.Q6KWeight, error) {
		qt := m.kqw[name]
		if qt == nil || qt.kind != kindQ6K {
			return nil, &MetalQ6ResidencyUnavailableError{Reason: "promised Q6_K projection is missing or wrong kind: " + name}
		}
		raw := rawByName[name]
		w := metalgemm.UploadQ6KGoOwned(raw, qt.out, qt.in)
		if w == nil {
			return nil, &MetalQ6ResidencyUnavailableError{Reason: fmt.Sprintf(
				"Q6_K Metal upload declined for %s: out=%d in=%d len(raw)=%d", name, qt.out, qt.in, len(raw))}
		}
		if allAlias && !w.NoCopy() {
			w.Release()
			return nil, &MetalQ6ResidencyUnavailableError{Reason: "Q6_K handle for " + name + " is a copied buffer, not the required no-copy alias"}
		}
		return w, nil
	}, func(w *metalgemm.Q6KWeight) { w.Release() })
	if err != nil {
		metalQ6Exact[m] = &metalQ6ExactState{err: err}
		return err
	}
	tbl := make(map[string]*metalgemm.Q6KWeight, len(names))
	for i, name := range names {
		tbl[name] = handles[i]
	}
	metalQ6KW[m] = tbl // immutable publication: readers only retrieve handles after this assignment.
	metalQ6Exact[m] = &metalQ6ExactState{names: append([]string(nil), names...), handles: handles, alias: allAlias}
	return nil
}

func (m *Model) MetalQ6ResidencyError() (error, bool) {
	if m == nil {
		return nil, false
	}
	metalQ4KMu.Lock()
	defer metalQ4KMu.Unlock()
	state, ok := metalQ6Exact[m]
	if !ok || state == nil || state.err == nil {
		return nil, false
	}
	return state.err, true
}

func (m *Model) metalQ2KWeight(name string, qt *kQuantTensor) *metalgemm.Q2KWeight {
	metalQ4KMu.Lock()
	defer metalQ4KMu.Unlock()
	tbl := metalQ2KW[m]
	if tbl == nil {
		tbl = map[string]*metalgemm.Q2KWeight{}
		metalQ2KW[m] = tbl
	}
	if w, ok := tbl[name]; ok {
		return w
	}
	w := metalgemm.UploadQ2K(qt.residentRawSnapshot(), qt.out, qt.in)
	tbl[name] = w
	return w
}

func (m *Model) metalQ8UploadAllowed() bool {
	metalQ4KMu.Lock()
	defer metalQ4KMu.Unlock()
	if v, ok := metalQ8Budget[m]; ok {
		return v
	}
	r := m.residentStoreReport()
	deviceTotal := int64(0)
	if total, ok := metalgemm.DeviceMemoryTotal(); ok {
		deviceTotal = int64(total)
	}
	allowed := q8UploadFits(r.TotalResidentBytes, r.Q8Bytes, deviceTotal, os.Getenv("FAK_METAL_Q8_UPLOAD"))
	metalQ8Budget[m] = allowed
	return allowed
}

func (m *Model) metalQ8Weight(name string, qt *q8Tensor) *metalgemm.Q8Weight {
	if _, err := qwen38MetalQ8RuntimeNames(m.Cfg); err == nil {
		if m.promoteMetalQ8Residency() != nil {
			return nil
		}
		metalQ4KMu.Lock()
		defer metalQ4KMu.Unlock()
		return metalQ8KW[m][name]
	}
	if !m.metalQ8UploadAllowed() {
		return nil
	}
	metalQ4KMu.Lock()
	defer metalQ4KMu.Unlock()
	tbl := metalQ8KW[m]
	if tbl == nil {
		tbl = map[string]*metalgemm.Q8Weight{}
		metalQ8KW[m] = tbl
	}
	if w, ok := tbl[name]; ok {
		return w
	}
	w := metalgemm.UploadQ8(qt.q, qt.d, qt.out, qt.in)
	tbl[name] = w
	return w
}

func (m *Model) metalNativeGraphProjection(name string) bool {
	if m.q4kw[name] != nil {
		return true
	}
	if q := m.kqw[name]; q != nil {
		return q.kind == kindQ6K || (q.kind == kindQ5K && metalgemm.Q5KAvailable())
	}
	return false
}

func (m *Model) metalQ8BandNames() ([]string, error) {
	names, err := qwen38MetalQ8RuntimeNames(m.Cfg)
	if err != nil {
		return nil, err
	}
	band := names[:0:0]
	for _, name := range names {
		if !m.metalNativeGraphProjection(name) {
			band = append(band, name)
		}
	}
	return band, nil
}

func (m *Model) promoteMetalQ8Residency() error {
	names, err := m.metalQ8BandNames()
	if err != nil {
		metalQ4KMu.Lock()
		if _, ok := metalQ8Exact[m]; !ok {
			metalQ8Exact[m] = &metalQ8ExactState{err: err}
		}
		metalQ4KMu.Unlock()
		return err
	}
	metalQ4KMu.Lock()
	defer metalQ4KMu.Unlock()
	if state, ok := metalQ8Exact[m]; ok {
		return state.err
	}
	r := m.residentStoreReport()
	deviceTotal := int64(0)
	if total, ok := metalgemm.DeviceMemoryTotal(); ok {
		deviceTotal = int64(total)
	}
	if err := q8AliasFits(r.TotalResidentBytes, deviceTotal, os.Getenv("FAK_METAL_Q8_UPLOAD")); err != nil {
		metalQ8Exact[m] = &metalQ8ExactState{err: err}
		return err
	}
	handles, err := buildAllOrNothing(names, func(name string) (*metalgemm.Q8Weight, error) {
		if m.q4kw[name] != nil || m.kqw[name] != nil {
			return nil, &MetalQ8ResidencyUnavailableError{Reason: "promised Q8 projection resolved to another quant type: " + name}
		}
		qt := m.q8w[name]
		if qt == nil {
			return nil, &MetalQ8ResidencyUnavailableError{Reason: "missing promised Q8 projection: " + name}
		}
		w := metalgemm.AliasQ8(qt.q, qt.d, qt.out, qt.in)
		if w == nil {
			return nil, &MetalQ8ResidencyUnavailableError{Reason: fmt.Sprintf(
				"no-copy Metal alias declined for %s: out=%d in=%d len(q)=%d len(d)=%d (owner must be page-aligned; see newQ8Tensor/makePageAlignedResidentBytes)",
				name, qt.out, qt.in, len(qt.q), len(qt.d))}
		}
		if !w.NoCopy() {
			w.Release()
			return nil, &MetalQ8ResidencyUnavailableError{Reason: "Q8 handle for " + name + " is a copied buffer, not the required no-copy alias"}
		}
		return w, nil
	}, func(w *metalgemm.Q8Weight) { w.Release() })
	if err != nil {
		metalQ8Exact[m] = &metalQ8ExactState{err: err}
		return err
	}
	tbl := make(map[string]*metalgemm.Q8Weight, len(names))
	for i, name := range names {
		tbl[name] = handles[i]
	}
	metalQ8KW[m] = tbl // immutable publication: readers only retrieve handles after this assignment.
	metalQ8Exact[m] = &metalQ8ExactState{names: append([]string(nil), names...), handles: handles}
	return nil
}

func (m *Model) releaseMetalQ8Residency() {
	metalQ4KMu.Lock()
	state := metalQ8Exact[m]
	delete(metalQ8Exact, m)
	tbl := metalQ8KW[m]
	delete(metalQ8KW, m)
	delete(metalQ8Budget, m)
	metalQ4KMu.Unlock()
	if state != nil && len(state.handles) > 0 {
		for i := len(state.handles) - 1; i >= 0; i-- {
			state.handles[i].Release()
		}
		return
	}
	// Preserve UploadQ8 compatibility while giving copied per-model handles deterministic teardown.
	for _, w := range tbl {
		if w != nil {
			w.Release()
		}
	}
}

func (m *Model) EagerMetalQ8Residency() error {
	if m == nil || !metalgemm.Available() {
		return nil
	}
	q6kNames := m.q6kRuntimeNames()
	switch n, ok := m.metalQ6KWeights(); {
	case !ok:
		if err, attempted := m.MetalQ6ResidencyError(); attempted {
			fmt.Fprintf(os.Stderr, "[metal-q8-residency] eager Q6_K promotion declined (%d named tensors): %v\n", len(q6kNames), err)
		} else {
			fmt.Fprintf(os.Stderr, "[metal-q8-residency] eager Q6_K promotion unavailable for %d named tensors\n", len(q6kNames))
		}
	case len(q6kNames) == 0:
		fmt.Fprintf(os.Stderr, "[metal-q8-residency] no Q6_K band present (0 named tensors)\n")
	default:
		route := "no-copy alias"
		metalQ4KMu.Lock()
		if st := metalQ6Exact[m]; st != nil && !st.alias {
			route = "additive copy"
		}
		metalQ4KMu.Unlock()
		fmt.Fprintf(os.Stderr, "[metal-q8-residency] eager Q6_K promotion published %d tensors GPU-resident (%s)\n", n, route)
	}
	names, guardErr := m.metalQ8BandNames()
	if guardErr != nil {
		return nil
	}
	if err := m.promoteMetalQ8Residency(); err != nil {
		fmt.Fprintf(os.Stderr, "[metal-q8-residency] eager Q8 promotion declined (%d named projections): %v\n", len(names), err)
		return err
	}
	fmt.Fprintf(os.Stderr, "[metal-q8-residency] eager Q8 promotion published %d no-copy projections\n", len(names))
	m.RefreshMetalResidency()
	return nil
}

func liveMetalWeightCounts() (q6k, q8 int) {
	return metalgemm.LiveQ6KWeights(), metalgemm.LiveQ8Weights()
}

func (m *Model) MetalQ8ResidencyError() (error, bool) {
	if m == nil {
		return nil, false
	}
	metalQ4KMu.Lock()
	defer metalQ4KMu.Unlock()
	state, ok := metalQ8Exact[m]
	if !ok || state == nil || state.err == nil {
		return nil, false
	}
	return state.err, true
}

func (m *Model) metalQ6KWeights() (int, bool) {
	if !metalgemm.Available() {
		return 0, false
	}
	names := m.q6kRuntimeNames()
	if len(names) == 0 {
		return 0, true
	}
	if err := m.promoteMetalQ6Residency(); err != nil {
		return 0, false
	}
	metalQ4KMu.Lock()
	state := metalQ6Exact[m]
	metalQ4KMu.Unlock()
	if state != nil && len(state.handles) > 0 {
		return len(state.handles), true
	}
	return len(names), true
}

func (m *Model) metalQ6KHeadResident(name string) bool {
	if m == nil || !metalgemm.Available() {
		return false
	}
	metalQ4KMu.Lock()
	defer metalQ4KMu.Unlock()
	if tbl := metalQ6KW[m]; tbl != nil && tbl[name] != nil {
		return true
	}
	return false
}

var q4kM5Disabled bool

func SetQ4KM5OptIn(on bool) { q4kM5Disabled = !on }

// q4kM5OptIn reports the widened-panel wide-tile opt-in. Default (undeclared) is ON.
func q4kM5OptIn() bool { return !q4kM5Disabled }

var kquantMulMMDisabled bool

func SetKQuantMulMMOptIn(on bool) { kquantMulMMDisabled = !on }

func q4kMMOptIn() bool { return os.Getenv("FAK_Q4K_MM") == "1" }

func (m *Model) withMetalQ4K(name string, qt *q4kTensor, use func(*metalgemm.Q4KWeight)) bool {
	if qt == nil {
		return false
	}
	w := m.metalQ4KWeight(name, qt)
	if w == nil {
		return false
	}
	use(w)
	return true
}

func (m *Model) metalQ4KWeight(name string, qt *q4kTensor) *metalgemm.Q4KWeight {
	metalQ4KMu.Lock()
	defer metalQ4KMu.Unlock()
	tbl := metalQ4KW[m]
	if tbl == nil {
		tbl = map[string]*metalgemm.Q4KWeight{}
		metalQ4KW[m] = tbl
	}
	if w, ok := tbl[name]; ok {
		return w
	}
	var w *metalgemm.Q4KWeight
	raw := qt.raw
	mappedAttempt := false
	copiedUpload := false
	if qt.lazy != nil {
		if span, offset, ok := qt.mappedRaw(); ok {
			mappedAttempt = true
			w = metalgemm.UploadQ4KMappedSpan(span, offset, qt.out, qt.in)
		}
		if w == nil {
			copiedUpload = true
			var err error
			raw, err = qt.materializeRaw()
			if err != nil {
				panic("model: lazy Q4_K read " + name + ": " + err.Error())
			}
			raw = pageAlignResidentBytes(raw)
		}
	}
	if w == nil {
		w = metalgemm.UploadQ4K(raw, qt.out, qt.in)
	}
	if qt.lazy != nil {
		switch {
		case w == nil:
			recordQ4KResidencyOutcome(m, name, qt.lazy.Bytes, q4kResidencyUploadFailure)
		case mappedAttempt && !copiedUpload:
			recordQ4KResidencyOutcome(m, name, qt.lazy.Bytes, q4kResidencyMappedSuccess)
		case copiedUpload && len(qt.lazy.MappedSpan) > 0:
			recordQ4KResidencyOutcome(m, name, qt.lazy.Bytes, q4kResidencyMappedDeclineCopiedUpload)
		}
	}
	tbl[name] = w // cache nil too, so a failed upload doesn't retry every token
	if qt.lazy == nil && w != nil && freeCPUCopyAfterUpload && !w.NoCopy() {
		qt.raw = nil
	}
	return w
}

func releaseMetalQ4KResidency(m *Model) {
	metalQ4KMu.Lock()
	tbl := metalQ4KW[m]
	delete(metalQ4KW, m)
	tblQ6K := metalQ6KW[m]
	delete(metalQ6KW, m)
	q6Exact := metalQ6Exact[m]
	delete(metalQ6Exact, m)
	tblQ2K := metalQ2KW[m]
	delete(metalQ2KW, m)
	tblQ5K := metalQ5KW[m]
	delete(metalQ5KW, m)
	metalQ4KMu.Unlock()
	for _, w := range tblQ5K {
		if w != nil {
			w.Release()
		}
	}
	for _, w := range tbl {
		if w != nil {
			w.Release()
		}
	}
	if q6Exact != nil && len(q6Exact.handles) > 0 {
		for i := len(q6Exact.handles) - 1; i >= 0; i-- {
			q6Exact.handles[i].Release()
		}
	} else {
		for _, w := range tblQ6K {
			if w != nil {
				w.Release()
			}
		}
	}
	for _, w := range tblQ2K {
		if w != nil {
			w.Release()
		}
	}
}
