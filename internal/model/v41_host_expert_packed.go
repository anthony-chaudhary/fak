package model

import (
	"fmt"
	"sync"
	"sync/atomic"
)

// The packed host GEMV computes a tier-faulted routed expert directly from its
// checkpoint bytes. The f32 triple path dequantizes all three projections into
// I*H blocks, then contracts them on one core. Here each output row is
// dequantized into a per-task buffer, reduced with fdot, and the rows are
// split across workers.
//
// Bit identity: for IQ2_XXS each row is iq2xxsDeviceOrderRowDot, the device
// kernel's own order (v41_host_expert_device_order.go), so a host-computed
// spilled expert matches the device route bit for bit. Every other kind keeps
// the host f32 triple's order: expertWeightF32Into writes row o as
// kQuantDequantSuperBlock over the row's blocks, and matRows/parMatRows reduce
// it as fdot(row, x); this kernel calls the same dequant into a buffer of the
// same length and the same fdot. Each row belongs to exactly one worker, so the
// worker count changes nothing. Mapped (FAK_GGUF_MMAP) faults are borrowed page-cache views, so a warm
// expert costs no disk read and no copy: the packed bytes are all it touches.

// hostExpertPackedConfig is the per-model opt-in. workers == 0 is off. It is
// configured before inference, like the other per-model execution knobs, and
// not changed concurrently with a forward pass.
type hostExpertPackedConfig struct {
	workers int
}

// SetHostExpertPackedGEMV selects the packed host GEMV for tier-faulted V4.1
// routed experts on the incremental decode path. workers <= 0 means the
// process worker budget; call ClearHostExpertPackedGEMV to restore the f32
// triple. IQ2_XXS rows follow the device kernel's order, so they can differ from
// the f32 triple in the last bits; every other kind is bit-identical to it.
// Call it before inference, not concurrently with a forward pass.
func (m *Model) SetHostExpertPackedGEMV(workers int) {
	if m == nil {
		return
	}
	if workers <= 0 {
		workers = currentWorkerCount()
	}
	if workers < 1 {
		workers = 1
	}
	if workers > 1<<20 {
		workers = 1 << 20
	}
	m.hostExpertPacked.workers = workers
}

// ClearHostExpertPackedGEMV restores the historical f32 triple path.
func (m *Model) ClearHostExpertPackedGEMV() {
	if m != nil {
		m.hostExpertPacked.workers = 0
	}
}

// HostExpertPackedWorkers reports the selected worker count, 0 when off.
func (m *Model) HostExpertPackedWorkers() int {
	if m == nil {
		return 0
	}
	return m.hostExpertPacked.workers
}

// hostPackedRowsPerTask is how many output rows one task owns. A task reuses
// one in-wide row buffer for all its rows, so buffers are bounded by the task
// count, not the row count.
const hostPackedRowsPerTask = 16

// hostPackedMinWork is the out*in below which the kernel stays on the calling
// goroutine. It only decides scheduling; the values are the same.
const hostPackedMinWork = 1 << 16

// kQuantPackedRowsInto writes y[o] = fdot(dequant(row o), x) for every row of
// q, split across workers. It is bit-identical to
// matRows(expertWeightF32Into(q), x) for any worker count, except IQ2_XXS,
// whose rows are iq2xxsDeviceOrderRowDot (bit-identical to the device GEMV). bufs is reusable
// scratch; the grown slice is returned.
func kQuantPackedRowsInto(q *kQuantTensor, x, y []float32, workers int, bufs []float32) []float32 {
	q.ensureRawCPU("routed-expert packed host GEMV")
	if len(x) != q.in || len(y) != q.out {
		panic(fmt.Sprintf("model: packed host GEMV shape: x=%d y=%d want in=%d out=%d", len(x), len(y), q.in, q.out))
	}
	bb, rb, bw := q.kind.blockBytes(), q.rowBytes(), q.kind.blockWeights()
	if q.nblk*bw != q.in || len(q.raw) < q.out*rb {
		panic(fmt.Sprintf("model: packed host GEMV layout: nblk=%d bw=%d in=%d raw=%d want>=%d", q.nblk, bw, q.in, len(q.raw), q.out*rb))
	}
	tasks := (q.out + hostPackedRowsPerTask - 1) / hostPackedRowsPerTask
	if workers > tasks {
		workers = tasks
	}
	if workers < 1 || q.out*q.in < hostPackedMinWork {
		workers = 1
	}
	if need := workers * q.in; cap(bufs) < need {
		bufs = make([]float32, need)
	}
	bufs = bufs[:workers*q.in]
	deviceOrder := hostPackedDeviceOrderKind(q.kind)
	rowRange := func(buf []float32, lo, hi int) {
		for o := lo; o < hi; o++ {
			raw := q.raw[o*rb : (o+1)*rb]
			if deviceOrder {
				y[o] = iq2xxsDeviceOrderRowDot(raw, x)
				continue
			}
			for b := 0; b < q.nblk; b++ {
				kQuantDequantSuperBlock(buf[b*bw:(b+1)*bw], raw[b*bb:(b+1)*bb], q.kind)
			}
			y[o] = fdot(buf, x)
		}
	}
	if workers == 1 {
		rowRange(bufs[:q.in:q.in], 0, q.out)
		return bufs
	}
	// Own goroutines, not parFor: this runs inside decode callers that may
	// already hold the parFor dispatch, and parFor does not nest. Tasks are
	// claimed dynamically; which worker computes a row never changes its value.
	var next atomic.Int64
	var wg sync.WaitGroup
	var panicOnce sync.Once
	var panicked any
	work := func(w int) {
		defer func() {
			if r := recover(); r != nil {
				panicOnce.Do(func() { panicked = r })
			}
		}()
		buf := bufs[w*q.in : (w+1)*q.in : (w+1)*q.in]
		for {
			t := int(next.Add(1) - 1)
			if t >= tasks {
				return
			}
			lo := t * hostPackedRowsPerTask
			rowRange(buf, lo, min(lo+hostPackedRowsPerTask, q.out))
		}
	}
	wg.Add(workers - 1)
	for w := 1; w < workers; w++ {
		go func(w int) {
			defer wg.Done()
			work(w)
		}(w)
	}
	work(0)
	wg.Wait()
	if panicked != nil {
		panic(panicked)
	}
	return bufs
}

// v41HostPackedExpert is the v41HostExpertProjection for one decode pick whose
// three projections are tier-faulted k-quant tensors. project ignores a nil w
// and contracts the packed tensor for the current stage; a non-nil w (an f32
// down weight after a device gate/up) keeps the historical matRows.
type v41HostPackedExpert struct {
	model   *Model
	names   [3]string
	weights [3]*kQuantTensor
	workers int
	stage   int
	ready   bool
	bufs    []float32
}

func (p *v41HostPackedExpert) project(w, x []float32, out, in int) []float32 {
	if w != nil {
		return matRows(w, x, out, in)
	}
	stage := p.stage
	p.stage++
	if !p.ready || stage > 2 || p.weights[stage] == nil {
		// gateUpShape/downShape refuse before any nil-weight projection runs.
		panic("model: packed host expert projected before its weights were faulted")
	}
	q := p.weights[stage]
	y := make([]float32, out)
	p.bufs = kQuantPackedRowsInto(q, x, y, p.workers, p.bufs)
	p.model.v41NoteExpertStreamedDequant(int64(out) * int64(in) * 4)
	return y
}

func (p *v41HostPackedExpert) gateUpShape(w1, w3 []float32, out, in int) bool {
	if !p.ready || len(w1) != 0 || len(w3) != 0 {
		return false
	}
	for _, q := range p.weights[:2] {
		if q == nil || q.out != out || q.in != in {
			return false
		}
	}
	return true
}

// downShape admits a nil down weight only when the packed down tensor has the
// [out,in] shape the down contraction asks for.
func (p *v41HostPackedExpert) downShape(w2 []float32, out, in int) bool {
	q := p.weights[2]
	return p.ready && len(w2) == 0 && q != nil && q.out == out && q.in == in
}

// combinedHostStage books the packed expert as one combined host stage, as the
// row-streamed cohort does: each row's dequant and dot are fused, so splitting
// dequant from contraction time would be invented.
func (p *v41HostPackedExpert) combinedHostStage() bool { return p.ready }

// v41HostExpertDownShape is the optional projection capability that lets the
// triple path hand a nil down weight to project.
type v41HostExpertDownShape interface {
	downShape(w2 []float32, out, in int) bool
}

// v41PlanHostPackedExpert returns a packed projection for one decode pick, or
// nil to keep the f32 triple. It declines unless the opt-in is set and all
// three projections would come from the checkpoint tier as k-quant entries:
// any layer-cache, manifest or resident-store hit keeps the historical order.
func (m *Model) v41PlanHostPackedExpert(l int, stem string, scratch *v41ProjScratch) *v41HostPackedExpert {
	workers := m.HostExpertPackedWorkers()
	if workers <= 0 || m.expertCheckpoint == nil {
		return nil
	}
	names := m.v41ExpertStemNames(l, stem)
	for _, name := range names {
		if scratch != nil {
			if _, cached := scratch.layerExperts[name]; cached {
				return nil
			}
		}
		if _, present := m.manifest[name]; present {
			return nil
		}
		if _, _, resident := m.residentShape(name); resident {
			return nil
		}
		if !m.expertCheckpoint.Has(name) {
			return nil
		}
	}
	tier := m.expertCheckpoint
	tier.mu.Lock()
	defer tier.mu.Unlock()
	for _, name := range names {
		e, ok := tier.index[name]
		if !ok || e.quant == ExpertCheckpointQ4K || tier.overlays[e.fused] != nil {
			return nil
		}
	}
	return &v41HostPackedExpert{model: m, names: names, workers: workers}
}

// load faults the three projections in w1, w3, w2 order, as the f32 triple
// does, and returns nil blocks: the projection reads the packed tensors.
func (p *v41HostPackedExpert) load(l int) ([]float32, []float32, []float32, error) {
	m := p.model
	for i, name := range p.names {
		opened := m.v41NowNanos()
		w, err := m.expertCheckpoint.fault(name)
		if err != nil {
			return nil, nil, nil, v41StageErr(v41StageMoE, l, fmt.Errorf("%w: tensor %s: %w", ErrV41ForwardStage, name, err))
		}
		if opened != 0 {
			m.v41NoteExpertFaultDoorNanos(m.v41NowNanos() - opened)
		}
		q := w.kq
		if w.q4 != nil || q == nil || q.out <= 0 || q.in <= 0 || q.nblk*q.kind.blockWeights() != q.in {
			return nil, nil, nil, v41StageErr(v41StageMoE, l, fmt.Errorf("%w: tensor %s: packed host expert needs a k-quant tensor", ErrV41ForwardStage, name))
		}
		p.weights[i] = q
		m.v41NoteExpertTierFault(faultedRawBytes(w), 0)
	}
	p.ready = true
	return nil, nil, nil, nil
}

// v41DecodeHostTriple returns the incremental decode's host triple loader and
// projection: the historical retained f32 triple with the default projection,
// or, when the packed opt-in admits this pick, the packed loader and kernel.
func (m *Model) v41DecodeHostTriple(l int, stem string, scratch *v41ProjScratch) (v41RoutedTripleLoader, v41HostExpertProjection) {
	if packed := m.v41PlanHostPackedExpert(l, stem, scratch); packed != nil {
		return func() ([]float32, []float32, []float32, error) { return packed.load(l) }, packed
	}
	return func() ([]float32, []float32, []float32, error) { return m.v41ExpertTripleInto(l, stem, scratch, true) }, nil
}
