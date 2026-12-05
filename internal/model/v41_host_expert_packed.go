package model

import (
	"fmt"
	"sync"
	"sync/atomic"
)

type hostExpertPackedConfig struct {
	workers int
}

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

const hostPackedRowsPerTask = 16

const hostPackedMinWork = 1 << 16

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

func (p *v41HostPackedExpert) downShape(w2 []float32, out, in int) bool {
	q := p.weights[2]
	return p.ready && len(w2) == 0 && q != nil && q.out == out && q.in == in
}

func (p *v41HostPackedExpert) combinedHostStage() bool { return p.ready }

type v41HostExpertDownShape interface {
	downShape(w2 []float32, out, in int) bool
}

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

func (m *Model) v41DecodeHostTriple(l int, stem string, scratch *v41ProjScratch) (v41RoutedTripleLoader, v41HostExpertProjection) {
	if packed := m.v41PlanHostPackedExpert(l, stem, scratch); packed != nil {
		return func() ([]float32, []float32, []float32, error) { return packed.load(l) }, packed
	}
	return func() ([]float32, []float32, []float32, error) { return m.v41ExpertTripleInto(l, stem, scratch, true) }, nil
}
