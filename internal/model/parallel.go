package model

import (
	"context"
	"fmt"
	"os"
	"runtime"
	"runtime/pprof"
	"sync"
	"sync/atomic"

	"github.com/anthony-chaudhary/fak/internal/mathx"
)

var numWorkers, workerBudgetSource = resolveBudgetWorkers(
	os.Getenv("FAK_WORKERS"), os.Getenv("FAK_BUDGET"), runtime.GOMAXPROCS(0),
	func(note string) { fmt.Fprintln(os.Stderr, "[fak] "+note) },
)

func NumWorkers() int { return currentWorkerCount() }

func WorkerBudget() string {
	_, source := currentWorkerBudget()
	return source
}

const parThreshold = 1 << 16

var parSpinBudget = envInt64Default("FAK_PAR_SPIN", 1<<20)

var parProbeProcs = func() int { return runtime.GOMAXPROCS(0) }

func envInt64Default(name string, def int64) int64 {
	if s := os.Getenv(name); s != "" {
		var n int64
		if _, err := fmt.Sscanf(s, "%d", &n); err == nil && n >= 0 {
			return n
		}
	}
	return def
}

type parSlot struct {
	seq      atomic.Uint64 // dispatch generation; release-signals the worker to join the steal loop
	wake     chan struct{}
	sleeping atomic.Bool
	_        [40]byte // pad to a cache line, avoid false sharing between slots
}

type parPoolGeneration struct {
	width int
	slots []parSlot
	stop  chan struct{}
	done  sync.WaitGroup
}

var parWorkerLabelContext = pprof.WithLabels(
	context.Background(),
	pprof.Labels("fak.component", "model.parallel"),
)

var (
	parDispatchMu sync.Mutex
	parPool       *parPoolGeneration

	parBody      func(lo, hi int)
	parN         int
	parChunkSize int
	parNumChunks int64
	parNextChunk atomic.Int64
	parActive    atomic.Int64
)

const parChunkGranularity = 4

func ensureParPool(width int) {
	if width < 1 {
		width = 1
	}
	if parPool != nil && parPool.width == width {
		return
	}
	if parPool != nil {
		close(parPool.stop)
		for i := range parPool.slots {
			select {
			case parPool.slots[i].wake <- struct{}{}:
			default:
			}
		}
		parPool.done.Wait()
	}
	g := &parPoolGeneration{width: width, stop: make(chan struct{})}
	if width > 1 {
		g.slots = make([]parSlot, width-1)
		for i := range g.slots {
			g.slots[i].wake = make(chan struct{}, 1)
		}
		for i := range g.slots {
			g.done.Add(1)
			go parWorkerLoop(g, i)
		}
	}
	parPool = g
}

func parGrab() {
	for {
		c := parNextChunk.Add(1) - 1
		if c >= parNumChunks {
			return
		}
		lo := int(c) * parChunkSize
		hi := lo + parChunkSize
		if hi > parN {
			hi = parN
		}
		parBody(lo, hi)
	}
}

func parWorkerLoop(g *parPoolGeneration, w int) {
	defer g.done.Done()
	pprof.SetGoroutineLabels(parWorkerLabelContext)

	sl := &g.slots[w]
	var last uint64
	var spun int64
	oversubscribed := g.width > parProbeProcs()
	for {
		select {
		case <-g.stop:
			return
		default:
		}
		s := sl.seq.Load()
		if s != last {
			last = s
			parGrab()
			parActive.Add(-1)
			spun = 0
			continue
		}
		if spun < parSpinBudget && !parParkIdleOnDevice.Load() {
			if oversubscribed && spun&63 == 63 {
				runtime.Gosched()
			}
			spun++
			continue
		}
		// Idle past the spin budget: park until woken (or until work raced in).
		sl.sleeping.Store(true)
		if sl.seq.Load() == last {
			select {
			case <-sl.wake:
			case <-g.stop:
				return
			}
		}
		sl.sleeping.Store(false)
		spun = 0
		oversubscribed = g.width > parProbeProcs()
	}
}

func fdot(r, x []float32) float32 { return mathx.FDot(r, x) }

func fdotStrided(r, x []float32, offset, stride int) float32 {
	var s0, s1, s2, s3, s4, s5, s6, s7 float32
	n := len(x)
	i := 0
	for ; i+8 <= n; i += 8 {
		j := offset + i*stride
		s0 += r[j] * x[i]
		s1 += r[j+stride] * x[i+1]
		s2 += r[j+2*stride] * x[i+2]
		s3 += r[j+3*stride] * x[i+3]
		s4 += r[j+4*stride] * x[i+4]
		s5 += r[j+5*stride] * x[i+5]
		s6 += r[j+6*stride] * x[i+6]
		s7 += r[j+7*stride] * x[i+7]
	}
	s := ((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7))
	for ; i < n; i++ {
		s += r[offset+i*stride] * x[i]
	}
	return s
}

func fdot3(r0, r1, r2, x []float32) (float32, float32, float32) {
	return fdot3scalar(r0, r1, r2, x)
}

func fdot3SIMD(r0, r1, r2, x []float32) (float32, float32, float32) {
	if a, b, c, ok := fdot3Fast(r0, r1, r2, x); ok {
		return a, b, c
	}
	return fdot3scalar(r0, r1, r2, x)
}

func fdot3scalar(r0, r1, r2, x []float32) (float32, float32, float32) {
	var a0, a1, a2, a3, a4, a5, a6, a7 float32
	var b0, b1, b2, b3, b4, b5, b6, b7 float32
	var c0, c1, c2, c3, c4, c5, c6, c7 float32
	n := len(x)
	i := 0
	for ; i+8 <= n; i += 8 {
		x0, x1, x2, x3 := x[i], x[i+1], x[i+2], x[i+3]
		x4, x5, x6, x7 := x[i+4], x[i+5], x[i+6], x[i+7]
		a0 += r0[i] * x0
		a1 += r0[i+1] * x1
		a2 += r0[i+2] * x2
		a3 += r0[i+3] * x3
		a4 += r0[i+4] * x4
		a5 += r0[i+5] * x5
		a6 += r0[i+6] * x6
		a7 += r0[i+7] * x7
		b0 += r1[i] * x0
		b1 += r1[i+1] * x1
		b2 += r1[i+2] * x2
		b3 += r1[i+3] * x3
		b4 += r1[i+4] * x4
		b5 += r1[i+5] * x5
		b6 += r1[i+6] * x6
		b7 += r1[i+7] * x7
		c0 += r2[i] * x0
		c1 += r2[i+1] * x1
		c2 += r2[i+2] * x2
		c3 += r2[i+3] * x3
		c4 += r2[i+4] * x4
		c5 += r2[i+5] * x5
		c6 += r2[i+6] * x6
		c7 += r2[i+7] * x7
	}
	a := ((a0 + a1) + (a2 + a3)) + ((a4 + a5) + (a6 + a7))
	b := ((b0 + b1) + (b2 + b3)) + ((b4 + b5) + (b6 + b7))
	c := ((c0 + c1) + (c2 + c3)) + ((c4 + c5) + (c6 + c7))
	for ; i < n; i++ {
		v := x[i]
		a += r0[i] * v
		b += r1[i] * v
		c += r2[i] * v
	}
	return a, b, c
}

func parFor(n, workers int, body func(lo, hi int)) {
	if n <= 1 {
		body(0, n)
		return
	}
	if workers < 1 {
		workers = 1
	}
	if workers > n {
		workers = n
	}
	parDispatchMu.Lock()
	poolWidth := currentWorkerCount()
	if poolWidth < workers {
		poolWidth = workers
	}
	ensureParPool(poolWidth)
	if workers <= 1 {
		parDispatchMu.Unlock()
		body(0, n)
		return
	}
	chunkSize := (n + workers*parChunkGranularity - 1) / (workers * parChunkGranularity)
	if chunkSize < 1 {
		chunkSize = 1
	}
	numChunks := int64((n + chunkSize - 1) / chunkSize)
	nDisp := workers - 1
	if nDisp > len(parPool.slots) {
		nDisp = len(parPool.slots)
	}
	parBody = body
	parN = n
	parChunkSize = chunkSize
	parNumChunks = numChunks
	parNextChunk.Store(0)
	parActive.Store(int64(nDisp))
	for w := 0; w < nDisp; w++ {
		sl := &parPool.slots[w]
		sl.seq.Add(1) // release: publishes parBody/parN/parChunkSize/parNumChunks
		if sl.sleeping.Load() {
			select {
			case sl.wake <- struct{}{}:
			default:
			}
		}
	}
	// The caller is the numWorkers'th worker: join the steal loop, then wait for the rest to drain.
	parGrab()
	for spins := 0; parActive.Load() != 0; spins++ {
		if spins >= 64 {
			runtime.Gosched()
			spins = 0
		}
	}
	parBody = nil
	parDispatchMu.Unlock()
}

const parElemThreshold = 1 << 19

func parForWork(n, workers, elemsPerItem int, body func(lo, hi int)) {
	if n*elemsPerItem < parElemThreshold {
		body(0, n)
		return
	}
	parFor(n, workers, body)
}

func parForRange(n, work int, body func(lo, hi int)) {
	parForRangeWorkers(n, work, currentWorkerCount(), body)
}

func parForRangeWorkers(n, work, workers int, body func(lo, hi int)) {
	if workers <= 1 || work < parThreshold {
		body(0, n)
		return
	}
	parFor(n, workers, body)
}

func parMatRows(w, x []float32, out, in int) []float32 {
	y := make([]float32, out)
	row := func(lo, hi int) {
		for o := lo; o < hi; o++ {
			y[o] = mathx.FDot(w[o*in:o*in+in], x)
		}
	}
	if out*in < parThreshold {
		row(0, out)
		return y
	}
	parFor(out, currentWorkerCount(), row)
	return y
}

func matMulBatch(w, X []float32, out, in, P int) []float32 {
	Y := make([]float32, P*out)
	body := func(lo, hi int) {
		for o := lo; o < hi; o++ {
			r := w[o*in : o*in+in]
			for t := 0; t < P; t++ {
				Y[t*out+o] = mathx.FDot(r, X[t*in:t*in+in])
			}
		}
	}
	if out*in*P < parThreshold {
		body(0, out)
		return Y
	}
	parFor(out, currentWorkerCount(), body)
	return Y
}
