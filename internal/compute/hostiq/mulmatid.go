package hostiq

import (
	"errors"
	"fmt"
	"sync"
)

// l2TaskBytes is the weight bytes one pool task owns. A (expert, row-range) task
// streams its rows once and applies them to every token routed to that expert, so
// the chunk is sized to stay resident in the per-core L2 across those passes.
const l2TaskBytes = 1 << 20

// minRowsPerTask keeps tasks large enough that per-task overhead stays small.
const minRowsPerTask = 16

// MatVec computes y = m · x for one token. len(x) must be m.Cols and len(y) m.Rows.
func MatVec(p *Pool, mode Mode, m Matrix, x, y []float32) error {
	return MulMatID(p, mode, []Matrix{m}, []int32{0}, x, 1, 1, y)
}

// MulMatID is the grouped mixture-of-experts product. For token t and slot j,
// with e = ids[t*k+j], it writes
//
//	y[(t*k+j)*rows : (t*k+j+1)*rows] = mats[e] · x[t*cols : (t+1)*cols]
//
// All matrices share Rows and Cols; each may carry its own Format. x holds
// tokens*cols values and y holds tokens*k*rows values. ModeQ8K quantizes every token
// once, before the grouped pass. Work is grouped per expert and split into row
// chunks across the pool. A nil pool uses SharedCrew.
func MulMatID(p *Pool, mode Mode, mats []Matrix, ids []int32, x []float32, tokens, k int, y []float32) error {
	if mode != ModeExact && mode != ModeQ8K {
		return fmt.Errorf("hostiq: unknown mode %d", int(mode))
	}
	rows, cols, err := checkMats(mats)
	if err != nil {
		return err
	}
	if tokens < 0 || k < 0 {
		return errors.New("hostiq: negative tokens or k")
	}
	if len(x) != tokens*cols {
		return fmt.Errorf("hostiq: MulMatID x=%d want %d", len(x), tokens*cols)
	}
	if err := checkGroup(mats, ids, tokens, k, rows, y); err != nil {
		return err
	}
	if tokens == 0 || k == 0 {
		return nil
	}
	if mode == ModeQ8K {
		qb := q8Scratch.Get().(*[]Q8KBlock)
		*qb = growQ8(*qb, tokens*(cols/BlockWeights))
		if err := quantizeInto(*qb, x, tokens, cols); err != nil {
			q8Scratch.Put(qb)
			return err
		}
		grouped(p, mode, mats, ids, x, *qb, tokens, k, rows, cols, y)
		q8Scratch.Put(qb)
		return nil
	}
	grouped(p, mode, mats, ids, x, nil, tokens, k, rows, cols, y)
	return nil
}

// q8Scratch recycles the per-call activation blocks of MulMatID, so a warm call
// allocates nothing.
var q8Scratch = sync.Pool{New: func() any { return new([]Q8KBlock) }}

// growQ8 returns s resized to n blocks, reusing capacity.
func growQ8(s []Q8KBlock, n int) []Q8KBlock {
	if cap(s) < n {
		return make([]Q8KBlock, n)
	}
	return s[:n]
}

// quantizeInto quantizes tokens rows of x into q (tokens*(cols/BlockWeights) blocks).
func quantizeInto(q []Q8KBlock, x []float32, tokens, cols int) error {
	nb := cols / BlockWeights
	for t := 0; t < tokens; t++ {
		if err := QuantizeQ8K(q[t*nb:(t+1)*nb], x[t*cols:(t+1)*cols]); err != nil {
			return err
		}
	}
	return nil
}

// QuantizeTokens quantizes tokens rows of x (tokens*cols values) to q8_K blocks.
// The result holds tokens*(cols/BlockWeights) blocks; token t owns the blocks
// [t*nb, (t+1)*nb) with nb = cols/BlockWeights. cols must be a multiple of
// BlockWeights. Each token is quantized exactly once, so callers that run several
// products on the same activations (gate and up of one MoE layer) should quantize
// once and call MulMatIDQ8 for each product.
func QuantizeTokens(x []float32, tokens, cols int) ([]Q8KBlock, error) {
	return QuantizeTokensInto(nil, x, tokens, cols)
}

// QuantizeTokensInto is QuantizeTokens writing into dst. The result reuses dst's
// capacity when it has room and allocates only when it must grow, so a caller that
// keeps dst across calls (one per layer and decode step) allocates nothing once warm.
// Pass the returned slice back as dst on the next call.
func QuantizeTokensInto(dst []Q8KBlock, x []float32, tokens, cols int) ([]Q8KBlock, error) {
	if tokens < 0 || cols <= 0 || cols%BlockWeights != 0 {
		return nil, fmt.Errorf("hostiq: QuantizeTokens tokens=%d cols=%d", tokens, cols)
	}
	if len(x) != tokens*cols {
		return nil, fmt.Errorf("hostiq: QuantizeTokens x=%d want %d", len(x), tokens*cols)
	}
	q := growQ8(dst, tokens*(cols/BlockWeights))
	if err := quantizeInto(q, x, tokens, cols); err != nil {
		return nil, err
	}
	return q, nil
}

// MulMatIDQ8 is MulMatID in ModeQ8K for activations already quantized by
// QuantizeTokens. q holds tokens*(cols/BlockWeights) blocks. The output is bit for
// bit the ModeQ8K output of MulMatID on the source activations.
func MulMatIDQ8(p *Pool, mats []Matrix, ids []int32, q []Q8KBlock, tokens, k int, y []float32) error {
	rows, cols, err := checkMats(mats)
	if err != nil {
		return err
	}
	if tokens < 0 || k < 0 {
		return errors.New("hostiq: negative tokens or k")
	}
	if want := tokens * (cols / BlockWeights); len(q) != want {
		return fmt.Errorf("hostiq: MulMatIDQ8 q blocks=%d want %d", len(q), want)
	}
	if err := checkGroup(mats, ids, tokens, k, rows, y); err != nil {
		return err
	}
	if tokens == 0 || k == 0 {
		return nil
	}
	grouped(p, ModeQ8K, mats, ids, nil, q, tokens, k, rows, cols, y)
	return nil
}

// checkMats validates every matrix and returns the shared shape.
func checkMats(mats []Matrix) (rows, cols int, err error) {
	if len(mats) == 0 {
		return 0, 0, errors.New("hostiq: MulMatID needs at least one matrix")
	}
	rows, cols = mats[0].Rows, mats[0].Cols
	for i := range mats {
		if err := mats[i].Validate(); err != nil {
			return 0, 0, fmt.Errorf("hostiq: matrix %d: %w", i, err)
		}
		if mats[i].Rows != rows || mats[i].Cols != cols {
			return 0, 0, fmt.Errorf("hostiq: matrix %d shape %dx%d differs from %dx%d", i, mats[i].Rows, mats[i].Cols, rows, cols)
		}
	}
	return rows, cols, nil
}

// checkGroup validates the routing ids and the output size for a grouped product.
func checkGroup(mats []Matrix, ids []int32, tokens, k, rows int, y []float32) error {
	if len(ids) != tokens*k || len(y) != tokens*k*rows {
		return fmt.Errorf("hostiq: MulMatID sizes ids=%d y=%d want %d %d", len(ids), len(y), tokens*k, tokens*k*rows)
	}
	for _, e := range ids {
		if e < 0 || int(e) >= len(mats) {
			return fmt.Errorf("hostiq: expert id %d out of range [0,%d)", e, len(mats))
		}
	}
	return nil
}

// groupCall holds one grouped product. It is recycled through groupFree, so the
// steady state allocates nothing: the routing scratch and the task list keep their
// capacity across calls. It implements taskRunner for the pool.
type groupCall struct {
	mode  Mode
	mats  []Matrix
	x     []float32
	q     []Q8KBlock
	k     int
	nb    int
	cols  int
	rows  int
	y     []float32
	isa   int
	start []int
	order []int32
	fill  []int
	tasks []groupTask
}

// groupTask is one (expert, row-range) unit of work.
type groupTask struct{ e, lo, hi int }

var groupFree = sync.Pool{New: func() any { return new(groupCall) }}

// grouped runs the product once the arguments are validated. x is read in
// ModeExact; q is read in ModeQ8K.
func grouped(p *Pool, mode Mode, mats []Matrix, ids []int32, x []float32, q []Q8KBlock,
	tokens, k, rows, cols int, y []float32) {
	if p == nil {
		p = SharedCrew()
	}
	g := groupFree.Get().(*groupCall)
	g.mode, g.mats, g.x, g.q = mode, mats, x, q
	g.k, g.nb, g.cols, g.rows, g.y, g.isa = k, cols/BlockWeights, cols, rows, y, bestISA()

	// Counting sort of (token, slot) pairs by expert: pair index pi = t*k+j.
	g.start = growZeroInts(g.start, len(mats)+1)
	for _, e := range ids {
		g.start[e+1]++
	}
	for e := 0; e < len(mats); e++ {
		g.start[e+1] += g.start[e]
	}
	g.order = growInt32s(g.order, len(ids))
	g.fill = growInts(g.fill, len(mats))
	copy(g.fill, g.start[:len(mats)])
	for pi, e := range ids {
		g.order[g.fill[e]] = int32(pi)
		g.fill[e]++
	}

	// Chunk the rows so one chunk of the widest matrix fits in L2, but never so
	// coarse that the active experts give fewer than four tasks per worker (decode
	// has few active experts, so the L2 bound alone would leave workers idle).
	rb, active := 0, 0
	for i := range mats {
		rb = max(rb, mats[i].RowBytes())
	}
	for e := range mats {
		if g.start[e+1] > g.start[e] {
			active++
		}
	}
	chunk := max(minRowsPerTask, l2TaskBytes/max(rb, 1))
	perExpert := (4*p.n + active - 1) / max(active, 1)
	chunk = min(chunk, max(minRowsPerTask, rows/max(perExpert, 1)))
	chunk -= chunk % minRowsPerTask
	chunk = max(chunk, minRowsPerTask)

	g.tasks = g.tasks[:0]
	for e := range mats {
		if g.start[e+1] == g.start[e] {
			continue
		}
		for lo := 0; lo < rows; lo += chunk {
			g.tasks = append(g.tasks, groupTask{e, lo, min(lo+chunk, rows)})
		}
	}

	p.runTasks(len(g.tasks), g)

	// Drop references to the caller's buffers before the call is recycled.
	g.mats, g.x, g.q, g.y = nil, nil, nil, nil
	groupFree.Put(g)
}

// runTask computes one (expert, row-range) task for every token routed to the expert.
func (g *groupCall) runTask(ti int) {
	tk := g.tasks[ti]
	m := &g.mats[tk.e]
	for _, pi := range g.order[g.start[tk.e]:g.start[tk.e+1]] {
		t := int(pi) / g.k
		out := g.y[int(pi)*g.rows+tk.lo : int(pi)*g.rows+tk.hi]
		if g.mode == ModeQ8K {
			runQ8KISA(m, g.q[t*g.nb:(t+1)*g.nb], tk.lo, tk.hi, out, isaFor(m.Format, g.isa))
		} else {
			runExact(m, g.x[t*g.cols:(t+1)*g.cols], tk.lo, tk.hi, out, g.isa >= isaAVX2)
		}
	}
}

// growInts returns s resized to n, reusing capacity.
func growInts(s []int, n int) []int {
	if cap(s) < n {
		return make([]int, n)
	}
	return s[:n]
}

// growZeroInts returns s resized to n and cleared.
func growZeroInts(s []int, n int) []int {
	s = growInts(s, n)
	clear(s)
	return s
}

// growInt32s returns s resized to n, reusing capacity.
func growInt32s(s []int32, n int) []int32 {
	if cap(s) < n {
		return make([]int32, n)
	}
	return s[:n]
}
