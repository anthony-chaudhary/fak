package hostiq

import (
	"errors"
	"fmt"
)

// rowsPerTask is the output-row chunk one pool task owns. Each (expert, chunk) task
// reads its rows once and applies them to every token routed to that expert.
const rowsPerTask = 16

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
	var q []Q8KBlock
	if mode == ModeQ8K {
		if q, err = QuantizeTokens(x, tokens, cols); err != nil {
			return err
		}
	}
	grouped(p, mode, mats, ids, x, q, tokens, k, rows, cols, y)
	return nil
}

// QuantizeTokens quantizes tokens rows of x (tokens*cols values) to q8_K blocks.
// The result holds tokens*(cols/BlockWeights) blocks; token t owns the blocks
// [t*nb, (t+1)*nb) with nb = cols/BlockWeights. cols must be a multiple of
// BlockWeights. Each token is quantized exactly once, so callers that run several
// products on the same activations (gate and up of one MoE layer) should quantize
// once and call MulMatIDQ8 for each product.
func QuantizeTokens(x []float32, tokens, cols int) ([]Q8KBlock, error) {
	if tokens < 0 || cols <= 0 || cols%BlockWeights != 0 {
		return nil, fmt.Errorf("hostiq: QuantizeTokens tokens=%d cols=%d", tokens, cols)
	}
	if len(x) != tokens*cols {
		return nil, fmt.Errorf("hostiq: QuantizeTokens x=%d want %d", len(x), tokens*cols)
	}
	nb := cols / BlockWeights
	q := make([]Q8KBlock, tokens*nb)
	for t := 0; t < tokens; t++ {
		if err := QuantizeQ8K(q[t*nb:(t+1)*nb], x[t*cols:(t+1)*cols]); err != nil {
			return nil, err
		}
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

// grouped runs the product once the arguments are validated. x is read in
// ModeExact; q is read in ModeQ8K.
func grouped(p *Pool, mode Mode, mats []Matrix, ids []int32, x []float32, q []Q8KBlock,
	tokens, k, rows, cols int, y []float32) {
	if p == nil {
		p = SharedCrew()
	}
	nb := cols / BlockWeights

	// Counting sort of (token, slot) pairs by expert: pair index pi = t*k+j.
	start := make([]int, len(mats)+1)
	for _, e := range ids {
		start[e+1]++
	}
	for e := 0; e < len(mats); e++ {
		start[e+1] += start[e]
	}
	order := make([]int32, len(ids))
	fill := append([]int(nil), start[:len(mats)]...)
	for pi, e := range ids {
		order[fill[e]] = int32(pi)
		fill[e]++
	}

	type task struct{ e, lo, hi int }
	var tasks []task
	for e := range mats {
		if start[e+1] == start[e] {
			continue
		}
		for lo := 0; lo < rows; lo += rowsPerTask {
			tasks = append(tasks, task{e, lo, min(lo+rowsPerTask, rows)})
		}
	}

	avx := haveAVX2
	p.run(len(tasks), func(ti int) {
		tk := tasks[ti]
		m := &mats[tk.e]
		for _, pi := range order[start[tk.e]:start[tk.e+1]] {
			t := int(pi) / k
			out := y[int(pi)*rows+tk.lo : int(pi)*rows+tk.hi]
			if mode == ModeQ8K {
				runQ8K(m, q[t*nb:(t+1)*nb], tk.lo, tk.hi, out, avx)
			} else {
				runExact(m, x[t*cols:(t+1)*cols], tk.lo, tk.hi, out, avx)
			}
		}
	})
}
