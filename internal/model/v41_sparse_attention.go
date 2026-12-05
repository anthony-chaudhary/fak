package model

import (
	"errors"
	"fmt"
	"math"
	"sync"
)

var ErrV41SparseSinkNonFinite = errors.New("model: DeepSeek V4.1 sparse sink produced a non-finite value")

type v41SparseSinkStage string

const (
	v41SinkStageScore   v41SparseSinkStage = "score accumulate"
	v41SinkStageSoftmax v41SparseSinkStage = "softmax denominator"
	v41SinkStageValue   v41SparseSinkStage = "weighted value accumulate"
	v41SinkStageInverse v41SparseSinkStage = "inverse rotation"
)

type V41SparseAttentionSinkOptions struct {
	B          int
	M          int
	Heads      int
	HeadDim    int
	TopK       int
	N          int
	Softmax    float32
	TopKLength []int32
	Inverse    func(ropeDim int, o []float32) error
	RopeDim    int
}

func V41SparseAttentionSink(q, kv []float32, sink []float32, idx []int32, opt V41SparseAttentionSinkOptions) ([]float32, error) {
	if opt.B <= 0 || opt.M <= 0 || opt.Heads <= 0 || opt.HeadDim <= 0 || opt.TopK < 0 || opt.N < 0 {
		return nil, fmt.Errorf("model: invalid V4.1 sparse sink geometry b=%d m=%d heads=%d dim=%d topk=%d n=%d", opt.B, opt.M, opt.Heads, opt.HeadDim, opt.TopK, opt.N)
	}
	if !finite32(opt.Softmax) || opt.Softmax == 0 {
		return nil, fmt.Errorf("model: V4.1 sparse sink softmax scale must be finite and non-zero, got %g", opt.Softmax)
	}
	if opt.Inverse != nil && (opt.RopeDim <= 0 || opt.RopeDim > opt.HeadDim || opt.RopeDim%2 != 0) {
		return nil, fmt.Errorf("model: V4.1 sparse sink inverse rotation needs an even rope dim in (0,%d], got %d", opt.HeadDim, opt.RopeDim)
	}
	if len(q) != opt.B*opt.M*opt.Heads*opt.HeadDim {
		return nil, fmt.Errorf("model: V4.1 sparse sink query length %d, want %d", len(q), opt.B*opt.M*opt.Heads*opt.HeadDim)
	}
	if len(kv) != opt.B*opt.N*opt.HeadDim {
		return nil, fmt.Errorf("model: V4.1 sparse sink kv length %d, want %d", len(kv), opt.B*opt.N*opt.HeadDim)
	}
	if len(idx) != opt.B*opt.M*opt.TopK {
		return nil, fmt.Errorf("model: V4.1 sparse sink index length %d, want %d", len(idx), opt.B*opt.M*opt.TopK)
	}
	if sink != nil && len(sink) != opt.Heads {
		return nil, fmt.Errorf("model: V4.1 sparse sink length %d, want %d", len(sink), opt.Heads)
	}
	if opt.TopKLength != nil && len(opt.TopKLength) != opt.B*opt.M {
		return nil, fmt.Errorf("model: V4.1 sparse sink topk length %d, want %d", len(opt.TopKLength), opt.B*opt.M)
	}
	if opt.TopKLength != nil {
		for i, v := range opt.TopKLength {
			if v < 0 || int(v) > opt.TopK {
				return nil, fmt.Errorf("model: V4.1 sparse sink topk length %d out of range at %d", v, i)
			}
		}
	}
	for i, v := range q {
		if !finite32(v) {
			return nil, fmt.Errorf("model: V4.1 sparse sink non-finite query element %d", i)
		}
	}
	for i, v := range kv {
		if !finite32(v) {
			return nil, fmt.Errorf("model: V4.1 sparse sink non-finite kv element %d", i)
		}
	}
	if sink != nil {
		for i, v := range sink {
			if !finite32(v) {
				return nil, fmt.Errorf("model: V4.1 sparse sink non-finite sink value %d", i)
			}
		}
	}
	for i, v := range idx {
		if v < -1 || int(v) >= opt.N {
			return nil, fmt.Errorf("model: V4.1 sparse sink row index %d out of range at %d", v, i)
		}
	}

	return v41SparseAttentionSinkChecked(q, sink, idx, opt, v41SparseSinkRows{flat: kv})
}

type v41SparseSinkRows struct {
	flat               []float32
	window, compressed [][]float32
}

func (r v41SparseSinkRows) row(batch, index, count, width int) []float32 {
	if r.flat != nil {
		lo := (batch*count + index) * width
		return r.flat[lo : lo+width : lo+width]
	}
	if index < len(r.window) {
		return r.window[index]
	}
	return r.compressed[index-len(r.window)]
}

func v41SparseSinkContractHead(o, q, sink []float32, idx []int32, opt V41SparseAttentionSinkOptions, rows v41SparseSinkRows, b, m, h, validCount int, terms []float32) error {
	negInf := float32(math.Inf(-1))
	qBase := ((b*opt.M+m)*opt.Heads + h) * opt.HeadDim
	idxBase := (b*opt.M + m) * opt.TopK
	// Stage 1: max over valid scaled scores, seeded with the sink.
	maxScore := negInf
	if sink != nil {
		maxScore = sink[h]
	}
	qv := q[qBase : qBase+opt.HeadDim]
	for i := 0; i < validCount; i++ {
		row := int(idx[idxBase+i])
		if row < 0 {
			continue
		}
		values := rows.row(b, row, opt.N, opt.HeadDim)
		vals := values[:len(qv)]
		var dot float32
		for d := range qv {
			dot += float32(qv[d] * vals[d])
		}
		dot *= opt.Softmax
		if !finite32(dot) {
			return sparseSinkNonFinite(v41SinkStageScore, b, m, h, row, -1, dot)
		}
		terms[i] = dot
		if dot > maxScore {
			maxScore = dot
		}
	}
	if maxScore == negInf {
		return nil
	}
	// Stage 2: softmax denominator with the sink included.
	var sum float32
	if sink != nil {
		sum = exp32(sink[h] - maxScore)
	}
	for i := 0; i < validCount; i++ {
		row := int(idx[idxBase+i])
		if row < 0 {
			continue
		}
		term := exp32(terms[i] - maxScore)
		if !finite32(term) {
			return sparseSinkNonFinite(v41SinkStageSoftmax, b, m, h, row, -1, term)
		}
		terms[i] = term
		sum += term
	}
	if !finite32(sum) {
		return sparseSinkNonFinite(v41SinkStageSoftmax, b, m, h, -1, -1, sum)
	}
	if sum == 0 {
		return nil
	}
	oBase := qBase
	out := o[oBase : oBase+opt.HeadDim]
	saved := terms[len(terms)-opt.HeadDim:]
	copy(saved, out)
	fast := true
	for i := 0; i < validCount; i++ {
		row := int(idx[idxBase+i])
		if row < 0 {
			continue
		}
		weight := terms[i] / sum
		if !finite32(weight) {
			fast = false
			break
		}
		vals := rows.row(b, row, opt.N, opt.HeadDim)[:len(out)]
		for d := range out {
			out[d] += float32(weight * vals[d])
		}
	}
	if fast {
		for _, v := range out {
			if !finite32(v) {
				fast = false
				break
			}
		}
	}
	if fast {
		return nil
	}
	return v41SinkValueStageChecked(o, rows, idx, opt, terms, sum, saved, b, m, h, validCount, idxBase, oBase)
}

func v41SinkValueStageChecked(o []float32, rows v41SparseSinkRows, idx []int32, opt V41SparseAttentionSinkOptions, terms []float32, sum float32, saved []float32, b, m, h, validCount, idxBase, oBase int) error {
	copy(o[oBase:oBase+opt.HeadDim], saved)
	for i := 0; i < validCount; i++ {
		row := int(idx[idxBase+i])
		if row < 0 {
			continue
		}
		values := rows.row(b, row, opt.N, opt.HeadDim)
		weight := terms[i] / sum
		if !finite32(weight) {
			return sparseSinkNonFinite(v41SinkStageValue, b, m, h, row, -1, weight)
		}
		for d := 0; d < opt.HeadDim; d++ {
			o[oBase+d] += float32(weight * values[d])
			if !finite32(o[oBase+d]) {
				return sparseSinkNonFinite(v41SinkStageValue, b, m, h, row, d, o[oBase+d])
			}
		}
	}
	return nil
}

func v41SparseAttentionSinkChecked(q, sink []float32, idx []int32, opt V41SparseAttentionSinkOptions, rows v41SparseSinkRows) ([]float32, error) {
	work := opt.HeadDim
	maxInt := int(^uint(0) >> 1)
	for _, factor := range []int{opt.TopK, opt.Heads} {
		if factor > 0 && work > maxInt/factor {
			work = maxInt
		} else {
			work *= factor
		}
	}
	workers := currentWorkerCount()
	if workers <= 1 || work < parThreshold {
		return v41SparseAttentionSinkSerial(q, sink, idx, opt, rows)
	}
	return v41SparseAttentionSinkPooled(q, sink, idx, opt, rows, work, workers)
}

const v41SparseSinkStackScratch = 512

func v41SparseAttentionSinkSerial(q, sink []float32, idx []int32, opt V41SparseAttentionSinkOptions, rows v41SparseSinkRows) ([]float32, error) {
	o := make([]float32, opt.B*opt.M*opt.Heads*opt.HeadDim)
	for b := 0; b < opt.B; b++ {
		for m := 0; m < opt.M; m++ {
			validCount := opt.TopK
			if opt.TopKLength != nil {
				validCount = int(opt.TopKLength[b*opt.M+m])
			}
			// One score/exp scratch per position, reused across its heads.
			var stack [v41SparseSinkStackScratch]float32
			var terms []float32
			if need := min(opt.TopK, len(idx)) + opt.HeadDim; need <= len(stack) {
				terms = stack[:need]
			} else {
				terms = make([]float32, need)
			}
			for h := 0; h < opt.Heads; h++ {
				if err := v41SparseSinkContractHead(o, q, sink, idx, opt, rows, b, m, h, validCount, terms); err != nil {
					return nil, err
				}
			}
		}
	}
	if err := v41SparseAttentionSinkInverse(o, opt); err != nil {
		return nil, err
	}
	return o, nil
}

func v41SparseAttentionSinkPooled(q, sink []float32, idx []int32, opt V41SparseAttentionSinkOptions, rows v41SparseSinkRows, work, workers int) ([]float32, error) {
	o := make([]float32, opt.B*opt.M*opt.Heads*opt.HeadDim)
	for b := 0; b < opt.B; b++ {
		for m := 0; m < opt.M; m++ {
			validCount := opt.TopK
			if opt.TopKLength != nil {
				validCount = int(opt.TopKLength[b*opt.M+m])
			}
			var firstErr error
			firstHead := opt.Heads
			var errorMu sync.Mutex
			parForRangeWorkers(opt.Heads, work, workers, func(lo, hi int) {
				// One score/exp scratch per active chunk, reused across its heads.
				terms := make([]float32, min(opt.TopK, len(idx))+opt.HeadDim)
				for h := lo; h < hi; h++ {
					if err := v41SparseSinkContractHead(o, q, sink, idx, opt, rows, b, m, h, validCount, terms); err != nil {
						errorMu.Lock()
						if h < firstHead {
							firstHead, firstErr = h, err
						}
						errorMu.Unlock()
						// Later heads in this chunk cannot precede its first failure.
						break
					}
				}
			})
			// All writers drain before error selection or any inverse callback.
			if firstErr != nil {
				return nil, firstErr
			}
		}
	}
	if err := v41SparseAttentionSinkInverse(o, opt); err != nil {
		return nil, err
	}
	return o, nil
}

func v41SparseAttentionSinkInverse(o []float32, opt V41SparseAttentionSinkOptions) error {
	if opt.Inverse == nil {
		return nil
	}
	for b := 0; b < opt.B; b++ {
		for m := 0; m < opt.M; m++ {
			for h := 0; h < opt.Heads; h++ {
				headBase := ((b*opt.M+m)*opt.Heads + h) * opt.HeadDim
				tail := o[headBase+opt.HeadDim-opt.RopeDim : headBase+opt.HeadDim]
				if err := opt.Inverse(opt.RopeDim, tail); err != nil {
					return err
				}
			}
		}
	}
	for i, value := range o {
		if !finite32(value) {
			head := i / opt.HeadDim
			return sparseSinkNonFinite(v41SinkStageInverse, head/(opt.M*opt.Heads), head/opt.Heads%opt.M, head%opt.Heads, -1, i%opt.HeadDim, value)
		}
	}
	return nil
}

func sparseSinkNonFinite(stage v41SparseSinkStage, b, m, h, row, d int, value float32) error {
	where := fmt.Sprintf("sparse sink %s produced a non-finite value b=%d m=%d h=%d", stage, b, m, h)
	if row >= 0 {
		where += fmt.Sprintf(" kvRow=%d", row)
	}
	if d >= 0 {
		where += fmt.Sprintf(" element=%d", d)
	}
	return fmt.Errorf("%w: %s value=%v", ErrV41SparseSinkNonFinite, where, value)
}

func V41GroupedOutputProjection(o, woA, woB []float32, b, m, heads, headDim, groups, oLoRARank, dim int) ([]float32, error) {
	if b <= 0 || m <= 0 || heads <= 0 || headDim <= 0 || groups <= 0 || oLoRARank <= 0 || dim <= 0 {
		return nil, fmt.Errorf("model: invalid V4.1 grouped output geometry b=%d m=%d heads=%d dim=%d groups=%d rank=%d out=%d", b, m, heads, headDim, groups, oLoRARank, dim)
	}
	if heads%groups != 0 {
		return nil, fmt.Errorf("model: V4.1 grouped output heads %d not divisible by groups %d", heads, groups)
	}
	headsPerGroup := heads / groups
	aRow := headsPerGroup * headDim
	if len(o) != b*m*heads*headDim {
		return nil, fmt.Errorf("model: V4.1 grouped output value length %d, want %d", len(o), b*m*heads*headDim)
	}
	if len(woA) != groups*oLoRARank*aRow {
		return nil, fmt.Errorf("model: V4.1 grouped output wo_a length %d, want %d", len(woA), groups*oLoRARank*aRow)
	}
	if len(woB) != dim*groups*oLoRARank {
		return nil, fmt.Errorf("model: V4.1 grouped output wo_b length %d, want %d", len(woB), dim*groups*oLoRARank)
	}
	for i, v := range o {
		if !finite32(v) {
			return nil, fmt.Errorf("model: V4.1 grouped output non-finite value element %d", i)
		}
	}
	for i, v := range woA {
		if !finite32(v) {
			return nil, fmt.Errorf("model: V4.1 grouped output non-finite wo_a element %d", i)
		}
	}
	for i, v := range woB {
		if !finite32(v) {
			return nil, fmt.Errorf("model: V4.1 grouped output non-finite wo_b element %d", i)
		}
	}

	joined := make([]float32, groups*oLoRARank)
	out := make([]float32, b*m*dim)
	for pos := 0; pos < b*m; pos++ {
		oBase := pos * heads * headDim
		for g := 0; g < groups; g++ {
			groupBase := oBase + g*aRow
			for r := 0; r < oLoRARank; r++ {
				aBase := (g*oLoRARank + r) * aRow
				var acc float32
				for k := 0; k < aRow; k++ {
					acc += float32(o[groupBase+k] * woA[aBase+k])
				}
				joined[g*oLoRARank+r] = acc
			}
		}
		for d := 0; d < dim; d++ {
			bBase := d * groups * oLoRARank
			var acc float32
			for k := 0; k < groups*oLoRARank; k++ {
				acc += float32(woB[bBase+k] * joined[k])
			}
			out[pos*dim+d] = acc
		}
	}
	return out, nil
}

func exp32(x float32) float32 { return float32(math.Exp(float64(x))) }
