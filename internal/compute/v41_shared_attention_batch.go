package compute

import (
	"fmt"
	"math"
	"slices"
)

// V41SharedAttentionBatchBackend contracts every position of one prefill layer
// in a single call (ds41-g4-device-sparse-attn-prefill-batch-20261201). It is the
// V41SharedAttentionBackend contract applied per position: position p reads
// q[p] (row-major [positions, heads, headDim]), contracts the counts[p] rows
// bank[rows[p*maxRows+r]] for r < counts[p] in slot order (each bank row is K
// and V for every head; duplicates are distinct slots), and writes out[p]. The
// per-position arithmetic, masks and fault attribution equal one
// V41SharedAttention call on the gathered rows, so the batch is bit-identical to
// the per-position path. A zero count yields an all-zero position.
//
// q, bank and sink are live unquantized row-major F32 tensors owned by this
// backend; sink is [heads] when hasSink, else a [1] zero dummy. rows entries
// below counts[p] must lie in [0, bankRows); trailing entries are ignored.
// A failure returns no usable output and must never trigger a host retry; an
// arithmetic failure is a *V41SharedAttentionBatchError naming the first
// failing position, wrapping that position's *V41SharedAttentionArithmeticError.
type V41SharedAttentionBatchBackend interface {
	V41SharedAttentionBackend
	SupportsV41SharedAttentionBatch() bool
	V41SharedAttentionBatch(q, bank, sink Tensor, rows, counts []int32, positions, maxRows, heads, headDim int, scale float32, mode V41SharedAttentionMode, hasSink bool) (Tensor, error)
}

// V41SharedAttentionBatchError attributes a batched failure to its position.
type V41SharedAttentionBatchError struct {
	Position int
	Err      error
}

func (e *V41SharedAttentionBatchError) Error() string {
	return fmt.Sprintf("compute: V4.1 shared attention batch position %d: %v", e.Position, e.Err)
}

func (e *V41SharedAttentionBatchError) Unwrap() error { return e.Err }

// validateV41SharedAttentionBatch checks batch metadata, selections and byte
// limits before native narrowing. It returns the bank row count.
func validateV41SharedAttentionBatch(q, bank, sink Tensor, rows, counts []int32, positions, maxRows, heads, headDim int, scale float32, mode V41SharedAttentionMode, hasSink bool) (int, error) {
	const maxABIInt = uint64(1<<31 - 1)
	bad := func(format string, args ...any) (int, error) {
		return 0, fmt.Errorf("compute: V4.1 shared attention batch "+format, args...)
	}
	if positions <= 0 || maxRows < 0 || heads <= 0 || headDim <= 0 ||
		uint64(positions) > maxABIInt || uint64(maxRows) > maxABIInt || uint64(heads) > maxABIInt || uint64(headDim) > maxABIInt {
		return bad("invalid geometry positions=%d maxRows=%d heads=%d headDim=%d", positions, maxRows, heads, headDim)
	}
	if mode != V41SharedAttentionPlain && mode != V41SharedAttentionCompressed {
		return bad("invalid mode %d", mode)
	}
	if scale == 0 || math.IsNaN(float64(scale)) || math.IsInf(float64(scale), 0) {
		return bad("requires finite nonzero scale")
	}
	if len(bank.Shape) != 2 || bank.Shape[1] != headDim || bank.Shape[0] < 0 {
		return bad("bank shape %v, want [rows,%d]", bank.Shape, headDim)
	}
	bankRows := bank.Shape[0]
	qElements := uint64(positions) * uint64(heads) * uint64(headDim)
	if qElements > maxABIInt || uint64(bankRows)*uint64(headDim) > maxABIInt ||
		uint64(positions)*uint64(maxRows) > maxABIInt || uint64(positions)*uint64(heads)*16 > maxABIInt {
		return bad("geometry exceeds native index range")
	}
	sinkElements := 1
	if hasSink {
		sinkElements = heads
	}
	for _, operand := range []struct {
		name string
		t    Tensor
		want []int
	}{
		{"q", q, []int{positions, heads, headDim}},
		{"bank", bank, []int{bankRows, headDim}},
		{"sink", sink, []int{sinkElements}},
	} {
		if operand.t.Dtype != F32 || operand.t.Layout != RowMajor || operand.t.Quant != nil || !slices.Equal(operand.t.Shape, operand.want) {
			return bad("%s must be unquantized row-major F32 with shape %v", operand.name, operand.want)
		}
	}
	if len(counts) != positions || len(rows) != positions*maxRows {
		return bad("selection lengths rows=%d counts=%d, want %d and %d", len(rows), len(counts), positions*maxRows, positions)
	}
	for p, c := range counts {
		if c < 0 || int(c) > maxRows {
			return bad("count %d at position %d outside [0,%d]", c, p, maxRows)
		}
		for _, row := range rows[p*maxRows : p*maxRows+int(c)] {
			if row < 0 || int(row) >= bankRows {
				return bad("bank row %d at position %d outside [0,%d)", row, p, bankRows)
			}
		}
	}
	return bankRows, nil
}

// decodeV41SharedAttentionBatchStatus validates every position's records and
// returns the first failing position's arithmetic fault in position order.
func decodeV41SharedAttentionBatchStatus(words []uint32, counts []int32, heads, headDim int) error {
	per := heads * v41SharedAttentionStatusWords
	if heads <= 0 || len(words) != len(counts)*per {
		return &V41SharedAttentionProtocolError{Head: -1, Message: "invalid batch status word count"}
	}
	for p, c := range counts {
		w := words[p*per : (p+1)*per]
		if c == 0 {
			for _, word := range w {
				if word != 0 {
					return &V41SharedAttentionBatchError{Position: p, Err: &V41SharedAttentionProtocolError{Head: -1, Message: "empty selection reported a fault"}}
				}
			}
			continue
		}
		if err := decodeV41SharedAttentionStatus(w, heads, int(c), headDim); err != nil {
			return &V41SharedAttentionBatchError{Position: p, Err: err}
		}
	}
	return nil
}

// V41SparseSinkExactBatchReference is the Go mirror of the batched kernel: the
// single-position mirror over each position's gathered rows. Test oracle only.
func V41SparseSinkExactBatchReference(q, bank, sink []float32, rows, counts []int32, maxRows, heads, dim int, scale float32, mode V41SharedAttentionMode) (out []float32, words []uint32) {
	positions := len(counts)
	out = make([]float32, positions*heads*dim)
	words = make([]uint32, positions*heads*v41SharedAttentionStatusWords)
	for p := 0; p < positions; p++ {
		gathered := make([]float32, 0, int(counts[p])*dim)
		for _, row := range rows[p*maxRows : p*maxRows+int(counts[p])] {
			gathered = append(gathered, bank[int(row)*dim:(int(row)+1)*dim]...)
		}
		o, w := V41SparseSinkExactReference(q[p*heads*dim:(p+1)*heads*dim], gathered, sink, heads, dim, scale, mode)
		copy(out[p*heads*dim:], o)
		copy(words[p*heads*v41SharedAttentionStatusWords:], w)
	}
	return out, words
}

// DecodeV41SharedAttentionBatchStatus exposes the batch status contract to
// backend doubles in other packages' tests.
func DecodeV41SharedAttentionBatchStatus(words []uint32, counts []int32, heads, headDim int) error {
	return decodeV41SharedAttentionBatchStatus(words, counts, heads, headDim)
}
