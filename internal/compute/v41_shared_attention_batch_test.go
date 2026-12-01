package compute

import (
	"errors"
	"math"
	"math/rand"
	"testing"
)

// fak-test:runtime fast est=100ms lane=default
func TestV41SparseSinkExactBatchReferenceMatchesControl(t *testing.T) {
	rng := rand.New(rand.NewSource(1201))
	const positions, heads, dim, bankRows, maxRows = 6, 5, 9, 11, 7
	fill := func(n int) []float32 {
		out := make([]float32, n)
		for i := range out {
			out[i] = float32(rng.NormFloat64())
		}
		return out
	}
	q, bank, sink := fill(positions*heads*dim), fill(bankRows*dim), fill(heads)
	rows := make([]int32, positions*maxRows)
	counts := make([]int32, positions)
	for p := range counts {
		counts[p] = int32(rng.Intn(maxRows + 1))
		if p == 2 {
			counts[p] = 0 // an empty selection is an all-zero position
		}
		for i := 0; i < maxRows; i++ {
			rows[p*maxRows+i] = int32(rng.Intn(bankRows))
		}
	}
	for _, mode := range []V41SharedAttentionMode{V41SharedAttentionPlain, V41SharedAttentionCompressed} {
		out, words := V41SparseSinkExactBatchReference(q, bank, sink, rows, counts, maxRows, heads, dim, 0.3, mode)
		if err := DecodeV41SharedAttentionBatchStatus(words, counts, heads, dim); err != nil {
			t.Fatal(err)
		}
		for p := 0; p < positions; p++ {
			got := out[p*heads*dim : (p+1)*heads*dim]
			if counts[p] == 0 {
				for i, v := range got {
					if v != 0 {
						t.Fatalf("empty position %d out[%d]=%g", p, i, v)
					}
				}
				continue
			}
			var gathered []float32
			for _, r := range rows[p*maxRows : p*maxRows+int(counts[p])] {
				gathered = append(gathered, bank[int(r)*dim:(int(r)+1)*dim]...)
			}
			want, err := v41SharedAttentionF32Control(q[p*heads*dim:(p+1)*heads*dim], gathered, sink, heads, dim, 0.3, mode)
			if err != nil {
				t.Fatal(err)
			}
			for i := range want {
				if math.Float32bits(got[i]) != math.Float32bits(want[i]) {
					t.Fatalf("mode %d position %d out[%d]=%g control=%g", mode, p, i, got[i], want[i])
				}
			}
		}
	}
}

// fak-test:runtime fast est=20ms lane=default
func TestV41SharedAttentionBatchStatusAndValidation(t *testing.T) {
	const heads, dim = 2, 3
	counts := []int32{2, 0, 3}
	words := make([]uint32, len(counts)*heads*4)
	if err := decodeV41SharedAttentionBatchStatus(words, counts, heads, dim); err != nil {
		t.Fatalf("all-success batch: %v", err)
	}
	// Position 2 head 1 faults at its slot 3; position 0 is clean.
	at := (2*heads + 1) * 4
	words[at], words[at+1], words[at+3] = uint32(V41SharedAttentionStageScore), 3, 0x7f800000
	var batch *V41SharedAttentionBatchError
	var arithmetic *V41SharedAttentionArithmeticError
	err := decodeV41SharedAttentionBatchStatus(words, counts, heads, dim)
	if !errors.As(err, &batch) || batch.Position != 2 || !errors.As(err, &arithmetic) || arithmetic.Head != 1 || arithmetic.SelectedSlot != 2 {
		t.Fatalf("want position 2 head 1 slot 2 score fault, got %v", err)
	}
	words[at+1] = 4 // slot beyond position 2's three rows
	if err := decodeV41SharedAttentionBatchStatus(words, counts, heads, dim); !errors.As(err, new(*V41SharedAttentionProtocolError)) {
		t.Fatalf("out-of-range slot must be a protocol error, got %v", err)
	}
	words = make([]uint32, len(counts)*heads*4)
	words[heads*4] = uint32(V41SharedAttentionStageScore) // the empty position cannot fault
	if err := decodeV41SharedAttentionBatchStatus(words, counts, heads, dim); !errors.As(err, new(*V41SharedAttentionProtocolError)) {
		t.Fatalf("empty-position fault must be a protocol error, got %v", err)
	}

	tensor := func(shape ...int) Tensor { return Tensor{Dtype: F32, Layout: RowMajor, Shape: shape} }
	q, bank, sink := tensor(3, heads, dim), tensor(4, dim), tensor(heads)
	rows := []int32{0, 3, -1, -1, -1, -1, 1, 2, 3}
	if _, err := validateV41SharedAttentionBatch(q, bank, sink, rows, counts, 3, 3, heads, dim, 0.5, V41SharedAttentionPlain, true); err != nil {
		t.Fatalf("valid batch refused: %v", err)
	}
	for name, mutate := range map[string]func(r, c []int32){
		"row-out-of-bank": func(r, c []int32) { r[1] = 4 },
		"negative-row":    func(r, c []int32) { r[0] = -1 },
		"count-too-large": func(r, c []int32) { c[0] = 4 },
	} {
		r, c := append([]int32(nil), rows...), append([]int32(nil), counts...)
		mutate(r, c)
		if _, err := validateV41SharedAttentionBatch(q, bank, sink, r, c, 3, 3, heads, dim, 0.5, V41SharedAttentionPlain, true); err == nil {
			t.Fatalf("%s accepted", name)
		}
	}
}
