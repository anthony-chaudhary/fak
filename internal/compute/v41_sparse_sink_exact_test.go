package compute

import (
	"errors"
	"math"
	"math/rand"
	"reflect"
	"testing"
)

// v41SparseSinkExactCompare runs the kernel mirror and the scalar control on
// one case and requires identical outcomes: the same decoded arithmetic fault,
// or bit-identical output.
func v41SparseSinkExactCompare(t *testing.T, name string, q, kv, sink []float32, heads, dim int, scale float32, mode V41SharedAttentionMode) error {
	t.Helper()
	rows := len(kv) / dim
	got, words := V41SparseSinkExactReference(q, kv, sink, heads, dim, scale, mode)
	gotErr := decodeV41SharedAttentionStatus(words, heads, rows, dim)
	want, wantErr := v41SharedAttentionF32Control(q, kv, sink, heads, dim, scale, mode)
	if (gotErr == nil) != (wantErr == nil) {
		t.Fatalf("%s: mirror err=%v control err=%v", name, gotErr, wantErr)
	}
	if wantErr != nil {
		if !reflect.DeepEqual(gotErr, wantErr) {
			t.Fatalf("%s: fault attribution mirror=%v control=%v", name, gotErr, wantErr)
		}
		return wantErr
	}
	for i := range want {
		if math.Float32bits(got[i]) != math.Float32bits(want[i]) {
			t.Fatalf("%s: out[%d] mirror=%g (0x%08x) control=%g (0x%08x)", name, i, got[i], math.Float32bits(got[i]), want[i], math.Float32bits(want[i]))
		}
	}
	return nil
}

// fak-test:runtime fast est=200ms lane=default
func TestV41SparseSinkExactReferenceMatchesControl(t *testing.T) {
	rng := rand.New(rand.NewSource(20261201))
	fill := func(n int, scale float64) []float32 {
		out := make([]float32, n)
		for i := range out {
			out[i] = float32(rng.NormFloat64() * scale)
		}
		return out
	}
	for c := 0; c < 160; c++ {
		heads, dim, rows := 1+rng.Intn(20), 1+rng.Intn(70), 1+rng.Intn(90)
		if c%16 == 0 {
			heads, dim, rows = 64, 512, 33 // DS4.1 Flash head geometry, short selection
		}
		mode := V41SharedAttentionMode(c % 2)
		q, kv := fill(heads*dim, 1), fill(rows*dim, 2)
		var sink []float32
		if c%3 != 0 {
			sink = fill(heads, 3)
		}
		scale := float32(1 / math.Sqrt(float64(dim)))
		if c%5 == 0 {
			scale = -scale // the contract admits any finite nonzero scale
		}
		if c%7 == 0 && rows > 1 {
			copy(kv[dim:2*dim], kv[:dim]) // duplicate selected rows stay distinct slots
		}
		if err := v41SparseSinkExactCompare(t, "random", q, kv, sink, heads, dim, scale, mode); err != nil {
			t.Fatalf("case %d: unexpected fault %v", c, err)
		}
	}
}

// fak-test:runtime fast est=20ms lane=default
func TestV41SparseSinkExactReferenceEdges(t *testing.T) {
	maxF := float32(math.MaxFloat32)
	t.Run("compressed-seed-survives", func(t *testing.T) {
		// score == -MaxFloat32: Compressed skips the head, Plain does not.
		for _, mode := range []V41SharedAttentionMode{V41SharedAttentionPlain, V41SharedAttentionCompressed} {
			if err := v41SparseSinkExactCompare(t, "seed", []float32{1}, []float32{-maxF}, nil, 1, 1, 1, mode); err != nil {
				t.Fatal(err)
			}
		}
		out, _ := V41SparseSinkExactReference([]float32{1}, []float32{-maxF}, nil, 1, 1, 1, V41SharedAttentionCompressed)
		if out[0] != 0 {
			t.Fatalf("compressed seed head must be zero, got %g", out[0])
		}
	})
	t.Run("sink-dominates", func(t *testing.T) {
		// exp(score-max) underflows to zero for every row; only the sink survives.
		if err := v41SparseSinkExactCompare(t, "sink", []float32{1, 1}, []float32{-1e30, 0, 5, -5}, []float32{1e30}, 1, 2, 1, V41SharedAttentionPlain); err != nil {
			t.Fatal(err)
		}
	})
	t.Run("score-fault-first-slot", func(t *testing.T) {
		err := v41SparseSinkExactCompare(t, "score", []float32{1e20, 1, 1e20, 1}, []float32{1, 1, 1e20, 1, 1e20, 1}, nil, 2, 2, 1, V41SharedAttentionPlain)
		var arithmetic *V41SharedAttentionArithmeticError
		if !errors.As(err, &arithmetic) || arithmetic.Stage != V41SharedAttentionStageScore || arithmetic.Head != 0 || arithmetic.SelectedSlot != 1 {
			t.Fatalf("want head 0 slot 1 score fault, got %v", err)
		}
	})
	t.Run("value-fault-first-row-then-element", func(t *testing.T) {
		// Equal weights 1/n round up, so n rows of MaxFloat32 overflow the
		// accumulator for some n; the first (row, element) must match.
		seen := false
		for rows := 3; rows <= 16; rows++ {
			kv := make([]float32, rows*2)
			for r := 0; r < rows; r++ {
				kv[r*2], kv[r*2+1] = 1, maxF
			}
			err := v41SparseSinkExactCompare(t, "value", []float32{0, 0, 0, 0}, kv, nil, 2, 2, 1, V41SharedAttentionPlain)
			var arithmetic *V41SharedAttentionArithmeticError
			if errors.As(err, &arithmetic) {
				if arithmetic.Stage != V41SharedAttentionStageValue || arithmetic.Element != 1 {
					t.Fatalf("rows=%d: want element-1 value fault, got %v", rows, err)
				}
				seen = true
			}
		}
		if !seen {
			t.Fatal("no row count produced a value-accumulator overflow; the fault corpus is vacuous")
		}
	})
}

// fak-test:runtime fast est=5ms lane=default
func TestV41DeviceSparseAttentionEnvDefaultsOff(t *testing.T) {
	for value, want := range map[string]bool{"": false, "0": false, "true": false, "1": true} {
		t.Setenv(V41DeviceSparseAttentionEnv, value)
		if got := V41DeviceSparseAttentionEnabled(); got != want {
			t.Fatalf("%s=%q enabled=%v want %v", V41DeviceSparseAttentionEnv, value, got, want)
		}
	}
}
