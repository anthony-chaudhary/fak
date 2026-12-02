//go:build cuda && cgo

package compute

import (
	"crypto/sha256"
	"fmt"
	"math"
	"os"
	"testing"
)

const (
	v41Q5KHeadRawEnv = "FAK_CUDA_V41_Q5K_HEAD_RAW"
	v41Q5KHeadBytes  = 455065600
	v41Q5KHeadSHA256 = "da8607063a4b09d98899723095864a20cd541bbf11e5422b581d884d2925ba88"
)

func v41Q5KCheckpointHead(tb testing.TB) []byte {
	tb.Helper()
	path := os.Getenv(v41Q5KHeadRawEnv)
	if path == "" {
		tb.Skip("set " + v41Q5KHeadRawEnv + " to the extracted 455065600-byte DS4.1 Q5_K output weight")
	}
	raw, err := os.ReadFile(path)
	if err != nil {
		tb.Fatalf("read Q5_K checkpoint head: %v", err)
	}
	if len(raw) != v41Q5KHeadBytes {
		tb.Fatalf("Q5_K checkpoint head bytes=%d, want %d", len(raw), v41Q5KHeadBytes)
	}
	if got := fmt.Sprintf("%x", sha256.Sum256(raw)); got != v41Q5KHeadSHA256 {
		tb.Fatalf("Q5_K checkpoint head sha256=%s, want %s", got, v41Q5KHeadSHA256)
	}
	return raw
}

func v41Q5KHeadInput(rows, in int) []float32 {
	x := make([]float32, rows*in)
	for row := 0; row < rows; row++ {
		for col := 0; col < in; col++ {
			h := uint32(col+row*in)*2654435761 + uint32(row+7)*40503
			h ^= h >> 15
			h *= 2246822519
			h ^= h >> 13
			v := float32(int32(h>>8)-(1<<23)) / float32(1<<23)
			bits := math.Float32bits(v)
			bits = (bits + 0x7fff + ((bits >> 16) & 1)) & 0xffff0000
			x[row*in+col] = math.Float32frombits(bits)
		}
	}
	return x
}

// TestCUDAV41Q5KVocabCohort proves the exact DS4.1 head geometry against P
// independent ordinary scalar projections and witnesses one candidate enqueue.
// fak-test:runtime slow est=60s lane=cuda
func TestCUDAV41Q5KVocabCohort(t *testing.T) {
	if os.Getenv("FAK_CUDA_V41_SHARED_HEAD") != "on" {
		t.Skip("set FAK_CUDA_V41_SHARED_HEAD=on for the opt-in witness")
	}
	cb := cudaOrSkip(t)
	const vocab, hidden, maxRows = 129280, 5120, 4
	if cudaQ56KMMVQQualification {
		if cb.V41SharedHeadAvailable(Q5_K, vocab, hidden, maxRows) {
			t.Fatal("Q5_K cohort admitted while the scalar P1 reference selects Q56K MMVQ")
		}
		t.Fatal("Q5_K cohort witness requires the default f32 Q56K archive, not the MMVQ qualification archive")
	}
	raw := v41Q5KCheckpointHead(t)
	w := cb.Upload(NewQ5K(Default(), []int{vocab, hidden}, raw), Q5_K)
	t.Cleanup(func() { cb.Free(w) })
	if !cb.V41SharedHeadAvailable(Q5_K, vocab, hidden, maxRows) {
		t.Fatal("exact Q5_K DS4.1 head unavailable with the opt-in enabled")
	}
	allX := v41Q5KHeadInput(maxRows, hidden)
	metadataX := mkResident(cb, []int{1, hidden}, allX[:hidden])
	defer cb.Free(metadataX)
	for _, tc := range []struct {
		name string
		edit func(*QuantSpec)
	}{
		{"block", func(q *QuantSpec) { q.Block = 128 }},
		{"axis", func(q *QuantSpec) { q.Axis = 1 }},
		{"bits", func(q *QuantSpec) { q.Bits = 4 }},
	} {
		t.Run("malformed-metadata-"+tc.name, func(t *testing.T) {
			bad := w
			q := *w.Quant
			tc.edit(&q)
			bad.Quant = &q
			before := cb.v41Q5KSharedHeadLaunchesForTest()
			panicked := false
			func() {
				defer func() { panicked = recover() != nil }()
				_ = cb.V41SharedHeadMatMul(bad, metadataX, 1)
			}()
			if !panicked {
				t.Fatal("malformed Q5_K metadata was accepted")
			}
			if after := cb.v41Q5KSharedHeadLaunchesForTest(); after != before {
				t.Fatalf("malformed metadata launched %d candidate kernels", after-before)
			}
		})
	}
	for rows := 1; rows <= maxRows; rows++ {
		t.Run(fmt.Sprintf("P%d", rows), func(t *testing.T) {
			want := make([]float32, 0, rows*vocab)
			for row := 0; row < rows; row++ {
				xr := mkResident(cb, []int{hidden}, allX[row*hidden:(row+1)*hidden])
				yr := cb.MatMul(w, xr)
				want = append(want, cb.Read(yr)...)
				cb.Free(yr)
				cb.Free(xr)
			}
			x := mkResident(cb, []int{rows, hidden}, allX[:rows*hidden])
			before := cb.v41Q5KSharedHeadLaunchesForTest()
			y := cb.V41SharedHeadMatMul(w, x, rows)
			got := cb.Read(y)
			after := cb.v41Q5KSharedHeadLaunchesForTest()
			cb.Free(y)
			cb.Free(x)
			if after-before != 1 {
				t.Fatalf("candidate launches=%d, want 1", after-before)
			}
			if len(got) != len(want) {
				t.Fatalf("output values=%d, want %d", len(got), len(want))
			}
			for i := range got {
				if math.Float32bits(got[i]) != math.Float32bits(want[i]) {
					t.Fatalf("row=%d output=%d cohort=%g (%#08x), scalar=%g (%#08x)",
						i/vocab, i%vocab, got[i], math.Float32bits(got[i]), want[i], math.Float32bits(want[i]))
				}
			}
		})
	}
}

// BenchmarkCUDAV41Q5KVocabCohort alternates P=1,4,2,3 to limit order bias.
// Run with a bounded count (for example -benchtime=3x); the weight is uploaded once.
func BenchmarkCUDAV41Q5KVocabCohort(b *testing.B) {
	be := Pick("cuda")
	cb, ok := be.(*cudaBackend)
	if !ok {
		b.Skip("cuda backend not registered (no reachable CUDA device)")
	}
	const vocab, hidden, maxRows = 129280, 5120, 4
	if !cb.V41SharedHeadAvailable(Q5_K, vocab, hidden, maxRows) {
		b.Skip("Q5_K shared-head opt-in unavailable or Q56K MMVQ changes the scalar reference")
	}
	raw := v41Q5KCheckpointHead(b)
	w := cb.Upload(NewQ5K(Default(), []int{vocab, hidden}, raw), Q5_K)
	b.Cleanup(func() { cb.Free(w) })
	values := v41Q5KHeadInput(maxRows, hidden)
	rowsOrder := [...]int{1, 4, 2, 3}
	panels := make(map[int]Tensor, len(rowsOrder))
	rowInputs := make([]Tensor, maxRows)
	for _, rows := range rowsOrder {
		panels[rows] = mkResident(cb, []int{rows, hidden}, values[:rows*hidden])
	}
	for row := range rowInputs {
		rowInputs[row] = mkResident(cb, []int{hidden}, values[row*hidden:(row+1)*hidden])
	}
	b.Cleanup(func() {
		for _, x := range panels {
			cb.Free(x)
		}
		for _, x := range rowInputs {
			cb.Free(x)
		}
	})
	for _, tc := range []struct {
		name string
		run  func(int)
	}{
		{"scalar", func(rows int) {
			for row := 0; row < rows; row++ {
				y := cb.MatMul(w, rowInputs[row])
				_ = cb.Read(y)
				cb.Free(y)
			}
		}},
		{"cohort", func(rows int) {
			y := cb.V41SharedHeadMatMul(w, panels[rows], rows)
			_ = cb.Read(y)
			cb.Free(y)
		}},
	} {
		b.Run(tc.name, func(b *testing.B) {
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				tc.run(rowsOrder[i%len(rowsOrder)])
			}
		})
	}
}
