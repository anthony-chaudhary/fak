package hostiq_test

import (
	"fmt"
	"math/rand"
	"runtime"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/compute/hostiq"
)

// The shape is the published DS4.1 routed-expert gate/up projection: I=2304 output
// rows, H=5120 inputs (internal/model/v41_swiglu.go). Weight bytes per
// call are rows*(cols/256)*blockBytes, and GB/s is reported from those bytes.
const (
	benchRows = 2304
	benchCols = 5120
)

func benchMatrix(b *testing.B, f hostiq.Format) hostiq.Matrix {
	b.Helper()
	rng := rand.New(rand.NewSource(int64(f)))
	raw := finiteRaw(rng, f, benchRows*benchCols/hostiq.BlockWeights)
	return hostiq.Matrix{Format: f, Rows: benchRows, Cols: benchCols, Raw: raw}
}

// BenchmarkHostIQMatVec reports effective weight GB/s for each format, mode and
// worker count. The worker counts are 1 and runtime.NumCPU().
func BenchmarkHostIQMatVec(b *testing.B) {
	workerCounts := []int{1}
	if n := runtime.NumCPU(); n > 1 {
		workerCounts = append(workerCounts, n)
	}
	x := make([]float32, benchCols)
	rng := rand.New(rand.NewSource(5))
	for i := range x {
		x[i] = float32(rng.NormFloat64())
	}
	for _, f := range []hostiq.Format{hostiq.IQ2XXS, hostiq.IQ2XS, hostiq.IQ1M} {
		m := benchMatrix(b, f)
		y := make([]float32, benchRows)
		for _, mode := range []hostiq.Mode{hostiq.ModeExact, hostiq.ModeQ8K} {
			modeName := "exact"
			if mode == hostiq.ModeQ8K {
				modeName = "q8k"
			}
			for _, w := range workerCounts {
				p := hostiq.NewPool(w)
				b.Run(fmt.Sprintf("%s/%s/workers=%d", f, modeName, w), func(b *testing.B) {
					b.SetBytes(int64(len(m.Raw)))
					b.ReportAllocs()
					for i := 0; i < b.N; i++ {
						if err := hostiq.MatVec(p, mode, m, x, y); err != nil {
							b.Fatal(err)
						}
					}
				})
				p.Close()
			}
		}
	}
}

// BenchmarkHostIQDownMatVec is the routed-expert down projection: D=5120 output rows,
// I=2304 inputs (down[e] is [d_model][ffn]). Only ModeQ8K, IQ2XXS and IQ2XS are
// measured on the workstation.
func BenchmarkHostIQDownMatVec(b *testing.B) {
	const rows, cols = 5120, 2304
	x := make([]float32, cols)
	rng := rand.New(rand.NewSource(6))
	for i := range x {
		x[i] = float32(rng.NormFloat64())
	}
	workers := runtime.NumCPU()
	for _, f := range []hostiq.Format{hostiq.IQ2XXS, hostiq.IQ2XS} {
		raw := finiteRaw(rand.New(rand.NewSource(int64(f))), f, rows*cols/hostiq.BlockWeights)
		m := hostiq.Matrix{Format: f, Rows: rows, Cols: cols, Raw: raw}
		y := make([]float32, rows)
		p := hostiq.NewPool(workers)
		b.Run(fmt.Sprintf("%s/q8k/workers=%d", f, workers), func(b *testing.B) {
			b.SetBytes(int64(len(m.Raw)))
			b.ReportAllocs()
			for i := 0; i < b.N; i++ {
				if err := hostiq.MatVec(p, hostiq.ModeQ8K, m, x, y); err != nil {
					b.Fatal(err)
				}
			}
		})
		p.Close()
	}
}
