package hostiq_test

import (
	"fmt"
	"math/rand"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/compute/hostiq"
)

// BenchmarkDecodeTop6 is the decode shape of one routed MoE layer at c=1: six expert
// picks per token, each a full projection. The DS4.1 gate/up shape is 2304x5120 and
// the down shape is 5120x2304. The experts rotate through 24 distinct buffers so the
// working set (24 experts) exceeds the last-level cache and the weights stream from
// memory as they do in production. Bytes/op counts the six weight matrices read.
func BenchmarkDecodeTop6(b *testing.B) {
	shapes := []struct {
		name       string
		rows, cols int
	}{{"gateup_2304x5120", 2304, 5120}, {"down_5120x2304", 5120, 2304}}
	const pool, picks = 24, 6
	for _, sh := range shapes {
		for _, f := range []hostiq.Format{hostiq.IQ2XXS, hostiq.IQ2XS, hostiq.IQ1M} {
			rng := rand.New(rand.NewSource(int64(f)))
			mats := make([]hostiq.Matrix, pool)
			for e := range mats {
				raw := finiteRaw(rng, f, sh.rows*sh.cols/hostiq.BlockWeights)
				mats[e] = hostiq.Matrix{Format: f, Rows: sh.rows, Cols: sh.cols, Raw: raw}
			}
			x := make([]float32, sh.cols)
			for i := range x {
				x[i] = float32(rng.NormFloat64())
			}
			y := make([]float32, picks*sh.rows)
			ids := make([]int32, picks)
			bytesPerOp := int64(picks) * int64(len(mats[0].Raw))
			for _, workers := range []int{1, 8, 16, 32} {
				p := hostiq.NewPool(workers)
				b.Run(fmt.Sprintf("%s/%s/threads=%d", sh.name, f, workers), func(b *testing.B) {
					b.SetBytes(bytesPerOp)
					b.ReportAllocs()
					for i := 0; i < b.N; i++ {
						for j := range ids {
							ids[j] = int32((i*picks + j) % pool)
						}
						if err := hostiq.MulMatID(p, hostiq.ModeQ8K, mats, ids, x, 1, picks, y); err != nil {
							b.Fatal(err)
						}
					}
				})
				p.Close()
			}
		}
	}
}
