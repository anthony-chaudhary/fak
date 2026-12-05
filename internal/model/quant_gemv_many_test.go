package model

import (
	"math"
	"testing"
)

func TestQMatRowsIntoManyMatchesSeparate(t *testing.T) {
	const in = 1536
	x := mkVec(in, 12345)
	qv := quantizeVecQ8(x)
	for _, outs := range [][]int{{1536, 256, 256}, {8960, 8960}, {1, 7, 3}, {64}} {
		targets := make([]qMatTarget, len(outs))
		sep := make([][]float32, len(outs))
		for i, out := range outs {
			w := mkVec(out*in, uint64(out*1009+i*31+7))
			qt := quantizeQ8(w, out, in)
			targets[i] = qMatTarget{qt: qt, dst: make([]float32, out)}
			sep[i] = qMatRows(qt, qv) // the per-target reference
		}
		qMatRowsIntoMany(qv, targets...)
		for i := range outs {
			for o := 0; o < outs[i]; o++ {
				if math.Float32bits(targets[i].dst[o]) != math.Float32bits(sep[i][o]) {
					t.Fatalf("outs=%v target=%d row=%d: grouped %08x != separate %08x",
						outs, i, o, math.Float32bits(targets[i].dst[o]), math.Float32bits(sep[i][o]))
				}
			}
		}
	}
}
