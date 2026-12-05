//go:build arm64 && !(fakaccel && darwin && cgo)

package model

//go:noescape
func qgemm8tile4x2NEON(qw, qx *int8, dw, dx *float32, in, nblk, outStride int, dst *float32)

const qgemmTile42MR = 4 // tile rows
const qgemmTile42NR = 2 // tile tokens

func qGemm8Tile4x2Into(qt *q8Tensor, qp *q8Panel, Y []float32) {
	out, in, nblk, P := qt.out, qt.in, qt.nblk, qp.P
	Pmain := P &^ (qgemmTile42NR - 1) // tokens handled by the NR=2 tile
	nTiles := out / qgemmTile42MR

	tile := func(lo, hi int) {
		for tt := lo; tt < hi; tt++ {
			o := tt * qgemmTile42MR
			for t := 0; t < Pmain; t += qgemmTile42NR {
				qgemm8tile4x2NEON(
					&qt.q[o*in], &qp.q[t*in],
					&qt.d[o*nblk], &qp.d[t*nblk],
					in, nblk, out, &Y[t*out+o],
				)
			}
		}
	}
	if out*in*P < parThreshold {
		tile(0, nTiles)
	} else {
		parFor(nTiles, currentWorkerCount(), tile)
	}

	// Remainder rows (out % MR): every token, via the matching scalar reference.
	qGemm8CellRect(qt, qp, Y, nTiles*qgemmTile42MR, out, 0, P, 4, false)
	// Remainder tokens (P % NR): the tiled rows still need these columns.
	qGemm8CellRect(qt, qp, Y, 0, nTiles*qgemmTile42MR, Pmain, P, 4, true)
}
