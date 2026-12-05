//go:build arm64 && !(fakaccel && darwin && cgo)

package model

import "os"

var armUseTile = os.Getenv("FAK_ARM_TILE") == "1"

//go:noescape
func qmatrows4NEON(qw, qx *int8, dw, dx *float32, in, nblk int, y *float32)

//go:noescape
func qgemm8tileNEON(qw, qx *int8, dw, dx *float32, in, nblk, outStride int, dst *float32)

const qgemmTileMR = 4 // tile rows
const qgemmTileNR = 4 // tile tokens

func qGemm8TileInto(qt *q8Tensor, qp *q8Panel, Y []float32) {
	out, in, nblk, P := qt.out, qt.in, qt.nblk, qp.P
	Pmain := P &^ (qgemmTileNR - 1) // tokens handled by the NR=4 tile
	nTiles := out / qgemmTileMR

	tile := func(lo, hi int) {
		for tt := lo; tt < hi; tt++ {
			o := tt * qgemmTileMR
			for t := 0; t < Pmain; t += qgemmTileNR {
				qgemm8tileNEON(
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
	qGemm8CellRect(qt, qp, Y, nTiles*qgemmTileMR, out, 0, P, 4, false)
	// Remainder tokens (P % NR): the tiled rows still need these columns.
	qGemm8CellRect(qt, qp, Y, 0, nTiles*qgemmTileMR, Pmain, P, 4, true)
}
