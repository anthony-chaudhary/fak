//go:build !amd64

package model

// q2kReduceRow computes the per-sub-block (I_s = Σ q2*qx, S_s = Σ qx) reductions for a Q2_K row.
func q2kReduceRow(row []byte, nblk int, qx []int8, IS, SS []int32) {
	q2kReduceRowScalar(row, nblk, qx, IS, SS)
}
