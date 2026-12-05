//go:build (!arm64 && !amd64) || (fakaccel && darwin && arm64 && cgo)

package model

// q5kReduceRow computes the per-sub-block (I_s = Σ q5*qx, S_s = Σ qx) reductions for a Q5_K row.
func q5kReduceRow(row []byte, nblk int, qx []int8, IS, SS []int32) {
	q5kReduceRowScalar(row, nblk, qx, IS, SS)
}
