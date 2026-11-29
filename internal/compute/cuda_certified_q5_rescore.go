//go:build cuda && cgo

package compute

/*
extern int fcuda_certified_q5_rescore(
    const unsigned char *w, const float *x, const int *ids, const int *counts,
    int *winners, float *raw, int in, int rows, int stride, int active_vocab, float cap);
*/
import "C"

import (
	"fmt"
	"math"
)

// Ink2CertifiedQ5Rescore consumes device int32 counts and padded ID rows.
// It writes tight int32 winners and optionally raw FP32 scores by candidate
// slot. A refused row receives -1. All input and output ranges are independent.
func (c *cudaBackend) Ink2CertifiedQ5Rescore(w Tensor, x, ids, counts, winner, raw Ink2Ref, rows, candidateStride, activeVocab int, cap float32) error {
	if w.Backend() != c || w.Buf() == nil || w.Dtype != Q5_K ||
		w.Layout != RowMajor || w.Quant == nil || w.Quant.Block != 256 || len(w.Shape) != 2 ||
		rows < 1 || rows > 56 || candidateStride < 1 || candidateStride > 256 ||
		activeVocab < 1 || activeVocab > w.Shape[0] || activeVocab > math.MaxInt32 ||
		cap < 0 || math.IsNaN(float64(cap)) || math.IsInf(float64(cap), 0) {
		return fmt.Errorf("invalid certified Q5 rescore shape")
	}
	in := w.Shape[1]
	if in < 256 || in%256 != 0 || in > math.MaxInt32/rows {
		return fmt.Errorf("invalid certified Q5 rescore input width")
	}
	fits := func(r Ink2Ref, n int) bool {
		return r.T.Backend() == c && r.T.Buf() != nil && r.T.Dtype == F32 &&
			r.Off >= 0 && r.Off <= r.T.Numel() && n <= r.T.Numel()-r.Off
	}
	slots := rows * candidateStride
	if !fits(x, rows*in) || !fits(ids, slots) || !fits(counts, rows) || !fits(winner, rows) ||
		(raw.T.Buf() != nil && !fits(raw, slots)) {
		return fmt.Errorf("invalid certified Q5 rescore buffer extent")
	}
	cudaMu.Lock()
	defer cudaMu.Unlock()
	wb := c.cudaBufForSubmit(w)
	return ink2Status("certified Q5 rescore", C.fcuda_certified_q5_rescore(
		(*C.uchar)(wb.ptr), c.ink2F(x), c.ink2I(ids), c.ink2I(counts),
		c.ink2I(winner), c.ink2F(raw), C.int(in), C.int(rows), C.int(candidateStride), C.int(activeVocab), C.float(cap)))
}
