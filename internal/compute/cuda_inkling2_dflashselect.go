//go:build cuda && cgo

package compute

/*
int fcuda_ink2df_select(const float *logits, int rows, int rowStride, int vocab, int k, const float *proj,
    const unsigned short *pred, const unsigned short *succ, int rank, const int *anchor,
    float softcap, float *scratch, int *path, int *cand);
*/
import "C"

import (
	"fmt"
	"math"
)

// ink2DFSelectCUDAScratchWords counts FP32-sized slots for the 64 partial value
// lists, their IDs, the merged IDs, and one finite flag for each row and slice.
func ink2DFSelectCUDAScratchWords(rows, k int) int {
	const slices = 64
	return rows * (2*slices*k + k + slices)
}

func ink2DFSelectCUDARefFits(r Ink2Ref, words int) bool {
	b, ok := r.T.buf.(*cudaBuf)
	return ok && b != nil && b.ptr != nil && r.T.Dtype == F32 && r.Off >= 0 && r.Off <= b.n/4 && words <= b.n/4-r.Off
}

func ink2DFSelectCUDACodebookFits(w Tensor, vocab, rank int) bool {
	b, ok := w.buf.(*cudaBuf)
	return ok && b != nil && b.ptr != nil && w.Dtype == BF16 && len(w.Shape) == 2 &&
		w.Shape[0] >= vocab && w.Shape[1] == rank && vocab <= b.n/2/rank
}

// Deliberately private until the whole draft backend and larger scratch are wired.
func (c *cudaBackend) ink2DFSelectCUDA(logits Ink2Ref, rows, rowStride, vocab, k int, proj Ink2Ref, pred, succ Tensor,
	anchor Ink2Ref, softcap float32, scratch, path, cand Ink2Ref) error {
	if len(pred.Shape) != 2 || rows < 1 || rows > 7 || k < 1 || k > 16 ||
		vocab < k || vocab > 64*64*256 || rowStride < vocab || rowStride > math.MaxInt32 ||
		softcap < 0 || math.IsNaN(float64(softcap)) || math.IsInf(float64(softcap), 0) {
		return fmt.Errorf("cuda inkling2 DFlash2 selector: invalid geometry or softcap")
	}
	rank := pred.Shape[1]
	if rank < 1 || rank > 256 {
		return fmt.Errorf("cuda inkling2 DFlash2 selector: invalid rank %d", rank)
	}
	cudaMu.Lock()
	defer cudaMu.Unlock()
	if !ink2DFSelectCUDACodebookFits(pred, vocab, rank) || !ink2DFSelectCUDACodebookFits(succ, vocab, rank) ||
		!ink2DFSelectCUDARefFits(logits, (rows-1)*rowStride+vocab) || !ink2DFSelectCUDARefFits(proj, rows*rank) ||
		!ink2DFSelectCUDARefFits(anchor, 1) || !ink2DFSelectCUDARefFits(scratch, ink2DFSelectCUDAScratchWords(rows, k)) ||
		!ink2DFSelectCUDARefFits(path, rows) || cand.T.buf != nil && !ink2DFSelectCUDARefFits(cand, rows*k) {
		return fmt.Errorf("cuda inkling2 DFlash2 selector: invalid buffer or insufficient capacity")
	}
	p := (*C.ushort)(c.cudaBufForSubmit(pred).ptr)
	s := (*C.ushort)(c.cudaBufForSubmit(succ).ptr)
	return ink2Status("DFlash2 select", C.fcuda_ink2df_select(
		c.ink2F(logits), C.int(rows), C.int(rowStride), C.int(vocab), C.int(k), c.ink2F(proj),
		p, s, C.int(rank), c.ink2I(anchor), C.float(softcap), c.ink2F(scratch), c.ink2I(path), c.ink2I(cand)))
}
