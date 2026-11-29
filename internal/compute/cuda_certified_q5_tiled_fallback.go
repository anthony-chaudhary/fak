//go:build cuda && cgo

package compute

/*
extern int fcuda_certified_q5_filter_tiled(const float *x, const void *ds4, const float *approx, const float *w,
    float *xn, unsigned int *best, unsigned int *cut, unsigned int *tileMax,
    int *ids, int *counts, int rows, int capacity, float cap);
extern int fcuda_certified_q5_dense_fallback(
    const unsigned char *w, const float *x, const int *winner, int *plan,
    unsigned long long *partial, int *dst, float *raw, int in, int vocab_stride,
    int active, int rows, float cap);
*/
import "C"

import (
	"fmt"
	"math"
)

const (
	certifiedHeadTileWidth                  = 8 * 256
	certifiedHeadTileCount                  = (certifiedHeadVocabulary + certifiedHeadTileWidth - 1) / certifiedHeadTileWidth
	certifiedHeadFallbackTiles              = 128
	certifiedHeadFallbackPartialWordsPerRow = certifiedHeadFallbackTiles * 2
)

func (c *cudaBackend) Ink2CertifiedQ5FilterTiled(w Tensor, x, ds4, approx, norms, xnorm, best, cut, tileMax, ids, counts Ink2Ref, rows, active, stride int, cap float32) error {
	if !c.certifiedQ5Weight(w) || rows < 8 || rows > 56 || active != certifiedHeadVocabulary || stride < 1 || stride > 256 ||
		cap < 0 || math.IsNaN(float64(cap)) || math.IsInf(float64(cap), 0) {
		return fmt.Errorf("invalid certified Q5 tiled filter geometry")
	}
	spans := []struct {
		ref   Ink2Ref
		words int
	}{
		{x, rows * certifiedHeadHidden},
		{ds4, rows * 20 * 144 / 4},
		{approx, rows * certifiedHeadStride},
		{norms, 5 * certifiedHeadStride},
		{xnorm, 5 * rows},
		{best, rows},
		{cut, rows},
		{tileMax, rows * certifiedHeadTileCount},
		{ids, rows * stride},
		{counts, rows},
	}
	for i, a := range spans {
		if !c.certifiedQ5Span(a.ref, a.words) || a.ref.T.Buf() == w.Buf() {
			return fmt.Errorf("invalid certified Q5 tiled filter span %d", i)
		}
		for _, b := range spans[:i] {
			if a.ref.T.Buf() == b.ref.T.Buf() && a.ref.Off < b.ref.Off+b.words && b.ref.Off < a.ref.Off+a.words {
				return fmt.Errorf("overlapping certified Q5 tiled filter span %d", i)
			}
		}
	}
	cudaMu.Lock()
	defer cudaMu.Unlock()
	return ink2Status("certified Q5 tiled filter", C.fcuda_certified_q5_filter_tiled(
		c.ink2F(x), c.ink2Ptr(ds4), c.ink2F(approx), c.ink2F(norms), c.ink2F(xnorm),
		(*C.uint)(c.ink2Ptr(best)), (*C.uint)(c.ink2Ptr(cut)), (*C.uint)(c.ink2Ptr(tileMax)),
		c.ink2I(ids), c.ink2I(counts), C.int(rows), C.int(stride), C.float(cap)))
}

// Ink2CertifiedQ5DenseFallback compacts refused rows (winner[row] < 0 || >= activeVocab)
// on-device, runs dense exact Q5_K scoring only for those rows, and finalizes every row's
// argmax token ID into dst[4*row] (preserving certified winners on non-refused rows).
// Workspace requirements: plan = 1+rows int32 words, partial = rows*256 int32 words (8-byte
// aligned, i.e. partial.Off%2 == 0), dst = 4*rows int32 words, optional raw = rows*w.Shape[0].
func (c *cudaBackend) Ink2CertifiedQ5DenseFallback(w Tensor, x, winner, plan, partial, dst, raw Ink2Ref, rows, activeVocab int, cap float32) error {
	if w.Backend() != c || w.Buf() == nil || w.Dtype != Q5_K ||
		w.Layout != RowMajor || w.Quant == nil || w.Quant.Block != 256 || len(w.Shape) != 2 ||
		rows < 1 || rows > 56 ||
		activeVocab < 1 || activeVocab > w.Shape[0] || activeVocab > math.MaxInt32 ||
		cap < 0 || math.IsNaN(float64(cap)) || math.IsInf(float64(cap), 0) {
		return fmt.Errorf("invalid certified Q5 dense fallback geometry")
	}
	vocabStride := w.Shape[0]
	in := w.Shape[1]
	if in < 256 || in > 4096 || in%256 != 0 || in > math.MaxInt32/rows {
		return fmt.Errorf("invalid certified Q5 dense fallback input width")
	}
	if partial.Off%2 != 0 {
		return fmt.Errorf("certified Q5 dense fallback partial workspace must be 8-byte aligned")
	}
	spans := []struct {
		ref   Ink2Ref
		words int
	}{
		{x, rows * in},
		{winner, rows},
		{plan, 1 + rows},
		{partial, rows * certifiedHeadFallbackPartialWordsPerRow},
		{dst, 4 * rows},
	}
	if raw.T.Buf() != nil {
		spans = append(spans, struct {
			ref   Ink2Ref
			words int
		}{raw, rows * vocabStride})
	}
	for i, a := range spans {
		if !c.certifiedQ5Span(a.ref, a.words) || a.ref.T.Buf() == w.Buf() {
			return fmt.Errorf("invalid certified Q5 dense fallback span %d", i)
		}
		for _, b := range spans[:i] {
			if a.ref.T.Buf() == b.ref.T.Buf() && a.ref.Off < b.ref.Off+b.words && b.ref.Off < a.ref.Off+a.words {
				return fmt.Errorf("overlapping certified Q5 dense fallback span %d", i)
			}
		}
	}
	cudaMu.Lock()
	defer cudaMu.Unlock()
	wb := c.cudaBufForSubmit(w)
	if wb.n < vocabStride*(in/256)*176 {
		return fmt.Errorf("certified Q5 dense fallback weight buffer is too short")
	}
	return ink2Status("certified Q5 dense fallback", C.fcuda_certified_q5_dense_fallback(
		(*C.uchar)(wb.ptr), c.ink2F(x), c.ink2I(winner), c.ink2I(plan),
		(*C.ulonglong)(c.ink2Ptr(partial)), c.ink2I(dst), c.ink2F(raw),
		C.int(in), C.int(vocabStride), C.int(activeVocab), C.int(rows), C.float(cap)))
}
