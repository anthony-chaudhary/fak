//go:build cuda && cgo

package compute

/*
extern int fcuda_certified_q5_weight_norms(const unsigned char *w, float *out);
extern int fcuda_certified_q5_filter(const float *x, const void *ds4, const float *approx, const float *w,
    float *xn, unsigned int *best, unsigned int *cut, int *ids, int *counts, int rows, int capacity, float cap);
*/
import "C"

import "fmt"

const certifiedHeadHidden = 2304
const certifiedHeadStride = 201024
const certifiedHeadVocabulary = 200058

func (c *cudaBackend) certifiedQ5Weight(w Tensor) bool {
	return w.Buf() != nil && w.Backend() == c && w.Dtype == Q5_K && len(w.Shape) == 2 &&
		w.Shape[0] == certifiedHeadStride && w.Shape[1] == certifiedHeadHidden
}

func (c *cudaBackend) certifiedQ5Span(ref Ink2Ref, words int) bool {
	return ref.T.Buf() != nil && ref.T.Backend() == c && ref.T.Dtype == F32 &&
		ref.Off >= 0 && words <= ref.T.Numel()-ref.Off
}

func (c *cudaBackend) Ink2CertifiedQ5WeightNorms(w Tensor, norms Ink2Ref) error {
	if !c.certifiedQ5Weight(w) || !c.certifiedQ5Span(norms, 5*certifiedHeadStride) || w.Buf() == norms.T.Buf() {
		return fmt.Errorf("certified Q5 weight norms require the pinned head and a separate output")
	}
	cudaMu.Lock()
	defer cudaMu.Unlock()
	b := c.cudaBufForSubmit(w)
	if b.n < certifiedHeadStride*(certifiedHeadHidden/256)*176 {
		return fmt.Errorf("certified Q5 weight buffer is too short")
	}
	return ink2Status("certified Q5 weight norms", C.fcuda_certified_q5_weight_norms((*C.uchar)(b.ptr), c.ink2F(norms)))
}

func (c *cudaBackend) Ink2CertifiedQ5Filter(w Tensor, x, ds4, approx, norms, xnorm, best, cut, ids, counts Ink2Ref, rows, active, stride int, cap float32) error {
	if !c.certifiedQ5Weight(w) || rows < 8 || rows > 56 || active != certifiedHeadVocabulary || stride < 1 || stride > 256 {
		return fmt.Errorf("invalid certified Q5 filter geometry")
	}
	spans := []struct {
		ref   Ink2Ref
		words int
	}{
		{x, rows * certifiedHeadHidden}, {ds4, rows * 20 * 144 / 4},
		{approx, rows * certifiedHeadStride}, {norms, 5 * certifiedHeadStride}, {xnorm, 5 * rows},
		{best, rows}, {cut, rows}, {ids, rows * stride}, {counts, rows},
	}
	for i, a := range spans {
		if !c.certifiedQ5Span(a.ref, a.words) || a.ref.T.Buf() == w.Buf() {
			return fmt.Errorf("invalid certified Q5 filter span %d", i)
		}
		for _, b := range spans[:i] {
			if a.ref.T.Buf() == b.ref.T.Buf() && a.ref.Off < b.ref.Off+b.words && b.ref.Off < a.ref.Off+a.words {
				return fmt.Errorf("overlapping certified Q5 filter span %d", i)
			}
		}
	}
	cudaMu.Lock()
	defer cudaMu.Unlock()
	return ink2Status("certified Q5 filter", C.fcuda_certified_q5_filter(
		c.ink2F(x), c.ink2Ptr(ds4), c.ink2F(approx), c.ink2F(norms), c.ink2F(xnorm),
		(*C.uint)(c.ink2Ptr(best)), (*C.uint)(c.ink2Ptr(cut)), c.ink2I(ids), c.ink2I(counts),
		C.int(rows), C.int(stride), C.float(cap)))
}
