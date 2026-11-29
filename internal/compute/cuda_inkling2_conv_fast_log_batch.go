//go:build cuda && cgo

package compute

/*
#include <stddef.h>
extern int fcuda_ink2p_conv_fast_log_batch(
    const float *x, const float *w, const float *dyn, float *hist, float *journal,
    float *out, const float *resid, int n, int heads, int kn, float norm, int T, int lanes,
    size_t hist_stride, size_t log_stride);
*/
import "C"

import "math"

// Ink2PConvFastLogBatch applies the scalar fast logged convolution to one full
// rectangular cohort. Rows are tight lane-major panels. History and journal
// strides count FP32 elements. Writable ranges must be independent of each
// other and the inputs. A refused shape returns false, nil without enqueueing.
func (c *cudaBackend) Ink2PConvFastLogBatch(x, w, dyn, hist, log, out, resid Ink2Ref, n, heads, kn int, norm float32, T, lanes, histStride, logStride int) (bool, error) {
	if n < 1 || n > math.MaxInt32-32 || heads < 0 || heads > math.MaxInt32/8 ||
		kn < 2 || kn > 8 || T < 1 || T > 32 || lanes < 2 || lanes > 8 ||
		(dyn.T.Buf() != nil && (heads == 0 || n%heads != 0)) {
		return false, nil
	}
	past := kn - 1
	histWidth := int64(n) * int64(past)
	logWidth := int64(n) * int64(past+T)
	if int64(histStride) < histWidth || int64(logStride) < logWidth {
		return false, nil
	}
	fits := func(ref Ink2Ref, lanes, stride, width int64) bool {
		if ref.T.Buf() == nil || ref.T.Backend() != c || ref.T.Dtype != F32 || ref.Off < 0 ||
			ref.Off > ref.T.Numel() {
			return false
		}
		room := int64(ref.T.Numel() - ref.Off)
		return width <= room && (lanes == 1 || stride <= (room-width)/(lanes-1))
	}
	rows := int64(lanes) * int64(T)
	values := rows * int64(n)
	if !fits(x, 1, 0, values) || !fits(w, 1, 0, int64(n)*int64(kn)) ||
		!fits(hist, int64(lanes), int64(histStride), histWidth) ||
		!fits(log, int64(lanes), int64(logStride), logWidth) ||
		!fits(out, 1, 0, values) ||
		(dyn.T.Buf() != nil && !fits(dyn, 1, 0, rows*int64(heads)*int64(kn))) ||
		(resid.T.Buf() != nil && !fits(resid, 1, 0, values)) {
		return false, nil
	}
	if x.T.Buf() == out.T.Buf() && int64(x.Off) < int64(out.Off)+values &&
		int64(out.Off) < int64(x.Off)+values {
		return false, nil
	}

	cudaMu.Lock()
	defer cudaMu.Unlock()
	rc := C.fcuda_ink2p_conv_fast_log_batch(c.ink2F(x), c.ink2F(w), c.ink2F(dyn), c.ink2F(hist),
		c.ink2F(log), c.ink2F(out), c.ink2F(resid), C.int(n), C.int(heads), C.int(kn), C.float(norm),
		C.int(T), C.int(lanes), C.size_t(histStride), C.size_t(logStride))
	if rc == -1 {
		return false, nil
	}
	return true, ink2Status("batched fast prefill conv with journal", rc)
}
