//go:build cuda && cgo

package compute

/*
#include <stdlib.h>
int fcuda_ink2_attend_packed(const float *q, const float *r, const float *sinks, const float *relBias,
    const float *kcache, const float *vcache, double *scores, float *out, const float *meta,
    int heads, int kvHeads, int headDim, int relLen, int extent, int window, int cap, float scale,
    const long long *st, int n, int packed_tree);
*/
import "C"

import (
	"fmt"
	"math"
	"os"
	"unsafe"
)

// Ink2BAttendPacked keeps the query strides of Ink2BAttend. Each metadata row
// contains [position, cache lane] as integer bits. The caller validates the
// positions and lane indices against the shared cache allocation before upload.
func (c *cudaBackend) Ink2BAttendPacked(q, r, sinks, relBias, kcache, vcache, scores, out, meta Ink2Ref,
	p Ink2AttnParams, extent, window, cap int, st Ink2SeqStrides, kvHalf bool, n int) error {
	if kvHalf || n < 1 || n > 56 || st.Meta != 2 || st.Scores%2 != 0 || scores.Off%2 != 0 ||
		p.Heads < 1 || p.Heads > math.MaxInt32 || p.KVHeads < 1 || p.Heads%p.KVHeads != 0 ||
		p.HeadDim < 1 || p.HeadDim > 256 || p.RelLen < 1 || p.RelLen > math.MaxInt32 ||
		cap < 1 || cap > math.MaxInt32 || extent < 0 || extent > math.MaxInt32 || window < 0 || window > math.MaxInt32 {
		return fmt.Errorf("cuda inkling2 packed attention: invalid geometry")
	}
	qWidth := int64(p.Heads) * int64(p.HeadDim)
	rWidth := int64(p.Heads) * int64(p.RelLen)
	kvDim := int64(p.KVHeads) * int64(p.HeadDim)
	if kvDim > math.MaxInt32 || qWidth > math.MaxInt32 || rWidth > math.MaxInt32 {
		return fmt.Errorf("cuda inkling2 packed attention: invalid head extent")
	}
	valid := func(ref Ink2Ref, width int64, stride, rows int) bool {
		if ref.T.Buf() == nil || ref.T.Dtype != F32 || ref.Off < 0 || width < 1 || int64(stride) < width {
			return false
		}
		available := int64(ref.T.Numel()) - int64(ref.Off)
		return available >= width && (rows == 1 || int64(stride) <= (available-width)/int64(rows-1))
	}
	kvWidth, scoreWidth := int64(cap)*kvDim, 2*int64(cap)*int64(p.Heads)
	biasWidth := max(1, int64(extent)*int64(p.RelLen))
	if biasWidth > math.MaxInt32 || !valid(q, qWidth, st.Q, n) || !valid(r, rWidth, st.R, n) ||
		!valid(sinks, int64(p.Heads), st.Sinks, n) || !valid(relBias, biasWidth, int(biasWidth), 1) ||
		!valid(kcache, kvWidth, st.KCache, 1) || !valid(vcache, kvWidth, st.VCache, 1) ||
		!valid(scores, scoreWidth, st.Scores, n) || !valid(out, qWidth, st.Out, n) || !valid(meta, 2, st.Meta, n) {
		return fmt.Errorf("cuda inkling2 packed attention: invalid device span")
	}
	tree := os.Getenv("FAK_INKLING2_PACKED_ATTN_TREE") == "1"
	cudaMu.Lock()
	defer cudaMu.Unlock()
	sp := ink2Strides(st)
	defer C.free(unsafe.Pointer(sp))
	return ink2Status("attend packed", C.fcuda_ink2_attend_packed(c.ink2F(q), c.ink2F(r), c.ink2F(sinks), c.ink2F(relBias),
		c.ink2F(kcache), c.ink2F(vcache), (*C.double)(c.ink2Ptr(scores)), c.ink2F(out), c.ink2F(meta), C.int(p.Heads),
		C.int(p.KVHeads), C.int(p.HeadDim), C.int(p.RelLen), C.int(extent), C.int(window), C.int(cap), C.float(p.Scale),
		sp, C.int(n), ink2Bool(tree)))
}
