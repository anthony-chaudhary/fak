//go:build cuda && cgo

package compute

/*
#include "cuda_backend.h"
*/
import "C"

import (
	"fmt"
	"os"
	"unsafe"
)

// cuda_v41_prefill_routed_backend.go -- the CUDA adapter that makes *cudaBackend a
// V41PrefillRoutedBackend (v41_prefill_routed_seam.go). It binds the seam's host-slice contract to the
// device entries already in cuda_v41_prefill_routed.go and cuda_v41_prefill_stage.go:
//
//	stage:    V41PrefillStageUpload(blob)  -> ring ticket (async H2D on the copy stream)
//	run:      x [T*H] host f32 uploaded once per window; rows/weights uploaded per window;
//	          per-expert arm, or the grouped arm when U >= v41PrefillGroupedMinExperts and the grouped
//	          scratch was prepared; the [T*H] output is read back once per window (the fence)
//	release:  V41PrefillStageRelease(ticket)
//
// Qualification is opt-in: V41PrefillRoutedQualified is true only under FAK_V41_PREFILL_EXPERT_PANEL=1.
// Resident experts are not special-cased here: every used expert is staged through the ring. The
// device-resident-pointer arm needs a kernel that reads per-expert base pointers and is not in this file.
// V41PrefillRoutedPrepare must run once before Run; it reserves the ring, the per-expert scratch and,
// when requested, the grouped scratch.

const (
	// v41PrefillRoutedQualifyEnv is the operator opt-in shared with the per-projection expert panel.
	v41PrefillRoutedQualifyEnv = "FAK_V41_PREFILL_EXPERT_PANEL"
	// v41PrefillGroupedMinExperts is the used-expert count from which Run takes the grouped batched arm.
	// Below it the per-expert arm is used, since few groups give the batched launch nothing to share.
	v41PrefillGroupedMinExperts = 32
)

var _ V41PrefillRoutedBackend = (*cudaBackend)(nil)

// cudaV41RoutedPrepared records the reservation made by V41PrefillRoutedPrepare on one backend. It lives
// on the cudaBackend (field v41Routed), so two backends never share geometry. Guarded by cudaMu.
type cudaV41RoutedPrepared struct {
	tokens, E, H, I int
	grouped         bool
}

// V41PrefillRoutedQualified admits the fused routed path only under the operator opt-in.
func (c *cudaBackend) V41PrefillRoutedQualified() bool {
	return os.Getenv(v41PrefillRoutedQualifyEnv) == "1"
}

// V41PrefillRoutedPrepare reserves the device scratch for the fused routed path. The stage ring takes
// maxBlobBytes per layer slot and H*I*2 bytes of fp16 dequant scratch per projection. The per-expert
// scratch covers up to maxTokens rows of an H x I layer over E experts. When slabBytes > 0 the grouped
// scratch is reserved as well and Run may take the grouped arm. Every reservation is all-or-nothing and
// idempotent for the same geometry, as in the callee seams.
//
// A second call on the same backend with a different geometry (tokens, E, H, I, or the grouped flag) is
// refused before any reservation changes, because Run derives its checks from the first one. The same
// geometry is an idempotent no-op.
func (c *cudaBackend) V41PrefillRoutedPrepare(maxTokens, E, H, I, maxBlobBytes, slabBytes int) error {
	if maxTokens <= 0 || E <= 0 || H <= 0 || I <= 0 || maxBlobBytes <= 0 {
		return fmt.Errorf("compute: cuda V4.1 prefill routed prepare refused tokens=%d E=%d H=%d I=%d blob=%d", maxTokens, E, H, I, maxBlobBytes)
	}
	grouped := slabBytes > 0
	want := cudaV41RoutedPrepared{tokens: maxTokens, E: E, H: H, I: I, grouped: grouped}
	cudaMu.Lock()
	prev := c.v41Routed
	cudaMu.Unlock()
	if prev.tokens > 0 && prev != want {
		return fmt.Errorf("compute: cuda V4.1 prefill routed prepare refused geometry change: prepared tokens=%d E=%d H=%d I=%d grouped=%v, got tokens=%d E=%d H=%d I=%d grouped=%v",
			prev.tokens, prev.E, prev.H, prev.I, prev.grouped, maxTokens, E, H, I, grouped)
	}
	if err := c.V41PrefillStageReserve(maxBlobBytes, H*I*2); err != nil {
		return err
	}
	if err := c.V41PrefillRoutedReserve(maxTokens, H, I); err != nil {
		return err
	}
	if grouped {
		if err := c.V41PrefillRoutedGroupedReserve(maxTokens, E, H, I, slabBytes); err != nil {
			return err
		}
	}
	cudaMu.Lock()
	defer cudaMu.Unlock()
	c.v41Routed = want
	return nil
}

// V41PrefillRoutedStage issues the async staging of one layer's packed blob and returns a *V41PrefillStageTicket.
func (c *cudaBackend) V41PrefillRoutedStage(blob []byte) (any, error) {
	t, err := c.V41PrefillStageUpload(blob)
	if err != nil {
		return nil, err
	}
	return &t, nil
}

// V41PrefillRoutedRelease ends the staging slot named by handle. A nil handle, or a ticket already
// released, is a no-op.
func (c *cudaBackend) V41PrefillRoutedRelease(handle any) error {
	if handle == nil {
		return nil
	}
	t, ok := handle.(*V41PrefillStageTicket)
	if !ok || t == nil {
		return fmt.Errorf("compute: cuda V4.1 prefill routed release refused foreign handle %T", handle)
	}
	if !t.live {
		return nil
	}
	return c.V41PrefillStageRelease(t)
}

// V41PrefillRoutedRun contracts one window of T tokens through the staged layer named by handle. x is the
// window's normalized hidden rows [T*H] row-major f32. The result is the weighted routed sum [T*H]
// row-major f32, read back to the host. It returns ErrV41PrefillFP16Fallback when the device fp16 range
// guard trips, so the caller runs the per-projection arm for that layer.
func (c *cudaBackend) V41PrefillRoutedRun(handle any, dt Dtype, H, I, T, E int, x []float32, groups V41RoutedGroups, limit float32) ([]float32, error) {
	t, ok := handle.(*V41PrefillStageTicket)
	if !ok || t == nil || !t.live {
		return nil, fmt.Errorf("compute: cuda V4.1 prefill routed run refused: no live staged handle")
	}
	if T <= 0 || H <= 0 || I <= 0 || E <= 0 || len(x) != T*H {
		return nil, fmt.Errorf("compute: cuda V4.1 prefill routed run refused geometry T=%d H=%d I=%d E=%d x=%d", T, H, I, E, len(x))
	}
	cudaMu.Lock()
	prep := c.v41Routed
	cudaMu.Unlock()
	if prep.tokens <= 0 {
		return nil, fmt.Errorf("compute: cuda V4.1 prefill routed run refused: V41PrefillRoutedPrepare not called")
	}
	if H != prep.H || I != prep.I || E != prep.E {
		return nil, fmt.Errorf("compute: cuda V4.1 prefill routed run refused: geometry H=%d I=%d E=%d differs from prepared H=%d I=%d E=%d",
			H, I, E, prep.H, prep.I, prep.E)
	}
	if T > prep.tokens {
		return nil, fmt.Errorf("%w: compute: cuda V4.1 prefill routed run window T=%d exceeds prepared tokens=%d", ErrV41PrefillCapacity, T, prep.tokens)
	}
	if len(groups.Rows) == 0 || len(groups.Experts) == 0 {
		return make([]float32, T*H), nil
	}
	grouped := prep.grouped && len(groups.Experts) >= v41PrefillGroupedMinExperts
	xT := c.v41PrefillRoutedUpload(x)
	rowsT := c.v41PrefillRoutedUpload(groups.Rows)
	weightsT := c.v41PrefillRoutedUpload(groups.Weights)
	var y Tensor
	var err error
	if grouped {
		y, err = c.V41PrefillRoutedLayerGrouped(*t, dt, H, I, T, E, xT, rowsT, weightsT, groups, limit)
	} else {
		y, err = c.V41PrefillRoutedLayer(*t, dt, H, I, T, E, xT, rowsT, weightsT, groups, limit)
	}
	if err != nil {
		return nil, err
	}
	return c.Read(y), nil
}

// v41PrefillRoutedUpload copies host f32 data into a transient device tensor, synchronously, under cudaMu.
// A refused copy panics as the other device uploads do.
func (c *cudaBackend) v41PrefillRoutedUpload(data []float32) Tensor {
	cudaMu.Lock()
	defer cudaMu.Unlock()
	t, b := c.devTr([]int{len(data)}, F32)
	if len(data) > 0 {
		if st := C.fcuda_h2d_checked(b.ptr, unsafe.Pointer(&data[0]), C.size_t(len(data)*F32.Bytes())); st != 0 {
			panic(fmt.Sprintf("compute: cuda V4.1 prefill routed upload refused (status %d, %d floats)", int(st), len(data)))
		}
	}
	return t
}
