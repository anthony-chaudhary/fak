//go:build cuda && cgo

package compute

// cuda_v41_q8c.go - Go entry for the DS4.1 routed-expert q8 integer-exact device contract
// (cuda/v41_q8c_mmid.cuh, ticket ds41-device-q8-contract-20261201). Default off: the caller
// selects this path only when FAK_V41_Q8_CONTRACT=1, and the default greedy path never reaches it.
//
// One call runs a routed MoE layer for T rows and K picks: gate+up fused with SwiGLU in one
// launch over all picks and rows, then the down projection with the weighted sum, all on device.
// No host synchronization happens inside the call. The caller holds cudaMu and owns every pointer.

/*
#include <stdint.h>
#include <stddef.h>

extern int fcuda_v41q8c_mmid(int fmt, const uint8_t *dWg, const uint8_t *dWu, const uint8_t *dWd,
	size_t estride_gu, size_t estride_d, int hidden, int ff, int K, int T, int n_expert,
	const float *dX, const int *dIds, const float *dPW, float swiglu_limit,
	float *dScratchQD, signed char *dScratchQQ, float *dH, float *dHQD,
	signed char *dHQQ, float *dOut);
extern int fcuda_v41q8c_mmid_pt(int fmt, const uint8_t *const *dTg, const uint8_t *const *dTu,
	const uint8_t *const *dTd, int hidden, int ff, int K, int T, int n_expert,
	const float *dX, const int *dIds, const float *dPW, float swiglu_limit,
	float *dScratchQD, signed char *dScratchQQ, float *dH, float *dHQD,
	signed char *dHQQ, float *dOut);
// The quantize and rowdot stages are separate exports so a device witness can drive one stage;
// their prototypes live here so the ABI parity check sees one seam for every q8c export.
extern int fcuda_v41q8c_mmid_ref(int fmt, const uint8_t *dWg, const uint8_t *dWu, const uint8_t *dWd,
	size_t estride_gu, size_t estride_d, int hidden, int ff, int K, int T, int n_expert,
	const float *dX, const int *dIds, const float *dPW, float swiglu_limit,
	float *dScratchQD, signed char *dScratchQQ, float *dH, float *dHQD,
	signed char *dHQQ, float *dOut);
extern int fcuda_v41q8c_quantize(const float *dX, int nblk, float *dQD, signed char *dQQ);
extern int fcuda_v41q8c_rowdot(int fmt, const uint8_t *dW, int nb, int rows, int T, const float *dQD,
	const signed char *dQQ, float *dOut);
*/
import "C"

import (
	"fmt"
	"os"
	"unsafe"
)

// V41Q8CFormat selects the expert weight dtype. Values match the device fmt codes.
type V41Q8CFormat int

const (
	V41Q8CIQ2XXS V41Q8CFormat = 0
	V41Q8CIQ2XS  V41Q8CFormat = 1
	V41Q8CIQ1M   V41Q8CFormat = 2
)

// cudaV41Q8CEnabled reports whether the q8 integer-exact device contract is selected.
func cudaV41Q8CEnabled() bool { return os.Getenv("FAK_V41_Q8_CONTRACT") == "1" }

// cudaV41Q8CArgs carries the device buffers for one routed layer. Expert e of the gate, up
// and down stacks starts at e*EstrideGU / e*EstrideD bytes.
type cudaV41Q8CArgs struct {
	Fmt                 V41Q8CFormat
	Wg, Wu, Wd          unsafe.Pointer
	EstrideGU, EstrideD uintptr
	Hidden, FF, K, T    int
	NExpert             int            // router ids >= NExpert are treated as zero contribution on device
	X, Ids, PW          unsafe.Pointer // f32 [T][Hidden], i32 [T*K], f32 [T*K]
	SwigluLimit         float32        // <= 0 disables the clamp
	ScratchQD           unsafe.Pointer // f32 [T*Hidden/256]
	ScratchQQ           unsafe.Pointer // i8  [T*Hidden]
	H                   unsafe.Pointer // f32 [T*K*FF]
	HQD                 unsafe.Pointer // f32 [T*K*FF/256]
	HQQ                 unsafe.Pointer // i8  [T*K*FF]
	Out                 unsafe.Pointer // f32 [T*Hidden]
}

// cudaV41Q8CMMID launches one routed MoE layer on the device with no host synchronization.
// Caller holds cudaMu.
func cudaV41Q8CMMID(a cudaV41Q8CArgs) error {
	rc := C.fcuda_v41q8c_mmid(
		C.int(a.Fmt),
		(*C.uint8_t)(a.Wg), (*C.uint8_t)(a.Wu), (*C.uint8_t)(a.Wd),
		C.size_t(a.EstrideGU), C.size_t(a.EstrideD),
		C.int(a.Hidden), C.int(a.FF), C.int(a.K), C.int(a.T), C.int(a.NExpert),
		(*C.float)(a.X), (*C.int)(a.Ids), (*C.float)(a.PW), C.float(a.SwigluLimit),
		(*C.float)(a.ScratchQD), (*C.schar)(a.ScratchQQ),
		(*C.float)(a.H), (*C.float)(a.HQD), (*C.schar)(a.HQQ),
		(*C.float)(a.Out),
	)
	if rc != 0 {
		return &CUDAOpError{
			Op:    "MatMul",
			Site:  "v41-q8c-mmid",
			Msg:   fmt.Sprintf("v41 q8 contract MMID launch failed (rc=%d; 1 = invalid geometry)", int(rc)),
			Class: MemoryActivation,
		}
	}
	return nil
}

// V41Q8CLayerArgs is the exported form of the device buffers for one routed layer, for the
// model-side q8 dispatch (ds41-hybrid-serve-20261202 W3). Field meaning matches cudaV41Q8CArgs.
type V41Q8CLayerArgs = cudaV41Q8CArgs

// V41Q8CMMIDLayerPtrs is V41Q8CMMIDLayer over per-expert device pointer tables. a.Wg, a.Wu and
// a.Wd are device arrays of NExpert pointers (gate, up, down base address per expert, each read
// as the expert's own projection); EstrideGU and EstrideD are ignored. Takes cudaMu itself.
func V41Q8CMMIDLayerPtrs(a V41Q8CLayerArgs) error {
	cudaMu.Lock()
	defer cudaMu.Unlock()
	rc := C.fcuda_v41q8c_mmid_pt(
		C.int(a.Fmt),
		(**C.uint8_t)(a.Wg), (**C.uint8_t)(a.Wu), (**C.uint8_t)(a.Wd),
		C.int(a.Hidden), C.int(a.FF), C.int(a.K), C.int(a.T), C.int(a.NExpert),
		(*C.float)(a.X), (*C.int)(a.Ids), (*C.float)(a.PW), C.float(a.SwigluLimit),
		(*C.float)(a.ScratchQD), (*C.schar)(a.ScratchQQ),
		(*C.float)(a.H), (*C.float)(a.HQD), (*C.schar)(a.HQQ),
		(*C.float)(a.Out),
	)
	if rc != 0 {
		return &CUDAOpError{
			Op:    "MatMul",
			Site:  "v41-q8c-mmid-ptrs",
			Msg:   fmt.Sprintf("v41 q8 contract MMID pointer-table launch failed (rc=%d; 1 = invalid geometry)", int(rc)),
			Class: MemoryActivation,
		}
	}
	return nil
}

// V41Q8CMMIDLayer runs one routed MoE layer under the q8 contract in one device call. It takes
// cudaMu itself, so callers outside this package need no lock. The caller owns every pointer
// and must keep the buffers alive until the call returns.
func V41Q8CMMIDLayer(a V41Q8CLayerArgs) error {
	cudaMu.Lock()
	defer cudaMu.Unlock()
	return cudaV41Q8CMMID(a)
}
