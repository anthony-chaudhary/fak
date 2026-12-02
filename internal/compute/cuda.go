//go:build cuda && cgo

// cuda.go — the cgo wrapper that registers a CUDA device backend into the compute
// registry. It is compiled ONLY under `-tags cuda`; the default `go build ./cmd/fak`
// excludes it entirely, so the shipped artifact stays one pure-Go binary (DIRECTION.md
// rule 1 + reviewer check 3). When linked, it self-registers an *Approx* backend named
// "cuda" that the registry hands out via Pick("cuda") / FAK_BACKEND=cuda; the Reference
// (cpu-ref) stays the Default, so nothing silently runs on the GPU.
//
// Every method delegates to the flat C ABI in cuda_backend.h (implemented by
// cuda_kernels.cu, compiled offline by nvcc into libfakcuda.a). The Go side re-validates
// shapes and owns the Tensor type; the C side carries only device pointers + shapes — a
// seam that carries data, never trust.
//
// Build (WSL, no sudo; see fak-dev build-cuda legacy):
//   nvcc -O3 -gencode arch=compute_120f,code=sm_120f -c cuda_kernels.cu -o cuda_kernels.o
//   (Blackwell consumer; use -gencode arch=compute_89,code=sm_89 on Ada. Plain
//   -arch=sm_120 compiles the FP4/NVFP4 kernels empty. sm_120f needs CUDA 12.9+.)
//   ar rcs libfakcuda.a cuda_kernels.o
//   CGO_CFLAGS="-I$CUDA_HOME/include" \
//   CGO_LDFLAGS="-L$PWD -L$CUDA_HOME/lib64 -Wl,-rpath,$CUDA_HOME/lib64 -Wl,-rpath,/usr/lib/wsl/lib" \
//   go build -tags cuda ./...

package compute

/*
#cgo CFLAGS: -I${SRCDIR}
#cgo LDFLAGS: -L${SRCDIR} -lfakcuda -lcudart -lcublas -lcublasLt -lstdc++ -lm
#include <stdlib.h>
#include "cuda_backend.h"
#include "cuda_kv_precision.h"
#include <stdint.h>
// Always-on device-work counters (cuda/kernel_profile.cuh; fold in cuda_device_work.go).
extern void fcuda_dw_counters(uint64_t *out, int n);
extern int fcuda_dw_site_rows(uint32_t *site, uint32_t *stage, uint64_t *syncs, uint64_t *wait_ns, uint64_t *d2h, int cap);
extern const char *fcuda_dw_stage_name(uint32_t id);
// Checked retained-IQ2 sequence ABI. These declarations and calls are enrolled
// by tools/cuda_abi_parity.py; definitions live in cuda/iq_gemv.cuh.
extern int fcuda_qwen35_iq2_sequence_checked_f32(const uint8_t *w, const float *x,
    float *y, int out, int in, int tokens, int xs);
extern int fcuda_qwen35_iq2_sequence_fence(void);
extern void fcuda_qwen35_iq2_sequence_retirement_failed(int status);
*/
import "C"

import (
	"fmt"
	"math"
	"os"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"
	"unsafe"

	"github.com/anthony-chaudhary/fak/internal/computetrace"
)

// cudaMu serializes all device ops: the cuBLAS handle and the single default stream are
// not safe under concurrent use, and this first backend favors obvious correctness over
// intra-backend concurrency (the async/stream seam is a tracked follow-up).
var cudaMu sync.Mutex

// cudaKernelProfileOn is set once at init when the shim read FAK_CUDA_TIMESTAMP_PROFILE=1
// (cuda_profile.go). It forces GraphBegin off, so capture never records the profile's events.
var cudaKernelProfileOn bool

// graphEnabled gates the reusable CUDA-graph decode path (FAK_CUDA_GRAPH=1, or a host's
// EnableCUDAGraph). The path ships: it instantiates one exec and patches each later token's
// capture in with cudaGraphExecUpdate (7.5 -> 119-120 tok/s on SmolLM2-135M under WSL2,
// GPU.md §3b). It stays OFF by default until graph replay shows bit-exact parity and no
// tok/s regression on CUDA 13.x hardware (P-06, fak#13985): a sm_80 native-Linux run
// measured 56.6 off vs 55.7 on, and #4370 records a CUDA 13.0 graph/eager divergence. When
// on, only a capture-eligible session preallocates its fixed-capacity KV (GraphKVPreallocFor),
// sized to the host's resolved context by SetCUDAGraphKVCapacity.
var graphEnabled bool

// cudaGraphReplays counts graph replays whose fence completed, so a hardware witness can
// prove a graph-enabled run actually replayed instead of comparing eager with eager.
var cudaGraphReplays atomic.Uint64

// tf32Enabled gates the TF32 tensor-core math mode for the f32 SGEMM path (FAK_CUDA_TF32=1,
// Lever 4 of the H100-KERNEL-5X-ROADMAP). OFF by default so the witnessed device-vs-cpuref cosine
// floors hold unchanged on the pedantic FP32-core path; when on, the f32 prefill GEMMs route
// through Hopper/Ampere tensor cores at TF32 input precision (F32 accumulate) for a large
// compute-bound prefill speedup at a small, disclosed mantissa-only precision cost. Read once at
// init() from the env; a host may flip it post-init via EnableCUDATF32() (tf32_cuda.go). Applied
// through applyCUDATF32 so both entry points share the single cuBLAS handle mutation.
var tf32Enabled bool

// applyCUDATF32 pushes tf32Enabled down to the cuBLAS handle (fcuda_set_tf32). No-op-safe before
// the device is registered (fcuda_set_tf32 itself guards a nil handle), so init() and a post-init
// EnableCUDATF32() can both call it unconditionally. The handle mutation is serialized by cudaMu
// — the same mutex every device call already holds — so a concurrent forward never races the mode
// flip.
func applyCUDATF32() {
	cudaMu.Lock()
	defer cudaMu.Unlock()
	if tf32Enabled {
		C.fcuda_set_tf32(1)
	} else {
		C.fcuda_set_tf32(0)
	}
}

// Context creation, the cuBLAS handle, the workspace and the arm probes cost a few hundred
// ms, so they run on first registry read (or StartBackendInit) instead of before main.
func init() { registerDeferred(startCUDABackend) }

// startCUDABackend brings the device up and returns the backend to register, or nil when
// no CUDA device is reachable so cpu-ref stays the only backend.
func startCUDABackend() Backend {
	var name [256]C.char
	var sm C.int
	var total C.size_t
	if C.fcuda_init(&name[0], 256, &sm, &total) != 0 {
		return nil
	}
	graphEnabled = os.Getenv("FAK_CUDA_GRAPH") == "1"
	// Typed device receipt (ticket rtx5090-sm120-detection-receipt): capture the raw init facts
	// here, thin, and hand them to the pure mapper in cuda_device_receipt.go. The receipt keeps
	// the device name fcuda_init used to discard, adds the driver version, wires in the
	// native/JIT/uncovered coverage verdict, and records every tracked arm's admission — enabled
	// or explicitly refused-with-reason, never silently downgraded.
	cudaDev = &cudaBackend{
		name:        "cuda",
		tier:        "sm_" + itoaC(int(sm)),
		totalMem:    int64(total), // KEEP the device VRAM total — it used to be read and discarded
		budgetBytes: cudaBudgetBytes(int64(total)),
		faultLatch:  NewDeviceFaultLatch("cuda", cudaFaultReconstructBudget),
		receipt: BuildCUDADeviceReceipt(CUDADeviceInitFacts{
			DeviceName:    C.GoString(&name[0]),
			Major:         int(sm) / 10,
			Minor:         int(sm) % 10,
			TotalMemBytes: int64(total),
			DriverVersion: captureCUDADriverVersion(),
		}, CUDABuildArches{}),
	}
	RegisterDeviceWorkReader("cuda", readCUDADeviceWork)
	initCUDAQ4KPrefillArm(int(sm))
	initCUDAQ4KDecodeArm()
	initCUDAQ6KPrefillArm(int(sm))
	initCUDAInk2PNVFP4W4A4()
	if C.fcuda_ts_enabled() != 0 {
		installCUDAKernelProfile()
	}
	// Apply the TF32 tensor-core math mode from the env now that fcuda_init has created the
	// cuBLAS handle (Lever 4). Default-off, so a run that does not set FAK_CUDA_TF32 keeps the
	// pedantic FP32-core path and its witnessed cosine floors; a host can still flip it later
	// via EnableCUDATF32().
	tf32Enabled = os.Getenv("FAK_CUDA_TF32") == "1"
	applyCUDATF32()
	return cudaDev
}

// captureCUDADriverVersion asks the CUDA runtime for the driver version via cudaDriverGetVersion
// and formats it as "major.minor[.patch]". It degrades to "" when the driver cannot answer, so
// the receipt reports an unknown driver instead of failing init — the receipt is a surface,
// never a gate. Safe to call here: fcuda_init already selected device 0 and loaded the driver.
func captureCUDADriverVersion() string {
	var ver C.int
	if C.fcuda_driver_get_version(&ver) != 0 {
		return ""
	}
	return formatCUDADriverVersion(int(ver))
}

// installCUDAKernelProfile creates the event ring and registers the "cuda" kernel profile
// reader. The reader is registered even when the ring fails (the shim says so on stderr),
// so an opted-in process reads the profile as unavailable rather than as off; with the
// profile off nothing registers.
func installCUDAKernelProfile() {
	cudaKernelProfileOn = true
	C.fcuda_ts_init()
	RegisterKernelProfileReader("cuda", readCUDAKernelProfile)
}

// readCUDAKernelProfile holds cudaMu: the shim's fold is plain state that every launch
// mutates, and the snapshot drains the pending event pairs first.
func readCUDAKernelProfile() (KernelProfile, bool) {
	cudaMu.Lock()
	defer cudaMu.Unlock()
	var tot C.fak_cuda_ts_totals
	n := int(C.fcuda_ts_snapshot(&tot, nil, 0))
	raw := make([]C.fak_cuda_ts_row, max(n, 0))
	if n > 0 && int(C.fcuda_ts_snapshot(&tot, &raw[0], C.int(n))) != n {
		return KernelProfile{}, false
	}
	rows := make([]cudaTSRow, len(raw))
	for i, r := range raw {
		rows[i] = cudaTSRow{Kid: uint32(r.kid), GX: uint32(r.gx), GY: uint32(r.gy), Calls: uint64(r.calls), NS: float64(r.ns)}
	}
	return cudaKernelProfileFromShim(cudaTSTotals{
		Enabled: tot.enabled != 0, Usable: tot.usable != 0, InitTried: tot.init_tried != 0,
		Batches: uint64(tot.batches), Ops: uint64(tot.ops), Truncated: uint64(tot.truncated),
		UntimedCompute: uint64(tot.untimed_compute), UntimedTransfer: uint64(tot.untimed_transfer),
		BarriersElided: uint64(tot.barriers_elided), GPUNS: float64(tot.gpu_ns), WallNS: float64(tot.wall_ns),
	}, n, rows, func(kid uint32) string { return C.GoString(C.fcuda_ts_kernel_name(C.uint32_t(kid))) })
}

// readCUDADeviceWork reads the shim's always-on atomics without cudaMu, so a scrape or
// decode-loop sample never waits behind an in-flight launch or sync. The cell table can grow
// between the size and fill calls; the loop retries with room to spare.
func readCUDADeviceWork() DeviceWork {
	var counters [cudaDWCounterCount]C.uint64_t
	C.fcuda_dw_counters(&counters[0], C.int(len(counters)))
	var raw [cudaDWCounterCount]uint64
	for i, v := range counters {
		raw[i] = uint64(v)
	}
	n := int(C.fcuda_dw_site_rows(nil, nil, nil, nil, nil, 0))
	for {
		capRows := n + 8
		ids := make([]C.uint32_t, 2*capRows)
		vals := make([]C.uint64_t, 3*capRows)
		n = int(C.fcuda_dw_site_rows(&ids[0], &ids[capRows], &vals[0], &vals[capRows], &vals[2*capRows], C.int(capRows)))
		if n > capRows {
			continue
		}
		cells := make([]cudaSyncCell, n)
		for i := range cells {
			cells[i] = cudaSyncCell{
				Site: uint32(ids[i]), Stage: uint32(ids[capRows+i]),
				Syncs: uint64(vals[i]), WaitNS: uint64(vals[capRows+i]), D2HBytes: uint64(vals[2*capRows+i]),
			}
		}
		return cudaDeviceWorkFromShim(raw, n, cells, func(id uint32) string {
			return C.GoString(C.fcuda_dw_stage_name(C.uint32_t(id)))
		})
	}
}

// Recycle returns every transient op-output buffer allocated since the last Recycle to the
// pooled allocator. The HAL calls it at each token boundary (after Read), where all
// intermediates are dead — the KV cache has already copied what it keeps, and weights are
// cached separately via Upload (never transient). cpu-ref has no Recycle, so this is a
// device-only fast path the HAL probes for.
func (c *cudaBackend) Recycle() {
	cudaMu.Lock()
	defer cudaMu.Unlock()
	if cudaQ56KMMVQReleaseBlocked() {
		return
	}
	if cudaQ4KAsyncReleaseBlockedLocked() {
		return
	} // preserve primary failure
	cudaV41CompressorDrainLocked(c)
	cudaQ4KAsyncRequireDrainLocked(c)
	if cudaKernelProfileOn {
		C.fcuda_ts_boundary() // token boundary: resolve this token's event pairs
		// Timing APIs can surface an earlier asynchronous fault. Native free
		// refuses a newly terminal stream, so preserve every Go root as well.
		if cudaQ56KMMVQReleaseBlocked() {
			return
		}
	}
	for _, b := range c.transient {
		if b.ptr != nil && !b.graphOncePinned {
			c.graphOnceFreeDependencyLocked(b)
			C.fcuda_free(b.ptr)
			b.ptr = nil
		}
	}
	clear(c.transient) // drop the handles so recycled cudaBufs are not kept reachable
	c.transient = c.transient[:0]
}

// compactTransientLocked drops transients already freed (ptr == nil), so a long prompt's
// per-op handles do not accumulate until the request's Recycle. Caller holds cudaMu.
func (c *cudaBackend) compactTransientLocked() {
	kept := c.transient[:0]
	for _, b := range c.transient {
		if b != nil && b.ptr != nil {
			kept = append(kept, b)
		}
	}
	clear(c.transient[len(kept):])
	c.transient = kept
}

// releaseTransientBuffers immediately returns an operation-owned subset of
// transients to the C-side pool and detaches it from the later Recycle sweep.
// The caller holds cudaMu and has already fenced/drained any kernel that may
// still reference the buffers.
func (c *cudaBackend) releaseTransientBuffers(buffers []*cudaBuf) {
	// A selected Q56 failed drain retains both native storage and Go owners.
	if cudaQ56KMMVQReleaseBlocked() {
		return
	}
	if len(buffers) == 0 {
		return
	}
	if cudaQ4KAsyncReleaseBlockedLocked() {
		return
	}
	cudaQ4KAsyncRequireDrainLocked(c)
	for _, target := range buffers {
		if target != nil && target.ptr != nil && !target.graphOncePinned {
			if cudaV41CompressorDeferFreeLocked(c, target) {
				continue
			}
			c.graphOnceFreeDependencyLocked(target)
			C.fcuda_free(target.ptr)
			target.ptr = nil
		}
	}
	kept := c.transient[:0]
	for _, live := range c.transient {
		release := false
		for _, target := range buffers {
			if live == target && cudaV41CompressorPendingIndex(target) < 0 {
				release = true
				break
			}
		}
		if !release {
			kept = append(kept, live)
		}
	}
	clear(c.transient[len(kept):])
	c.transient = kept
}

// cudaAllocationCountsForTest is the allocation witness for failure-path tests.
// live counts C-side allocations currently checked out of the pool; transient
// counts Go handles awaiting Recycle. Both are read under the allocator mutex so
// one assertion observes a coherent instant.
func (c *cudaBackend) cudaAllocationCountsForTest() (transient, live int) {
	cudaMu.Lock()
	defer cudaMu.Unlock()
	return len(c.transient), int(C.fcuda_live_allocations())
}

// TrimLarge frees cached allocator buckets larger than maxKeepBytes while preserving the
// small-buffer pool that makes steady-state decode cheap. GLM-DSA's sparse-attention gather
// creates large, one-off selK/selV buffers whose exact sizes grow with context; keeping one
// bucket per position can consume multiple GB on the largest sweeps.
func (c *cudaBackend) TrimLarge(maxKeepBytes int) {
	if maxKeepBytes < 0 {
		maxKeepBytes = 0
	}
	cudaMu.Lock()
	defer cudaMu.Unlock()
	if status := int(C.fcuda_trim_pool_large_checked(C.size_t(maxKeepBytes))); status != 0 {
		var cause error
		if fault := c.faultLatch.Observe(DeviceFaultExecution, "trim-pool", status); fault != nil {
			cause = fault
		}
		panic(&CUDAOpError{Op: "TrimLarge", Site: "trim-pool", Msg: "cached allocations retained after cleanup failure", Code: status, Err: cause})
	}
}

// GraphBegin/GraphEndLaunch capture one token's op stream into a CUDA graph and replay it
// as a single launch — the only way past the proven ~12 tok/s op-per-call WSL floor. The
// HAL calls GraphBegin after the (pre-capture) input upload, issues the layer ops (which
// the open capture records on g_stream), then GraphEndLaunch to instantiate+launch+fence
// before reading logits. The caller pins the goroutine to one OS thread for the token.
// Preconditions the HAL guarantees: pool warm (no cudaMalloc during capture) + fixed-
// capacity KV (no realloc during capture).
func (c *cudaBackend) GraphBegin() bool {
	if !graphEnabled || cudaKernelProfileOn || cudaStreamConcurrencyLimit() > 1 {
		// Per-token capture is off unless FAK_CUDA_GRAPH=1, the kernel profile times
		// the ungraphed launch stream (a capture would record its events as graph nodes),
		// and global g_exec capture is mutually exclusive with concurrent sessions (#13986).
		return false
	}
	cudaMu.Lock()
	defer cudaMu.Unlock()
	cudaV41CompressorDrainLocked(c)
	cudaQ4KAsyncRequireDrainLocked(c)
	// #969: deepen every pool bucket BEFORE opening capture. The warm forward pools one set of
	// each transient size, but a single captured decodeChain holds several same-size transients
	// (the per-layer RMSNorm outputs, etc.) live at once, so the pool can drain mid-forward and a
	// same-size devTr then misses -> cudaMalloc, illegal during capture. graphPrewarmDepth spares
	// per bucket bound the peak same-size concurrency for any realistic layer count; this runs
	// outside capture, so the cudaMalloc's here are legal and the captured forward is then served
	// entirely from the free list.
	C.fcuda_graph_prewarm(C.int(graphPrewarmDepth))
	if C.fcuda_graph_begin() == 0 {
		c.capturing = true
		return true
	}
	return false
}

// graphPrewarmDepth is the spare-buffer headroom per pool size class seeded before each capture.
// The peak same-size live transient count in one decode forward scales with layer count (a couple
// per layer); 128 comfortably covers deep models while costing only a few hundred bytes × 128 per
// distinct small size — negligible VRAM, paid once per token boundary and almost entirely reused.
const graphPrewarmDepth = 128

// GraphEndLaunch instantiates, launches, and fences the captured CUDA graph for
// the token — the replay half of GraphBegin.
func (c *cudaBackend) GraphEndLaunch() {
	cudaMu.Lock()
	defer cudaMu.Unlock()
	c.capturing = false
	if code := int(C.fcuda_graph_end_launch()); code != 0 {
		C.fcuda_graph_reset()
		err := graphEndLaunchError(code)
		if code == graphFenceFailed {
			// An asynchronous fault inside the replayed graph (for example a captured GDN
			// decode) surfaces here; latch it so later operations refuse the suspect context.
			c.faultLatch.Observe(DeviceFaultExecution, err.Site, code)
		}
		panic(err)
	}
	cudaGraphReplays.Add(1)
}

// Qwen35GDNCaptureLegal reports that fcuda_qwen35_gdn_decode_f32 skips its in-op stream
// synchronize while a capture is open, so a hybrid decode step can be captured and its
// asynchronous faults surface at the graph fence (GraphEndLaunch).
func (c *cudaBackend) Qwen35GDNCaptureLegal() bool { return true }

// GraphReset drops the kept exec graph so a new session captures fresh (the exec is bound
// to one session's buffer addresses). The HAL calls it at NewBackendSession.
func (c *cudaBackend) GraphReset() {
	c.GraphOnceInvalidate()
	if !graphEnabled {
		return
	}
	cudaMu.Lock()
	defer cudaMu.Unlock()
	c.capturing = false
	C.fcuda_graph_reset()
}

// GraphAbort ends and DISCARDS an open stream capture without instantiating or launching it.
// The HAL calls it on its panic path (a capture left open because something unwound past
// GraphEndLaunch). It clears the stream's capture state so the next op — and the next request
// — runs normally instead of failing "operation not permitted while capturing" forever.
func (c *cudaBackend) GraphAbort() {
	cudaMu.Lock()
	defer cudaMu.Unlock()
	c.capturing = false
	C.fcuda_graph_abort()
}

// IsCapturing reports whether a CUDA graph capture is currently open on g_stream (#10716).
// Constant and parameter uploads consult this to bypass host-side skip caching.
func (c *cudaBackend) IsCapturing() bool {
	if c == nil {
		return false
	}
	cudaMu.Lock()
	defer cudaMu.Unlock()
	return c.capturing
}

// UploadConstantParam uploads parameter or constant float32 data into dst. Under
// stream capture (c.capturing is true), the upload is emitted unconditionally so
// that replayed graph executions are self-contained and contain every parameter
// assignment. Outside capture, uploads with matching paramKey may be elided (#10716).
func (c *cudaBackend) UploadConstantParam(dst Tensor, data []float32, paramKey uint64, lastUploaded *uint64) {
	cudaMu.Lock()
	defer cudaMu.Unlock()
	if !c.capturing && lastUploaded != nil && *lastUploaded == paramKey {
		return
	}
	if len(data) == 0 {
		if lastUploaded != nil {
			*lastUploaded = paramKey
		}
		return
	}
	buf := c.cudaBufForSubmit(dst)
	nbytes := len(data) * F32.Bytes()
	if nbytes > buf.n {
		panic(&CUDAOpError{
			Op:    "UploadConstantParam",
			Site:  "upload-constant-param",
			Msg:   "UploadConstantParam destination buffer too small",
			Class: buf.class,
		})
	}
	C.fcuda_h2d(buf.ptr, unsafe.Pointer(&data[0]), C.size_t(nbytes))
	if lastUploaded != nil {
		*lastUploaded = paramKey
	}
}

// DeviceMemory reports CUDA VRAM total plus the current free bytes from cudaMemGetInfo.
// If the runtime cannot provide a fresh snapshot, it preserves the capacity contract by
// returning the init-time total with free=FreeUnknown rather than failing closed.
func (c *cudaBackend) DeviceMemory() (total, free int64, known bool) {
	if c == nil || c.totalMem <= 0 {
		return 0, FreeUnknown, false
	}
	cudaMu.Lock()
	defer cudaMu.Unlock()
	var freeMem C.size_t
	var totalMem C.size_t
	if C.fcuda_mem_info(&freeMem, &totalMem) == 0 && totalMem > 0 {
		return uint64ToCapInt64(uint64(totalMem)), uint64ToCapInt64(uint64(freeMem)), true
	}
	return c.totalMem, FreeUnknown, true
}

// ---- primitives -----------------------------------------------------------------

func (c *cudaBackend) cf(t Tensor) *C.float {
	return (*C.float)(c.cudaBufForSubmit(t).ptr)
}

// cptr is the raw device pointer (void*), for dtypes whose element type is not *C.float — the
// F16 weight buffer (__half) the HGEMM path reads.
func (c *cudaBackend) cptr(t Tensor) unsafe.Pointer {
	return c.cudaBufForSubmit(t).ptr
}

// colMajorFlag reports w's HGEMM layout selector: 1 when the weight was transpose-repacked to
// column-major at H2D (op_N), 0 for the row-major SGEMM recipe (op_T).
func colMajorFlag(w Tensor) C.int {
	if w.Layout == ColMajor {
		return 1
	}
	return 0
}

// SupportsDeviceWeightDtype reports the exact dtype set cudaBackend.MatMul has a case
// for, matching that switch: F32, F16, Q8_0, Q4_K, Q5_K, Q6_K, Q2_0, Q2_K, Q3_K, IQ4_XS and NVFP4. Every other
// dtype falls to the switch's CUDAOpError default, so it is reported false here.
func (c *cudaBackend) SupportsDeviceWeightDtype(dt Dtype) bool {
	return cudaDeviceWeightDtypeSupported(dt)
}

const cudaNVFP4IntMax = int(^uint32(0) >> 1)

type cudaNVFP4ResidentMeta struct {
	buf              *cudaBuf
	packedBytes      int
	linearScaleBytes int
	globalScale      float32
	linearScale      unsafe.Pointer
}

// checkedCUDANVFP4Resident validates only the canonical packed-plus-linear
// resident contract shared by W4A16 and explicit W4A4. Lt tiled geometry is
// intentionally absent here so ordinary uploads retain their original shape.
func (c *cudaBackend) checkedCUDANVFP4Resident(t Tensor) (cudaNVFP4ResidentMeta, error) {
	if t.Backend() != c || t.Dtype != NVFP4 || t.Layout != RowMajor {
		return cudaNVFP4ResidentMeta{}, fmt.Errorf("%w: requires an owned row-major NVFP4 tensor", ErrNVFP4Shape)
	}
	packedBytes, linearBytes, err := nvfp4PayloadShape(t.Shape)
	if err != nil {
		return cudaNVFP4ResidentMeta{}, err
	}
	q := t.Quant
	if q == nil || q.Block != NVFP4BlockSize || q.Axis != 2 || q.Bits != 4 ||
		!q.Symmetric || q.StaticAct || len(q.ZeroPoint) != 0 || len(q.Scale) != 1 {
		return cudaNVFP4ResidentMeta{}, fmt.Errorf("%w: invalid CUDA NVFP4 quantization metadata", ErrNVFP4Scale)
	}
	global := q.Scale[0]
	if !nvfp4Finite(global) || global < 0 {
		return cudaNVFP4ResidentMeta{}, fmt.Errorf("%w: tensor scale must be finite and non-negative", ErrNVFP4Scale)
	}
	b, ok := t.buf.(*cudaBuf)
	if !ok || b == nil || b.ptr == nil {
		return cudaNVFP4ResidentMeta{}, fmt.Errorf("%w: invalid resident CUDA NVFP4 payload", ErrNVFP4Shape)
	}
	linear := unsafe.Add(b.ptr, packedBytes)
	if b.view {
		if b.n != packedBytes || b.scales == nil || b.scalesN != linearBytes {
			return cudaNVFP4ResidentMeta{}, fmt.Errorf("%w: invalid CUDA NVFP4 row view", ErrNVFP4Shape)
		}
		linear = b.scales
	} else if b.n != packedBytes+linearBytes || b.scales != nil {
		return cudaNVFP4ResidentMeta{}, fmt.Errorf("%w: invalid resident CUDA NVFP4 payload", ErrNVFP4Shape)
	}
	return cudaNVFP4ResidentMeta{b, packedBytes, linearBytes, global, linear}, nil
}

func cudaNVFP4SM(tier string) (int, bool) {
	value, ok := strings.CutPrefix(tier, "sm_")
	if !ok {
		return 0, false
	}
	sm, err := strconv.Atoi(value)
	return sm, err == nil
}

func cudaNVFP4LtUnsupportedStatus(status C.int) bool {
	return status == C.FCUDA_NVFP4_LT_CAPTURE ||
		status == C.FCUDA_NVFP4_LT_COMPILE_UNSUPPORTED ||
		status == C.FCUDA_NVFP4_LT_RUNTIME_UNSUPPORTED ||
		status == C.FCUDA_NVFP4_LT_WORKSPACE_UNAVAILABLE ||
		status == C.FCUDA_NVFP4_LT_HEURISTIC_UNAVAILABLE
}

// cudaNVFP4Operands validates every host-visible part of the packed W4A16 contract before
// a pointer crosses the C ABI. Raw E4M3FN bytes were validated by NewNVFP4 and again by
// uploadNVFP4; after upload they are immutable device memory and need no host readback.
func (c *cudaBackend) cudaNVFP4Operands(w, x Tensor, rows int, batched bool) (out, in int, global float32, scales unsafe.Pointer) {
	resident, err := c.checkedCUDANVFP4Resident(w)
	if err != nil {
		panic(err)
	}
	out, in = w.Shape[0], w.Shape[1]
	global, scales = resident.globalScale, resident.linearScale
	validShape := !batched && rows == 1 && len(x.Shape) == 1 && x.Shape[0] == in
	if batched {
		validShape = rows > 0 && len(x.Shape) == 2 && x.Shape[0] == rows && x.Shape[1] == in
	}
	if !validShape || x.Dtype != F32 || x.Layout != RowMajor || x.Quant != nil {
		panic(fmt.Errorf("%w: CUDA requires matching row-major F32 activations", ErrNVFP4Input))
	}
	xb, ok := x.buf.(*cudaBuf)
	values, valuesOK := fp8Block32Product(rows, in)
	bytes, bytesOK := fp8Block32Product(values, F32.Bytes())
	outputs, outputsOK := fp8Block32Product(rows, out)
	if !ok || xb == nil || xb.ptr == nil || !valuesOK || !bytesOK || !outputsOK || xb.n != bytes ||
		out > cudaNVFP4IntMax || in > cudaNVFP4IntMax || rows > cudaNVFP4IntMax || outputs > cudaNVFP4IntMax {
		panic(fmt.Errorf("%w: invalid or unrepresentable CUDA activation payload", ErrNVFP4Input))
	}
	return out, in, global, scales
}
func (c *cudaBackend) MatMulNVFP4(w, a Tensor) (Tensor, error) {
	cudaMu.Lock()
	defer cudaMu.Unlock()
	wResident, err := c.checkedCUDANVFP4Resident(w)
	if err != nil {
		return Tensor{}, err
	}
	aResident, err := c.checkedCUDANVFP4Resident(a)
	if err != nil {
		return Tensor{}, err
	}
	out, k, rows := w.Shape[0], w.Shape[1], a.Shape[0]
	if a.Shape[1] != k || k%32 != 0 || out%4 != 0 {
		return Tensor{}, fmt.Errorf("%w: Lt W4A4 needs matching K divisible by 32 and output width divisible by 4", ErrNVFP4Shape)
	}
	count, ok := fp8Block32Product(rows, out)
	if !ok || count <= 0 || out > cudaNVFP4IntMax || k > cudaNVFP4IntMax || rows > cudaNVFP4IntMax {
		return Tensor{}, fmt.Errorf("%w: invalid or unrepresentable output shape [%d %d]", ErrNVFP4Shape, rows, out)
	}
	alpha := nvfp4RoundedF32(wResident.globalScale * aResident.globalScale)
	if !nvfp4Finite(alpha) || (wResident.globalScale != 0 && aResident.globalScale != 0 && alpha == 0) {
		return Tensor{}, fmt.Errorf("%w: invalid tensor-global product", ErrNVFP4Scale)
	}
	if c.capturing {
		return Tensor{}, fmt.Errorf("%w: CUDA graph capture is open", ErrNVFP4GEMMUnsupported)
	}
	sm, ok := cudaNVFP4SM(c.tier)
	if !ok {
		return Tensor{}, fmt.Errorf("%w: unknown CUDA architecture %q", ErrNVFP4GEMMUnsupported, c.tier)
	}
	if sm != 100 && sm != 103 && sm != 120 {
		return Tensor{}, fmt.Errorf("%w: sm_%d is not an NVFP4 cuBLASLt target", ErrNVFP4GEMMUnsupported, sm)
	}
	var libraryVersion C.size_t
	status := C.fcuda_nvfp4_w4a4_preflight(&libraryVersion)
	if status != C.FCUDA_NVFP4_LT_OK {
		if cudaNVFP4LtUnsupportedStatus(status) {
			return Tensor{}, fmt.Errorf("%w: cuBLASLt preflight status %d", ErrNVFP4GEMMUnsupported, int(status))
		}
		return Tensor{}, fmt.Errorf("cuda NVFP4 cuBLASLt preflight failed: status %d", int(status))
	}
	eligible, skipAlgo66 := nvfp4CUBLASLtPolicy(sm, int(libraryVersion))
	if !eligible {
		return Tensor{}, fmt.Errorf("%w: sm_%d with cuBLASLt %d is unqualified", ErrNVFP4GEMMUnsupported, sm, uint64(libraryVersion))
	}
	_, wScaleBytes, _, err := nvfp4ScaleLayoutGeometry(out, k/NVFP4BlockSize)
	if err != nil {
		return Tensor{}, err
	}
	_, aScaleBytes, _, err := nvfp4ScaleLayoutGeometry(rows, k/NVFP4BlockSize)
	if err != nil {
		return Tensor{}, err
	}
	nbytes, ok := fp8Block32Product(count, F32.Bytes())
	if !ok {
		return Tensor{}, fmt.Errorf("%w: output byte size overflows", ErrNVFP4Shape)
	}
	allocDevice := func(bytes int, class MemoryClass, site string) (*cudaBuf, error) {
		cls, siteID := cudaAllocTag(class, site, false)
		p := C.fcuda_malloc_tagged(C.size_t(bytes), cls, siteID)
		if p == nil {
			return nil, &DeviceAllocError{Bytes: bytes, Site: site, Class: class}
		}
		return &cudaBuf{ptr: unsafe.Pointer(p), n: bytes, class: class}, nil
	}
	yBuf, err := allocDevice(nbytes, MemoryActivation, "nvfp4-w4a4-output")
	if err != nil {
		return Tensor{}, err
	}
	wScaleBuf, err := allocDevice(wScaleBytes, MemoryScratchpad, "nvfp4-w4a4-weight-scales")
	if err != nil {
		C.fcuda_free(yBuf.ptr)
		yBuf.ptr = nil
		return Tensor{}, err
	}
	aScaleBuf, err := allocDevice(aScaleBytes, MemoryScratchpad, "nvfp4-w4a4-activation-scales")
	if err != nil {
		C.fcuda_free(wScaleBuf.ptr)
		wScaleBuf.ptr = nil
		C.fcuda_free(yBuf.ptr)
		yBuf.ptr = nil
		return Tensor{}, err
	}
	y := makeTensor(c, F32, RowMajor, []int{rows, out}, nil, yBuf)
	wLinearScale := wResident.linearScale
	aLinearScale := aResident.linearScale
	skip := C.int(0)
	if skipAlgo66 {
		skip = 1
	}
	status = C.fcuda_nvfp4_w4a4_f32(
		(*C.uint8_t)(wResident.buf.ptr), (*C.uint8_t)(wLinearScale), (*C.uint8_t)(wScaleBuf.ptr), C.size_t(wScaleBytes),
		(*C.uint8_t)(aResident.buf.ptr), (*C.uint8_t)(aLinearScale), (*C.uint8_t)(aScaleBuf.ptr), C.size_t(aScaleBytes),
		(*C.float)(yBuf.ptr), C.int(out), C.int(k), C.int(rows), C.float(alpha), skip)
	if status != C.FCUDA_NVFP4_LT_OK {
		// No Lt enqueue succeeded. Any preceding permutation work is ordered on
		// g_stream, so returning these buffers to the same-stream pool is safe.
		C.fcuda_free(aScaleBuf.ptr)
		aScaleBuf.ptr = nil
		C.fcuda_free(wScaleBuf.ptr)
		wScaleBuf.ptr = nil
		C.fcuda_free(yBuf.ptr)
		yBuf.ptr = nil
		if status == C.FCUDA_NVFP4_LT_GEOMETRY {
			return Tensor{}, fmt.Errorf("%w: cuBLASLt rejected validated geometry", ErrNVFP4Shape)
		}
		if cudaNVFP4LtUnsupportedStatus(status) {
			return Tensor{}, fmt.Errorf("%w: cuBLASLt status %d", ErrNVFP4GEMMUnsupported, int(status))
		}
		return Tensor{}, fmt.Errorf("cuda NVFP4 cuBLASLt call failed: status %d", int(status))
	}
	generation := atomic.LoadUint64(&c.fenceGen)
	for _, buffer := range []*cudaBuf{yBuf, wScaleBuf, aScaleBuf} {
		buffer.be = c
		buffer.bornGen = generation
	}
	// Retain both scale images until the normal post-fence Recycle. They cannot
	// re-enter g_pool while the asynchronous Lt enqueue may still read them.
	c.transient = append(c.transient, yBuf, wScaleBuf, aScaleBuf)
	return y, nil
}

// cudaNVFP4LtCalls is an unexported QA witness. Tests snapshot it around
// MatMulNVFP4 and synchronize by Read before asserting a one-call delta.
func (c *cudaBackend) cudaNVFP4LtCallsForTest() uint64 {
	cudaMu.Lock()
	defer cudaMu.Unlock()
	return uint64(C.fcuda_nvfp4_w4a4_lt_calls())
}

// Qualification is typed into the native archive; no request/environment switch.
// Raw metadata admission must precede cudaBufForSubmit (which can submit a peer
// compressor), tracing, and allocations. Default/P>=4 behavior is untouched.
var cudaQ56KMMVQQualification = C.fcuda_q56k_mmvq_enabled() != 0 // immutable native archive selection

func cudaQ56KMMVQReleaseBlocked() bool {
	// Keep this historical name for the shared cleanup/ownership call sites.
	// IQ2 or any other peer's failed drain freezes owners even when Q56 is off.
	// This adds a native status query to healthy default cleanup, not a fence.
	return C.fak_v41_checked_stream_terminal() != 0
}

// Caller holds cudaMu. Native launch and immediate status capture occur in one
// C call (CUDA last-error state is host-thread-local). Success only enqueues;
// failure drains before release, and an uncertain drain keeps every owner.
func (c *cudaBackend) qwen35SequenceIQ2LaunchLocked(w, x, y Tensor, tokens int) error {
	kind := 0
	if w.Dtype == IQ2_XS {
		kind = 1
	}
	wb := w.buf.(*cudaBuf)
	rc := int(C.fcuda_qwen35_iq2_sequence_checked_f32((*C.uint8_t)(wb.ptr), c.cf(x), c.cf(y), C.int(w.Shape[0]), C.int(w.Shape[1]), C.int(tokens), C.int(kind)))
	if rc == 0 {
		return nil
	}
	b := y.buf.(*cudaBuf)
	atomic.StoreUint32(&b.invalid, 1)
	var cause error
	if fault := c.faultLatch.Observe(DeviceFaultExecution, "qwen35-iq2-launch", rc); fault != nil {
		cause = fault
	}
	c.releaseTransientBuffers([]*cudaBuf{b}) // shared terminal guard retains failed drains
	return &CUDAOpError{Op: cudaQwen35IQ2SequenceOp, Site: "launch", Code: rc, Msg: "IQ2 launch refused; output withheld", Err: cause}
}

func (c *cudaBackend) qwen35SequenceIQ2FenceLocked() int {
	rc := int(C.fcuda_qwen35_iq2_sequence_fence())
	if rc != 0 {
		c.faultLatch.Observe(DeviceFaultExecution, "qwen35-iq2-fence", rc)
	}
	return rc
}

func cudaQwen35IQ2SequenceRetirementFailedLocked(status int) {
	C.fcuda_qwen35_iq2_sequence_retirement_failed(C.int(status))
}

func cudaQ56KMMVQSelected(w Tensor, p int) bool {
	return (w.Dtype == Q5_K || w.Dtype == Q6_K) && p < 4 && cudaQ56KMMVQQualification
}
func cudaQ56KMMVQRefusal(reason string) error {
	return &CUDAOpError{Op: "Q56KMMVQ", Site: "preflight", Msg: reason, Code: -75603, Class: MemoryActivation}
}
func (c *cudaBackend) cudaQ56KMMVQBuffer(t Tensor, n int) (*cudaBuf, error) {
	b, ok := t.buf.(*cudaBuf)
	if t.Backend() != c || !ok || b == nil || b.ptr == nil || b.device != 0 || b.managed || b.scales != nil || b.n < n || b.invalidForSubmit() {
		return nil, cudaQ56KMMVQRefusal("require live owned device-0 storage, sufficient extent and no auxiliary scales")
	}
	if _, pending := cudaAsyncPending[b.ptr]; pending {
		return nil, cudaQ56KMMVQRefusal("upload owner has not retired")
	}
	if cudaV41CompressorPendingIndex(b) >= 0 {
		return nil, cudaQ56KMMVQRefusal("pending compressor owner is not adopted")
	}
	return b, nil
}
func (c *cudaBackend) validateQ56KMMVQWeight(w Tensor, p int) error {
	if !cudaQ56KMMVQSelected(w, p) {
		return nil
	}
	if err := c.faultLatch.Admit("q56k-mmvq"); err != nil {
		return err
	}
	if c.capturing || cudaQ4KAsyncReleaseBlockedLocked() {
		return cudaQ56KMMVQRefusal("capture or pending asynchronous peer owner is unsupported")
	}
	if p < 1 || len(w.Shape) != 2 || w.Shape[0] <= 0 || w.Shape[1] <= 0 || w.Shape[1]%256 != 0 || w.Layout != RowMajor || w.Quant == nil || w.Quant.Block != 256 {
		return cudaQ56KMMVQRefusal("require canonical positive block-256 row-major Q5_K/Q6_K and P=1..3")
	}
	if _, ok := qwen35GDNCheckedMul(qwen35GDNMaxCInt, int64(w.Shape[0]), int64(w.Shape[1])); !ok {
		return cudaQ56KMMVQRefusal("weight indexing exceeds the CUDA int ABI")
	}
	for _, width := range w.Shape {
		if _, ok := qwen35GDNCheckedMul(qwen35GDNMaxCInt, int64(p), int64(width)); !ok {
			return cudaQ56KMMVQRefusal("panel indexing exceeds the CUDA int ABI")
		}
	}
	bytes, kind := 176, 5
	if w.Dtype == Q6_K {
		bytes, kind = 210, 6
	}
	b, err := c.cudaQ56KMMVQBuffer(w, w.Shape[0]*(w.Shape[1]/256)*bytes)
	if err != nil {
		return err
	}
	rc := int(C.fcuda_q56k_mmvq_preflight((*C.uint8_t)(b.ptr), nil, C.int(w.Shape[0]), C.int(w.Shape[1]), C.int(p), C.int(kind)))
	if rc != 0 {
		return cudaGEMMError("q56k-mmvq-weight-admission", rc, cudaGEMMScratch{})
	}
	return nil
}
func (c *cudaBackend) validateQ56KMMVQOperands(w, x Tensor, p int) error {
	if !cudaQ56KMMVQSelected(w, p) {
		return nil
	}
	if err := c.validateQ56KMMVQWeight(w, p); err != nil {
		return err
	}
	in := w.Shape[1]
	shape := len(x.Shape) == 2 && x.Shape[0] == p && x.Shape[1] == in || p == 1 && len(x.Shape) == 1 && x.Shape[0] == in
	if !shape || x.Dtype != F32 || x.Layout != RowMajor || x.Quant != nil {
		return cudaQ56KMMVQRefusal("activation must be F32 row-major [P,in] (or a P1 vector)")
	}
	b, err := c.cudaQ56KMMVQBuffer(x, p*in*4)
	if err != nil {
		return err
	}
	kind := 5
	if w.Dtype == Q6_K {
		kind = 6
	}
	wb := w.buf.(*cudaBuf)
	rc := int(C.fcuda_q56k_mmvq_preflight((*C.uint8_t)(wb.ptr), (*C.float)(b.ptr), C.int(w.Shape[0]), C.int(in), C.int(p), C.int(kind)))
	if rc != 0 {
		return cudaGEMMError("q56k-mmvq-operand-admission", rc, cudaGEMMScratch{})
	}
	return nil
}

// The checked native selected arm drains submitted work on immediate failure.
// A failed drain sets the shared terminal latch; neither this helper nor outer
// sequence/GDN cleanup may detach or recycle the now-uncertain owners.
func (c *cudaBackend) q56KMMVQFailure(y Tensor, rc, in, p int) error {
	if cudaQ56KMMQQualification && p >= 128 {
		return c.q56KMMQFailure(y, rc)
	}
	if rc == 0 {
		return nil
	}
	if b, ok := y.buf.(*cudaBuf); ok {
		atomic.StoreUint32(&b.invalid, 1)
		if C.fcuda_q56k_mmvq_terminal() == 0 {
			c.releaseTransientBuffers([]*cudaBuf{b})
		}
	}
	if C.fcuda_q56k_mmvq_terminal() != 0 {
		c.faultLatch.Observe(DeviceFaultExecution, "q56k-mmvq-terminal", rc)
	}
	return cudaGEMMError("q56k-mmvq", rc, cudaGEMMScratch{main: p * (in / 32) * 36})
}
func (c *cudaBackend) cudaQ56KMMVQForTest() (bool, uint64, uint64, uint64) {
	cudaMu.Lock()
	defer cudaMu.Unlock()
	return C.fcuda_q56k_mmvq_enabled() != 0, uint64(C.fcuda_q56k_mmvq_launch_count(5)), uint64(C.fcuda_q56k_mmvq_launch_count(6)), atomic.LoadUint64(&c.fenceGen)
}

// Required-device negative seam: use real owned weight/output storage and the
// checked native ABI. Only the activation pointer is deliberately absent.
func (c *cudaBackend) cudaQ56KMMVQNullInputForTest(w, y Tensor) int {
	cudaMu.Lock()
	defer cudaMu.Unlock()
	if !cudaQ56KMMVQSelected(w, 1) || c.validateQ56KMMVQWeight(w, 1) != nil {
		return -75601
	}
	b, err := c.cudaQ56KMMVQBuffer(y, w.Shape[0]*4)
	if err != nil {
		return -75603
	}
	wb := w.buf.(*cudaBuf)
	if w.Dtype == Q5_K {
		return int(C.fcuda_q5k_matmul_checked_f32((*C.uint8_t)(wb.ptr), nil, (*C.float)(b.ptr), C.int(w.Shape[0]), C.int(w.Shape[1]), 1))
	}
	return int(C.fcuda_q6k_matmul_checked_f32((*C.uint8_t)(wb.ptr), nil, (*C.float)(b.ptr), C.int(w.Shape[0]), C.int(w.Shape[1]), 1))
}

// MatMul computes y = x @ Wᵀ as a decode GEMV (P=1), dispatching on the weight dtype to the
// SGEMM (F32), tensor-core HGEMM (F16), or native Q8_0/Q4_K device GEMV; output is F32-resident.
func (c *cudaBackend) MatMul(w, x Tensor) Tensor {
	cudaMu.Lock()
	defer cudaMu.Unlock()
	return c.cudaMatMulLocked(w, x)
}

// Caller holds cudaMu; reused by the bounded compressor producer scope.
func (c *cudaBackend) cudaMatMulLocked(w, x Tensor) Tensor {
	if err := c.validateQ56KMMVQOperands(w, x, 1); err != nil {
		panic(err)
	}
	trace := false
	var started time.Time
	var y Tensor
	completed := false
	defer func() {
		if trace {
			ms := float64(C.fcuda_event_elapsed_ms_end())
			if completed {
				if event, ok := w.cudaMatMulTraceEvent(c.Name(), x, y, 1, started, ms, false); ok {
					computetrace.Record(event)
				}
			}
		}
	}()
	if w.Dtype == Q2_K {
		c.checkQ2KOperands(w, x, 1, false)
	}
	trace = computetrace.Enabled()
	if trace {
		started = time.Now()
		C.fcuda_event_elapsed_ms_start()
	}
	if w.Dtype == Q3_K {
		c.checkQ3KWeight(w)
	}
	var out, in int
	var nvfp4Global float32
	var nvfp4Scales unsafe.Pointer
	if w.Dtype == NVFP4 {
		out, in, nvfp4Global, nvfp4Scales = c.cudaNVFP4Operands(w, x, 1, false)
	} else {
		out, in = w.Shape[0], w.Shape[1]
	}
	switch w.Dtype {
	case F32:
		y, _ = c.devTr([]int{out}, F32)
		C.fcuda_matmul_f32(c.cf(w), c.cf(x), c.cf(y), C.int(out), C.int(in), 1)
	case F16:
		// tensor-core HGEMM (#484): F16 weight, f32 activation (converted to __half C-side), f32
		// accumulate/output. P=1 (decode GEMV); the activation x stays F32-resident.
		y, _ = c.devTr([]int{out}, F32)
		C.fcuda_matmul_f16(c.cptr(w), c.cf(x), c.cf(y), C.int(out), C.int(in), 1, colMajorFlag(w))
	case Q8_0:
		// native Q8_0 GEMV (#485): int8 codes + per-block f32 scales resident, the activation
		// quantized to int8 ON DEVICE; integer per-block dot scaled by (weight·activation block
		// scales), F32 accumulate. No dequant-to-f32 round trip — the weight stays int8 in VRAM.
		wb := c.cudaBufForSubmit(w)
		y, _ = c.devTr([]int{out}, F32)
		cudaGEMMStatus("MatMul", int(C.fcuda_q8_matmul_f32((*C.int8_t)(wb.ptr), (*C.float)(wb.scales), c.cf(x), c.cf(y),
			C.int(out), C.int(in), 1, C.int(w.Quant.Block))), cudaQ8MatMulScratch(out, in, 1, w.Quant.Block))
	case Q4_K:
		// native Q4_K GEMV (#485): the dequant (w = d·scale·code − dmin·min) is fused into the
		// GEMM tile straight off the resident super-block bytes; the weight stays int4 in VRAM.
		wb := c.cudaBufForSubmit(w)
		y, _ = c.devTr([]int{out}, F32)
		cudaGEMMStatus("MatMul", int(C.fcuda_q4k_matmul_f32((*C.uint8_t)(wb.ptr), c.cf(x), c.cf(y), C.int(out), C.int(in), 1)), cudaQ4KScratch(out, in, 1))
	case Q5_K:
		wb := c.cudaBufForSubmit(w)
		y, _ = c.devTr([]int{out}, F32)
		if err := c.q56KMMVQFailure(y, int(C.fcuda_q5k_matmul_checked_f32((*C.uint8_t)(wb.ptr), c.cf(x), c.cf(y), C.int(out), C.int(in), 1)), in, 1); err != nil {
			panic(err)
		}
	case Q6_K:
		wb := c.cudaBufForSubmit(w)
		y, _ = c.devTr([]int{out}, F32)
		if err := c.q56KMMVQFailure(y, int(C.fcuda_q6k_matmul_checked_f32((*C.uint8_t)(wb.ptr), c.cf(x), c.cf(y), C.int(out), C.int(in), 1)), in, 1); err != nil {
			panic(err)
		}
	case Q3_K:
		c.checkQ3KOperands(w, x, out, in, 1, false)
		wb := c.cudaBufForSubmit(w)
		y, _ = c.devTr([]int{out}, F32)
		cudaGEMMStatus("MatMul", int(C.fcuda_q3k_matmul_f32((*C.uint8_t)(wb.ptr), c.cf(x), c.cf(y), C.int(out), C.int(in), 1)), cudaGEMMScratch{})
	case Q2_K:
		// native Q2_K GEMV (#11945): dequant fused into the GEMV tile straight off the
		// resident super-block bytes; the weight stays 2-bit (84 bytes / 256 elements) in VRAM.
		wb := c.cudaBufForSubmit(w)
		y, _ = c.devTr([]int{out}, F32)
		cudaGEMMStatus("MatMul", int(C.fcuda_q2k_matmul_f32((*C.uint8_t)(wb.ptr), c.cf(x), c.cf(y), C.int(out), C.int(in), 1)), cudaGEMMScratch{})
	case IQ2_XXS, IQ2_XS, IQ1_M, IQ4_NL, IQ2_S, IQ3_XXS, IQ3_S:
		// native i-quant GEMV: codebook decode fused into a warp-per-row GEMV off the resident
		// verbatim super-block bytes (IQ2_XXS 2.06 / IQ2_XS 2.31 / IQ1_M 1.75 / IQ4_NL 4.5 /
		// IQ2_S 2.56 / IQ3_XXS 3.06 / IQ3_S 3.44 bpw in VRAM).
		wb := c.cudaBufForSubmit(w)
		y, _ = c.devTr([]int{out}, F32)
		cudaIQGEMV(w.Dtype, wb, c.cf(x), c.cf(y), out, in, 1)
	case IQ4_XS:
		// native IQ4_XS GEMV: the 136-byte super-blocks stay packed (4.25 bpw) in VRAM; f32 GEMV, or
		// llama.cpp's q8_1 DP4A MMVQ under the shared k-quant mmvq decode arm (cuda/iq4xs_mmvq.cuh).
		wb := c.cudaBufForSubmit(w)
		y, _ = c.devTr([]int{out}, F32)
		cudaGEMMStatus("MatMul", int(C.fcuda_iq4xs_matmul_f32((*C.uint8_t)(wb.ptr), c.cf(x), c.cf(y), C.int(out), C.int(in), 1)), cudaGEMMScratch{})
	case Q2_0:
		// native packed-ternary Q2_0 GEMV (#4872): 2-bit codes + per-block f32 scales resident, the
		// signed indicator unpacked and multiply-accumulated against the f32 activation on device
		// (no dequant-to-f32, no activation quant); one block scale folded per block, F32 accumulate.
		wb := c.cudaBufForSubmit(w)
		y, _ = c.devTr([]int{out}, F32)
		C.fcuda_q2_0_matmul_f32((*C.uint8_t)(wb.ptr), (*C.float)(wb.scales), c.cf(x), c.cf(y),
			C.int(out), C.int(in), 1, C.int(w.Quant.Block))
	case NVFP4:
		wb := c.cudaBufForSubmit(w)
		y, _ = c.devTr([]int{out}, F32)
		cudaGEMMStatus("MatMul", int(C.fcuda_nvfp4_w4a16_split_f32(
			(*C.uint8_t)(wb.ptr), (*C.uint8_t)(nvfp4Scales), c.cf(x), c.cf(y), C.int(out), C.int(in), 1, C.float(nvfp4Global))), cudaGEMMScratch{})
	default:
		panic(&CUDAOpError{
			Op:    "MatMul",
			Site:  "matmul-weight-dtype",
			Msg:   "cuda MatMul supports F32/F16/Q8_0/Q4_K/Q5_K/Q6_K/Q2_0/Q2_K/Q3_K/IQ2_XXS/IQ2_XS/IQ1_M/IQ4_NL/IQ2_S/IQ3_XXS/IQ3_S/IQ4_XS/NVFP4 weights today (got " + w.Dtype.String() + "); other quantized device GEMM is a tracked follow-up",
			Class: MemoryActivation,
		})
	}
	// Shape post-condition (#972): the GEMV must yield exactly `out` rows. A wrong-shaped result
	// (the sm_80 / CUDA-13.0 witness saw a non-block-aligned out=257 come back as 64) is a launch
	// or binding fault — fail loud at the call site naming the dtype + dims, not silently downstream.
	if n := y.Numel(); n != out {
		panic(&CUDAOpError{
			Op:    "MatMul",
			Site:  "matmul-shape-postcondition",
			Msg:   "cuda MatMul " + w.Dtype.String() + " out=" + itoaC(out) + " in=" + itoaC(in) + " produced " + itoaC(n) + " rows",
			Class: MemoryActivation,
		})
	}
	completed = true
	return y
}

// BatchedMatMul computes the prefill GEMM Y = X @ Wᵀ for P activation rows, dispatching on the
// weight dtype to the SGEMM (F32), tensor-core HGEMM (F16), or native Q8_0/Q4_K device GEMM.
func (c *cudaBackend) BatchedMatMul(w, X Tensor, P int) Tensor {
	cudaMu.Lock()
	defer cudaMu.Unlock()
	return c.batchedMatMulLocked(w, X, P)
}

// batchedMatMulLocked preserves dispatch and tracing while the caller holds cudaMu.
func (c *cudaBackend) batchedMatMulLocked(w, X Tensor, P int) Tensor {
	trace := false
	var started time.Time
	var y Tensor
	completed := false
	defer func() {
		if trace {
			ms := float64(C.fcuda_event_elapsed_ms_end())
			if completed {
				if event, ok := w.cudaMatMulTraceEvent(c.Name(), X, y, P, started, ms, true); ok {
					computetrace.Record(event)
				}
			}
		}
	}()
	if err := c.validateQ56KProjectionOperands(w, X, P); err != nil {
		panic(err)
	}
	if w.Dtype == Q2_K {
		c.checkQ2KOperands(w, X, P, true)
	}
	trace = computetrace.Enabled()
	if trace {
		started = time.Now()
		C.fcuda_event_elapsed_ms_start()
	}
	if w.Dtype == Q3_K {
		c.checkQ3KWeight(w)
	}
	var out, in int
	var nvfp4Global float32
	var nvfp4Scales unsafe.Pointer
	if w.Dtype == NVFP4 {
		out, in, nvfp4Global, nvfp4Scales = c.cudaNVFP4Operands(w, X, P, true)
	} else {
		out, in = w.Shape[0], w.Shape[1]
	}
	switch w.Dtype {
	case F32:
		y, _ = c.devTr([]int{P, out}, F32)
		C.fcuda_matmul_f32(c.cf(w), c.cf(X), c.cf(y), C.int(out), C.int(in), C.int(P))
	case F16:
		// tensor-core HGEMM (#484): the prefill GEMM where fp16/tensor-cores pay off most.
		y, _ = c.devTr([]int{P, out}, F32)
		C.fcuda_matmul_f16(c.cptr(w), c.cf(X), c.cf(y), C.int(out), C.int(in), C.int(P), colMajorFlag(w))
	case Q8_0:
		// native Q8_0 prefill GEMM (#485): each of the P activation rows is quantized to int8 on
		// device, then the per-block integer dot against the resident int8 weight, F32 accumulate.
		wb := c.cudaBufForSubmit(w)
		y, _ = c.devTr([]int{P, out}, F32)
		cudaGEMMStatus("BatchedMatMul", int(C.fcuda_q8_matmul_f32((*C.int8_t)(wb.ptr), (*C.float)(wb.scales), c.cf(X), c.cf(y),
			C.int(out), C.int(in), C.int(P), C.int(w.Quant.Block))), cudaQ8MatMulScratch(out, in, P, w.Quant.Block))
	case Q4_K:
		// native Q4_K prefill GEMM (#485): dequant fused into the tile off the resident super-block
		// bytes, dotted with each of the P f32 activation rows, F32 accumulate.
		wb := c.cudaBufForSubmit(w)
		y, _ = c.devTr([]int{P, out}, F32)
		cudaGEMMStatus("BatchedMatMul", int(C.fcuda_q4k_matmul_f32((*C.uint8_t)(wb.ptr), c.cf(X), c.cf(y), C.int(out), C.int(in), C.int(P))), cudaQ4KScratch(out, in, P))
	case Q5_K:
		wb := c.cudaBufForSubmit(w)
		y, _ = c.devTr([]int{P, out}, F32)
		if err := c.q56KMMVQFailure(y, c.q56KProjectionStatus(w, wb, X, y, P), in, P); err != nil {
			panic(err)
		}
	case Q6_K:
		wb := c.cudaBufForSubmit(w)
		y, _ = c.devTr([]int{P, out}, F32)
		if rc, ran := c.q6KPrefillMMQStatus(w, wb, X, y, P); ran && rc == cudaQ6KPrefillMMQScratchMiss {
			panic(cudaGEMMError("BatchedMatMul", rc, cudaGEMMScratch{main: cudaQ6KPrefillMMQScratchBytes(in, P)}))
		} else if ran {
			if err := c.q56KMMQFailure(y, rc); err != nil {
				panic(err)
			}
		} else if err := c.q56KMMVQFailure(y, c.q56KProjectionStatus(w, wb, X, y, P), in, P); err != nil {
			panic(err)
		}
	case Q3_K:
		c.checkQ3KOperands(w, X, out, in, P, true)
		wb := c.cudaBufForSubmit(w)
		y, _ = c.devTr([]int{P, out}, F32)
		cudaGEMMStatus("BatchedMatMul", int(C.fcuda_q3k_matmul_f32((*C.uint8_t)(wb.ptr), c.cf(X), c.cf(y), C.int(out), C.int(in), C.int(P))), cudaKQuantScratch(out, in, P))
	case Q2_K:
		// native Q2_K prefill GEMM (#11945): dequant fused into the tile off the resident super-block
		// bytes, dotted with each of the P f32 activation rows, F32 accumulate.
		wb := c.cudaBufForSubmit(w)
		y, _ = c.devTr([]int{P, out}, F32)
		cudaGEMMStatus("BatchedMatMul", int(C.fcuda_q2k_matmul_f32((*C.uint8_t)(wb.ptr), c.cf(X), c.cf(y), C.int(out), C.int(in), C.int(P))), cudaKQuantScratch(out, in, P))
	case IQ2_XXS, IQ2_XS, IQ1_M, IQ4_NL, IQ2_S, IQ3_XXS, IQ3_S:
		wb := c.cudaBufForSubmit(w)
		y, _ = c.devTr([]int{P, out}, F32)
		cudaIQGEMV(w.Dtype, wb, c.cf(X), c.cf(y), out, in, P)
	case IQ4_XS:
		wb := c.cudaBufForSubmit(w)
		y, _ = c.devTr([]int{P, out}, F32)
		cudaGEMMStatus("BatchedMatMul", int(C.fcuda_iq4xs_matmul_f32((*C.uint8_t)(wb.ptr), c.cf(X), c.cf(y), C.int(out), C.int(in), C.int(P))), cudaKQuantScratch(out, in, P))
	case Q2_0:
		// native packed-ternary Q2_0 prefill GEMM (#4872): each of the P f32 activation rows dotted
		// against the resident 2-bit ternary weight (unpacked signed indicator, one block scale folded
		// per block), F32 accumulate. The weight stays 0.25 byte/elem in VRAM.
		wb := c.cudaBufForSubmit(w)
		y, _ = c.devTr([]int{P, out}, F32)
		C.fcuda_q2_0_matmul_f32((*C.uint8_t)(wb.ptr), (*C.float)(wb.scales), c.cf(X), c.cf(y),
			C.int(out), C.int(in), C.int(P), C.int(w.Quant.Block))
	case NVFP4:
		wb := c.cudaBufForSubmit(w)
		y, _ = c.devTr([]int{P, out}, F32)
		cudaGEMMStatus("BatchedMatMul", int(C.fcuda_nvfp4_w4a16_split_f32(
			(*C.uint8_t)(wb.ptr), (*C.uint8_t)(nvfp4Scales), c.cf(X), c.cf(y), C.int(out), C.int(in), C.int(P), C.float(nvfp4Global))), cudaGEMMScratch{})
	default:
		panic(&CUDAOpError{
			Op:    "BatchedMatMul",
			Site:  "batched-matmul-weight-dtype",
			Msg:   "cuda BatchedMatMul supports F32/F16/Q8_0/Q4_K/Q5_K/Q6_K/Q2_0/Q2_K/Q3_K/IQ2_XXS/IQ2_XS/IQ1_M/IQ4_NL/IQ2_S/IQ3_XXS/IQ3_S/IQ4_XS/NVFP4 weights today (got " + w.Dtype.String() + ")",
			Class: MemoryActivation,
		})
	}
	// Shape post-condition (#972): the batched GEMM must yield exactly P*out elements. Catch a
	// short/wrong-shaped device result loud at the call site rather than as silent garbage.
	if n, want := y.Numel(), P*out; n != want {
		panic(&CUDAOpError{
			Op:    "BatchedMatMul",
			Site:  "batched-matmul-shape-postcondition",
			Msg:   "cuda BatchedMatMul " + w.Dtype.String() + " out=" + itoaC(out) + " in=" + itoaC(in) + " P=" + itoaC(P) + " produced " + itoaC(n) + " want " + itoaC(want),
			Class: MemoryActivation,
		})
	}
	completed = true
	return y
}

// RMSNorm runs the RMS-normalization kernel over each row of x (one weight-width row at a time),
// returning a new F32-resident tensor of x's shape.
func (c *cudaBackend) RMSNorm(x, weight Tensor, eps float32) Tensor {
	cudaMu.Lock()
	defer cudaMu.Unlock()
	n := weight.Numel()
	rows := x.Numel() / n
	y, _ := c.devTr(append([]int(nil), x.Shape...), F32)
	if cudaRMSNormWidthDispatchEnabled && c.rmsNormWidthDispatchLocked(cudaRMSNormWidthAuto, x, weight, y, rows, n, eps) >= 0 {
		return y
	}
	C.fcuda_rmsnorm_f32(c.cf(x), c.cf(weight), c.cf(y), C.int(rows), C.int(n), C.float(eps))
	return y
}

// RoPE returns a NEW tensor (value semantics, matching cpuref): copy then rotate in place.
func (c *cudaBackend) RoPE(x Tensor, pos, nHeads, headDim int, theta float64) Tensor {
	cudaMu.Lock()
	defer cudaMu.Unlock()
	xbuf := c.cudaBufForSubmit(x)
	y, ybuf := c.devTr(append([]int(nil), x.Shape...), F32)
	C.fcuda_d2d(ybuf.ptr, xbuf.ptr, C.size_t(x.Numel()*4))
	if !c.graphOnceRoPELocked(y, nHeads, headDim, theta) {
		C.fcuda_rope_f32(c.cf(y), C.int(pos), C.int(nHeads), C.int(headDim), C.double(theta))
	}
	return y
}

// PartialRoPEQK applies Qwen3.5/3.6's rotate-half RoPE to rotaryDim values of
// every Q/K head while preserving the unrotated tail. Both results stay resident.
func (c *cudaBackend) PartialRoPEQK(
	q, k Tensor,
	pos, nQHeads, nKHeads, headDim, rotaryDim int,
	theta float64,
) (Tensor, Tensor) {
	cudaMu.Lock()
	defer cudaMu.Unlock()
	qOut, _ := c.devTr([]int{nQHeads * headDim}, F32)
	kOut, _ := c.devTr([]int{nKHeads * headDim}, F32)
	C.fcuda_partial_rope_qk_f32(
		c.cf(q), c.cf(k), c.cf(qOut), c.cf(kOut),
		C.int(pos), C.int(nQHeads), C.int(nKHeads),
		C.int(headDim), C.int(rotaryDim), C.double(theta),
	)
	return qOut, kOut
}

// SigmoidMulInPlace applies x *= sigmoid(gate) without crossing the host boundary.
func (c *cudaBackend) SigmoidMulInPlace(x, gate Tensor) {
	if x.Numel() != gate.Numel() {
		panic(&CUDAOpError{
			Op:    "SigmoidMulInPlace",
			Site:  "sigmoid-shape-match",
			Msg:   "sigmoid gate shape mismatch",
			Class: MemoryActivation,
		})
	}
	cudaMu.Lock()
	defer cudaMu.Unlock()
	C.fcuda_sigmoid_mul_f32(c.cf(x), c.cf(gate), C.int(x.Numel()))
}

// SplitQwen35QueryGate separates Qwen's per-head [query, gate] projection rows on device.
func (c *cudaBackend) SplitQwen35QueryGate(qg Tensor, nHeads, headDim int) (Tensor, Tensor) {
	if qg.Numel() != 2*nHeads*headDim {
		panic(&CUDAOpError{
			Op:    "SplitQwen35QueryGate",
			Site:  "split-qg-shape-match",
			Msg:   "Qwen query/gate projection shape mismatch",
			Class: MemoryActivation,
		})
	}
	cudaMu.Lock()
	defer cudaMu.Unlock()
	q, _ := c.devTr([]int{nHeads * headDim}, F32)
	gate, _ := c.devTr([]int{nHeads * headDim}, F32)
	C.fcuda_split_qwen35_qg_f32(c.cf(qg), c.cf(q), c.cf(gate), C.int(nHeads), C.int(headDim))
	return q, gate
}

// SwiGLU computes silu(gate)*up element-wise on device, returning a new F32-resident tensor of
// gate's shape.
func (c *cudaBackend) SwiGLU(gate, up Tensor) Tensor {
	cudaMu.Lock()
	defer cudaMu.Unlock()
	n := gate.Numel()
	y, _ := c.devTr(append([]int(nil), gate.Shape...), F32)
	C.fcuda_swiglu_f32(c.cf(gate), c.cf(up), c.cf(y), C.int(n))
	return y
}

// AddInPlace adds src into dst element-wise on device (the residual dst += src).
func (c *cudaBackend) AddInPlace(dst, src Tensor) {
	cudaMu.Lock()
	defer cudaMu.Unlock()
	C.fcuda_add_f32(c.cf(dst), c.cf(src), C.int(dst.Numel()))
}

// AddBias adds the width-long bias vector into every row of dst on device (dst += bias broadcast
// across rows).
func (c *cudaBackend) AddBias(dst, bias Tensor) {
	cudaMu.Lock()
	defer cudaMu.Unlock()
	width := bias.Numel()
	rows := dst.Numel() / width
	C.fcuda_add_bias_f32(c.cf(dst), c.cf(bias), C.int(rows), C.int(width))
}

// Attention lowers the whole fused op to ONE flash/online-softmax kernel (#486, Caps.FusedAttn):
// k_flash_attention streams the KV window with a running (max, sum, accumulator) so no scores[nPos]
// row is ever materialized and no per-call scratch is allocated (the old g_attn_scratch is unused on
// this path). causal/grp/scale arrive as kernel params: grp = nH/nKV selects the KV head; the cache
// holds exactly the attendable keys, so causality is by construction; scale folds into the score.
func (c *cudaBackend) Attention(q Tensor, kv KVStore, layer int, causal bool, grp int, scale float32) Tensor {
	cudaMu.Lock()
	defer cudaMu.Unlock()
	if pk, ok := kv.(*cudaPagedKV); ok {
		return c.pagedAttentionLocked(q, pk, layer, grp, scale)
	}
	ck := kv.(*cudaKV)
	hd, nKV := ck.cfg.HeadDim, ck.cfg.NumKVHeads
	nH := grp * nKV
	w := nKV * hd
	nPos := ck.K[layer].len / w
	out, _ := c.devTr([]int{nH * hd}, F32)
	if ck.K[layer].dtype != F32 {
		if q.Dtype != F32 {
			panic("cuda: typed KV attention requires F32 query")
		}
		cudaKVCheck(C.fcuda_kv_attention_typed(c.cf(q), ck.K[layer].ptr, ck.V[layer].ptr, c.cf(out), 1, C.int(nPos-1), cudaKVElements(nH), cudaKVElements(nKV), cudaKVElements(hd), C.float(scale), C.int(ck.K[layer].dtype)))
		return out
	}
	if !c.graphOnceAttentionLocked(q, out, ck, layer, nH, nKV, hd, scale) {
		C.fcuda_flash_attention_f32(c.cf(q),
			(*C.float)(ck.K[layer].ptr), (*C.float)(ck.V[layer].ptr),
			c.cf(out), C.int(nPos), C.int(ck.maxPos), C.int(nH), C.int(nKV), C.int(hd), C.float(scale))
	}
	return out
}

// SpecVerifyAttention runs the split-KV multi-query speculative verify attention kernel (#11100).
// q is [qLen, nH, d], k is [kvLen, nHkv, d], v is [kvLen, nHkv, d], out is [qLen, nH, d].
// Inputs and any reused output must be live row-major F32 CUDA tensors.
// Query tiling across BLOCK_M with KV sequence splitting across NUM_SEGMENTS
// thread blocks and online softmax merging.
func (c *cudaBackend) SpecVerifyAttention(q, k, v, out *Tensor, qLen, kvLen, nH, nHkv, d int) error {
	if q == nil || k == nil || v == nil || out == nil {
		return fmt.Errorf("compute: SpecVerifyAttention nil tensor argument")
	}
	if q.buf == nil || k.buf == nil || v.buf == nil {
		return fmt.Errorf("compute: SpecVerifyAttention unallocated input tensor")
	}
	if qLen <= 0 || kvLen <= 0 || kvLen < qLen {
		return fmt.Errorf("compute: SpecVerifyAttention invalid lengths qLen=%d kvLen=%d", qLen, kvLen)
	}
	if nH <= 0 || nHkv <= 0 || (nH%nHkv) != 0 {
		return fmt.Errorf("compute: SpecVerifyAttention invalid heads nH=%d nHkv=%d", nH, nHkv)
	}
	if d <= 0 {
		return fmt.Errorf("compute: SpecVerifyAttention invalid head dim d=%d", d)
	}
	expectedQ := qLen * nH * d
	expectedKV := kvLen * nHkv * d
	if q.Numel() != expectedQ {
		return fmt.Errorf("compute: SpecVerifyAttention q numel %d != expected %d", q.Numel(), expectedQ)
	}
	if k.Numel() != expectedKV {
		return fmt.Errorf("compute: SpecVerifyAttention k numel %d != expected %d", k.Numel(), expectedKV)
	}
	if v.Numel() != expectedKV {
		return fmt.Errorf("compute: SpecVerifyAttention v numel %d != expected %d", v.Numel(), expectedKV)
	}

	cudaMu.Lock()
	defer cudaMu.Unlock()

	if err := c.validateSpecVerifyOperandsLocked(q, k, v, out, expectedQ); err != nil {
		return err
	}

	if out.buf == nil || out.Numel() != expectedQ {
		devOut, _ := c.devTr([]int{qLen, nH, d}, F32)
		*out = devOut
	}

	scale := float32(1.0 / math.Sqrt(float64(d)))
	rc := int(C.fcuda_spec_verify_attention_f32(
		c.cf(*q), c.cf(*k), c.cf(*v), c.cf(*out),
		C.int(qLen), C.int(kvLen), C.int(nH), C.int(nHkv), C.int(d), C.float(scale)))
	if rc != 0 {
		return fmt.Errorf("compute: fcuda_spec_verify_attention_f32 failed rc=%d", rc)
	}
	return nil
}

// TreeVerifyAttention runs one fused K<=32 branch-tree attention pass. The
// uint32 rows are copied into the CUDA launch parameter block; the device does
// not allocate or stream a dense KxK mask.
func (c *cudaBackend) TreeVerifyAttention(q, k, v, out *Tensor, maskRows []uint32, qLen, kvLen, nH, nHkv, d int) error {
	if err := validateTreeVerifyAttention(q, k, v, out, maskRows, qLen, kvLen, nH, nHkv, d); err != nil {
		return err
	}
	if q.buf == nil || k.buf == nil || v.buf == nil {
		return fmt.Errorf("compute: TreeVerifyAttention unallocated input tensor")
	}

	cudaMu.Lock()
	defer cudaMu.Unlock()

	expectedQ := qLen * nH * d
	if out.buf == nil || out.Numel() != expectedQ {
		devOut, _ := c.devTr([]int{qLen, nH, d}, F32)
		*out = devOut
	}
	scale := float32(1 / math.Sqrt(float64(d)))
	rc := int(C.fcuda_tree_verify_attention_f32(
		c.cf(*q), c.cf(*k), c.cf(*v), c.cf(*out),
		(*C.uint32_t)(unsafe.Pointer(&maskRows[0])),
		C.int(qLen), C.int(kvLen), C.int(nH), C.int(nHkv), C.int(d), C.float(scale)))
	if rc != 0 {
		return fmt.Errorf("compute: fcuda_tree_verify_attention_f32 failed rc=%d", rc)
	}
	return nil
}

// PrefillBatch executes batched prompt prefill across a sequence panel (P x D) in 1 pass on CUDA GPU (#11036),
// keeping Q/K/V, RoPE, KV append, causal attention, and optional Wo projection device-resident without per-token host round-trips.
func (c *cudaBackend) PrefillBatch(args PrefillBatchArgs) (PrefillBatchResult, error) {
	P, _, err := validatePrefillBatchArgs(&args)
	if err != nil {
		return PrefillBatchResult{}, err
	}

	nH := args.NumHeads
	nKV := args.NumKVHeads
	hd := args.HeadDim
	grp := nH / nKV
	qOut := nH * hd
	kvOut := nKV * hd
	startPos := args.StartPos

	// Ensure inputs are resident device tensors.
	xDev := args.X
	hostX, isHostX := c.Host(xDev)
	var qf, kf, vf []float32
	var qTen, kTen, vTen Tensor
	if isHostX {
		qf, kf, vf, err = c.prefillHostProjections(xDev, hostX, args.Wq, args.Wk, args.Wv, P)
		if err != nil {
			return PrefillBatchResult{}, err
		}
	} else {
		wqDev := args.Wq
		if _, isHost := c.Host(wqDev); isHost {
			wqDev = c.Upload(wqDev, F32)
		}
		wkDev := args.Wk
		if _, isHost := c.Host(wkDev); isHost {
			wkDev = c.Upload(wkDev, F32)
		}
		wvDev := args.Wv
		if _, isHost := c.Host(wvDev); isHost {
			wvDev = c.Upload(wvDev, F32)
		}
		qTen = c.BatchedMatMul(wqDev, xDev, P)
		kTen = c.BatchedMatMul(wkDev, xDev, P)
		vTen = c.BatchedMatMul(wvDev, xDev, P)
	}

	kvPrec, isPagedKV, canResidentKV := inspectCUDAPrefillKV(args.KV)
	major, minor, archOK := parseCUDATierMajorMinor(c.Tier())
	if !archOK {
		major, minor = 8, 0
	}
	attnBackend := SelectCUDAAttentionKernel(major, minor, CUDARegimePrefill, CUDAAttentionOptions{
		HeadDim:     hd,
		Tokens:      P,
		KVPrecision: kvPrec,
		Paged:       isPagedKV,
	})

	if qTen.buf == nil {
		qTen, kTen, vTen = c.uploadPrefillQKVPanels(qf, kf, vf, P, qOut, kvOut)
	}

	// GPU-resident RoPE panel for Q and K across [0..P).
	qRopedDev := c.PromptPanelRoPE(qTen, P, startPos, nH, hd, args.RopeTheta)
	kRopedDev := c.PromptPanelRoPE(kTen, P, startPos, nKV, hd, args.RopeTheta)

	var ctxDev Tensor
	if attnBackend.GPUResident() && canResidentKV {
		if args.KV != nil {
			c.PromptPanelAppendKV(args.KV, args.Layer, kTen, kRopedDev, vTen, startPos, P)
			ctxDev = c.PromptPanelAttention(qRopedDev, args.KV, args.Layer, P, startPos, grp, args.Scale)
		} else {
			ctxDev, err = c.promptPanelAttentionDirect(qRopedDev, kRopedDev, vTen, P, nH, nKV, hd, args.Scale)
			if err != nil {
				return PrefillBatchResult{}, err
			}
		}
	} else {
		// Fallback for non-panel or non-F32 KV stores when device panel append does not apply.
		kRawAll := c.Read(kTen)
		kRoped := c.Read(kRopedDev)
		vfHost := c.Read(vTen)
		if args.KV != nil {
			for t := 0; t < P; t++ {
				pos := startPos + t
				rawTen := c.Upload(NewF32(Default(), []int{kvOut}, kRawAll[t*kvOut:(t+1)*kvOut]), F32)
				ropeTen := c.Upload(NewF32(Default(), []int{kvOut}, kRoped[t*kvOut:(t+1)*kvOut]), F32)
				vRowTen := c.Upload(NewF32(Default(), []int{kvOut}, vfHost[t*kvOut:(t+1)*kvOut]), F32)
				args.KV.AppendKV(args.Layer, rawTen, ropeTen, vRowTen, pos)
			}
			if _, ok := args.KV.(*cudaKV); ok && attnBackend.GPUResident() {
				ctxDev = c.PromptPanelAttention(qRopedDev, args.KV, args.Layer, P, startPos, grp, args.Scale)
			} else if _, ok := args.KV.(*cudaPagedKV); ok && attnBackend.GPUResident() {
				ctxDev = c.PromptPanelAttention(qRopedDev, args.KV, args.Layer, P, startPos, grp, args.Scale)
			} else {
				qRoped := c.Read(qRopedDev)
				allK := c.Read(args.KV.KeysView(args.Layer))
				allV := c.Read(args.KV.ValuesView(args.Layer))
				totalPositions := len(allK) / kvOut
				context := prefillBatchCausalAttention(qRoped, allK, allV, P, startPos, totalPositions, nH, nKV, hd, args.Scale)
				ctxDev = c.Upload(NewF32(Default(), []int{P, qOut}, context), F32)
			}
		} else {
			qRoped := c.Read(qRopedDev)
			context := prefillBatchCausalAttention(qRoped, kRoped, vfHost, P, 0, P, nH, nKV, hd, args.Scale)
			ctxDev = c.Upload(NewF32(Default(), []int{P, qOut}, context), F32)
		}
	}

	var outTen Tensor
	if args.Wo.buf != nil {
		woDev := args.Wo
		if _, isHost := c.Host(woDev); isHost {
			woDev = c.Upload(woDev, F32)
		}
		outTen = c.BatchedMatMul(woDev, ctxDev, P)
	} else {
		outTen = ctxDev
	}

	return PrefillBatchResult{
		Output:  outTen,
		Context: ctxDev,
		Tokens:  P,
	}, nil
}

func inspectCUDAPrefillKV(kv KVStore) (prec KVPrecision, paged bool, panelSupported bool) {
	if kv == nil {
		return KVPrecisionF32, false, true
	}
	switch s := kv.(type) {
	case *cudaKV:
		p := s.cfg.Precision
		return p, false, p == 0 || p == KVPrecisionF32
	case *cudaPagedKV:
		p := s.cfg.Precision
		return p, true, p == 0 || p == KVPrecisionF32
	default:
		return KVPrecisionF32, false, false
	}
}

func (c *cudaBackend) uploadPrefillQKVPanels(qf, kf, vf []float32, P, qOut, kvOut int) (Tensor, Tensor, Tensor) {
	qTen := c.Upload(NewF32(Default(), []int{P, qOut}, qf), F32)
	kTen := c.Upload(NewF32(Default(), []int{P, kvOut}, kf), F32)
	vTen := c.Upload(NewF32(Default(), []int{P, kvOut}, vf), F32)
	return qTen, kTen, vTen
}

func (c *cudaBackend) promptPanelAttentionDirect(q, k, v Tensor, tokens, nH, nKV, hd int, scale float32) (Tensor, error) {
	qOut := nH * hd
	elems := tokens * qOut
	cudaMu.Lock()
	defer cudaMu.Unlock()
	if err := AdmitDevice(c, "prefill-panel-attention"); err != nil {
		return Tensor{}, err
	}
	b := c.dallocClass(elems*4, MemoryActivation, "prefill-panel-attention")
	out := makeTensor(c, F32, RowMajor, []int{tokens, qOut}, nil, b)
	status := int(C.fcuda_causal_attention_panel_f32(c.cf(q), c.cf(k), c.cf(v), c.cf(out), C.int(tokens), 0, C.int(nH), C.int(nKV), C.int(hd), C.float(scale)))
	if status != 0 {
		c.cudaFreeStorageLocked(out)
		return Tensor{}, &CUDAOpError{Op: "Attention", Site: "prefill-panel-attention", Code: status, Msg: "causal panel attention failed"}
	}
	return out, nil
}
