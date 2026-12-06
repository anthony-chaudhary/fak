//go:build vulkan && (windows || linux) && cgo

// vulkan.go registers a Vulkan compute backend behind the compute.Backend seam.
// It mirrors cuda.go closely: default builds exclude it, it is Approx rather than
// Reference, and device buffers are opaque handles that the Go forward loop never
// dereferences. The C++ shim is built offline into libfakvulkan.a; see
// docs/compute/vulkan-linux.md for Linux and build_vulkan.ps1 for Windows.

package compute

/*
#cgo CFLAGS: -I${SRCDIR}
#cgo !v41_indexer_witness,!v41_bf16_boundary_witness,!v41_logit_scale_witness,!v41_tail_rope_exact_witness LDFLAGS: -L${SRCDIR} -lfakvulkan
#cgo v41_indexer_witness,!v41_bf16_boundary_witness,!v41_logit_scale_witness,!v41_tail_rope_exact_witness LDFLAGS: -L${SRCDIR} -lfakvulkan_v41_indexer_witness
#cgo v41_bf16_boundary_witness,!v41_indexer_witness,!v41_logit_scale_witness,!v41_tail_rope_exact_witness LDFLAGS: -L${SRCDIR} -lfakvulkan_v41_bf16_boundary_witness
#cgo v41_logit_scale_witness,!v41_indexer_witness,!v41_bf16_boundary_witness,!v41_tail_rope_exact_witness LDFLAGS: -L${SRCDIR} -lfakvulkan_v41_logit_scale_witness
#cgo v41_tail_rope_exact_witness,!v41_indexer_witness,!v41_bf16_boundary_witness,!v41_logit_scale_witness LDFLAGS: -L${SRCDIR} -lfakvulkan_v41_tail_rope_exact_witness
#include <stdlib.h>
#include "vulkan_backend.h"
int fvk_dispatch_profile_enabled(void);
// Issue-local adapter while the shared Vulkan C ABI remains stable: the fused Q2_K
// tail reuses the required q2k_matmul pipeline rather than adding an optional module.
void fvk_swiglu_q2k_matmul_add_f32(const void *dW, const void *dG, const void *dU,
                                   void *dD, int out, int in, int P);
void fvk_rmsnorm_q2k_matmul2_f32(const void* dW0, const void* dW1,
    const void* dX, const void* dNorm, void* dY0, void* dY1,
    int out0, int out1, int in, int P, float eps);

// Issue-local #12217 ABI pending the generic #11096 VMM contract. Keeping these declarations
// beside the only Go consumer avoids widening the public backend header before that contract lands.
void *fvk_malloc_weight(size_t bytes, uint64_t max_arena_bytes);
void *fvk_malloc_offload_weight(size_t bytes);
void fvk_offload_weight_stats(uint64_t *reused, uint64_t *fresh);
int fvk_set_offload_host_visible(int on);
int fvk_offload_host_visible(void);
uint64_t fvk_offload_host_visible_pages(void);
void fvk_weight_arena_stats(uint64_t *memory_allocations, uint64_t *buffer_bindings,
                            uint64_t *reserved_bytes, uint64_t *live_bytes,
                            uint64_t *peak_reserved_bytes);

// #12218 exact batch resource hazards: the Go lowering proves a window's declarations
// complete, then arms the shim and sets one ordinal-keyed sync verdict per declared
// dispatch. The ordinal is the shim's own recorded-op index, read at declaration time, so
// a verdict can only elide the exact dispatch it was computed for.
void fvk_batch_hazards_arm(int armed);
int fvk_batch_hazards_armed(void);
int fvk_batch_next_ordinal(void);
void fvk_batch_hazards_set(int ordinal, int needs_sync);
void fvk_batch_hazards_reset(void);
*/
import "C"

import (
	"fmt"
	"github.com/anthony-chaudhary/fak/internal/compute/strix"
	"github.com/anthony-chaudhary/fak/internal/computetrace"
	"log"
	"math"
	"os"
	"path/filepath"
	"sync"
	"time"
	"unsafe"
)

var vulkanMu sync.Mutex

// The accumulator shares the native profiler's immutable startup gate and process
// lifetime across backend wrappers. All fields are protected by vulkanMu.
var vulkanUploadAttribution = struct {
	enabled    bool
	bytes      BackendH2DAttribution
	lastTotal  uint64
	lastDirect uint64
	err        error
}{enabled: C.fvk_dispatch_profile_enabled() != 0}

type vulkanQ4KHomeKey struct {
	src   unsafe.Pointer
	bytes int
}

type vulkanQ4KHome struct {
	ptr   unsafe.Pointer
	bytes int64
}

func (v *vulkanBackend) freeHomesLocked() {
	if len(v.homes) == 0 {
		v.homes = nil
		v.homeBytes = 0
		return
	}
	C.fvk_batch_flush()
	for _, home := range v.homes {
		if home.ptr != nil {
			C.fvk_free(home.ptr)
		}
	}
	v.dlUsed -= v.homeBytes
	if v.dlUsed < 0 {
		v.dlUsed = 0
	}
	v.homes = nil
	v.homeBytes = 0
}

func (v *vulkanBackend) q4kHomeLocked(wb *vulkanBuf) (unsafe.Pointer, bool) {
	if wb == nil || wb.ptr == nil || wb.n <= 0 {
		v.homeBypasses++
		return nil, false
	}
	key := vulkanQ4KHomeKey{src: wb.ptr, bytes: wb.n}
	if home, ok := v.homes[key]; ok && home.ptr != nil {
		v.homeHits++
		return home.ptr, true
	}
	capBytes := v.homeCapLocked()
	remaining := capBytes - v.homeBytes
	if capBytes == 0 || int64(wb.n) > remaining || v.dlUsed+int64(wb.n)+v.q4kStageBytes > v.budgetBytes {
		v.homeBypasses++
		return nil, false
	}
	wasBatch := C.fvk_batch_active()
	if wasBatch {
		C.fvk_batch_flush()
	}
	ptr := C.fvk_malloc(C.size_t(wb.n))
	if ptr != nil && !v.debugBufferDeviceLocal(&vulkanBuf{ptr: unsafe.Pointer(ptr), n: wb.n}) {
		C.fvk_free(ptr)
		ptr = nil
	}
	if ptr == nil {
		if wasBatch {
			C.fvk_batch_begin()
		}
		v.homeBypasses++
		return nil, false
	}
	C.fvk_d2d(ptr, wb.ptr, C.size_t(wb.n))
	C.fvk_batch_flush()
	if wasBatch {
		C.fvk_batch_begin()
	}
	if v.homes == nil {
		v.homes = make(map[vulkanQ4KHomeKey]vulkanQ4KHome)
	}
	home := vulkanQ4KHome{ptr: ptr, bytes: int64(wb.n)}
	v.homes[key] = home
	v.dlUsed += home.bytes
	v.homeBytes += home.bytes
	v.homeCopied += home.bytes
	v.homeMisses++
	return ptr, true
}
func init() {
	nativeVulkanDispatchProfileEnabled = vulkanUploadAttribution.enabled
	spirv := resolveVulkanSPIRVDir(os.Getenv("FAK_VULKAN_SPIRV"), os.Executable, filepath.EvalSymlinks, os.Stat)
	if spirv == "" {
		return
	}
	cdir := C.CString(spirv)
	defer C.free(unsafe.Pointer(cdir))
	var name [256]C.char
	var discrete C.int
	if C.fvk_init(&name[0], 256, &discrete, cdir) != 0 {
		return
	}
	tier := "integrated"
	if discrete != 0 {
		tier = "discrete"
	}
	totalDeviceLocal := vulkanCapInt64(C.fvk_total_device_local_memory())
	vulkanDev = &vulkanBackend{
		name:                         "vulkan",
		tier:                         tier + ":" + C.GoString(&name[0]),
		haveQ8:                       C.fvk_have_q8() != 0,
		haveQ8GDNInProj:              C.fvk_have_qwen35_gdn_q8_in_proj() != 0,
		haveQ8GDNInProjPanel:         C.fvk_have_qwen35_gdn_q8_in_proj_panel() != 0,
		haveQwenAttentionPostprocess: C.fvk_have_qwen35_attention_postprocess() != 0,
		haveQwenAttentionQG:          C.fvk_have_qwen35_attention_qg() != 0,
		haveQ6KPanel:                 C.fvk_have_q6k_matmul_panel() != 0,
		haveQ5KPanel:                 C.fvk_have_q5k_matmul_panel() != 0,
		haveQwenResidualNorm:         C.fvk_have_qwen35_residual_norm() != 0,
		haveQ8SequencePair:           C.fvk_have_qwen35_q8_pair() != 0,
		haveAttention:                true,
		haveCoopmat:                  C.fvk_have_cooperative_matrix() != 0,
		haveMemoryBudget:             C.fvk_have_memory_budget() != 0,
		totalMem:                     totalDeviceLocal,
		budgetBytes:                  vulkanBudgetBytes(totalDeviceLocal),
		maxBufferBytes:               vulkanCapInt64(C.fvk_max_buffer_bytes()),
		maxStorageBufferRange:        vulkanCapInt64(C.fvk_max_storage_buffer_range()),
		maxMemoryAllocationSize:      vulkanCapInt64(C.fvk_max_memory_allocation_size()),
	}
	fusedPresent, fusedMissing := probeFusedShaders(spirv, os.Stat)
	recordFusedShaderWarnings(fusedMissing, log.Printf)
	vulkanDev.haveQ4KFusedRMSNormMatMul2 = fusedPresent[FusedOpQ4KRMSNormMatMul2]
	vulkanDev.haveQ4KFusedSwiGLUMatMulAdd = fusedPresent[FusedOpQ4KSwiGLUMatMulAdd]
	Register(vulkanDev)
	DeclareFusedOps()
	RegisterDeviceWorkReader("vulkan", readVulkanDeviceWork)
	if vulkanTimestampProfileEnabled() {
		RegisterKernelProfileReader("vulkan", readVulkanKernelProfile)
	}
	carveout, known := vulkanDev.DedicatedVRAMCarveout()
	if vulkanOffloadPagesHostVisible(discrete == 0, carveout, known) {
		C.fvk_set_offload_host_visible(1)
	}
}

// readVulkanDeviceWork reads the shim's always-on atomics without vulkanMu, so a
// scrape or decode-loop sample never waits behind an in-flight submit. The
// per-kernel timestamp profile is the one decode-loop read that does take
// vulkanMu, and it is registered only when that profile is on.
func readVulkanDeviceWork() DeviceWork {
	var dispatches, readback, submitWait C.uint64_t
	C.fvk_device_work_counters(&dispatches, &readback, &submitWait)
	w := DeviceWork{Dispatches: uint64(dispatches), ReadbackBytes: uint64(readback), SubmitWaitNS: uint64(submitWait)}
	w.Submits, w.SubmitsObserved = uint64(C.fvk_device_submits()), true
	readVulkanDeviceSync(&w)
	return w
}

func vulkanTimestampProfileEnabled() bool { return C.fvk_ts_enabled() != 0 }

// readVulkanKernelProfile holds vulkanMu: the shim's timestamp fold is plain
// state that recording and batch collection mutate, so both snapshot calls must
// see one quiescent fold. A fold that has not yet timed its first batch is a
// valid zero baseline; one whose timestamp pool failed is unusable.
func readVulkanKernelProfile() (KernelProfile, bool) {
	vulkanMu.Lock()
	defer vulkanMu.Unlock()
	var tot C.fvk_ts_totals
	n := int(C.fvk_ts_snapshot(&tot, nil, 0))
	if tot.enabled == 0 || (tot.usable == 0 && tot.init_tried != 0) || n < 0 {
		return KernelProfile{}, false
	}
	rows := make([]C.fvk_ts_row, n)
	if n > 0 && int(C.fvk_ts_snapshot(&tot, &rows[0], C.int(n))) != n {
		return KernelProfile{}, false
	}
	p := KernelProfile{
		Batches:         uint64(tot.batches),
		Ops:             uint64(tot.ops),
		Truncated:       uint64(tot.truncated),
		UntimedCompute:  uint64(tot.untimed_compute),
		UntimedTransfer: uint64(tot.untimed_transfer),
		BarriersElided:  uint64(tot.barriers_elided),
		GPUNS:           float64(tot.gpu_ns),
		WallNS:          float64(tot.wall_ns),
		Rows:            make([]KernelRow, 0, n),
	}
	for _, r := range rows {
		p.Rows = append(p.Rows, KernelRow{
			Kernel: C.GoString(C.fvk_ts_kernel_name(r.kid)),
			GX:     uint32(r.gx),
			GY:     uint32(r.gy),
			Calls:  uint64(r.calls),
			NS:     float64(r.ns),
		})
	}
	return p, true
}

// VulkanDebugSetOffloadHostVisible forces the expert-ring page placement for a test and returns
// the prior setting and whether the forced one took effect (it needs a mapped UMA device).
func (v *vulkanBackend) VulkanDebugSetOffloadHostVisible(on bool) (prev, applied bool) {
	vulkanMu.Lock()
	defer vulkanMu.Unlock()
	prev = C.fvk_offload_host_visible() != 0
	flag := C.int(0)
	if on {
		flag = 1
	}
	return prev, C.fvk_set_offload_host_visible(flag) != 0
}

// VulkanOffloadHostVisiblePages counts expert-ring pages allocated in mapped host-visible memory.
func (v *vulkanBackend) VulkanOffloadHostVisiblePages() uint64 {
	vulkanMu.Lock()
	defer vulkanMu.Unlock()
	return uint64(C.fvk_offload_host_visible_pages())
}

func (v *vulkanBackend) VulkanDebugQ2KDispatchSnapshot() (compute, q2k, swiglu, add uint64) {
	vulkanMu.Lock()
	defer vulkanMu.Unlock()
	var p C.fvk_dispatch_profile
	C.fvk_dispatch_profile_snapshot(&p)
	return uint64(p.compute_dispatches), uint64(p.q2k_matmul_dispatches),
		uint64(p.other_swiglu_dispatches), uint64(p.other_add_dispatches)
}

func vulkanCapInt64(v C.uint64_t) int64 {
	u := uint64(v)
	const maxInt64 = uint64(1<<63 - 1)
	if u > maxInt64 {
		return 0
	}
	return int64(u)
}

var vulkanDev *vulkanBackend

type vulkanBuf struct {
	ptr                 unsafe.Pointer
	n                   int
	logicalN            int
	class               MemoryClass
	scalePtr            unsafe.Pointer
	scaleN              int
	scaleBudgetedBytes  int64
	scaleHostVisible    bool
	q8Chunks            []vulkanQ8Chunk
	budgetedWeightBytes int64
	hostVisibleWeight   bool
	// Only a fresh V4.1 attention output opts into checked D2H. The owner is
	// never placed in freeTransient; native pool reuse creates a new Go wrapper
	// with this flag clear. Arbitrary clones/derived tensors do not inherit it.
	v41CheckedRead bool
}

func (v *vulkanBackend) weightArenaStatsLocked() VulkanWeightArenaStats {
	var memoryAllocations, bufferBindings C.uint64_t
	var reservedBytes, liveBytes, peakReservedBytes C.uint64_t
	C.fvk_weight_arena_stats(
		&memoryAllocations,
		&bufferBindings,
		&reservedBytes,
		&liveBytes,
		&peakReservedBytes,
	)
	return VulkanWeightArenaStats{
		MemoryAllocations: uint64(memoryAllocations),
		BufferBindings:    uint64(bufferBindings),
		ReservedBytes:     uint64(reservedBytes),
		LiveBytes:         uint64(liveBytes),
		PeakReservedBytes: uint64(peakReservedBytes),
	}
}

type vulkanQ8Chunk struct {
	rowStart            int
	rows                int
	ptr                 unsafe.Pointer
	n                   int
	scalePtr            unsafe.Pointer
	scaleN              int
	budgetedWeightBytes int64
	hostVisibleWeight   bool
	scaleBudgetedBytes  int64
	scaleHostVisible    bool
}

type vulkanBackend struct {
	name   string
	tier   string
	haveQ8 bool
	// batchNodeSeq advances per declared dispatch inside a batch window so the hazard
	// ledger's edges are unique and deterministic (#12218).
	batchNodeSeq                 int
	haveQ8GDNInProj              bool
	haveQ8GDNInProjPanel         bool
	haveQwenAttentionPostprocess bool
	haveQwenAttentionQG          bool
	haveQ6KPanel                 bool
	haveQ5KPanel                 bool
	haveQwenResidualNorm         bool
	haveQ8SequencePair           bool
	haveCoopmat                  bool
	haveAttention                bool
	transient                    []*vulkanBuf
	freeTransient                map[int][]*vulkanBuf
	transientPoolGauge
	// Strix Halo (GFX1151) preflight subsystems, handed over by the serve runtime
	// when Strix silicon is detected. Retained for the backend's zero-copy UMA and
	// 32MB MALL allocation paths; nil on every discrete/CPU/non-Strix build.
	strixUMA  *strix.UMAPointerManager
	strixMALL *strix.MALLTiler
	// Device-local residency budget (Stage-1 offload). budgetBytes is the cap on device-local
	// memory fak will request for weights; 0 = unbounded (the prior behavior). dlUsed tracks
	// bytes placed device-local so far. When the next weight would exceed the budget it is
	// placed host-visible deliberately (in upload order — early layers stay device-local), so
	// the cold tail spills by CHOICE instead of by losing the allocation race. Set via
	// FAK_GPU_BUDGET_MB. Guarded by vulkanMu (mutated only inside locked upload paths).
	budgetBytes int64
	dlUsed      int64
	hostvisN    int // count of weights placed host-visible (for the bench report)
	// Single-resource caps queried from the Vulkan physical device. maxBufferBytes is the
	// effective STORAGE buffer ceiling: min(maxStorageBufferRange, maxMemoryAllocationSize)
	// when both are known. It does not solve chunking, but it turns a raw driver allocation
	// failure into a deterministic refusal that names the over-cap buffer (#362).
	haveMemoryBudget            bool
	totalMem                    int64
	maxBufferBytes              int64
	maxStorageBufferRange       int64
	maxMemoryAllocationSize     int64
	q4kProfile                  bool
	q4kDeviceCalls              int64
	q4kDevicePackedBytes        int64
	q4kHostVisibleCalls         int64
	q4kHostVisiblePackedBytes   int64
	q4kStage                    bool
	q4kStagePtr                 unsafe.Pointer
	q4kStageBytes               int64
	q4kStagedCalls              int64
	q4kStagedBytes              int64
	q4kStageFallbacks           int64
	homes                       map[vulkanQ4KHomeKey]vulkanQ4KHome
	homeHits                    int64
	homeMisses                  int64
	homeBypasses                int64
	homeBytes                   int64
	homeCopied                  int64
	disableVectorGDN            bool
	vectorGDNCalls              int64
	scalarGDNCalls              int64
	q8GDNFusedInProjCalls       int64
	q8GDNComposedInProjCalls    int64
	qwen35TileKernelCalls       int64
	qwen35TileCopyCalls         int64
	haveQ4KFusedRMSNormMatMul2  bool
	haveQ4KFusedSwiGLUMatMulAdd bool
	forceScalarQ4K              bool
	q4kFusionRMSNormCalls       int64
	q4kFusionSwiGLUCalls        int64
	q4kComposedRMSNormCalls     int64
	q4kComposedSwiGLUCalls      int64
	// strixGEMVKernel holds the admitted gfx1151 Wave32 Q2_K decode GEMV. It is nil unless the
	// roofline decode path was explicitly requested AND admitted (fail-closed); a nil kernel
	// means the path must refuse, never fall back to the scalar CPU/shader composition.
	strixGEMVKernel *strix.Wave32GEMVDecodeKernel
}

// RetireRequestResources fences any recorded work before returning request-owned
// transient buffers to reusable capacity. Cancellation and request-end paths call
// this explicitly; token-boundary Recycle uses the same ordering.
func (v *vulkanBackend) RetireRequestResources() {
	vulkanMu.Lock()
	defer vulkanMu.Unlock()
	// The Go transient pool bypasses fvk_free, so it cannot rely on the shim's
	// g_batchFreed parking. Complete the command buffer first: only then may an
	// address be handed to the next request or token.
	C.fvk_retire_request()
	requireVulkanSubmissionHealthyLocked("RetireRequestResources")
	for _, b := range v.transient {
		if b.ptr != nil {
			v.recycleTransientLocked(b)
			b.ptr = nil
		}
	}
	v.transient = v.transient[:0]
	C.fvk_trim_pool_if_over(512)
}

// Trim frees all pooled transient buffers and asks the C++ shim to release its idle
// device-pool memory, reclaiming VRAM held only for reuse.
func (v *vulkanBackend) Trim() {
	vulkanMu.Lock()
	defer vulkanMu.Unlock()
	v.trimTransientLocked()
	C.fvk_trim_pool()
}

// DeviceMemory reports the Vulkan device-local heap total and, when VK_EXT_memory_budget is
// available, the current device-local budget headroom. Drivers without the extension keep
// the prior fail-open behavior: total known, free unknown.
func (v *vulkanBackend) DeviceMemory() (total, free int64, known bool) {
	if v == nil || v.totalMem <= 0 {
		return 0, FreeUnknown, false
	}
	// Capacity reads also feed synchronous observability paths such as /metrics.
	// A Vulkan dispatch holds vulkanMu while the driver waits for GPU completion;
	// blocking here therefore makes an otherwise healthy HTTP server unscrapeable
	// for the full dispatch. Total memory is immutable after backend creation, so
	// preserve that legitimate value and report only the volatile free value as
	// unavailable while the command stream is busy.
	if !vulkanMu.TryLock() {
		return v.totalMem, FreeUnknown, true
	}
	defer vulkanMu.Unlock()
	if v.haveMemoryBudget {
		var budget C.uint64_t
		var usage C.uint64_t
		var freeBytes C.uint64_t
		if C.fvk_device_local_memory_budget(&budget, &usage, &freeBytes) != 0 {
			if free := vulkanCapInt64(freeBytes); free >= 0 {
				return v.totalMem, free, true
			}
		}
	}
	return v.totalMem, FreeUnknown, true
}

func (v *vulkanBackend) BeginBatch() {
	vulkanMu.Lock()
	defer vulkanMu.Unlock()
	v.batchNodeSeq = 0
	vulkanBatchLedger().begin()
	C.fvk_batch_begin()
}

func (v *vulkanBackend) flushBatchLocked(cycle bool) {
	armed := VulkanHazardLoweringArmed(os.Getenv)
	plan, stats := vulkanBatchLedger().lower(armed)
	vulkanBatchStatsGlobal.observe(stats)
	// Arm the shim only for a window the lowering fully proved, and set one verdict per
	// edge keyed by the successor's recorder ordinal. An unarmed or non-exact window
	// leaves the shim on the coarse global barrier (fail closed).
	if armed && plan.Exact {
		C.fvk_batch_hazards_reset()
		C.fvk_batch_hazards_arm(1)
		for _, edge := range plan.Edges {
			sync := C.int(0)
			if edge.NeedsSync {
				sync = C.int(1)
			}
			C.fvk_batch_hazards_set(C.int(edge.NextShimOrdinal), sync)
		}
	} else {
		C.fvk_batch_hazards_arm(0)
	}
	if cycle {
		C.fvk_batch_cycle()
	} else {
		C.fvk_batch_flush()
	}
	C.fvk_batch_hazards_arm(0)
	C.fvk_batch_hazards_reset()
}

// recordBatchDispatch declares one batched dispatch's buffer ranges to the open hazard
// window. It is a no-op outside a window, so a caller never has to check batch state.
// The node id advances per declaration so a window's edges are stable and unique, and
// the shim's current op ordinal is captured so a verdict binds to the exact recorded op.
func (v *vulkanBackend) recordBatchDispatch(accesses ...VulkanBufferAccess) {
	v.batchNodeSeq++
	ordinal := 0
	if C.fvk_batch_active() {
		ordinal = int(C.fvk_batch_next_ordinal())
	}
	vulkanBatchLedger().record(VulkanDispatchAccess{
		NodeID:      v.batchNodeSeq,
		ShimOrdinal: ordinal,
		Declared:    true,
		Accesses:    accesses,
	})
}

// TeardownResources flushes in-flight work before releasing backend-owned
// reusable resources. Repeated calls are valid; staging buffers can join this
// lifecycle without adding per-operation queue fences. A sticky submission
// failure returns an error without relinquishing Go ownership or accounting.
func (v *vulkanBackend) TeardownResources() error {
	vulkanMu.Lock()
	defer vulkanMu.Unlock()
	C.fvk_batch_flush()
	return vulkanTeardownAfterFlush(int(C.fvk_submission_status()), func() {
		v.freeHomesLocked()
		if v.q4kStagePtr != nil {
			C.fvk_free(v.q4kStagePtr)
			v.dlUsed -= v.q4kStageBytes
			v.q4kStagePtr = nil
			v.q4kStageBytes = 0
		}
		C.fvk_trim_pool()
	})
}

func (v *vulkanBackend) dallocForClass(nbytes int, class MemoryClass, what string) *vulkanBuf {
	requireVulkanSubmissionHealthyLocked("dallocForClass")
	v.checkResourceCap(nbytes, what)
	p := C.fvk_malloc(C.size_t(nbytes))
	if p == nil {
		// Device-local (and the shim's own host-visible storage fallback) is exhausted. Rather
		// than crash the whole run, try a clean host-visible allocation as a last resort — slow
		// but alive. This is what makes a budgeted run degrade gracefully when KV/scratch (which
		// don't go through the weight budget) outgrow the remaining device-local headroom,
		// instead of the old hard panic. A nil here too is a genuine OOM with nowhere left.
		p = C.fvk_malloc_hostvis(C.size_t(nbytes))
		if p == nil {
			panic(&DeviceAllocError{Bytes: nbytes, Site: "vulkan:" + what, Class: class})
		}
	}
	return &vulkanBuf{ptr: unsafe.Pointer(p), n: nbytes, class: class}
}

func (v *vulkanBackend) dallocHostVisFor(nbytes int, what string) *vulkanBuf {
	requireVulkanSubmissionHealthyLocked("dallocHostVisFor")
	v.checkResourceCap(nbytes, what)
	p := C.fvk_malloc_hostvis(C.size_t(nbytes))
	if p == nil {
		panic(&DeviceAllocError{Bytes: nbytes, Site: "vulkan:" + what, Class: MemoryOffload})
	}
	return &vulkanBuf{ptr: unsafe.Pointer(p), n: nbytes, class: MemoryOffload}
}

// dallocHostVisWeightFor is dallocHostVisFor for an immutable weight: on UMA direct upload the
// shim maps a host-coherent allocation so the upload skips the staging copy (fak#13668).
func (v *vulkanBackend) dallocHostVisWeightFor(nbytes int, what string) *vulkanBuf {
	requireVulkanSubmissionHealthyLocked("dallocHostVisWeightFor")
	v.checkResourceCap(nbytes, what)
	p := C.fvk_malloc_hostvis_weight(C.size_t(nbytes))
	if p == nil {
		panic(&DeviceAllocError{Bytes: nbytes, Site: "vulkan:" + what, Class: MemoryOffload})
	}
	return &vulkanBuf{ptr: unsafe.Pointer(p), n: nbytes, class: MemoryOffload}
}

func (v *vulkanBackend) dallocWeightFor(nbytes int, what string) *vulkanBuf {
	requireVulkanSubmissionHealthyLocked("dallocWeightFor")
	if v.budgetBytes > 0 && v.dlUsed+int64(nbytes) > v.budgetBytes {
		buf := v.dallocHostVisWeightFor(nbytes, what)
		v.accountWeightPlacement(buf, nbytes)
		return buf
	}
	v.checkResourceCap(nbytes, what)
	arenaLimit := v.totalMem
	if v.budgetBytes > 0 {
		arenaLimit = v.budgetBytes
	}
	var maxArenaBytes C.uint64_t
	if arenaLimit > 0 {
		maxArenaBytes = C.uint64_t(arenaLimit)
	}
	p := C.fvk_malloc_weight(C.size_t(nbytes), maxArenaBytes)
	var buf *vulkanBuf
	if p == nil {
		// Arena exhaustion must not escape its declared reservation bound by falling back to an
		// untracked device allocation. Preserve the existing deliberate host-visible recovery.
		buf = v.dallocHostVisWeightFor(nbytes, what)
	} else {
		buf = &vulkanBuf{ptr: unsafe.Pointer(p), n: nbytes, class: MemoryWeights}
	}
	v.accountWeightPlacement(buf, nbytes)
	return buf
}

// dallocWeightClassFor places a K-quant weight. A MemoryOffload page (an expert-ring page-in,
// evicted and replaced while the model runs) takes the size-bucketed device pool, so an evicted
// page's buffer is reused by the next same-size page-in; every other weight keeps the bump-only
// arena, whose bytes are released only when every arena buffer is dead. Both keep the residency
// budget's host-visible spill. Caller holds vulkanMu.
func (v *vulkanBackend) dallocWeightClassFor(nbytes int, class MemoryClass, what string) *vulkanBuf {
	if class != MemoryOffload {
		return v.dallocWeightFor(nbytes, what)
	}
	requireVulkanSubmissionHealthyLocked("dallocWeightClassFor")
	if v.budgetBytes > 0 && v.dlUsed+int64(nbytes) > v.budgetBytes {
		buf := v.dallocHostVisWeightFor(nbytes, what)
		v.accountWeightPlacement(buf, nbytes)
		return buf
	}
	v.checkResourceCap(nbytes, what)
	var buf *vulkanBuf
	if p := C.fvk_malloc_offload_weight(C.size_t(nbytes)); p != nil {
		buf = &vulkanBuf{ptr: unsafe.Pointer(p), n: nbytes, class: MemoryOffload}
	} else {
		buf = v.dallocHostVisWeightFor(nbytes, what)
	}
	v.accountWeightPlacement(buf, nbytes)
	return buf
}

// VulkanOffloadWeightCounters reports how many paged-weight page-ins reused a pooled device
// buffer versus allocated fresh device memory. A ring that churns within its budget settles on
// reuse; steady fresh growth means pages are not coming back.
func (v *vulkanBackend) VulkanOffloadWeightCounters() (reused, fresh uint64) {
	vulkanMu.Lock()
	defer vulkanMu.Unlock()
	var r, f C.uint64_t
	C.fvk_offload_weight_stats(&r, &f)
	return uint64(r), uint64(f)
}

func (v *vulkanBackend) dallocTransient(nbytes int) *vulkanBuf {
	requireVulkanSubmissionHealthyLocked("dallocTransient")
	if v.freeTransient != nil {
		bucket := v.freeTransient[nbytes]
		if len(bucket) > 0 {
			b := bucket[len(bucket)-1]
			v.freeTransient[nbytes] = bucket[:len(bucket)-1]
			v.reused(nbytes)
			if !v.debugBufferDeviceLocal(b) {
				C.fvk_free(b.ptr)
				return v.dallocFor(nbytes, "transient storage buffer")
			}
			return b
		}
	}
	return v.dallocFor(nbytes, "transient storage buffer")
}

func (v *vulkanBackend) recycleTransientLocked(b *vulkanBuf) {
	requireVulkanSubmissionHealthyLocked("recycleTransientLocked")
	if b == nil || b.ptr == nil {
		return
	}
	if v.freeTransient == nil {
		v.freeTransient = make(map[int][]*vulkanBuf)
	}
	if !v.debugBufferDeviceLocal(b) {
		C.fvk_free(b.ptr)
		return
	}
	bucket := v.freeTransient[b.n]
	owner := &vulkanBuf{ptr: b.ptr, n: b.n, class: b.class}
	if len(bucket) < vulkanGoPoolBucketCap {
		v.freeTransient[b.n] = append(bucket, owner)
		v.parked(b.n)
	} else {
		C.fvk_free(owner.ptr)
	}
}

func (v *vulkanBackend) trimTransientLocked() {
	requireVulkanSubmissionHealthyLocked("trimTransientLocked")
	for _, bucket := range v.freeTransient {
		for _, b := range bucket {
			if b.ptr != nil {
				C.fvk_free(b.ptr)
				b.ptr = nil
			}
		}
	}
	clear(v.freeTransient)
	v.drained()
}

func (v *vulkanBackend) uploadClass(t Tensor, as Dtype, class MemoryClass, what string) Tensor {
	requireRowMajor("vulkan Upload", t)
	vulkanMu.Lock()
	defer vulkanMu.Unlock()
	if vulkanUploadAttribution.enabled {
		// Register after Unlock so partial native-accounted uploads are recorded
		// before releasing the lock, including when an upload panics.
		defer vulkanBeginUploadAttributionLocked(class)()
	}
	hb, ok := t.buf.(HostBuffer)
	if !ok {
		panic("compute: vulkan Upload expects host data")
	}
	if t.Dtype == Q4_K {
		return v.uploadQ4KLocked(t, class)
	}
	if t.Dtype == Q6_K {
		if as != Q6_K {
			panic("compute: vulkan packed Q6_K upload requires as=Q6_K")
		}
		return v.uploadQ6KLocked(t, class)
	}
	if t.Dtype == Q5_K {
		if as != Q5_K {
			panic("compute: vulkan packed Q5_K upload requires as=Q5_K")
		}
		return v.uploadQ5KLocked(t, class)
	}
	if t.Dtype == Q3_K {
		if as != Q3_K {
			panic("compute: vulkan packed Q3_K upload requires as=Q3_K")
		}
		return v.uploadQ3KLocked(t, class)
	}
	if t.Dtype == Q2_K {
		return v.uploadQ2KLocked(t, class)
	}
	if isRawIQ(t.Dtype) {
		return v.uploadRawIQLocked(t)
	}
	if t.Dtype == Q8_0 {
		if t.Quant == nil {
			panic("compute: vulkan Upload Q8 tensor missing QuantSpec")
		}
		return v.uploadQ8Locked(t.Shape, hb.I8(), t.Quant.Scale, t.Quant.Block)
	}
	if t.Dtype != F32 {
		panic("compute: vulkan Upload supports only F32 today (got " + t.Dtype.String() + ")")
	}
	f := hb.F32()
	if class != MemoryWeights {
		if as != F32 {
			panic("compute: vulkan classed Upload supports only F32 activation/runtime uploads")
		}
		buf := v.dallocForClass(t.Numel()*F32.Bytes(), class, what)
		out := makeF32TensorLike(v, t, buf)
		return finishF32Upload(out, f, func(values []float32) {
			C.fvk_h2d(buf.ptr, unsafe.Pointer(&values[0]), C.size_t(len(values)*4))
		})
	}
	if as == Q8_0 {
		q := QuantizeQ8(Default(), t.Shape, f, 32)
		qh := q.buf.(HostBuffer)
		return v.uploadQ8Locked(q.Shape, qh.I8(), q.Quant.Scale, q.Quant.Block)
	}
	buf := v.dallocWeightFor(t.Numel()*F32.Bytes(), what)
	out := makeF32TensorLike(v, t, buf)
	return finishF32Upload(out, f, func(values []float32) {
		C.fvk_h2d(buf.ptr, unsafe.Pointer(&values[0]), C.size_t(len(values)*4))
	})
}

func (v *vulkanBackend) uploadQ4KLocked(t Tensor, class MemoryClass) Tensor {
	hb, ok := t.buf.(HostBuffer)
	if !ok || len(t.Shape) != 2 || t.Shape[1]%256 != 0 {
		panic("compute: vulkan Q4_K upload requires host raw bytes and [out,in] with in divisible by 256")
	}
	codes := hb.I8()
	raw := i8View(codes)
	want := t.Shape[0] * (t.Shape[1] / 256) * 144
	if len(raw) != want {
		panic("compute: vulkan Q4_K raw byte length does not match shape")
	}
	buf := v.dallocWeightClassFor(len(raw), class, "Q4_K weight buffer "+shapeText(t.Shape))
	if len(raw) > 0 {
		C.fvk_h2d(buf.ptr, unsafe.Pointer(&raw[0]), C.size_t(len(raw)))
	}
	return makeTensor(v, Q4_K, RowMajor, append([]int(nil), t.Shape...), nil, buf)
}

func (v *vulkanBackend) uploadQ6KLocked(t Tensor, class MemoryClass) Tensor {
	hb, ok := t.buf.(HostBuffer)
	if !ok || len(t.Shape) != 2 || t.Shape[0] <= 0 || t.Shape[1] <= 0 || t.Shape[1]%256 != 0 {
		panic("compute: vulkan Q6_K upload requires host raw bytes and [out,in] with positive in divisible by 256")
	}
	if C.fvk_have_q6k_matmul() == 0 {
		panic("compute: vulkan Q6_K upload requested but the loaded shader bundle lacks q6k_matmul")
	}
	raw := i8View(hb.I8())
	payloadBytes, residentBytes := vulkanQ6KByteSizes(t.Shape[0], t.Shape[1])
	if len(raw) != payloadBytes {
		panic("compute: vulkan Q6_K raw byte length does not match shape")
	}
	// The shader byte-addresses a uint SSBO. Zero-fill the allocation tail so a
	// final 210-byte block has a complete descriptor-visible word.
	resident := raw
	if residentBytes != payloadBytes {
		resident = make([]byte, residentBytes)
		copy(resident, raw)
	}
	buf := v.dallocWeightClassFor(residentBytes, class, "Q6_K weight buffer "+shapeText(t.Shape))
	buf.logicalN = payloadBytes
	if residentBytes > 0 {
		C.fvk_h2d(buf.ptr, unsafe.Pointer(&resident[0]), C.size_t(residentBytes))
	}
	return makeTensor(v, Q6_K, RowMajor, append([]int(nil), t.Shape...), t.Quant, buf)
}

func (v *vulkanBackend) uploadQ5KLocked(t Tensor, class MemoryClass) Tensor {
	hb, ok := t.buf.(HostBuffer)
	if !ok || len(t.Shape) != 2 || t.Shape[0] <= 0 || t.Shape[1] <= 0 || t.Shape[1]%256 != 0 {
		panic("compute: vulkan Q5_K upload requires host raw bytes and [out,in] with positive in divisible by 256")
	}
	if C.fvk_have_q5k_matmul() == 0 {
		panic("compute: vulkan Q5_K upload requested but the loaded shader bundle lacks q5k_matmul")
	}
	raw := i8View(hb.I8())
	payloadBytes, residentBytes := vulkanQ5KByteSizes(t.Shape[0], t.Shape[1])
	if len(raw) != payloadBytes {
		panic("compute: vulkan Q5_K raw byte length does not match shape")
	}
	// A 176-byte Q5_K superblock is four-byte aligned, but pad the allocation
	// tail so the final word load stays inside the descriptor range.
	resident := raw
	if residentBytes != payloadBytes {
		resident = make([]byte, residentBytes)
		copy(resident, raw)
	}
	buf := v.dallocWeightClassFor(residentBytes, class, "Q5_K weight buffer "+shapeText(t.Shape))
	buf.logicalN = payloadBytes
	if residentBytes > 0 {
		C.fvk_h2d(buf.ptr, unsafe.Pointer(&resident[0]), C.size_t(residentBytes))
	}
	return makeTensor(v, Q5_K, RowMajor, append([]int(nil), t.Shape...), t.Quant, buf)
}

func (v *vulkanBackend) uploadQ2KLocked(t Tensor, class MemoryClass) Tensor {
	hb, ok := t.buf.(HostBuffer)
	if !ok || len(t.Shape) != 2 || t.Shape[1]%q2kSuper != 0 {
		panic("compute: vulkan Q2_K upload requires host raw bytes and [out,in] with in divisible by 256")
	}
	codes := hb.I8()
	raw := i8View(codes)
	want := t.Shape[0] * (t.Shape[1] / q2kSuper) * q2kSuperBlock
	if len(raw) != want {
		panic("compute: vulkan Q2_K raw byte length does not match shape")
	}
	buf := v.dallocWeightClassFor(len(raw), class, "Q2_K weight buffer "+shapeText(t.Shape))
	if len(raw) > 0 {
		C.fvk_h2d(buf.ptr, unsafe.Pointer(&raw[0]), C.size_t(len(raw)))
	}
	return makeTensor(v, Q2_K, RowMajor, append([]int(nil), t.Shape...), t.Quant, buf)
}

func (v *vulkanBackend) uploadQ3KLocked(t Tensor, class MemoryClass) Tensor {
	hb, ok := t.buf.(HostBuffer)
	if !ok || len(t.Shape) != 2 || t.Shape[0] <= 0 || t.Shape[1] <= 0 || t.Shape[1]%q3kSuper != 0 {
		panic("compute: vulkan Q3_K upload requires host raw bytes and [out,in] with positive in divisible by 256")
	}
	if C.fvk_have_q3k_matmul() == 0 {
		panic("compute: vulkan Q3_K upload requested but the loaded shader bundle lacks q3k_matmul")
	}
	raw := i8View(hb.I8())
	payloadBytes, residentBytes := vulkanQ3KByteSizes(t.Shape[0], t.Shape[1])
	if len(raw) != payloadBytes {
		panic("compute: vulkan Q3_K raw byte length does not match shape")
	}
	// A 110-byte Q3_K super-block is only two-byte aligned, so pad the allocation tail
	// until the final descriptor-visible u32 load stays inside the buffer range.
	resident := raw
	if residentBytes != payloadBytes {
		resident = make([]byte, residentBytes)
		copy(resident, raw)
	}
	buf := v.dallocWeightClassFor(residentBytes, class, "Q3_K weight buffer "+shapeText(t.Shape))
	buf.logicalN = payloadBytes
	if residentBytes > 0 {
		C.fvk_h2d(buf.ptr, unsafe.Pointer(&resident[0]), C.size_t(residentBytes))
	}
	return makeTensor(v, Q3_K, RowMajor, append([]int(nil), t.Shape...), t.Quant, buf)
}
func (v *vulkanBackend) uploadQ8Locked(shape []int, codes []int8, scales []float32, block int) Tensor {
	return v.uploadQ8WithOperations(shape, codes, scales, block,
		v.dallocWeightFor,
		func(dst, src unsafe.Pointer, bytes int) { C.fvk_h2d(dst, src, C.size_t(bytes)) },
		func(ptr unsafe.Pointer) { C.fvk_free(ptr) },
	)
}

// Read returns the tensor as host f32: a host-backed buffer is returned directly, a
// device buffer is copied D2H into a fresh slice (the device-to-host fence).
func (v *vulkanBackend) Read(t Tensor) []float32 {
	vulkanMu.Lock()
	defer vulkanMu.Unlock()
	return readF32Tensor(t, func(buf Buffer, out []float32) {
		db := buf.(*vulkanBuf)
		if len(out) > 0 {
			var status int
			if db.v41CheckedRead {
				status = int(C.fvk_v41_d2h(unsafe.Pointer(&out[0]), db.ptr, C.size_t(len(out)*4)))
			} else {
				status = int(C.fvk_d2h(unsafe.Pointer(&out[0]), db.ptr, C.size_t(len(out)*4)))
			}
			if status != 0 {
				panic(vulkanReadError(status))
			}
		}
	})
}

func vulkanReadError(status int) *BackendError {
	class := VulkanClassSubmissionFailed
	sentinel := ErrVulkanSubmissionFailed
	message := fmt.Sprintf("device-to-host copy failed with native status %d", status)
	switch status {
	case -4: // VK_ERROR_DEVICE_LOST
		class = VulkanClassDeviceLost
		sentinel = ErrVulkanDeviceLost
		message = fmt.Sprintf("device lost during device-to-host copy (native status %d)", status)
	case -1, -2: // VK_ERROR_OUT_OF_HOST_MEMORY, VK_ERROR_OUT_OF_DEVICE_MEMORY
		class = VulkanClassAllocationFailed
		sentinel = ErrVulkanAllocationFailed
		message = fmt.Sprintf("device-to-host staging allocation failed (native status %d)", status)
	case int(C.FVK_D2H_STAGING_ALLOCATION_FAILED):
		class = VulkanClassAllocationFailed
		sentinel = ErrVulkanAllocationFailed
		message = "device-to-host staging allocation failed (native cause unavailable)"
	}
	return &BackendError{
		Backend: "vulkan",
		Class:   class,
		Site:    "Read",
		Message: message,
		Err:     sentinel,
	}
}

// CloneTensor makes an independently owned device-to-device copy for persistent
// backend state. fvk_d2d records into an open Vulkan batch when one exists, so the
// flush is part of the clone contract: after this method returns either owner may be
// freed without invalidating the other's bytes.
func (v *vulkanBackend) CloneTensor(t Tensor) (Tensor, error) {
	vulkanMu.Lock()
	defer vulkanMu.Unlock()
	b, ok := t.buf.(*vulkanBuf)
	if !ok || b == nil || b.ptr == nil {
		return Tensor{}, fmt.Errorf("vulkan: CloneTensor requires a live vulkan tensor")
	}
	if b.scalePtr != nil || len(b.q8Chunks) != 0 {
		return Tensor{}, fmt.Errorf("vulkan: CloneTensor does not support tensors with auxiliary buffers")
	}
	if b.n <= 0 {
		return Tensor{}, fmt.Errorf("vulkan: CloneTensor invalid allocation size %d", b.n)
	}
	class := b.class
	if class == "" {
		class = MemoryUnknown
	}
	dup := v.dallocForClass(b.n, class, "tensor clone "+shapeText(t.Shape))
	dup.logicalN = b.logicalN
	C.fvk_d2d(dup.ptr, b.ptr, C.size_t(b.n))
	C.fvk_batch_flush()
	out := t
	out.Shape = append([]int(nil), t.Shape...)
	out.buf = dup
	return out, nil
}

// Free releases the tensor's device buffer (and its companion Q8 scale buffer, if any)
// back to the shim and nils the handle; it is a no-op for a non-device tensor.
func (v *vulkanBackend) Free(t Tensor) {
	vulkanMu.Lock()
	defer vulkanMu.Unlock()
	if db, ok := t.buf.(*vulkanBuf); ok {
		v.freeQ8ChunksWithOperation(db, func(ptr unsafe.Pointer) { C.fvk_free(ptr) })
		if db.ptr == nil {
			return
		}
		if db.scalePtr != nil {
			C.fvk_free(db.scalePtr)
			if db.scaleBudgetedBytes > 0 {
				v.dlUsed -= db.scaleBudgetedBytes
				db.scaleBudgetedBytes = 0
			}
			if db.scaleHostVisible {
				if v.hostvisN > 0 {
					v.hostvisN--
				}
				db.scaleHostVisible = false
			}
			db.scalePtr = nil
			db.scaleN = 0
		}
		C.fvk_free(db.ptr)
		db.ptr = nil
		if db.budgetedWeightBytes > 0 {
			v.dlUsed -= db.budgetedWeightBytes
			if v.dlUsed < 0 {
				v.dlUsed = 0
			}
			db.budgetedWeightBytes = 0
		}
		if db.hostVisibleWeight {
			if v.hostvisN > 0 {
				v.hostvisN--
			}
			db.hostVisibleWeight = false
		}
	}
}

// SupportsQ6KMatMul reports whether the loaded bundle contains the optional
// packed Q6_K projection pipeline. Callers can reject admission before allocating.
func (v *vulkanBackend) SupportsQ6KMatMul() bool {
	return v != nil && C.fvk_have_q6k_matmul() != 0
}

// SupportsQ5KMatMul reports whether the loaded bundle contains the optional
// packed Q5_K projection pipeline. Callers can reject admission before allocating.
func (v *vulkanBackend) SupportsQ5KMatMul() bool {
	return v != nil && C.fvk_have_q5k_matmul() != 0
}

// SupportsQ3KMatMul reports whether the loaded bundle contains the optional packed
// Q3_K projection pipeline. Callers can reject admission before allocating.
func (v *vulkanBackend) SupportsQ3KMatMul() bool {
	return v != nil && C.fvk_have_q3k_matmul() != 0
}

func (v *vulkanBackend) VulkanDebugBatchActive() bool {
	vulkanMu.Lock()
	defer vulkanMu.Unlock()
	return bool(C.fvk_batch_active())
}

func (v *vulkanBackend) VulkanDebugBatchInflight() bool {
	vulkanMu.Lock()
	defer vulkanMu.Unlock()
	return C.fvk_batch_inflight() != 0
}

func (v *vulkanBackend) VulkanDebugResetQ4KStage() {
	vulkanMu.Lock()
	defer vulkanMu.Unlock()
	C.fvk_batch_flush()
	v.freeHomesLocked()
	if v.q4kStagePtr != nil {
		C.fvk_free(v.q4kStagePtr)
		v.dlUsed -= v.q4kStageBytes
		v.q4kStagePtr = nil
		v.q4kStageBytes = 0
	}
	v.q4kStagedCalls = 0
	v.q4kStagedBytes = 0
	v.q4kStageFallbacks = 0
	v.homeHits = 0
	v.homeMisses = 0
	v.homeBypasses = 0
	v.homeCopied = 0
}

func (v *vulkanBackend) ensureQ4KStageLocked(bytes int) unsafe.Pointer {
	need := int64(bytes)
	if v.q4kStagePtr != nil && v.q4kStageBytes >= need {
		return v.q4kStagePtr
	}
	old := v.q4kStageBytes
	if v.budgetBytes > 0 && v.dlUsed-old+need > v.budgetBytes {
		v.q4kStageFallbacks++
		return nil
	}
	resumeBatch := C.fvk_batch_active()
	if resumeBatch {
		defer C.fvk_batch_begin()
	}
	// Growth is rare and must not release storage referenced by pending commands.
	C.fvk_batch_flush()
	if v.q4kStagePtr != nil {
		C.fvk_free(v.q4kStagePtr)
		v.dlUsed -= old
		v.q4kStagePtr = nil
		v.q4kStageBytes = 0
	}
	v.checkResourceCap(bytes, "Q4_K staging buffer")
	p := C.fvk_malloc(C.size_t(bytes))
	if p == nil {
		v.q4kStageFallbacks++
		return nil
	}
	stage := &vulkanBuf{ptr: unsafe.Pointer(p), n: bytes}
	if !v.debugBufferDeviceLocal(stage) {
		C.fvk_free(p)
		v.q4kStageFallbacks++
		return nil
	}
	v.q4kStagePtr = unsafe.Pointer(p)
	v.q4kStageBytes = need
	v.dlUsed += need
	return v.q4kStagePtr
}

func (v *vulkanBackend) q4kMatMulLocked(w, x, y Tensor, out, in, P int) {
	wb := w.buf.(*vulkanBuf)
	if v.q4kProfile {
		v.profileQ4KMatMulLocked(wb.n, wb.hostVisibleWeight, v.debugBufferDeviceLocal(wb))
	}
	weight := wb.ptr
	if v.q4kStage && wb.hostVisibleWeight {
		if home, ok := v.q4kHomeLocked(wb); ok {
			weight = home
		} else if stage := v.ensureQ4KStageLocked(wb.n); stage != nil {
			C.fvk_d2d(stage, wb.ptr, C.size_t(wb.n))
			weight = stage
			v.q4kStagedCalls++
			v.q4kStagedBytes += int64(wb.n)
		}
	}
	if v.mmCM1MatMulPtrLocked(Q4_K, weight, x, y, out, in, P, "q4k_matmul") {
		return
	}
	_, _, _ = v.Q4KMatMul2DDispatchGrid(out, P)
	C.fvk_q4k_matmul_f32(weight, v.vp(x), v.vp(y), C.int(out), C.int(in), C.int(P))
}

func (v *vulkanBackend) q2kMatMulLocked(w, x, y Tensor, out, in, P int) {
	wb := w.buf.(*vulkanBuf)
	C.fvk_q2k_matmul_f32(wb.ptr, v.vp(x), v.vp(y), C.int(out), C.int(in), C.int(P))
}

func (v *vulkanBackend) validateQ6KMatMulInputs(w, x Tensor, P int) (out, in int) {
	if C.fvk_have_q6k_matmul() == 0 {
		panic("compute: vulkan Q6_K matmul requested but the loaded shader bundle lacks q6k_matmul")
	}
	if w.Dtype != Q6_K || x.Dtype != F32 || len(w.Shape) != 2 {
		panic("compute: vulkan Q6_K matmul requires a 2D Q6_K weight and F32 input")
	}
	if w.Backend() != Backend(v) || x.Backend() != Backend(v) || !w.Ready() || !x.Ready() {
		panic("compute: vulkan Q6_K matmul requires ready tensors owned by this backend")
	}
	if _, ok := w.buf.(*vulkanBuf); !ok {
		panic("compute: vulkan Q6_K weight lacks a Vulkan buffer")
	}
	if _, ok := x.buf.(*vulkanBuf); !ok {
		panic("compute: vulkan Q6_K input lacks a Vulkan buffer")
	}
	out, in = w.Shape[0], w.Shape[1]
	payloadBytes, _ := vulkanQ6KByteSizes(out, in)
	wb := w.buf.(*vulkanBuf)
	if wb.logicalN != payloadBytes {
		panic("compute: vulkan Q6_K resident payload does not match weight shape")
	}
	if P <= 0 || uint64(P) > vulkanQ6KMaxIndex/uint64(in) ||
		uint64(P) > vulkanQ6KMaxIndex/uint64(out) {
		panic("compute: vulkan Q6_K activation or output exceeds uint32 shader indexing")
	}
	if uint64(P) > vulkanQ6KMaxCInt {
		panic("compute: vulkan Q6_K token count exceeds the C int ABI")
	}
	yElements := uint64(P) * uint64(out)
	dispatchGroups := (yElements + 63) / 64
	if maxGroups := uint64(C.fvk_max_compute_work_group_count_x()); maxGroups == 0 || dispatchGroups > maxGroups {
		panic("compute: vulkan Q6_K dispatch exceeds maxComputeWorkGroupCount[0]")
	}
	if x.Numel() != int(uint64(P)*uint64(in)) {
		panic("compute: vulkan Q6_K input shape does not match P*in")
	}
	return out, in
}

func (v *vulkanBackend) q6kMatMulLocked(w, x, y Tensor, P int) {
	out, in := v.validateQ6KMatMulInputs(w, x, P)
	if y.Dtype != F32 || y.Backend() != Backend(v) || !y.Ready() || y.Numel() != P*out {
		panic("compute: vulkan Q6_K output is not a ready P*out F32 Vulkan tensor")
	}
	if v.tryQ6KPanelLocked(w, x, y, out, in, P) {
		return
	}
	wb := w.buf.(*vulkanBuf)
	C.fvk_q6k_matmul_f32(wb.ptr, v.vp(x), v.vp(y), C.int(out), C.int(in), C.int(P))
}

func (v *vulkanBackend) validateQ5KMatMulInputs(w, x Tensor, P int) (out, in int) {
	if C.fvk_have_q5k_matmul() == 0 {
		panic("compute: vulkan Q5_K matmul requested but the loaded shader bundle lacks q5k_matmul")
	}
	if w.Dtype != Q5_K || x.Dtype != F32 || len(w.Shape) != 2 {
		panic("compute: vulkan Q5_K matmul requires a 2D Q5_K weight and F32 input")
	}
	if w.Backend() != Backend(v) || x.Backend() != Backend(v) || !w.Ready() || !x.Ready() {
		panic("compute: vulkan Q5_K matmul requires ready tensors owned by this backend")
	}
	if _, ok := w.buf.(*vulkanBuf); !ok {
		panic("compute: vulkan Q5_K weight lacks a Vulkan buffer")
	}
	if _, ok := x.buf.(*vulkanBuf); !ok {
		panic("compute: vulkan Q5_K input lacks a Vulkan buffer")
	}
	out, in = w.Shape[0], w.Shape[1]
	payloadBytes, _ := vulkanQ5KByteSizes(out, in)
	wb := w.buf.(*vulkanBuf)
	if wb.logicalN != payloadBytes {
		panic("compute: vulkan Q5_K resident payload does not match weight shape")
	}
	if P <= 0 || uint64(P) > vulkanQ5KMaxIndex/uint64(in) ||
		uint64(P) > vulkanQ5KMaxIndex/uint64(out) {
		panic("compute: vulkan Q5_K activation or output exceeds uint32 shader indexing")
	}
	if uint64(P) > vulkanQ5KMaxCInt {
		panic("compute: vulkan Q5_K token count exceeds the C int ABI")
	}
	yElements := uint64(P) * uint64(out)
	dispatchGroups := (yElements + 63) / 64
	if maxGroups := uint64(C.fvk_max_compute_work_group_count_x()); maxGroups == 0 || dispatchGroups > maxGroups {
		panic("compute: vulkan Q5_K dispatch exceeds maxComputeWorkGroupCount[0]")
	}
	if x.Numel() != int(uint64(P)*uint64(in)) {
		panic("compute: vulkan Q5_K input shape does not match P*in")
	}
	return out, in
}

func (v *vulkanBackend) q5kMatMulLocked(w, x, y Tensor, P int) {
	out, in := v.validateQ5KMatMulInputs(w, x, P)
	if y.Dtype != F32 || y.Backend() != Backend(v) || !y.Ready() || y.Numel() != P*out {
		panic("compute: vulkan Q5_K output is not a ready P*out F32 Vulkan tensor")
	}
	if v.tryQ5KPanelLocked(w, x, y, out, in, P) {
		return
	}
	wb := w.buf.(*vulkanBuf)
	C.fvk_q5k_matmul_f32(wb.ptr, v.vp(x), v.vp(y), C.int(out), C.int(in), C.int(P))
}

func (v *vulkanBackend) validateQ3KMatMulInputs(w, x Tensor, P int) (out, in int) {
	if C.fvk_have_q3k_matmul() == 0 {
		panic("compute: vulkan Q3_K matmul requested but the loaded shader bundle lacks q3k_matmul")
	}
	if w.Dtype != Q3_K || x.Dtype != F32 || len(w.Shape) != 2 {
		panic("compute: vulkan Q3_K matmul requires a 2D Q3_K weight and F32 input")
	}
	if w.Backend() != Backend(v) || x.Backend() != Backend(v) || !w.Ready() || !x.Ready() {
		panic("compute: vulkan Q3_K matmul requires ready tensors owned by this backend")
	}
	if _, ok := w.buf.(*vulkanBuf); !ok {
		panic("compute: vulkan Q3_K weight lacks a Vulkan buffer")
	}
	if _, ok := x.buf.(*vulkanBuf); !ok {
		panic("compute: vulkan Q3_K input lacks a Vulkan buffer")
	}
	out, in = w.Shape[0], w.Shape[1]
	payloadBytes, _ := vulkanQ3KByteSizes(out, in)
	wb := w.buf.(*vulkanBuf)
	if wb.logicalN != payloadBytes {
		panic("compute: vulkan Q3_K resident payload does not match weight shape")
	}
	if P <= 0 || uint64(P) > vulkanQ3KMaxIndex/uint64(in) ||
		uint64(P) > vulkanQ3KMaxIndex/uint64(out) {
		panic("compute: vulkan Q3_K activation or output exceeds uint32 shader indexing")
	}
	if uint64(P) > vulkanQ3KMaxCInt {
		panic("compute: vulkan Q3_K token count exceeds the C int ABI")
	}
	yElements := uint64(P) * uint64(out)
	dispatchGroups := (yElements + 63) / 64
	if maxGroups := uint64(C.fvk_max_compute_work_group_count_x()); maxGroups == 0 || dispatchGroups > maxGroups {
		panic("compute: vulkan Q3_K dispatch exceeds maxComputeWorkGroupCount[0]")
	}
	if x.Numel() != int(uint64(P)*uint64(in)) {
		panic("compute: vulkan Q3_K input shape does not match P*in")
	}
	return out, in
}

func (v *vulkanBackend) q3kMatMulLocked(w, x, y Tensor, P int) {
	out, in := v.validateQ3KMatMulInputs(w, x, P)
	if y.Dtype != F32 || y.Backend() != Backend(v) || !y.Ready() || y.Numel() != P*out {
		panic("compute: vulkan Q3_K output is not a ready P*out F32 Vulkan tensor")
	}
	wb := w.buf.(*vulkanBuf)
	C.fvk_q3k_matmul_f32(wb.ptr, v.vp(x), v.vp(y), C.int(out), C.int(in), C.int(P))
}

// MatMul dispatches the decode GEMV on the device. The kernel-event emission
// point lives here, not in the per-dtype q*kMatMulLocked helpers, because this
// is the single function every weight dtype and every dispatch shape funnels
// through: one event per MatMul, so a dispatch can never be double-counted, and
// a kernel that ran is always reported.
//
// The device timing is resolved BEFORE the dispatch is recorded into the command
// buffer, from the fail-closed performance-query surface only. This shim exposes
// no per-dispatch performance-query counter read, so on today's devices the
// honest verdict is the typed-unavailable marker — never a host-monotonic
// number wearing a device timer domain.
//
// The probe runs before vulkanMu is taken and the event is recorded after it is
// released: the probe locks vulkanMu itself (sync.Mutex is not reentrant), and the
// process observer must never run while the device lock is held.
func (v *vulkanBackend) MatMul(w, x Tensor) Tensor {
	emitKernel := computetrace.Emitting()
	var kernelStarted time.Time
	var kernelTiming vulkanKernelTiming
	if emitKernel {
		kernelTiming = vulkanKernelTimingFrom(ObservePhasePerformanceQuery(v), vulkanKernelPhase, nil)
		defer func() {
			recordVulkanMatMulKernel(v.Name(), w, x, kernelStarted, kernelTiming)
		}()
	}
	vulkanMu.Lock()
	defer vulkanMu.Unlock()
	if emitKernel {
		kernelStarted = time.Now()
	}
	if w.Dtype == Q6_K {
		v.validateQ6KMatMulInputs(w, x, 1)
	}
	if w.Dtype == Q5_K {
		v.validateQ5KMatMulInputs(w, x, 1)
	}
	if w.Dtype == Q3_K {
		v.validateQ3KMatMulInputs(w, x, 1)
	}
	out, in := w.Shape[0], w.Shape[1]
	if v41ScalarHeadShape(w.Dtype, out, in, 1) && v.v41ScalarHeadAvailableLocked(out, in, 1) {
		y := v.v41ScalarHeadLocked(w, x, 1)
		y.Shape = []int{out}
		return y
	}
	y, _ := v.devTr([]int{out}, F32)
	if isRawIQ(w.Dtype) {
		v.iqMatVecLocked(w, x, y, out, in, 1)
		return y
	}
	switch w.Dtype {
	case F32:
		C.fvk_matmul_f32(v.vp(w), v.vp(x), v.vp(y), C.int(out), C.int(in), 1)
	case Q8_0:
		v.q8MatMulLocked(w, x, y, out, in, 1)
	case Q4_K:
		v.q4kMatMulLocked(w, x, y, out, in, 1)
	case Q6_K:
		v.q6kMatMulLocked(w, x, y, 1)
	case Q5_K:
		v.q5kMatMulLocked(w, x, y, 1)
	case Q3_K:
		v.q3kMatMulLocked(w, x, y, 1)
	case Q2_K:
		if v.strixWave32DecodeGEMVRequested() {
			// Roofline decode path: the gfx1151 Wave32 Q2_K GEMV is requested explicitly.
			// It must be dispatched as a real device kernel or the call refuses — never a
			// silent degradation to the scalar CPU/q2k shader path (fail closed).
			if err := v.requireStrixWave32DecodeGEMV(); err != nil {
				panic("compute: vulkan " + err.Error())
			}
			v.strixWave32GEMVDecodeLocked(w, x, y, out, in)
		} else {
			v.q2kMatMulLocked(w, x, y, out, in, 1)
		}
	default:
		panic("compute: vulkan MatMul unsupported weight dtype " + w.Dtype.String())
	}
	return y
}

func (v *vulkanBackend) q8MatMulLocked(w, x, y Tensor, out, in, P int) {
	wb := v.q8WeightBufLocked(w, in, "Q8 MatMul")
	if len(wb.q8Chunks) > 0 {
		v.q8MatMulChunksLocked(wb, x, y, out, in, P)
		return
	}
	if v.q8CooperativeMatrixActive(P) {
		gridX, gridY, _ := v.Q8MatMul2DDispatchGrid(out, P)
		C.fvk_q8_matmul_2d_f32(wb.ptr, wb.scalePtr, v.vp(x), v.vp(y),
			C.int(out), C.int(in), C.int(P), C.uint(gridX), C.uint(gridY))
		return
	}
	C.fvk_q8_matmul_f32(wb.ptr, wb.scalePtr, v.vp(x), v.vp(y),
		C.int(out), C.int(in), C.int(P))
}

func (v *vulkanBackend) q8MatMulChunksLocked(wb *vulkanBuf, x, y Tensor, out, in, P int) {
	for _, chunk := range wb.q8Chunks {
		tmpShape := []int{P, chunk.rows}
		if P == 1 {
			tmpShape = []int{chunk.rows}
		}
		_, tmpBuf := v.devTr(tmpShape, F32)
		if v.q8CooperativeMatrixActive(P) {
			gridX, gridY, _ := v.Q8MatMul2DDispatchGrid(chunk.rows, P)
			C.fvk_q8_matmul_2d_f32(chunk.ptr, chunk.scalePtr, v.vp(x), tmpBuf.ptr,
				C.int(chunk.rows), C.int(in), C.int(P), C.uint(gridX), C.uint(gridY))
		} else {
			C.fvk_q8_matmul_f32(chunk.ptr, chunk.scalePtr, v.vp(x), tmpBuf.ptr,
				C.int(chunk.rows), C.int(in), C.int(P))
		}
		v.copyQ8ChunkOutputLocked(y.buf.(*vulkanBuf), tmpBuf, out, chunk.rowStart, chunk.rows, P)
	}
}

func (v *vulkanBackend) copyQ8ChunkOutputLocked(dst, src *vulkanBuf, out, rowStart, rows, P int) {
	if P > 1 && P <= math.MaxInt32 {
		if out <= 0 || out > math.MaxInt/4 || rowStart < 0 || rowStart > out || rows <= 0 || rows > out-rowStart {
			panic("compute: Vulkan Q8 chunk output copy has invalid row geometry")
		}
		if status := int(C.fvk_d2d_strided_rows(dst.ptr, C.size_t(rowStart*4), C.size_t(out*4), src.ptr, C.int(P), C.size_t(rows*4))); status != 0 {
			panic(fmt.Errorf("compute: Vulkan Q8 chunk output copy failed closed (code %d)", status))
		}
		return
	}
	// Keep the single-row decode path allocation-free and preserve the generic
	// count range beyond the signed native copy ABI without truncation.
	bytes := rows * F32.Bytes()
	for p := 0; p < P; p++ {
		dstOff := (p*out + rowStart) * F32.Bytes()
		srcOff := p * rows * F32.Bytes()
		C.fvk_d2d_range(dst.ptr, C.size_t(dstOff), src.ptr, C.size_t(srcOff), C.size_t(bytes))
	}
}
