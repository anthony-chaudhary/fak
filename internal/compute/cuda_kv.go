//go:build cuda && cgo

package compute

/*
#include <stdlib.h>
#include "cuda_backend.h"
#include "cuda_kv_precision.h"
*/
import "C"

import (
	"fmt"
	"os"
	"runtime"
	"sync/atomic"
	"unsafe"
)

// cudaKVMaxPos is the fixed cache capacity (in positions) each capturing session's device
// KV preallocates, so AppendKV never reallocs — a hard requirement for CUDA-graph capture (a
// cudaMalloc during capture is illegal). A serve raises it to the resolved context via
// SetCUDAGraphKVCapacity on every enable path, so a real prompt never grows the cache
// mid-capture. Read only inside the NewKV prealloc decision, so a plain const-like var.
var cudaKVMaxPos = GraphKVDefaultPositions

// graphKVFitWarned limits the does-not-fit notice to one stderr line per process.
var graphKVFitWarned atomic.Bool

// NewKV creates a device-resident KV store for cfg's geometry. A capture-eligible session
// (cfg.GraphCapture) under graphs preallocates a fixed cudaKVMaxPos capacity (no mid-token
// cudaMalloc) when it fits the free device memory; every other session stays growable and
// runs uncaptured (GraphCaptureReady reports false).
func (c *cudaBackend) NewKV(cfg KVConfig) KVStore {
	if CUDAPagedKVEnabled() && CUDAPagedKVEligible(cfg) {
		return c.newPagedKV(cfg)
	}
	return c.newContiguousKV(cfg)
}

// NewPagedKV returns a device-side paged KV store when cfg's geometry is
// eligible for the CUDA paged-attention kernel, or (nil, false) otherwise.
func (c *cudaBackend) NewPagedKV(cfg KVConfig) (KVStore, bool) {
	if !CUDAPagedKVEligible(cfg) {
		return nil, false
	}
	return c.newPagedKV(cfg), true
}

func (c *cudaBackend) newContiguousKV(cfg KVConfig) *cudaKV {
	cudaMu.Lock()
	defer cudaMu.Unlock()
	k, err := c.newContiguousKVLocked(cfg)
	if err != nil {
		panic(err)
	}
	return k
}

// newContiguousKVLocked owns native allocator-map access and rollback under the
// caller's cudaMu. Restore already holds this lock; public construction does not.
// Admission errors return to restore; the public constructor raises them.
func (c *cudaBackend) newContiguousKVLocked(cfg KVConfig) (*cudaKV, error) {
	dtype := F32
	switch cfg.Precision {
	case KVPrecisionF32:
	case KVPrecisionF16:
		dtype = F16
	case KVPrecisionBF16:
		dtype = BF16
	default:
		panic(fmt.Sprintf("cuda: unrealized KV precision %s", cfg.Precision))
	}
	if dtype != F32 && (cfg.NumKVHeads <= 0 || cfg.HeadDim <= 0 || cfg.NumKVHeads > 2147483647/cfg.HeadDim) {
		panic("cuda: narrowed KV row exceeds native element bound")
	}
	k := &cudaKV{be: c, cfg: cfg}
	k.K = make([]dslice, cfg.NumLayers)
	k.Kraw = make([]dslice, cfg.NumLayers)
	k.V = make([]dslice, cfg.NumLayers)
	for l := range k.K {
		k.K[l].dtype = dtype
		k.V[l].dtype = dtype
	}
	if err := k.sharedStopErrorLocked("kv-create"); err != nil {
		return nil, err
	}
	free := FreeUnknown
	if graphEnabled && cfg.GraphCapture {
		// Caller holds cudaMu for the allocator maps used below. The runtime
		// memory query itself is thread-safe.
		var freeMem, totalMem C.size_t
		if C.fcuda_mem_info(&freeMem, &totalMem) == 0 && totalMem > 0 {
			free = uint64ToCapInt64(uint64(freeMem))
		}
	}
	prealloc := GraphKVPreallocFor(graphEnabled, cfg, cudaKVMaxPos, free)
	if prealloc.Reason == GraphKVDoesNotFit && graphKVFitWarned.CompareAndSwap(false, true) {
		fmt.Fprintf(os.Stderr, "fak-cuda: graph KV prealloc %d bytes (%d positions) exceeds free device memory %d bytes; session runs uncaptured\n", prealloc.Bytes, prealloc.Positions, free)
	}
	if prealloc.Preallocate {
		k.maxPos = prealloc.Positions
		capF := k.maxPos * cfg.NumKVHeads * cfg.HeadDim
		k.preallocateGraphWithOperations(capF,
			func(bytes int, site string) unsafe.Pointer { return c.dallocKV(bytes, site).ptr },
			func(ptr unsafe.Pointer) { C.fcuda_free(ptr) },
		)
	}
	return k, nil
}

// GraphCaptureReady reports whether this store holds the fixed graph capacity. Only such a
// store can sit under an open capture: a growable or cloned store may cudaMalloc on append.
func (k *cudaKV) GraphCaptureReady() bool { return k != nil && k.maxPos > 0 }

// preallocateGraphWithOperations owns the fresh, unpublished cache until every
// row is allocated. A later allocation panic must retire earlier rows without
// replacing the original panic or skipping a row if cleanup itself panics.
// Native free returns device allocations to the pool; it does not prove physical
// reclamation or recovery of a poisoned CUDA context.
func (k *cudaKV) preallocateGraphWithOperations(capF int, alloc func(int, string) unsafe.Pointer, release func(unsafe.Pointer)) {
	for _, row := range k.K {
		if row.dtype != F32 {
			cudaKVElements(capF)
		}
	}
	complete := false
	defer func() {
		if complete {
			return
		}
		releaseKVDeviceSlices(k.K, k.Kraw, k.V, &k.pos, func(d *dslice) {
			ptr := d.ptr
			*d = dslice{}
			if ptr != nil {
				func() {
					defer func() { _ = recover() }()
					release(ptr)
				}()
			}
		})
	}()
	for l := range k.K {
		k.K[l] = dslice{ptr: alloc(capF*k.K[l].dtype.Bytes(), "kv-key-prealloc layer "+itoaC(l)), cap: capF, dtype: k.K[l].dtype}
		k.Kraw[l] = dslice{ptr: alloc(capF*F32.Bytes(), "kv-pre-rope-key-prealloc layer "+itoaC(l)), cap: capF}
		k.V[l] = dslice{ptr: alloc(capF*k.V[l].dtype.Bytes(), "kv-value-prealloc layer "+itoaC(l)), cap: capF, dtype: k.V[l].dtype}
	}
	complete = true
}

func (c *cudaBackend) dallocKV(nbytes int, site string) *cudaBuf {
	if site == "" {
		site = "kv-cache"
	}
	return c.dallocClass(nbytes, MemoryKVCache, site)
}

// dslice is a growable VRAM float buffer (len/cap in floats).
type dslice struct {
	ptr      unsafe.Pointer
	len, cap int
	dtype    Dtype // F32 zero value preserves existing callers
}

func (c *cudaBackend) growAppend(d *dslice, srcPtr unsafe.Pointer, nFloats int, site string) {
	if d.dtype != F32 {
		cudaKVElements(nFloats)
		if d.len < 0 || d.len > 2147483647-nFloats {
			panic("cuda: narrowed KV append exceeds native element bound")
		}
	}
	if d.len+nFloats > d.cap {
		if c.capturing {
			// Growing allocates, which an open capture forbids; refuse before the
			// allocator reaches the #969 guard and its managed-memory fallback.
			panic(graphKVGrowError(site))
		}
		ncap := d.cap*2 + nFloats
		if d.dtype != F32 && ncap > 2147483647 {
			ncap = d.len + nFloats
		}
		np := c.dallocKV(ncap*d.dtype.Bytes(), site).ptr
		if d.len > 0 {
			C.fcuda_d2d(unsafe.Pointer(np), d.ptr, C.size_t(d.len*d.dtype.Bytes()))
		}
		if d.ptr != nil {
			C.fcuda_free(d.ptr)
		}
		d.ptr = unsafe.Pointer(np)
		d.cap = ncap
	}
	// kernel-form append (scalar offset) instead of a cudaMemcpy to a moving pointer, so a
	// captured decode graph stays reusable via cudaGraphExecUpdate as the cache grows.
	if d.dtype == F32 {
		if !c.graphOnceKVWriteLocked(d, srcPtr, nFloats) {
			C.fcuda_kv_write((*C.float)(d.ptr), (*C.float)(srcPtr), C.int(d.len), C.int(nFloats))
		}
	} else {
		cudaKVCheck(C.fcuda_kv_store_typed(d.ptr, (*C.float)(srcPtr), C.int(d.len), C.int(nFloats), C.int(d.dtype)))
	}
	d.len += nFloats
}

type cudaKV struct {
	be     *cudaBackend
	cfg    KVConfig
	maxPos int // fixed capacity in positions (preallocated so AppendKV never reallocs)
	K      []dslice
	Kraw   []dslice
	V      []dslice
	pos    []int

	releaseRetained bool
	releaseNext     *cudaKV
	snapshotCopy    *cudaKVSnapshotCopy // active/failed host and conversion ownership
}

// cudaKVSnapshotCopy owns a nonempty copy's host backing store and optional
// conversion buffer. Never copy it after pinning. A failed copy keeps it alive
// through the retained KV; cgo's implicit host pin ends when the call returns.
type cudaKVSnapshotCopy struct {
	host       []float32
	conversion *cudaBuf
	pin        runtime.Pinner
}

// cudaKVReleaseOwners is a process-lifetime quarantine for terminal-refused
// releases. cudaMu protects this intrusive root and every retained link.
var cudaKVReleaseOwners *cudaKV

// retainReleaseOwnerLocked preserves existing device owners without allocating.
// A caller may already have detached its KV handle before calling Free.
func (k *cudaKV) retainReleaseOwnerLocked() {
	if k.releaseRetained {
		return
	}
	if k.snapshotCopy != nil {
		k.releaseRetained = true
		k.releaseNext, cudaKVReleaseOwners = cudaKVReleaseOwners, k
		return
	}
	for _, rows := range [3][]dslice{k.K, k.Kraw, k.V} {
		for _, row := range rows {
			if row.ptr != nil {
				k.releaseRetained = true
				k.releaseNext, cudaKVReleaseOwners = cudaKVReleaseOwners, k
				return
			}
		}
	}
}

func (k *cudaKV) stride() int { return k.cfg.NumKVHeads * k.cfg.HeadDim }

func (k *cudaKV) ResidentBytes() int64 {
	bytes := int64(len(k.pos)) * 8
	for l := range k.K {
		for _, d := range []dslice{k.K[l], k.Kraw[l], k.V[l]} {
			bytes += int64(d.len) * int64(d.dtype.Bytes())
		}
	}
	return bytes
}

func (k *cudaKV) AppendKV(layer int, kRaw, kRoPE, v Tensor, pos int) {
	cudaMu.Lock()
	defer cudaMu.Unlock()
	w := k.stride()
	k.preflightTypedAppend(layer, w)
	if kRaw.Dtype != F32 || kRoPE.Dtype != F32 || v.Dtype != F32 {
		panic("cuda: KV append requires F32 source rows")
	}
	// Preflight all three sources before the first append so a poisoned second or
	// third operand cannot leave a partially advanced KV row.
	kRawBuf := k.be.cudaBufForSubmit(kRaw)
	kRoPEBuf := k.be.cudaBufForSubmit(kRoPE)
	vBuf := k.be.cudaBufForSubmit(v)
	k.be.growAppend(&k.Kraw[layer], kRawBuf.ptr, w, "kv-pre-rope-key-grow layer "+itoaC(layer))
	k.be.growAppend(&k.K[layer], kRoPEBuf.ptr, w, "kv-key-grow layer "+itoaC(layer))
	k.be.growAppend(&k.V[layer], vBuf.ptr, w, "kv-value-grow layer "+itoaC(layer))
	if layer == 0 {
		k.pos = append(k.pos, pos)
	}
}

// Len reports the number of cached positions (entries per layer).
func (k *cudaKV) Len() int   { return len(k.pos) }
func (k *cudaKV) Pos() []int { return append([]int(nil), k.pos...) }

func (k *cudaKV) KeysView(layer int) Tensor {
	w := k.stride()
	n := k.K[layer].len / w
	return makeTensor(k.be, k.K[layer].dtype, RowMajor, []int{n, w}, nil, &cudaBuf{ptr: k.K[layer].ptr, n: k.K[layer].len * k.K[layer].dtype.Bytes(), class: MemoryKVCache})
}

// ValuesView returns a device handle onto the layer's cached values as a flat [pos, nKV*hd]
// tensor (a VRAM view, not a host copy — Host on it stays (nil,false)).
func (k *cudaKV) ValuesView(layer int) Tensor {
	w := k.stride()
	n := k.V[layer].len / w
	return makeTensor(k.be, k.V[layer].dtype, RowMajor, []int{n, w}, nil, &cudaBuf{ptr: k.V[layer].ptr, n: k.V[layer].len * k.V[layer].dtype.Bytes(), class: MemoryKVCache})
}

// sharedStopErrorLocked refuses a consumer before it can publish host data or
// mutate a retained owner. Caller holds cudaMu; this is a status query, not a
// completion fence or protection against a new failure later in the operation.
func (k *cudaKV) sharedStopErrorLocked(site string) error {
	if k.releaseRetained || cudaQ56KMMVQReleaseBlocked() {
		return &BackendError{Backend: "cuda", Site: site, Class: "cuda-terminal-stream", Message: "shared private stream is uncertain; process teardown required"}
	}
	return nil
}

// Evict compacts the cache ON-GPU — no host round-trip (#479). For every layer it shifts
// the survivors of K/Kraw/V down past the [from,from+n) span, then re-derives the post-RoPE
// K of each survivor whose absolute position changed by a SINGLE rotation of its (already
// device-resident) Kraw at the NEW index — the very kernel AppendKV used, so a device evict
// is bit-identical to a device run that never saw the span (the Approx-gate witness). The
// prefix [0,from) is left byte-for-byte untouched; that asymmetry — only the suffix is
// repositioned — is the write-time quarantine witness (MODEL-ARCH-SEAM §3, O1–O3): a span
// evicted before the query attends vanishes, but one evicted after downstream tokens already
// attended cannot be un-seen. The KV never leaves VRAM, so Host() on these tensors stays
// (nil,false). The host round-trip this replaces lived on cpuKV.Evict / earlier cudaKV.
func (k *cudaKV) Evict(from, n int) int {
	cudaMu.Lock()
	defer cudaMu.Unlock()
	if err := k.sharedStopErrorLocked("kv-evict"); err != nil {
		panic(err)
	}
	k.be.graphOnceInvalidateKVLocked(k)
	if from < 0 || n <= 0 || from >= len(k.pos) {
		return 0
	}
	end := len(k.pos)
	if n < len(k.pos)-from {
		end = from + n
	}
	w := k.stride()
	hd, nKV := k.cfg.HeadDim, k.cfg.NumKVHeads
	fromF, endF := from*w, end*w
	tailFloats := (len(k.pos) - end) * w // survivors after the span (shared by K/Kraw/V)
	// survivor positions after compaction: prefix keeps its index, suffix shifts down.
	newPos := append(append([]int(nil), k.pos[:from]...), k.pos[end:]...)
	// One reused scratch buffer for the leftward shift: an in-place device-to-device copy of
	// overlapping regions is undefined, so the tail is staged through disjoint VRAM. Stream
	// ordering (everything on g_stream) serializes the per-layer reuse correctly.
	var scratch unsafe.Pointer
	scratchFloats := tailFloats
	if k.cfg.Precision == KVPrecisionF16 || k.cfg.Precision == KVPrecisionBF16 {
		if scratchFloats < w {
			scratchFloats = w
		}
	}
	if scratchFloats > 0 {
		cls, siteID := cudaAllocTag(MemoryScratchpad, "kv-attention-scratch", false)
		scratch = unsafe.Pointer(C.fcuda_malloc_tagged(C.size_t(scratchFloats*4), cls, siteID))
		if scratch == nil {
			panic(&DeviceAllocError{Bytes: scratchFloats * 4, Site: "evict-scratch", Class: MemoryScratchpad})
		}
	}
	for l := 0; l < k.cfg.NumLayers; l++ {
		k.be.compactDS(&k.K[l], fromF, endF, tailFloats, scratch)
		k.be.compactDS(&k.Kraw[l], fromF, endF, tailFloats, scratch)
		k.be.compactDS(&k.V[l], fromF, endF, tailFloats, scratch)
		for i := range newPos {
			if newPos[i] == i {
				continue // prefix survivor: position unchanged, post-RoPE K stays byte-for-byte
			}
			// K[i] <- Kraw[i] (disjoint buffers, no overlap) then one in-place rotation at i.
			kRow := unsafe.Add(k.K[l].ptr, i*w*k.K[l].dtype.Bytes())
			if k.K[l].dtype == F32 {
				C.fcuda_d2d(kRow, offsetF(k.Kraw[l].ptr, i*w), C.size_t(w*4))
				C.fcuda_rope_f32((*C.float)(kRow), C.int(i), C.int(nKV), C.int(hd), C.double(k.cfg.RopeTheta))
			} else {
				// tailFloats >= w whenever a moved survivor exists.
				C.fcuda_d2d(scratch, offsetF(k.Kraw[l].ptr, i*w), C.size_t(w*4))
				C.fcuda_rope_f32((*C.float)(scratch), C.int(i), C.int(nKV), C.int(hd), C.double(k.cfg.RopeTheta))
				cudaKVCheck(C.fcuda_kv_store_typed(kRow, (*C.float)(scratch), 0, C.int(w), C.int(k.K[l].dtype)))
			}
		}
	}
	if scratch != nil {
		C.fcuda_free(scratch)
	}
	k.pos = append(k.pos[:from], k.pos[end:]...)
	for i := range k.pos {
		k.pos[i] = i
	}
	return end - from
}

// offsetF advances a device pointer by nFloats f32 elements. The KV buffers are C-allocated
// (cudaMalloc), not Go-managed memory, so this is the correct way to address a sub-row and
// is outside the GC's purview (the vet unsafeptr concern is for Go-heap pointers, not these).
func offsetF(p unsafe.Pointer, nFloats int) unsafe.Pointer {
	return unsafe.Pointer(uintptr(p) + uintptr(nFloats)*4)
}

// compactDS removes the float span [fromF,endF) from a position-major device buffer in place
// by shifting its tailFloats-long tail down through a caller-supplied disjoint scratch. A
// direct leftward device-to-device copy would overlap (src and dst intersect), which
// cudaMemcpy leaves undefined; staging through scratch is well-defined and never touches the
// host. Both copies ride g_stream, so they stay ordered against each other and the re-RoPE.
func (c *cudaBackend) compactDS(d *dslice, fromF, endF, tailFloats int, scratch unsafe.Pointer) {
	if tailFloats > 0 {
		C.fcuda_d2d(scratch, unsafe.Add(d.ptr, endF*d.dtype.Bytes()), C.size_t(tailFloats*d.dtype.Bytes()))
		C.fcuda_d2d(unsafe.Add(d.ptr, fromF*d.dtype.Bytes()), scratch, C.size_t(tailFloats*d.dtype.Bytes()))
	}
	d.len -= endF - fromF
}

// Clone deep-copies the cache device-to-device (a fresh VRAM allocation per layer for K/Kraw/V
// plus the position list), so a forked session reuses the prefix without sharing storage.
func (k *cudaKV) Clone() KVStore {
	cudaMu.Lock()
	defer cudaMu.Unlock()
	if err := k.sharedStopErrorLocked("kv-clone"); err != nil {
		panic(err)
	}
	return k.cloneWithOperations(
		func(bytes int, site string) unsafe.Pointer { return k.be.dallocKV(bytes, site).ptr },
		func(dst, src unsafe.Pointer, bytes int) int {
			return int(C.fcuda_kv_clone_d2d_checked(dst, src, C.size_t(bytes)))
		},
		func(ptr unsafe.Pointer) { C.fcuda_free(ptr) },
	)
}

// cloneWithOperations runs under the caller's cudaMu. Destination rows own each
// allocation before the copy; a later allocation panic attempts cleanup of
// unpublished rows without touching the source or recursively calling public Free.
// A returned copy failure retains both owners; successful submission is not a
// completion fence. Allocation-panic cleanup still uses the existing void release.
func (k *cudaKV) cloneWithOperations(alloc func(int, string) unsafe.Pointer, copyDevice func(unsafe.Pointer, unsafe.Pointer, int) int, release func(unsafe.Pointer)) *cudaKV {
	n := &cudaKV{be: k.be, cfg: k.cfg,
		K: make([]dslice, len(k.K)), Kraw: make([]dslice, len(k.Kraw)), V: make([]dslice, len(k.V)),
		pos: append([]int(nil), k.pos...)}
	published := false
	defer func() {
		if published || n.releaseRetained {
			return
		}
		for _, rows := range [][]dslice{n.K, n.Kraw, n.V} {
			for i := range rows {
				ptr := rows[i].ptr
				rows[i] = dslice{}
				if ptr != nil {
					// Preserve the original panic and continue retiring other rows
					// if a cleanup callback itself panics. No pointer is retried.
					func() {
						defer func() { _ = recover() }()
						release(ptr)
					}()
				}
			}
		}
	}()
	cp := func(dst, src *dslice, site string) {
		dst.dtype = src.dtype
		if src.len == 0 {
			return
		}
		np := alloc(src.len*src.dtype.Bytes(), site)
		dst.ptr, dst.len, dst.cap = np, src.len, src.len
		if status := copyDevice(np, src.ptr, src.len*src.dtype.Bytes()); status != 0 {
			// Native status has already closed shared admission. Root both
			// existing owners before allocating an error or unwinding.
			k.retainReleaseOwnerLocked()
			n.retainReleaseOwnerLocked()
			panic(&CUDAOpError{Op: "Clone", Site: site, Code: status, Class: MemoryKVCache, Msg: "device copy submission failed; owners retained"})
		}
	}
	for l := range k.K {
		cp(&n.K[l], &k.K[l], "kv-key-clone layer "+itoaC(l))
		cp(&n.Kraw[l], &k.Kraw[l], "kv-pre-rope-key-clone layer "+itoaC(l))
		cp(&n.V[l], &k.V[l], "kv-value-clone layer "+itoaC(l))
	}
	published = true
	return n
}

// snapshotFailureLocked receives a status already latched by the snapshot-only
// native adapter. Retain input, conversion and pinned host owners before
// observing or returning the error. A failed operation is not permission to retry or free.
func (k *cudaKV) snapshotFailureLocked(site string, status int) error {
	k.retainReleaseOwnerLocked()
	k.be.faultLatch.Observe(DeviceFaultExecution, site, status)
	return &CUDAOpError{Op: "SnapshotToHost", Site: site, Code: status, Msg: "snapshot device operation failed; owners retained"}
}

// SnapshotToHost copies the complete CUDA KV owner into ordinary host DRAM,
// including pre-RoPE Kraw. The source remains resident until the caller
// explicitly frees/demotes it, preserving stage-before-evict ordering.
func (k *cudaKV) SnapshotToHost() (KVHostSnapshot, error) {
	if k == nil {
		return KVHostSnapshot{}, fmt.Errorf("cuda: cannot snapshot nil KV store")
	}
	cudaMu.Lock()
	defer cudaMu.Unlock()
	if err := k.sharedStopErrorLocked("kv-snapshot"); err != nil {
		return KVHostSnapshot{}, err
	}
	copyDS := func(src dslice) ([]float32, error) {
		out := make([]float32, src.len)
		if len(out) > 0 {
			holder := &cudaKVSnapshotCopy{host: out}
			if src.dtype != F32 {
				holder.conversion = k.be.dallocClass(src.len*4, MemoryScratchpad, "kv-snapshot-conversion")
			}
			k.snapshotCopy = holder
			copied, retired := false, false
			// Register ownership cleanup before Pin or either native operation.
			// The active defer roots k/holder during the call; failure or panic
			// transfers that root to the existing allocation-free retained list.
			defer func() {
				if copied {
					holder.pin.Unpin()
					holder.host = nil
				}
				if retired {
					k.snapshotCopy = nil
				} else {
					k.retainReleaseOwnerLocked()
				}
			}()
			holder.pin.Pin(&out[0])
			ptr := src.ptr
			if holder.conversion != nil {
				ptr = holder.conversion.ptr
				if status := int(C.fcuda_kv_snapshot_load_checked((*C.float)(ptr), src.ptr, C.int(src.len), C.int(src.dtype))); status != 0 {
					return nil, k.snapshotFailureLocked("kv-snapshot-convert", status)
				}
			}
			if status := int(C.fcuda_kv_snapshot_d2h_checked(unsafe.Pointer(&out[0]), ptr, C.size_t(len(out)*F32.Bytes()))); status != 0 {
				return nil, k.snapshotFailureLocked("kv-snapshot-d2h", status)
			}
			copied = true
			// Only a successful copy certifies this prefix. Later row failure
			// withholds the entire image but cannot undo a genuine earlier fence.
			atomic.AddUint64(&k.be.fenceGen, 1)
			if holder.conversion != nil {
				disposition := C.int(0)
				status := int(C.fcuda_kv_snapshot_release_checked(holder.conversion.ptr, C.size_t(holder.conversion.n), &disposition))
				if disposition == C.FCUDA_KV_SNAPSHOT_RETIRED {
					// A native pool now owns this allocation, or physical free
					// succeeded. Never retain it as a retryable conversion owner.
					holder.conversion = nil
					retired = true
				}
				if status != 0 || disposition != C.FCUDA_KV_SNAPSHOT_RETIRED {
					// A zero status cannot certify an absent/malformed receipt.
					status = int(C.fcuda_kv_snapshot_release_failed(C.int(status)))
					return nil, k.snapshotFailureLocked("kv-snapshot-release", status)
				}
			}
			retired = true
		}
		return out, nil
	}
	out := KVHostSnapshot{
		Config: cloneKVConfig(k.cfg),
		Pos:    append([]int(nil), k.pos...),
		K:      make([][]float32, len(k.K)),
		KRaw:   make([][]float32, len(k.Kraw)),
		V:      make([][]float32, len(k.V)),
	}
	for layer := range k.K {
		var err error
		if out.K[layer], err = copyDS(k.K[layer]); err != nil {
			return KVHostSnapshot{}, err
		}
		if out.KRaw[layer], err = copyDS(k.Kraw[layer]); err != nil {
			return KVHostSnapshot{}, err
		}
		if out.V[layer], err = copyDS(k.V[layer]); err != nil {
			return KVHostSnapshot{}, err
		}
	}
	return out, out.Validate()
}

// RestoreKVFromHost bulk-copies a complete host image back into fresh CUDA KV
// allocations. It is the inverse of SnapshotToHost; no per-token forward runs.
func (c *cudaBackend) RestoreKVFromHost(state KVHostSnapshot) (out KVStore, err error) {
	if CUDAPagedKVEnabled() && CUDAPagedKVEligible(state.Config) {
		return c.restorePagedKVFromHost(state)
	}
	return c.restoreContiguousKVFromHost(state)
}

func (c *cudaBackend) restoreContiguousKVFromHost(state KVHostSnapshot) (out KVStore, err error) {
	if err := state.Validate(); err != nil {
		return nil, err
	}
	cudaMu.Lock()
	defer cudaMu.Unlock()
	k, err := c.newContiguousKVLocked(cloneKVConfig(state.Config))
	if err != nil {
		return nil, err
	}
	if k == nil {
		return nil, fmt.Errorf("cuda: NewKV returned an incompatible store during host restore")
	}
	k.pos = append([]int(nil), state.Pos...)
	freePartial := func() {
		free := func(d *dslice) {
			if d.ptr != nil {
				C.fcuda_free(d.ptr)
				d.ptr = nil
			}
			d.len, d.cap = 0, 0
		}
		for layer := range k.K {
			free(&k.K[layer])
			free(&k.Kraw[layer])
			free(&k.V[layer])
		}
	}
	defer func() {
		if r := recover(); r != nil {
			freePartial()
			err = fmt.Errorf("cuda: restore KV from host: %v", r)
			out = nil
		}
	}()
	copyHost := func(dst *dslice, src []float32, site string) {
		if len(src) == 0 {
			return
		}
		if dst.dtype != F32 {
			cudaKVElements(len(src))
		}
		restoreCUDAKVAllocation(&dst.ptr, &dst.len, &dst.cap, len(src),
			func() unsafe.Pointer { return c.dallocKV(len(src)*dst.dtype.Bytes(), site).ptr },
			func(ptr unsafe.Pointer) { C.fcuda_free(ptr) },
		)
		if dst.dtype == F32 {
			C.fcuda_h2d(dst.ptr, unsafe.Pointer(&src[0]), C.size_t(len(src)*4))
		} else {
			ptr := c.dallocClass(len(src)*4, MemoryScratchpad, "kv-restore-conversion").ptr
			defer C.fcuda_free(ptr)
			C.fcuda_h2d(ptr, unsafe.Pointer(&src[0]), C.size_t(len(src)*4))
			cudaKVCheck(C.fcuda_kv_store_typed(dst.ptr, (*C.float)(ptr), 0, C.int(len(src)), C.int(dst.dtype)))
		}
		dst.len = len(src)
	}
	for layer := range state.K {
		copyHost(&k.K[layer], state.K[layer], "kv-key-host-restore layer "+itoaC(layer))
		copyHost(&k.Kraw[layer], state.KRaw[layer], "kv-pre-rope-key-host-restore layer "+itoaC(layer))
		copyHost(&k.V[layer], state.V[layer], "kv-value-host-restore layer "+itoaC(layer))
	}
	return k, nil
}

// Free releases every layer's K/Kraw/V VRAM buffer and clears the position list.
// A preexisting shared stop instead preserves and roots the complete owner;
// native void free would refuse without communicating that outcome to Go.
// This entry guard does not cover a terminal transition during a later free.
func (k *cudaKV) Free() {
	cudaMu.Lock()
	defer cudaMu.Unlock()
	if k.releaseRetained || cudaQ56KMMVQReleaseBlocked() {
		k.retainReleaseOwnerLocked()
		return
	}
	k.be.graphOnceInvalidateKVLocked(k)
	releaseKVDeviceSlices(k.K, k.Kraw, k.V, &k.pos, func(d *dslice) {
		releaseDeviceSlice(&d.ptr, &d.len, &d.cap, func(pointer unsafe.Pointer) { C.fcuda_free(pointer) })
	})
}

// itoaC is a tiny int->string for the tier label (avoids importing strconv into the
// build-tagged file's surface).
func itoaC(n int) string {
	if n == 0 {
		return "0"
	}
	neg := n < 0
	if neg {
		n = -n
	}
	var b [20]byte
	i := len(b)
	for n > 0 {
		i--
		b[i] = byte('0' + n%10)
		n /= 10
	}
	if neg {
		i--
		b[i] = '-'
	}
	return string(b[i:])
}

// Typed KV launch errors are fatal after submission: callers must not replay a partially written cache.
func cudaKVCheck(status C.int) {
	if status != 0 {
		panic(fmt.Sprintf("cuda: typed KV launch failed (%d)", int(status)))
	}
}

func cudaKVElements(n int) C.int {
	if n < 0 || uint64(n) > 2147483647 {
		panic("cuda: narrowed KV exceeds native element bound")
	}
	return C.int(n)
}

// Bound every plane before the first append; the F32 shadow must not advance
// before a narrowed attended plane discovers an unrepresentable native offset.
func (k *cudaKV) preflightTypedAppend(layer, n int) {
	if k.cfg.Precision != KVPrecisionF16 && k.cfg.Precision != KVPrecisionBF16 {
		return
	}
	cudaKVElements(n)
	for _, row := range []dslice{k.Kraw[layer], k.K[layer], k.V[layer]} {
		if row.len < 0 || row.len > 2147483647-n {
			panic("cuda: narrowed KV append exceeds native element bound")
		}
	}
}
