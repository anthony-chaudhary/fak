//go:build cuda && cgo

package compute

/*
#include "cuda_backend.h"
*/
import "C"

import (
	"fmt"
	"time"
	"unsafe"
)

// cuda_v41_prefill_stage.go -- Go side of the staged upload of host-resident routed experts for the
// DS4.1 batched prefill panel (ticket ds41-prefill-gemm-20261202, step 3). The device ring lives in
// cuda/v41_prefill_stage.cuh; this file owns the protocol and the counters. Every entry point takes
// cudaMu. Reserving the ring is the caller's one-time setup.
//
// Per-ubatch protocol, for layer L with two slots alternating by the device round-robin cursor:
//
//	reserve once:  V41PrefillStageReserve(maxLayerUsedExpertBytes, maxProjectionOutInFP16Bytes)
//	prefetch:      tk[L+1] = V41PrefillStageUpload(blob[L+1])   // before layer L's panels
//	compute L:     for each projection p of layer L's used experts, at byte offset off:
//	                   y = V41PrefillExpertPanelStaged(tk[L], off, dt, out, in, x, rows)
//	               V41PrefillStageRelease(tk[L])                 // after its last panel is enqueued
//
// blob[L] is the raw IQ super-block bytes of every used expert's gate, up and down projections,
// packed back to back; the offset of each projection is the running sum of
// cudaV41PrefillRawBytes over the preceding projections. A ticket may be waited on once by its
// first panel call; later panel calls on the same ticket reuse the wait. A ticket must be released
// before its slot is reused two uploads later, or the upload is refused. A ticket carries the slot's
// generation; after release, or after the slot is re-uploaded, every call on the old ticket is refused,
// so a stale copy cannot read or release the slot's newer contents. Release clears the ticket's live
// flag through its pointer receiver.

// cudaV41StageStats accumulates host-side counters, mutated only under cudaMu.
var cudaV41StageStats V41PrefillStageCounters

// V41PrefillStageTicket names one staged layer blob in flight on a device slot. gen is the slot
// generation the upload was issued under; the device refuses any other generation.
type V41PrefillStageTicket struct {
	slot  int
	gen   uint64
	bytes int
	live  bool
}

// V41PrefillStageCounters is a cumulative snapshot of the staged path. Upload* covers the host
// pageable->pinned copy plus the async issue (host time). UploadDeviceMs is the copy-stream H2D time
// of uploads whose completion event has been observed (summed by flush). Panel* is the host
// dispatch time of the staged panel calls; with the GEMM enqueued on g_stream it is dispatch-side,
// not device-completion time, which is measured at the seam's next Read fence.
type V41PrefillStageCounters struct {
	Uploads             uint64
	UploadBytes         uint64
	UploadIssueNs       uint64
	UploadDeviceMs      float64
	Panels              uint64
	PanelNs             uint64
	RoutedFP16Fallbacks uint64
}

// cudaV41PrefillRawBytes is the raw IQ byte size of an [out, in] matrix of dt, the per-projection
// slice of a staged blob. It refuses dtypes outside the census slate and in % 256 != 0.
func cudaV41PrefillRawBytes(dt Dtype, out, in int) (int, error) {
	if _, err := cudaV41PrefillDequantFmt(dt); err != nil {
		return 0, err
	}
	if out <= 0 || in <= 0 || in%rawIQSuper != 0 {
		return 0, fmt.Errorf("cudaV41PrefillRawBytes: refused geometry out=%d in=%d", out, in)
	}
	return out * (in / rawIQSuper) * cudaV41PrefillDequantBytesPerSuper(dt), nil
}

// V41PrefillStageReserve allocates the device slots, pinned host slots and fp16 dequant scratch once.
// slotBytes is the largest per-layer used-expert blob; fp16Bytes is the largest out*in*2 projection.
// A later call that fits the existing reservation is a no-op; one that does not returns an error and
// changes nothing.
func (c *cudaBackend) V41PrefillStageReserve(slotBytes, fp16Bytes int) error {
	if slotBytes <= 0 || fp16Bytes <= 0 {
		return fmt.Errorf("compute: cuda V4.1 prefill stage reserve refused slot=%d fp16=%d", slotBytes, fp16Bytes)
	}
	cudaMu.Lock()
	defer cudaMu.Unlock()
	if rc := C.fcuda_v41_stage_reserve(C.size_t(slotBytes), C.size_t(fp16Bytes)); rc != 0 {
		return fmt.Errorf("compute: cuda V4.1 prefill stage reserve failed (code %d)", int(rc))
	}
	return nil
}

// V41PrefillStageUpload is the prefetch hook. It issues an async H2D of one layer's packed blob onto
// the copy stream, into the next FREE device slot, and returns the ticket naming that slot. It does
// not block on the GEMMs of the layer in flight, so calling it for L+1 before layer L's panels is the
// overlap. It is refused (error) when the ring is not reserved, the blob exceeds the slot, or both
// slots are still held by unreleased tickets; the caller then uploads synchronously or waits.
func (c *cudaBackend) V41PrefillStageUpload(blob []byte) (V41PrefillStageTicket, error) {
	if len(blob) == 0 {
		return V41PrefillStageTicket{}, fmt.Errorf("compute: cuda V4.1 prefill stage upload refused empty blob")
	}
	cudaMu.Lock()
	defer cudaMu.Unlock()
	var slot C.int
	var gen C.ulonglong
	start := time.Now()
	rc := C.fcuda_v41_stage_upload(unsafe.Pointer(&blob[0]), C.size_t(len(blob)), &slot, &gen)
	cudaV41StageStats.UploadIssueNs += uint64(time.Since(start))
	if rc == 1 {
		// Return code 1 is the ring's refusal (not reserved, blob over the slot, both slots held, capture open).
		return V41PrefillStageTicket{}, fmt.Errorf("%w: compute: cuda V4.1 prefill stage upload refused (code %d, %d bytes)", ErrV41PrefillCapacity, int(rc), len(blob))
	}
	if rc != 0 {
		return V41PrefillStageTicket{}, fmt.Errorf("compute: cuda V4.1 prefill stage upload failed (code %d, %d bytes)", int(rc), len(blob))
	}
	cudaV41StageStats.Uploads++
	cudaV41StageStats.UploadBytes += uint64(len(blob))
	return V41PrefillStageTicket{slot: int(slot), gen: uint64(gen), bytes: len(blob), live: true}, nil
}

// V41PrefillExpertPanelStaged contracts rows activation rows through one projection whose raw bytes sit
// at byte offset off inside the ticket's staged blob, and returns a caller-owned flat F32 [rows*out]
// tensor. The first call on a ticket makes g_stream wait on the upload's ready event. The GEMM is the
// dequant-to-fp16 plus cublasGemmEx arm on the reserved scratch, so it never frees device memory.
func (c *cudaBackend) V41PrefillExpertPanelStaged(t V41PrefillStageTicket, off int, dt Dtype, out, in int, input Tensor, rows int) (Tensor, error) {
	if !t.live {
		return Tensor{}, fmt.Errorf("compute: cuda V4.1 prefill staged panel refused dead ticket")
	}
	fmtCode, err := cudaV41PrefillDequantFmt(dt)
	if err != nil {
		return Tensor{}, err
	}
	raw, err := cudaV41PrefillRawBytes(dt, out, in)
	if err != nil {
		return Tensor{}, err
	}
	if rows <= 0 || rows > V41PrefillExpertPanelMaxRows || off < 0 || off+raw > t.bytes {
		return Tensor{}, fmt.Errorf("compute: cuda V4.1 prefill staged panel refused rows=%d off=%d raw=%d blob=%d", rows, off, raw, t.bytes)
	}
	cudaMu.Lock()
	defer cudaMu.Unlock()
	start := time.Now()
	if rc := C.fcuda_v41_stage_compute_wait(C.int(t.slot), C.ulonglong(t.gen)); rc != 0 {
		return Tensor{}, fmt.Errorf("compute: cuda V4.1 prefill staged panel compute wait refused (code %d)", int(rc))
	}
	y, _ := c.devTr([]int{rows * out}, F32)
	rc := C.fcuda_v41_prefill_gemm_panel_staged(C.int(t.slot), C.ulonglong(t.gen), C.size_t(off), C.int(fmtCode), c.cf(input), c.cf(y), C.int(out), C.int(in), C.int(rows))
	if rc != 0 {
		return Tensor{}, fmt.Errorf("compute: cuda V4.1 prefill staged panel GEMM refused (code %d)", int(rc))
	}
	cudaV41StageStats.Panels++
	cudaV41StageStats.PanelNs += uint64(time.Since(start))
	return y, nil
}

// V41PrefillStageRelease ends a ticket. It records the g_stream position after the ticket's consumers,
// so the copy stream may overwrite the slot on a later upload. Call it after the layer's last panel
// has been enqueued, not after it has completed. On success the ticket's live flag is cleared, so the
// caller's copy is dead; the device also refuses a stale generation, so a copy taken earlier is safe.
//
// A ticket that was never waited on (ISSUED: refused before any panel ran) is waited on here first, so
// the release is legal and the slot returns to FREE. The wait orders g_stream after the upload's ready
// event, which is the only ordering the slot reuse needs. The wait on an IN_USE ticket is a no-op.
func (c *cudaBackend) V41PrefillStageRelease(t *V41PrefillStageTicket) error {
	if t == nil || !t.live {
		return fmt.Errorf("compute: cuda V4.1 prefill stage release refused dead ticket")
	}
	cudaMu.Lock()
	defer cudaMu.Unlock()
	if rc := C.fcuda_v41_stage_compute_wait(C.int(t.slot), C.ulonglong(t.gen)); rc != 0 {
		return fmt.Errorf("compute: cuda V4.1 prefill stage release refused (wait code %d)", int(rc))
	}
	if rc := C.fcuda_v41_stage_release(C.int(t.slot), C.ulonglong(t.gen)); rc != 0 {
		return fmt.Errorf("compute: cuda V4.1 prefill stage release refused (code %d)", int(rc))
	}
	t.live = false
	return nil
}

// V41PrefillStageSnapshot returns the cumulative counters. It folds in the device H2D time of uploads
// whose ready event has completed. It never blocks. Per-ubatch figures are the difference of two
// snapshots taken around the ubatch, read after the seam's Read fence.
func (c *cudaBackend) V41PrefillStageSnapshot() V41PrefillStageCounters {
	cudaMu.Lock()
	defer cudaMu.Unlock()
	C.fcuda_v41_stage_flush_timing()
	var deviceMs C.double
	C.fcuda_v41_stage_counters(nil, nil, &deviceMs)
	snap := cudaV41StageStats
	snap.UploadDeviceMs = float64(deviceMs)
	return snap
}
