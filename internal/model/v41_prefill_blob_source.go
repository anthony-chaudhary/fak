package model

// v41_prefill_blob_source.go -- raw packed expert bytes for the fused routed prefill when the routed experts
// are not resident as kQuant raw bytes. On the real serve config the routed experts are served by the
// ExpertCheckpointTier (the mapped GGUF range or the demand ring), so m.kqw holds no routed projection and the
// resident lookup in v41PrefillRawProjection misses. This file makes the tier a second raw source. A
// projection's bytes are the tier's indexed per-expert range: a borrowed mapped range on a mapped reader, or one
// copy on a copying reader. v41PrefillBuildLayerBlob copies each range once into the layer blob.
//
// Sizing reads the tier index only (quant kind and stride), never payload, so the installer's whole-model
// length walk moves no bytes and faults nothing. TestV41PrefillBlobSourceTierServedPacksGGUFBytes pins that.
//
// Staging budget. Prepare reserves v41PrefillRoutedSlots whole-layer device slots plus one H x I fp16 dequant
// scratch. v41PrefillStagingFits checks that need before Prepare, so a model that cannot fit is a counted
// install refusal (v41PrefillReasonStagingBudget) rather than a failure in the kernel stage. Two inputs:
//   - free VRAM from compute.DeviceMemoryInfo at bind. Device placement that is already allocated (the static
//     placement pin set) is already excluded from that reading.
//   - the tier's declared device ring ceiling (DeviceRingBudget). The ring allocates on fault, after bind, so
//     its bytes are not yet in the free reading and are subtracted here. This assumes the first forward is the
//     first ring allocation; the install log line reports both numbers.
// A backend that cannot report free memory (FreeUnknown) is not refused: the capacity contract is fail-open,
// and the install logs that the budget is unverified.
//
// Interaction with FAK_V41_STATIC_PLACEMENT=1: a device-placed layer is staged once and pinned by the placement
// install, so its experts never need the per-layer staging slot. The fused hook still stages whole layers through
// the two slots today, and the budget still reserves them. The resident-pointer arm that would skip staging for
// placed layers is a follow-up in the fused hook (T1, v41_prefill_routed_hook.go); this file does not change it.

import (
	"log"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

// v41PrefillReasonStagingBudget counts an install refused because the staging need does not fit in free device
// memory beside the tier's device ring. The hook then runs the historical path for every layer (no_raw_blob).
const v41PrefillReasonStagingBudget = "staging_budget_refused"

// v41PrefillTierRaw returns one projection's dtype and raw bytes from the expert checkpoint tier. The tier must
// index the name. A fault error, a non-IQ kind, or an empty range is not available, so the installer refuses
// the model rather than packing a partial layer.
func (m *Model) v41PrefillTierRaw(name string) (compute.Dtype, []byte, bool) {
	t := m.expertCheckpoint
	if t == nil || !t.Has(name) {
		return 0, nil, false
	}
	w, err := t.fault(name)
	if err != nil || w.kq == nil || len(w.kq.raw) == 0 {
		return 0, nil, false
	}
	dt, ok := v41PrefillDtypeOfKind(w.kq.kind)
	return dt, w.kq.raw, ok
}

// v41PrefillProjectionSize returns one projection's dtype and byte size without reading payload: the resident
// slice length, or the tier index stride. Only the IQ kinds the fused path admits are reported available.
func (m *Model) v41PrefillProjectionSize(name string) (compute.Dtype, int, bool) {
	if qt := m.kqw[name]; qt != nil && len(qt.raw) > 0 {
		dt, ok := v41PrefillDtypeOfKind(qt.kind)
		return dt, len(qt.raw), ok
	}
	t := m.expertCheckpoint
	if t == nil {
		return 0, 0, false
	}
	t.mu.Lock()
	e, ok := t.index[name]
	t.mu.Unlock()
	if !ok {
		return 0, 0, false
	}
	switch e.quant {
	case ExpertCheckpointIQ2XXS, ExpertCheckpointIQ2XS, ExpertCheckpointIQ1M:
		return e.dtype(), int(e.stride), true
	}
	return 0, 0, false
}

// v41PrefillStagingNeed is the device memory Prepare reserves: the slot ring (v41PrefillRoutedSlots whole-layer
// blobs) plus the fp16 dequant scratch for one H x I projection.
func v41PrefillStagingNeed(maxBlobBytes, fp16Bytes int64) int64 {
	return int64(v41PrefillRoutedSlots)*maxBlobBytes + fp16Bytes
}

// v41PrefillStagingFits reports whether need fits in freeBytes once ringBytes (the tier's declared ring
// ceiling, not yet allocated at bind) is set aside.
func v41PrefillStagingFits(freeBytes, ringBytes, need int64) bool {
	return freeBytes-ringBytes >= need
}

// v41PrefillCountInstallRefusal counts one install refusal on the forward state's stats.
func v41PrefillCountInstallRefusal(st *v41ForwardState, reason string) {
	if st.prefillRouted == nil {
		st.prefillRouted = &v41PrefillRoutedStats{}
	}
	st.prefillRouted.fallback(reason)
}

// v41PrefillCheckStagingBudget logs the staging need against free device memory and reports whether the install
// may proceed. Unknown free memory proceeds (fail-open) and logs that the budget is unverified.
func v41PrefillCheckStagingBudget(st *v41ForwardState, be compute.Backend, ringBytes, maxBlob, fp16 int64) bool {
	need := v41PrefillStagingNeed(maxBlob, fp16)
	_, free, known := compute.DeviceMemoryInfo(be)
	if !known || free == compute.FreeUnknown {
		log.Printf("v41 prefill routed: staging budget unverified (device free unknown): need=%d bytes ring=%d", need, ringBytes)
		return true
	}
	if !v41PrefillStagingFits(free, ringBytes, need) {
		log.Printf("v41 prefill routed: not installed, staging budget refused: need=%d bytes (slots=%d x blob=%d + fp16=%d) free=%d ring=%d; fallback to historical path",
			need, v41PrefillRoutedSlots, maxBlob, fp16, free, ringBytes)
		v41PrefillCountInstallRefusal(st, v41PrefillReasonStagingBudget)
		return false
	}
	log.Printf("v41 prefill routed: staging budget ok: need=%d bytes free=%d ring=%d", need, free, ringBytes)
	return true
}
