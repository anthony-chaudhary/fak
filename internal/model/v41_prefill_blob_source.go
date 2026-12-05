package model

import (
	"log"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

const v41PrefillReasonStagingBudget = "staging_budget_refused"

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

func v41PrefillStagingNeed(maxBlobBytes, fp16Bytes int64) int64 {
	return int64(v41PrefillRoutedSlots)*maxBlobBytes + fp16Bytes
}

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
