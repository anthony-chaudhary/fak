package model

import (
	"log"
	"strings"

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

func v41PrefillStagingFits(freeBytes, reservedBytes, need int64) bool {
	return freeBytes-reservedBytes >= need
}

type v41PrefillStagingReserve struct {
	ringBytes  int64
	denseBytes int64
	kvBytes    int64
}

func (r v41PrefillStagingReserve) total() int64 {
	return r.ringBytes + r.denseBytes + r.kvBytes
}

func v41PrefillKVBits(s *Session) int {
	if s == nil {
		return 16
	}
	switch s.KVPrecision {
	case KVPrecisionFP32:
		return 32
	case KVPrecisionQ8_0:
		return 8
	case KVPrecisionQ4_0, KVPrecisionNVFP4:
		return 4
	}
	return 16
}

func v41PrefillUnmaterializedDenseBytes(m *Model, be compute.Backend) int64 {
	if m == nil {
		return 0
	}
	var total int64
	for name, qt := range m.q4kw {
		if qt == nil || strings.Contains(name, ".ffn.experts.") {
			continue
		}
		if len(qt.raw) > 0 {
			total += int64(len(qt.raw))
		} else if qt.lazy != nil && qt.lazy.Bytes > 0 {
			total += int64(qt.lazy.Bytes)
		}
	}
	for name, qt := range m.kqw {
		if qt == nil || strings.Contains(name, ".ffn.experts.") {
			continue
		}
		if raw := qt.residentRawSnapshot(); len(raw) > 0 {
			total += int64(len(raw))
		} else if qt.lazy != nil && qt.lazy.Bytes > 0 {
			total += int64(qt.lazy.Bytes)
		}
	}
	q8Mu.RLock()
	for name, qt := range m.q8w {
		if qt == nil || strings.Contains(name, ".ffn.experts.") {
			continue
		}
		total += int64(len(qt.q)) + int64(len(qt.d))*4
	}
	q8Mu.RUnlock()
	for name, qt := range m.q2w {
		if qt == nil || strings.Contains(name, ".ffn.experts.") {
			continue
		}
		total += int64(len(qt.raw)) + int64(len(qt.q)) + int64(len(qt.d))*4
	}
	total += int64(len(m.raw))
	if m.denseResidentBoundBytes > total {
		total = m.denseResidentBoundBytes
	}
	resident := m.ResidentDeviceWeightBytes(be)
	if total <= resident {
		return 0
	}
	return total - resident
}

func v41PrefillUnmaterializedKVBytes(s *Session) int64 {
	if s == nil || s.M == nil {
		return 0
	}
	cfg := s.M.Cfg
	var planned int64
	if cfg.NumLayers > 0 && cfg.NumKVHeads > 0 && cfg.HeadDim > 0 {
		pos := cfg.MaxPositionEmbeddings
		if pos <= 0 {
			pos = 16384
		}
		planned = cfg.KVCacheBytesAtBits(pos, v41PrefillKVBits(s))
		if capBytes := denseDecodeKVBudgetBytes.Load(); capBytes > 0 && planned > capBytes {
			planned = capBytes
		}
	} else if cfg.IsDeepSeekV41() {
		if capBytes := denseDecodeKVBudgetBytes.Load(); capBytes > 0 {
			planned = capBytes
		}
	}
	var resident int64
	if s.halKV != nil {
		resident = s.halKV.ResidentBytes()
	}
	if planned <= resident {
		return 0
	}
	return planned - resident
}

func v41PrefillPlannedReserve(s *Session) v41PrefillStagingReserve {
	if s == nil || s.M == nil {
		return v41PrefillStagingReserve{}
	}
	ring := s.M.expertCheckpoint.DeviceRingBudget()
	if ring <= 0 && s.ExpertRingBytes > 0 {
		ring = s.ExpertRingBytes
	}
	return v41PrefillStagingReserve{
		ringBytes:  ring,
		denseBytes: v41PrefillUnmaterializedDenseBytes(s.M, s.Backend),
		kvBytes:    v41PrefillUnmaterializedKVBytes(s),
	}
}

func v41PrefillCountInstallRefusal(st *v41ForwardState, reason string) {
	if st.prefillRouted == nil {
		st.prefillRouted = &v41PrefillRoutedStats{}
	}
	st.prefillRouted.fallback(reason)
}

func v41PrefillCheckStagingBudget(st *v41ForwardState, s *Session, maxBlob, fp16 int64) bool {
	need := v41PrefillStagingNeed(maxBlob, fp16)
	reserve := v41PrefillPlannedReserve(s)
	if reserve.ringBytes > 0 && need > reserve.ringBytes {
		log.Printf("v41 prefill routed: not installed, staging budget refused: need=%d bytes (slots=%d x blob=%d + fp16=%d) exceeds device_ring=%d; fallback to historical path",
			need, v41PrefillRoutedSlots, maxBlob, fp16, reserve.ringBytes)
		v41PrefillCountInstallRefusal(st, v41PrefillReasonStagingBudget)
		return false
	}
	_, free, known := compute.DeviceMemoryInfo(s.Backend)
	if !known || free == compute.FreeUnknown {
		log.Printf("v41 prefill routed: staging budget unverified (device free unknown): need=%d bytes reserved=%d (ring=%d dense=%d kv=%d)",
			need, reserve.total(), reserve.ringBytes, reserve.denseBytes, reserve.kvBytes)
		return true
	}
	if !v41PrefillStagingFits(free, reserve.total(), need) {
		log.Printf("v41 prefill routed: not installed, staging budget refused: need=%d bytes (slots=%d x blob=%d + fp16=%d) free=%d reserved=%d (ring=%d dense=%d kv=%d); fallback to historical path",
			need, v41PrefillRoutedSlots, maxBlob, fp16, free, reserve.total(), reserve.ringBytes, reserve.denseBytes, reserve.kvBytes)
		v41PrefillCountInstallRefusal(st, v41PrefillReasonStagingBudget)
		return false
	}
	log.Printf("v41 prefill routed: staging budget ok: need=%d bytes free=%d reserved=%d (ring=%d dense=%d kv=%d)",
		need, free, reserve.total(), reserve.ringBytes, reserve.denseBytes, reserve.kvBytes)
	return true
}
