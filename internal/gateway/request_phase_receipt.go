package gateway

import (
	"encoding/json"
	"math"
	"net/http"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/anthony-chaudhary/fak/internal/enginestep"
	"github.com/anthony-chaudhary/fak/internal/modelperfobs"
	"github.com/anthony-chaudhary/fak/internal/nativeperf"
	"github.com/anthony-chaudhary/fak/internal/perfledger"
)

const requestPhaseForwardPath = "request_engine_phases"

type requestPhaseMarks struct {
	began, admitted, engineEnd time.Time
	load                       modelLoadLifecycle
}

func requestPhaseMarksFrom(src perfSource) requestPhaseMarks {
	marks := requestPhaseMarks{began: src.began}
	o := src.observation
	if o == nil {
		return marks
	}
	o.mu.Lock()
	marks.admitted, marks.load = o.admittedAt, o.lifecycle
	ctx := o.phaseContext
	o.mu.Unlock()
	marks.engineEnd, _ = enginestep.RequestPhaseEndFromContext(ctx)
	return marks
}

func (m requestPhaseMarks) spans(e2e, engine time.Duration) (admit, out, loadStart, loadEnd time.Duration) {
	if m.began.IsZero() {
		return 0, 0, 0, 0
	}
	if !m.admitted.IsZero() {
		if a := m.admitted.Sub(m.began); a > 0 && a+engine <= e2e {
			admit = a
		}
	}
	if !m.engineEnd.IsZero() {
		if end := m.engineEnd.Sub(m.began); end >= admit+engine && end <= e2e {
			out = e2e - end
		}
	}
	if admit > 0 && m.load.RecordedUnixMS > 0 && m.load.LoadSeconds > 0 && !math.IsInf(m.load.LoadSeconds, 0) {
		end := time.UnixMilli(m.load.RecordedUnixMS)
		start := end.Add(-time.Duration(m.load.LoadSeconds * float64(time.Second)))
		loadStart = max(start.Sub(m.began), 0)
		loadEnd = min(end.Sub(m.began), admit)
		if loadEnd <= loadStart {
			loadStart, loadEnd = 0, 0
		}
	}
	return admit, out, loadStart, loadEnd
}

type requestPhaseRing struct {
	mu      sync.Mutex
	rows    []modelperfobs.RequestPhaseReceipt
	dropped bool
	refused atomic.Uint64
}

func (r *requestPhaseRing) add(row modelperfobs.RequestPhaseReceipt) {
	r.mu.Lock()
	r.rows = append(r.rows, row)
	if len(r.rows) > perfledger.RingCap {
		r.rows = append([]modelperfobs.RequestPhaseReceipt(nil), r.rows[len(r.rows)-perfledger.RingCap:]...)
		r.dropped = true
	}
	r.mu.Unlock()
}

func (r *requestPhaseRing) snapshot(n int) ([]modelperfobs.RequestPhaseReceipt, bool) {
	r.mu.Lock()
	defer r.mu.Unlock()
	start := 0
	if n > 0 && n < len(r.rows) {
		start = len(r.rows) - n
	}
	return append([]modelperfobs.RequestPhaseReceipt(nil), r.rows[start:]...), r.dropped
}

func (m *gatewayMetrics) recordRequestPhases(rec perfledger.Record, decode nativeperf.PhaseReceipt, decodeOK bool, marks requestPhaseMarks) {
	if m == nil || rec.Error != "" || rec.Engine == nil || rec.NativeTiming == nil {
		return
	}
	row, ok := buildRequestPhaseReceipt(rec, decode, decodeOK, marks)
	if !ok {
		m.requestPhases.refused.Add(1)
		return
	}
	m.requestPhases.add(row)
	if sink := m.phaseSink.Load(); sink != nil {
		sink.Offer(row)
	}
}

func buildRequestPhaseReceipt(rec perfledger.Record, decode nativeperf.PhaseReceipt, decodeOK bool, marks requestPhaseMarks) (modelperfobs.RequestPhaseReceipt, bool) {
	n := rec.NativeTiming
	if strings.TrimSpace(rec.RequestID) == "" || strings.TrimSpace(rec.Model) == "" {
		return modelperfobs.RequestPhaseReceipt{}, false
	}
	prefill, okP := msDuration(n.PrefillMS)
	dec, okD := msDuration(n.DecodeMS)
	e2e, okE := msDuration(rec.E2EMS)
	if !okP || !okD || !okE {
		return modelperfobs.RequestPhaseReceipt{}, false
	}
	engine := prefill + dec
	if engine <= 0 || engine > e2e {
		return modelperfobs.RequestPhaseReceipt{}, false
	}
	admit, out, loadStart, loadEnd := marks.spans(e2e, engine)
	wall := admit + engine + out
	backend := strings.TrimSpace(rec.Identity.Backend)
	if backend == "" && decodeOK {
		backend = strings.TrimSpace(decode.Backend)
	}
	if backend == "" {
		backend = "fak"
	}
	recorder := nativeperf.NewPhaseRecorder("inkernel", backend, requestPhaseForwardPath, wall)
	recorder.SetFallbackActive(rec.PrefillRoute != nil && rec.PrefillRoute.FallbackActive)
	if admit > 0 && recorder.Add(nativeperf.PhaseQueueAdmission, "", 0, admit, nativeperf.WorkActive) != nil {
		return modelperfobs.RequestPhaseReceipt{}, false
	}
	if loadEnd > loadStart && recorder.Add(nativeperf.PhaseModelLoad, nativeperf.PhaseQueueAdmission, loadStart, loadEnd, nativeperf.WorkWait) != nil {
		return modelperfobs.RequestPhaseReceipt{}, false
	}
	if prefill > 0 && recorder.Add(nativeperf.PhasePrefill, "", admit, admit+prefill, nativeperf.WorkActive) != nil {
		return modelperfobs.RequestPhaseReceipt{}, false
	}
	decodeAt := admit + prefill
	if dec > 0 {
		if recorder.Add(nativeperf.PhaseDecode, "", decodeAt, decodeAt+dec, nativeperf.WorkActive) != nil {
			return modelperfobs.RequestPhaseReceipt{}, false
		}
		if decodeOK {
			kernel := exclusivePhaseWall(decode, nativeperf.PhaseKernel)
			syncWait := exclusivePhaseWall(decode, nativeperf.PhaseSynchronization)
			if kernel+syncWait <= dec {
				if kernel > 0 && recorder.Add(nativeperf.PhaseKernel, nativeperf.PhaseDecode, decodeAt, decodeAt+kernel, nativeperf.WorkActive) != nil {
					return modelperfobs.RequestPhaseReceipt{}, false
				}
				if syncWait > 0 && recorder.Add(nativeperf.PhaseSynchronization, nativeperf.PhaseDecode, decodeAt+kernel, decodeAt+kernel+syncWait, nativeperf.WorkWait) != nil {
					return modelperfobs.RequestPhaseReceipt{}, false
				}
			}
		}
	}
	if out > 0 && recorder.Add(nativeperf.PhaseOutput, "", admit+engine, wall, nativeperf.WorkActive) != nil {
		return modelperfobs.RequestPhaseReceipt{}, false
	}
	receipt, err := recorder.Finalize(0)
	if err != nil {
		return modelperfobs.RequestPhaseReceipt{}, false
	}
	unattributed := float64(e2e-wall) / float64(time.Millisecond)
	return modelperfobs.RequestPhaseReceipt{
		Schema:         modelperfobs.RequestPhaseSchema,
		RequestID:      rec.RequestID,
		Model:          rec.Model,
		Backend:        backend,
		Receipt:        receipt,
		UnattributedMS: &unattributed,
	}, true
}

func exclusivePhaseWall(r nativeperf.PhaseReceipt, phase nativeperf.Phase) time.Duration {
	for _, p := range r.Phases {
		if p.Phase == phase && p.Exclusive.Wall > 0 {
			return p.Exclusive.Wall
		}
	}
	return 0
}

func msDuration(ms float64) (time.Duration, bool) {
	if ms < 0 || math.IsNaN(ms) || math.IsInf(ms, 0) || ms > float64(math.MaxInt64)/float64(time.Millisecond) {
		return 0, false
	}
	return time.Duration(math.Round(ms * float64(time.Millisecond))), true
}

func (s *Server) handleFakPerfPhases(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet && r.Method != http.MethodHead {
		w.Header().Set("Allow", "GET, HEAD")
		http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
		return
	}
	n := 0
	if raw := strings.TrimSpace(r.URL.Query().Get("n")); raw != "" {
		v, err := strconv.Atoi(raw)
		if err != nil || v <= 0 {
			http.Error(w, "n must be a positive integer", http.StatusBadRequest)
			return
		}
		n = v
	}
	var rows []modelperfobs.RequestPhaseReceipt
	var dropped bool
	var refused uint64
	if s != nil && s.metrics != nil {
		rows, dropped = s.metrics.requestPhases.snapshot(n)
		refused = s.metrics.requestPhases.refused.Load()
	}
	w.Header().Set("Content-Type", "application/x-ndjson")
	w.Header().Set("X-Fak-Phases-Refused", strconv.FormatUint(refused, 10))
	w.Header().Set("X-Fak-Phases-Capped", strconv.FormatBool(dropped))
	w.WriteHeader(http.StatusOK)
	if r.Method == http.MethodHead {
		return
	}
	enc := json.NewEncoder(w)
	for _, row := range rows {
		if enc.Encode(row) != nil {
			return
		}
	}
}
