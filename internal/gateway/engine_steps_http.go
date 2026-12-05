package gateway

import (
	"net/http"
	"strconv"
	"strings"

	"github.com/anthony-chaudhary/fak/internal/enginestep"
	"github.com/anthony-chaudhary/fak/internal/stepobs"
)

const engineStepsDefaultRecent = 32

// engineStepsSchema versions the /v1/fak/observation/engine envelope.
const engineStepsSchema = "fak-observation-engine/1"

type engineStepsResponse struct {
	Schema   string              `json:"schema"`
	Planner  string              `json:"planner"`
	Native   bool                `json:"native"`
	Engine   enginestep.Snapshot `json:"engine"`
	Substeps *stepobs.Snapshot   `json:"substeps"`
}

func (s *Server) nativeEngineServing() bool {
	if s == nil {
		return false
	}
	switch plannerKind(s.planner) {
	case "inkernel", "dual":
		return true
	default:
		return false
	}
}

func (s *Server) writeEngineStepMetrics(b *strings.Builder) {
	if b == nil || !s.nativeEngineServing() {
		return
	}
	enginestep.Default.WritePrometheus(b)
	stepobs.Default.WritePrometheus(b)
}

func (s *Server) handleFakObservationEngine(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet && r.Method != http.MethodHead {
		w.Header().Set("Allow", "GET, HEAD")
		http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
		return
	}
	q := r.URL.Query()
	n := engineStepsDefaultRecent
	if raw := q.Get("n"); raw != "" {
		v, err := strconv.Atoi(raw)
		if err != nil || v < 0 {
			http.Error(w, "n must be a non-negative integer", http.StatusBadRequest)
			return
		}
		n = v
	}
	kind := q.Get("kind")
	switch kind {
	case "", enginestep.KindDecodeStep, enginestep.KindPrefillChunk, enginestep.KindCohort, enginestep.KindPhase:
	default:
		http.Error(w, "kind must be one of decode_step, prefill_chunk, cohort, phase", http.StatusBadRequest)
		return
	}
	native := s.nativeEngineServing()
	snap := enginestep.Default.Snapshot(n, kind)
	var substeps *stepobs.Snapshot
	if native {
		observed := stepobs.Default.Snapshot()
		substeps = &observed
	}
	if q.Get("format") == "compact" {
		w.Header().Set("Content-Type", "text/plain; charset=utf-8")
		if !native {
			_, _ = w.Write([]byte("ENGINE not native (planner=" + plannerKind(s.planner) + ")\n"))
			return
		}
		_, _ = w.Write([]byte(snap.Compact() + " | " + substeps.Compact() + "\n"))
		return
	}
	writeJSON(w, http.StatusOK, engineStepsResponse{
		Schema:   engineStepsSchema,
		Planner:  plannerKind(s.planner),
		Native:   native,
		Engine:   snap,
		Substeps: substeps,
	})
}
