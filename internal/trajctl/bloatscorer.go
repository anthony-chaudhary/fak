package trajctl

import "fmt"

const (
	// VerifyBloatScorerMethod is the W2 method that detects verification
	// latency creep (including timeouts) and workspace LOC/file bloat while W3
	// milestone progress remains flat.
	VerifyBloatScorerMethod = "verify-bloat"
	// VerifyBloatScorerVersion is this scorer's version.
	VerifyBloatScorerVersion = "1"

	defaultVerifyLatencyMultiplier = 2.0
	defaultVerifyMinLatencyMs      = int64(1000)
	defaultVerifyMinLOCDelta       = 500
	defaultVerifyMinFileDelta      = 10
)

// VerifySample captures one verification checkpoint's duration, workspace
// footprint, and pass/timeout status.
type VerifySample struct {
	UnixMillis       int64 `json:"unix_millis,omitempty"`
	VerifyDurationMs int64 `json:"verify_duration_ms"`
	Files            int   `json:"files"`
	LinesOfCode      int   `json:"lines_of_code"`
	PassedCount      int   `json:"passed_count"`
	TimedOut         bool  `json:"timed_out,omitempty"`
}

// VerifyBloatScorer emits W2 warning rows when verification latency spikes or
// workspace size balloons without accompanying W3 milestone progress.
type VerifyBloatScorer struct {
	LatencyMultiplier float64
	MinLatencyMs      int64
	MinLOCDelta       int
	MinFileDelta      int
}

// Method implements Scorer.
func (VerifyBloatScorer) Method() string { return VerifyBloatScorerMethod }

// Version implements Scorer.
func (VerifyBloatScorer) Version() string { return VerifyBloatScorerVersion }

// ScoreSamples evaluates a chronological slice of VerifySamples against prior
// W3 progress rows. It stays silent when W3 progress improved or when fewer
// than 2 samples are available.
func (s VerifyBloatScorer) ScoreSamples(obj Objective, samples []VerifySample, priorScores []ScoreRow, unixMillis int64) []ScoreRow {
	if (obj.Status != StatusActive && obj.Status != StatusPaused) || len(samples) < 2 {
		return nil
	}
	if delta, ok := commitProgressDelta(obj.ID, priorScores); ok && delta > curveFlatEpsilon {
		return nil
	}

	mult := s.LatencyMultiplier
	if mult <= 0 {
		mult = defaultVerifyLatencyMultiplier
	}
	minLat := s.MinLatencyMs
	if minLat <= 0 {
		minLat = defaultVerifyMinLatencyMs
	}
	minLOC := s.MinLOCDelta
	if minLOC <= 0 {
		minLOC = defaultVerifyMinLOCDelta
	}
	minFiles := s.MinFileDelta
	if minFiles <= 0 {
		minFiles = defaultVerifyMinFileDelta
	}

	baseline := samples[0]
	latest := samples[len(samples)-1]
	var out []ScoreRow

	latencyCreep := latest.TimedOut ||
		(baseline.VerifyDurationMs > 0 &&
			latest.VerifyDurationMs >= minLat &&
			float64(latest.VerifyDurationMs) >= mult*float64(baseline.VerifyDurationMs) &&
			latest.PassedCount <= baseline.PassedCount)
	if latencyCreep {
		out = append(out, ScoreRow{
			ObjectiveID: obj.ID,
			Value:       1.0,
			Method:      VerifyBloatScorerMethod,
			Version:     VerifyBloatScorerVersion,
			Witness:     W2,
			Evidence: []EvidenceRef{{
				Kind: "verify-sample",
				Ref:  obj.ID,
				Detail: fmt.Sprintf("latency_creep: baseline_ms=%d latest_ms=%d timed_out=%v passed=%d->%d",
					baseline.VerifyDurationMs, latest.VerifyDurationMs, latest.TimedOut, baseline.PassedCount, latest.PassedCount),
			}},
			UnixMillis: unixMillis,
		})
	}

	locDelta := latest.LinesOfCode - baseline.LinesOfCode
	fileDelta := latest.Files - baseline.Files
	if locDelta >= minLOC || fileDelta >= minFiles {
		out = append(out, ScoreRow{
			ObjectiveID: obj.ID,
			Value:       1.0,
			Method:      VerifyBloatScorerMethod,
			Version:     VerifyBloatScorerVersion,
			Witness:     W2,
			Evidence: []EvidenceRef{{
				Kind: "verify-sample",
				Ref:  obj.ID,
				Detail: fmt.Sprintf("workspace_bloat: loc_delta=%+d file_delta=%+d",
					locDelta, fileDelta),
			}},
			UnixMillis: unixMillis,
		})
	}
	return out
}
