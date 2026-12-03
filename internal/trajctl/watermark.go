package trajctl

import "sort"

// WatermarkSchema is the pinned schema id for a high-water-mark report.
const WatermarkSchema = "fak-trajctl-watermark/1"

// HighWaterMark summarizes the peak W3 verified progress reached by an
// objective, whether it has regressed below that peak, and the peak commit SHA
// available for rollback.
type HighWaterMark struct {
	ObjectiveID         string  `json:"objective_id"`
	Method              string  `json:"method,omitempty"`
	PeakValue           float64 `json:"peak_value"`
	PeakUnixMillis      int64   `json:"peak_unix_millis,omitempty"`
	PeakCommitSHA       string  `json:"peak_commit_sha,omitempty"`
	LatestValue         float64 `json:"latest_value"`
	LatestUnixMillis    int64   `json:"latest_unix_millis,omitempty"`
	Regression          float64 `json:"regression"`
	TransientDips       int     `json:"transient_dips"`
	Regressed           bool    `json:"regressed"`
	RollbackRecommended bool    `json:"rollback_recommended"`
}

// WatermarkReport is the schema-pinned envelope for high-water-mark checks.
type WatermarkReport struct {
	Schema     string          `json:"schema"`
	Objectives []HighWaterMark `json:"objectives"`
}

// HighWaterMark folds an objective's W3 progress rows chronologically to track
// its verified peak, transient self-corrected dips, and any unrecovered
// regression at the latest checkpoint.
func (s State) HighWaterMark(objectiveID string) (HighWaterMark, bool) {
	if _, ok := s.Objectives[objectiveID]; !ok {
		return HighWaterMark{}, false
	}
	method, rows := s.watermarkRows(objectiveID)
	hwm := HighWaterMark{
		ObjectiveID: objectiveID,
		Method:      method,
	}
	if len(rows) == 0 {
		return hwm, true
	}

	var peak float64
	var peakUnix int64
	var peakSHA string
	inDip := false
	dipRefPeak := 0.0

	for i, row := range rows {
		if i == 0 || row.Value > peak+curveFlatEpsilon || (row.Value >= peak && peakSHA == "" && firstCommitSHA(row.Evidence) != "") {
			if i == 0 || row.Value > peak {
				peak = row.Value
				peakUnix = row.UnixMillis
				peakSHA = firstCommitSHA(row.Evidence)
			} else if sha := firstCommitSHA(row.Evidence); sha != "" && peakSHA == "" {
				peakSHA = sha
			}
		}
		if inDip && row.Value >= dipRefPeak {
			hwm.TransientDips++
			inDip = false
		}
		if row.Value < peak-curveFlatEpsilon && !inDip {
			inDip = true
			dipRefPeak = peak
		}
	}

	latest := rows[len(rows)-1]
	reg := peak - latest.Value
	if reg < 0 {
		reg = 0
	}
	hwm.PeakValue = peak
	hwm.PeakUnixMillis = peakUnix
	hwm.PeakCommitSHA = peakSHA
	hwm.LatestValue = latest.Value
	hwm.LatestUnixMillis = latest.UnixMillis
	hwm.Regression = reg
	hwm.Regressed = reg > curveFlatEpsilon
	hwm.RollbackRecommended = hwm.Regressed && peakSHA != ""
	return hwm, true
}

// HighWaterMarks folds every open (active|paused) objective worst-first by
// regression magnitude, then objective id.
func (s State) HighWaterMarks() WatermarkReport {
	rep := WatermarkReport{
		Schema:     WatermarkSchema,
		Objectives: make([]HighWaterMark, 0),
	}
	for _, id := range s.ObjectiveIDs() {
		if !objectiveOpen(s.Objectives[id].Status) {
			continue
		}
		hwm, _ := s.HighWaterMark(id)
		rep.Objectives = append(rep.Objectives, hwm)
	}
	sort.SliceStable(rep.Objectives, func(i, j int) bool {
		a, b := rep.Objectives[i], rep.Objectives[j]
		if a.Regression != b.Regression {
			return a.Regression > b.Regression
		}
		return a.ObjectiveID < b.ObjectiveID
	})
	return rep
}

func (s State) watermarkRows(objectiveID string) (string, []ScoreRow) {
	var commitRows, benchRows []ScoreRow
	for _, row := range s.Scores {
		if row.ObjectiveID != objectiveID || row.Witness != W3 {
			continue
		}
		switch row.Method {
		case CommitScorerMethod:
			commitRows = append(commitRows, row)
		case BenchScorerMethod:
			benchRows = append(benchRows, row)
		}
	}
	method := CommitScorerMethod
	rows := commitRows
	if len(rows) == 0 && len(benchRows) > 0 {
		method = BenchScorerMethod
		rows = benchRows
	}
	sort.SliceStable(rows, func(i, j int) bool {
		return rows[i].UnixMillis < rows[j].UnixMillis
	})
	return method, rows
}

func firstCommitSHA(refs []EvidenceRef) string {
	for _, ref := range refs {
		if ref.Kind == "commit" && ref.Ref != "" {
			return ref.Ref
		}
	}
	return ""
}
