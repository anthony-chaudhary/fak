package perfledger

import (
	"math"
)

// GoodputSummary aggregates goodput counts, pass ratio, throughput, and per-SLO failures.
type GoodputSummary struct {
	Configured       bool           `json:"configured"`
	TotalRecords     int            `json:"total_records"`
	GoodRecords      int            `json:"good_records"`
	GoodputRatio     float64        `json:"goodput_ratio"`
	GoodputRPS       float64        `json:"goodput_rps"`
	PerSLOPassCounts map[string]int `json:"per_slo_pass_counts,omitempty"`
}

// EvaluateRecordGoodness checks a single metric map against slos, honoring
// LargerIsBetter directionality and returning any failing or missing SLO tags.
func EvaluateRecordGoodness(record map[string]float64, slos *GoodputSLOs) (bool, []string) {
	if slos == nil || len(slos.thresholds) == 0 {
		return false, nil
	}
	var failed []string
	for _, th := range slos.thresholds {
		val, ok := record[th.tag]
		if !ok || math.IsNaN(val) {
			failed = append(failed, th.tag)
			continue
		}
		if th.largerIsBetter {
			if val < th.value {
				failed = append(failed, th.tag)
			}
		} else if val > th.value {
			failed = append(failed, th.tag)
		}
	}
	return len(failed) == 0, failed
}

// EvaluateGoodput computes goodput summary metrics across records using slos
// and the run duration in seconds.
func EvaluateGoodput(records []Record, slos *GoodputSLOs, durationSec float64) GoodputSummary {
	summary := GoodputSummary{
		TotalRecords: len(records),
	}
	if slos == nil || len(slos.thresholds) == 0 {
		return summary
	}
	summary.Configured = true
	passCounts := make(map[string]int, len(slos.thresholds))
	for _, th := range slos.thresholds {
		passCounts[th.tag] = 0
	}

	good := 0
	for i := range records {
		vals := GoodputRecordValues(records[i])
		ok, failed := EvaluateRecordGoodness(vals, slos)
		if ok {
			good++
		}
		failedSet := make(map[string]struct{}, len(failed))
		for _, tag := range failed {
			failedSet[tag] = struct{}{}
		}
		for _, th := range slos.thresholds {
			if _, isFailed := failedSet[th.tag]; !isFailed {
				passCounts[th.tag]++
			}
		}
	}

	summary.GoodRecords = good
	summary.PerSLOPassCounts = passCounts
	if len(records) > 0 {
		summary.GoodputRatio = float64(good) / float64(len(records))
	}
	if durationSec > 0 && !math.IsNaN(durationSec) && !math.IsInf(durationSec, 0) {
		summary.GoodputRPS = float64(good) / durationSec
	}
	return summary
}
