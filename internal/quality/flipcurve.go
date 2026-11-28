package quality

import (
	"fmt"

	"github.com/anthony-chaudhary/fak/internal/logitoracle"
)

// FlipCurveToMetricComparisons converts per-rung Poisson tail p-values from a
// logitoracle.FlipCurveReport into MetricComparison entries so callers can
// adjudicate the severity curve through ControlMultiplicity.
func FlipCurveToMetricComparisons(r logitoracle.FlipCurveReport, model, slice string, tier Tier, costSeconds float64, ev Evidence) []MetricComparison {
	out := make([]MetricComparison, len(r.Rungs))
	for i, rr := range r.Rungs {
		e := ev
		if e.CaseID == "" {
			e.CaseID = fmt.Sprintf("flip-rung-%.2f", rr.RungNats)
		}
		if e.State == "" {
			if rr.Exceeded {
				e.State = StateFail
			} else {
				e.State = StatePass
			}
		}
		out[i] = MetricComparison{
			Model:       model,
			Slice:       slice,
			Metric:      fmt.Sprintf("flip_rung_%.2f", rr.RungNats),
			P:           rr.TailPValue,
			Tier:        tier,
			CostSeconds: costSeconds,
			Evidence:    e,
		}
	}
	return out
}
