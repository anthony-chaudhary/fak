package gateway

import "github.com/anthony-chaudhary/fak/internal/metrics"

func (s AdjudicationSummary) AnchorRefusedRising() bool {
	return s.AnchorPlacement != nil && s.AnchorPlacement.Findings > 0
}

func (s AdjudicationSummary) AnchorRefusalAlarmed() bool {
	return s.AnchorPlacement != nil && s.AnchorPlacement.Alarmed
}

func (s AdjudicationSummary) AnchorRefusalBanner() string {
	if s.AnchorPlacement == nil {
		return ""
	}
	return s.AnchorPlacement.BannerRow()
}

func (s AdjudicationSummary) AnchorRefusalOutcomes() []metrics.AnchorOutcomeTally {
	if s.AnchorPlacement == nil {
		return nil
	}
	var out []metrics.AnchorOutcomeTally
	for _, t := range s.AnchorPlacement.ByOutcome {
		if t.Class == metrics.AnchorRefused {
			out = append(out, t)
		}
	}
	return out
}
