package perfledger

// EffectiveLatencyRecord captures the timestamps needed for
// coordinated-omission-aware latency accounting:
//   - effective_latency = end_ns - credit_issued_ns
//   - credit_to_start_latency = request_start_ns - credit_issued_ns
type EffectiveLatencyRecord struct {
	CreditIssuedNS int64 `json:"credit_issued_ns"`
	RequestStartNS int64 `json:"request_start_ns"`
	EndNS          int64 `json:"end_ns"`
	Errored        bool  `json:"errored"`
}

// EffectiveLatencySummary holds the success-only effective latency, the
// failure-inflated adjusted view, and the credit-to-start queue wait.
type EffectiveLatencySummary struct {
	Effective     *EffectiveLatency `json:"effective,omitempty"`
	Adjusted      *EffectiveLatency `json:"adjusted,omitempty"`
	QueueWait     *EffectiveLatency `json:"queue_wait,omitempty"`
	IssuedCount   int               `json:"issued_count"`
	UnissuedCount int               `json:"unissued_count"`
	ErrorCount    int               `json:"error_count"`
}

// EffectiveLatencyDeltaMS computes max(0, end_ns - credit_issued_ns) in
// milliseconds. Returns (0, false) when creditIssuedNS <= 0.
func EffectiveLatencyDeltaMS(endNS, creditIssuedNS int64) (float64, bool) {
	if creditIssuedNS <= 0 {
		return 0, false
	}
	delta := endNS - creditIssuedNS
	if delta < 0 {
		delta = 0
	}
	return float64(delta) / nsPerMS, true
}

// SummarizeEffectiveLatency computes CO-aware effective_latency and
// credit_to_start_latency summaries from a slice of records. Records without a
// positive CreditIssuedNS are excluded from both populations.
func SummarizeEffectiveLatency(records []EffectiveLatencyRecord) EffectiveLatencySummary {
	samples := make([]EffectiveSample, 0, len(records))
	queueWaitSamples := make([]EffectiveSample, 0, len(records))
	var summary EffectiveLatencySummary

	for _, r := range records {
		if r.CreditIssuedNS <= 0 {
			summary.UnissuedCount++
			continue
		}
		summary.IssuedCount++
		if r.Errored {
			summary.ErrorCount++
		}
		samples = append(samples, EffectiveSample{
			EndNS:          r.EndNS,
			CreditIssuedNS: r.CreditIssuedNS,
			Errored:        r.Errored,
		})
		if r.RequestStartNS > 0 && !r.Errored {
			queueWaitSamples = append(queueWaitSamples, EffectiveSample{
				EndNS:          r.RequestStartNS,
				CreditIssuedNS: r.CreditIssuedNS,
			})
		}
	}

	summary.Effective = ComputeEffectiveLatency(samples)
	summary.Adjusted = ComputeAdjustedEffectiveLatency(samples)
	summary.QueueWait = ComputeEffectiveLatency(queueWaitSamples)
	return summary
}
