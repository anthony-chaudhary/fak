package gateway

import "testing"

// TestServedVerdictReuseRequiresNoIntervening: a served-hit probe verdict is reusable at
// fall-through only while no adjudication has completed since the probe. A sibling call
// adjudicated in between may have changed stateful kernel rules, so the probe verdict
// predates that state and must be re-adjudicated.
func TestServedVerdictReuseRequiresNoIntervening(t *testing.T) {
	// The probe entered at generation 6 and its own completion stamped 7.
	v := servedVerdict{tool: "read", policyArgs: "a", wv: WireVerdict{Kind: "TRANSFORM"}, from: 6, gen: 7}
	if !v.currentAt(7) {
		t.Fatalf("verdict must be reusable when no adjudication ran since the probe")
	}
	if v.currentAt(8) {
		t.Fatalf("verdict must not be reused after a sibling adjudication completed")
	}
	if (servedVerdict{poisoned: true, from: 6, gen: 7}).currentAt(7) {
		t.Fatalf("a poisoned verdict must never be reusable")
	}
}

// TestServedVerdictRejectsSiblingInsideSpan: a sibling that completes while the probe is in
// flight advances the generation between the probe's entry and its own completion. Its
// verdict may predate that sibling's state change even though gen still matches the current
// generation, so the probe verdict is not reusable.
func TestServedVerdictRejectsSiblingInsideSpan(t *testing.T) {
	// Entered at 6, a sibling completed at 7, the probe completed at 8.
	v := servedVerdict{tool: "read", policyArgs: "a", wv: WireVerdict{Kind: "TRANSFORM"}, from: 6, gen: 8}
	if v.currentAt(8) {
		t.Fatalf("a probe whose span holds a sibling completion must not be reusable")
	}
}
