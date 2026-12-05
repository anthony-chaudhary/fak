package gateway

import "testing"

func TestServedVerdictReuseRequiresNoIntervening(t *testing.T) {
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

func TestServedVerdictRejectsSiblingInsideSpan(t *testing.T) {
	v := servedVerdict{tool: "read", policyArgs: "a", wv: WireVerdict{Kind: "TRANSFORM"}, from: 6, gen: 8}
	if v.currentAt(8) {
		t.Fatalf("a probe whose span holds a sibling completion must not be reusable")
	}
}
