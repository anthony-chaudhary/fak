package gateway

import "testing"

// TestServedVerdictsConsumeOnceAndPoisonRepeatedID (#3947): the per-turn memo, keyed by
// call position, hands a verdict out at most once, only to the same tool on the same
// policy arguments, and a position that is remembered twice in the turn is never reused.
func TestServedVerdictsConsumeOnceAndPoisonRepeatedID(t *testing.T) {
	v := servedVerdict{tool: "read", policyArgs: "a", wv: WireVerdict{Kind: "ALLOW"}}

	m := servedVerdicts{}
	m.remember(0, v)
	if _, ok := m.take(0, "bash", "a"); ok {
		t.Fatalf("take with a different tool reused the verdict")
	}
	if _, ok := m.take(0, "read", "a"); ok {
		t.Fatalf("take after a tool mismatch still returned the consumed verdict")
	}

	m = servedVerdicts{}
	m.remember(0, v)
	if _, ok := m.take(0, "read", "b"); ok {
		t.Fatalf("take with different policy arguments reused the verdict")
	}

	m = servedVerdicts{}
	m.remember(0, v)
	if _, ok := m.take(0, "read", "a"); !ok {
		t.Fatalf("first take of a matching verdict must succeed")
	}
	if _, ok := m.take(0, "read", "a"); ok {
		t.Fatalf("second take must not reuse a consumed verdict")
	}

	m = servedVerdicts{}
	m.remember(0, v)
	m.remember(0, v)
	if _, ok := m.take(0, "read", "a"); ok {
		t.Fatalf("a repeated id within one turn must be poisoned, not reused")
	}

	m = servedVerdicts{}
	m.remember(0, v)
	if _, ok := m.take(0, "read", "a"); !ok {
		t.Fatalf("first take must succeed before the id repeats")
	}
	m.remember(0, v)
	if _, ok := m.take(0, "read", "a"); ok {
		t.Fatalf("an id remembered again after being consumed must stay poisoned")
	}
}
