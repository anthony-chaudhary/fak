package rsiloop

import "testing"

func TestDreamRSIObjAndHeldOutSelection(t *testing.T) {
	inc := EvalWorldSplit{
		Train: []ReplayResult{{BestScore: 0.80, RevealedCount: 4, EffectiveRounds: 2}},
		Held:  []ReplayResult{{BestScore: 0.80, RevealedCount: 4, EffectiveRounds: 2}},
	}
	// Candidate 0 increases work without held-out gain -> must be rejected.
	workHeavy := EvalWorldSplit{
		Train: []ReplayResult{{BestScore: 0.95, RevealedCount: 6, EffectiveRounds: 3}},
		Held:  []ReplayResult{{BestScore: 0.79, RevealedCount: 6, EffectiveRounds: 3}},
	}
	// Candidate 1 improves held-out quality and reduces work -> accepted.
	cleaner := EvalWorldSplit{
		Train: []ReplayResult{{BestScore: 0.85, RevealedCount: 3, EffectiveRounds: 2}},
		Held:  []ReplayResult{{BestScore: 0.85, RevealedCount: 3, EffectiveRounds: 2}},
	}
	picked := SelectPolicyWithHeldOut(inc, []EvalWorldSplit{workHeavy, cleaner}, 0.05)
	if picked != 1 {
		t.Fatalf("expected candidate 1, got %d", picked)
	}
}
