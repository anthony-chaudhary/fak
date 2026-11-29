package rsiloop

import "testing"

func TestDreamRSICrossEpisodeKnob(t *testing.T) {
	st := EpisodeKnobState{Beta: 0.5, EpisodesSinceChg: 0}
	st.LockForEpisode()
	if !st.Locked {
		t.Fatal("expected locked state")
	}
	// Cooldown blocks first update.
	if b, changed := st.ProposeBetaUpdate(0.1, 0.1, 1); changed || b != 0.5 {
		t.Fatalf("expected cooldown block, got %v/%v", b, changed)
	}
	// Cooldown satisfied and both agree -> updates.
	if b, changed := st.ProposeBetaUpdate(0.1, 0.2, 1); !changed || b != 0.65 {
		t.Fatalf("expected update to 0.65, got %v/%v", b, changed)
	}
}
