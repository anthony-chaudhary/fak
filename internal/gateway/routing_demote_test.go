package gateway

import (
	"testing"
	"time"
)

func TestRouter_DemoteModel_RoutesAroundDeniedTier(t *testing.T) {
	r := threeTier(StrategyHybrid)
	base := time.Unix(1_700_000_000, 0)
	r.now = func() time.Time { return base }

	d, err := r.Route(Classify(100, LatencyInteractive, ComplexityLow))
	if err != nil || d.Tier.Name != "small" {
		t.Fatalf("baseline: a 100-token request should win small, got %q err=%v", d.Tier.Name, err)
	}

	r.DemoteModel("small", 30*time.Second)
	if r.Healthy("small") {
		t.Fatal("small should read unhealthy while its entitlement cooldown is active")
	}
	d, err = r.Route(Classify(100, LatencyInteractive, ComplexityLow))
	if err != nil {
		t.Fatalf("a denied small tier should fall through, not fail: %v", err)
	}
	if d.Tier.Name != "medium" {
		t.Fatalf("a demoted small tier should route to medium, got %q", d.Tier.Name)
	}
}

func TestRouter_DemoteModel_SelfRecoversAfterCooldown(t *testing.T) {
	r := threeTier(StrategyHybrid)
	now := time.Unix(1_700_000_000, 0)
	r.now = func() time.Time { return now }

	r.DemoteModel("small", 30*time.Second)
	if r.Healthy("small") {
		t.Fatal("small should be demoted immediately after DemoteModel")
	}

	now = now.Add(29 * time.Second)
	if r.Healthy("small") {
		t.Fatal("small should still be demoted 1s before the cooldown expires")
	}

	now = now.Add(2 * time.Second)
	if !r.Healthy("small") {
		t.Fatal("small should self-recover once the cooldown elapses")
	}
	d, err := r.Route(Classify(100, LatencyInteractive, ComplexityLow))
	if err != nil || d.Tier.Name != "small" {
		t.Fatalf("recovered small should win its natural request again, got %q err=%v", d.Tier.Name, err)
	}
}

func TestRouter_DemoteModel_ExtendsNeverShortens(t *testing.T) {
	r := threeTier(StrategyHybrid)
	now := time.Unix(1_700_000_000, 0)
	r.now = func() time.Time { return now }

	r.DemoteModel("small", 60*time.Second)
	r.DemoteModel("small", 5*time.Second)
	now = now.Add(10 * time.Second)
	if r.Healthy("small") {
		t.Fatal("a shorter re-demote must not shorten an active longer cooldown")
	}
	r.DemoteModel("small", 120*time.Second)
	now = now.Add(70 * time.Second) // past the original 60s window, inside the extended one
	if r.Healthy("small") {
		t.Fatal("a longer re-demote should extend the cooldown")
	}
}

func TestRouter_DemoteModel_NoOpGuards(t *testing.T) {
	r := threeTier(StrategyHybrid)
	r.DemoteModel("small", 0)            // zero window: no-op
	r.DemoteModel("", time.Second)       // empty model: no-op
	r.DemoteModel("nonesuch", time.Hour) // unknown model: matches no tier
	for _, name := range []string{"small", "medium", "large"} {
		if !r.Healthy(name) {
			t.Fatalf("no-op DemoteModel must leave %q healthy", name)
		}
	}
}
