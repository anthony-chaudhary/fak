package dispatchorder

import (
	"encoding/json"
	"strings"
	"testing"
)

func TestAgeBoostAndQueuedSinceZeroPreservesExactRanking(t *testing.T) {
	in := Input{
		NowUnix: base,
		Candidates: []Candidate{
			{ID: "p2", Key: "A", Priority: 150, UpdatedUnix: base - 10},
			{ID: "p0", Key: "B", Priority: 1000, UpdatedUnix: base - 500},
			{ID: "none", Key: "C", UpdatedUnix: base - 1},
		},
	}
	got := Plan(in)
	want := []string{"p0", "p2", "none"}
	if len(got.Keep) != len(want) {
		t.Fatalf("keep = %v, want %v", got.Keep, want)
	}
	for i, id := range want {
		if got.Keep[i] != id {
			t.Errorf("keep[%d] = %q, want %q", i, got.Keep[i], id)
		}
	}
	b, err := json.Marshal(Candidate{ID: "zero"})
	if err != nil {
		t.Fatalf("marshal: %v", err)
	}
	for _, key := range []string{"age_boost", "queued_since"} {
		if strings.Contains(string(b), key) {
			t.Errorf("zero-value Candidate JSON %s contains %q (omitempty required)", b, key)
		}
	}
}

func TestAgeBoostOvertakesHigherPriority(t *testing.T) {
	r := Plan(Input{
		NowUnix: base,
		Candidates: []Candidate{
			{ID: "fresh-p1", Key: "A", Priority: 400, UpdatedUnix: base - 10},
			{ID: "aged-p2", Key: "B", Priority: 150, AgeBoost: 300, UpdatedUnix: base - 500},
			{ID: "slightly-aged-p2", Key: "C", Priority: 150, AgeBoost: 120, UpdatedUnix: base - 200},
		},
	})
	want := []string{"aged-p2", "fresh-p1", "slightly-aged-p2"}
	if len(r.Keep) != len(want) {
		t.Fatalf("keep = %v, want %v", r.Keep, want)
	}
	for i, id := range want {
		if r.Keep[i] != id {
			t.Errorf("keep[%d] = %q, want %q", i, r.Keep[i], id)
		}
	}
}

func TestQueuedSinceFoldsSoftAgingIntoPriority(t *testing.T) {
	r := Plan(Input{
		NowUnix: base,
		Candidates: []Candidate{
			{ID: "fresh-p1", Key: "A", Priority: 400, QueuedSince: base - 30, UpdatedUnix: base - 10},
			{ID: "aged-default", Key: "B", Priority: 60, QueuedSince: base - 3600, UpdatedUnix: base - 500},
			{ID: "future-skew", Key: "C", Priority: 60, QueuedSince: base + 1000, UpdatedUnix: base - 5},
			{ID: "explicit-boost", Key: "D", Priority: 60, AgeBoost: 500, QueuedSince: base - 3600, UpdatedUnix: base - 900},
		},
	})
	want := []string{"explicit-boost", "aged-default", "fresh-p1", "future-skew"}
	if len(r.Keep) != len(want) {
		t.Fatalf("keep = %v, want %v", r.Keep, want)
	}
	for i, id := range want {
		if r.Keep[i] != id {
			t.Errorf("keep[%d] = %q, want %q", i, r.Keep[i], id)
		}
	}
}

func TestAgeBoostLeadsCollisionAdmission(t *testing.T) {
	r := Plan(Input{
		NowUnix: base,
		Candidates: []Candidate{
			{ID: "fresh-p1", Key: "A", Lane: "cmd", Tree: []string{"cmd/fak/**"}, Priority: 400, UpdatedUnix: base - 10},
			{ID: "aged-p2", Key: "B", Lane: "cmd", Tree: []string{"cmd/fak/dispatch_wave.go"}, Priority: 150, AgeBoost: 300, UpdatedUnix: base - 500},
		},
	})
	if r.Pick() != "aged-p2" {
		t.Fatalf("pick = %q, want aged-p2 (effective priority leads collision admission)", r.Pick())
	}
	if dispoOf(r, "aged-p2") != DispKeep || dispoOf(r, "fresh-p1") != DispCollisionRisk {
		t.Fatalf("dispositions aged=%q fresh=%q, want keep/collision_risk", dispoOf(r, "aged-p2"), dispoOf(r, "fresh-p1"))
	}
}
