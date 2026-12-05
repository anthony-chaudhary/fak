package adjudicator

import (
	"testing"
	"time"
)

func TestSlidingBudgetTrackerCommitOnlyOnAllow(t *testing.T) {
	tr := NewSlidingBudgetTracker(BudgetWallConfig{
		Window:         10 * time.Second,
		MaxVolumeBytes: 100,
		MaxSensitivity: 5,
		MaxNovelty:     2,
	})
	t0 := time.Unix(1000, 0)

	// Step 1: within all bounds -> evaluate ok, commit on allow.
	res := tr.Evaluate(t0, "s1", "target-a", 60, 2)
	if !res.Allowed || res.VolumeBytes != 60 || res.Sensitivity != 2 || res.Novelty != 1 {
		t.Fatalf("step 1 unexpected result: %+v", res)
	}
	tr.Commit(t0, "s1", "target-a", 60, 2)

	// Step 2: exceeds volume_bytes (60+50=110 > 100) -> denied, NOT committed.
	res = tr.Evaluate(t0.Add(time.Second), "s1", "target-b", 50, 1)
	if res.Allowed || res.ViolatedWall != "volume_bytes" {
		t.Fatalf("step 2 expected volume_bytes violation, got %+v", res)
	}

	// Step 3: smaller call (30 bytes) should still fit because step 2 was not committed.
	res = tr.Evaluate(t0.Add(2*time.Second), "s1", "target-b", 30, 1)
	if !res.Allowed || res.VolumeBytes != 90 || res.Novelty != 2 {
		t.Fatalf("step 3 expected allowed with 90 bytes, got %+v", res)
	}
	tr.Commit(t0.Add(2*time.Second), "s1", "target-b", 30, 1)

	// Step 4: 3rd distinct target exceeds novelty (>2) -> denied.
	res = tr.Evaluate(t0.Add(3*time.Second), "s1", "target-c", 5, 1)
	if res.Allowed || res.ViolatedWall != "novelty" {
		t.Fatalf("step 4 expected novelty violation, got %+v", res)
	}

	// Step 5: sensitivity exceeded (3+3=6 > 5) -> denied.
	res = tr.Evaluate(t0.Add(3*time.Second), "s1", "target-a", 5, 3)
	if res.Allowed || res.ViolatedWall != "sensitivity" {
		t.Fatalf("step 5 expected sensitivity violation, got %+v", res)
	}

	// Step 6: after window expires, budget is reclaimed.
	res = tr.Evaluate(t0.Add(15*time.Second), "s1", "target-c", 80, 4)
	if !res.Allowed || res.VolumeBytes != 80 || res.Novelty != 1 {
		t.Fatalf("step 6 expected window expiry to reset usage, got %+v", res)
	}
}

func TestSlidingBudgetTrackerEmptySessionUsesAnonymousBucket(t *testing.T) {
	tr := NewSlidingBudgetTracker(BudgetWallConfig{
		Window:         10 * time.Second,
		MaxVolumeBytes: 100,
		MaxSensitivity: 5,
		MaxNovelty:     2,
	})
	t0 := time.Unix(2000, 0)

	res := tr.Evaluate(t0, "", "a", 70, 2)
	if !res.Allowed || res.VolumeBytes != 70 {
		t.Fatalf("first empty session call unexpected: %+v", res)
	}
	tr.Commit(t0, "", "a", 70, 2)

	res = tr.Evaluate(t0.Add(time.Second), "", "b", 40, 1)
	if res.Allowed || res.ViolatedWall != "volume_bytes" {
		t.Fatalf("second empty session call should trip volume_bytes wall, got %+v", res)
	}
}
