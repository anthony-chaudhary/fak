package actionsrunway

import (
	"context"
	"errors"
	"testing"
	"time"
)

type stubClient struct {
	snap Snapshot
	err  error
}

func (s stubClient) Fetch(_ context.Context, _ Query) (Snapshot, error) {
	return s.snap, s.err
}

func TestActionsRunwayClassification(t *testing.T) {
	now := time.Date(2026, 12, 6, 12, 0, 0, 0, time.UTC)
	limit := 4

	t.Run("available_runway_admits", func(t *testing.T) {
		snap := Snapshot{
			Repo:           "owner/fak",
			CurrentHeadSHA: "sha-head",
			AncestryKnown:  true,
			Ancestors:      map[string]bool{"sha-release": true},
			RunnerLimit:    &limit,
			APIAvailable:   true,
			Runs: []RunRecord{
				{
					ID: 101, WorkflowName: "release-artifacts", HeadSHA: "sha-release",
					HeadBranch: "main", Status: "queued", CreatedAt: now.Add(-10 * time.Second),
					JobsKnown: true,
					Jobs:      []JobRecord{},
				},
			},
		}
		rep := Evaluate(snap, Query{ReleaseSHA: "sha-release", Demand: 2}, now)
		if rep.Decision != DecisionAdmit {
			t.Fatalf("decision = %s, want %s (%+v)", rep.Decision, DecisionAdmit, rep)
		}
		if rep.ActiveJobs == nil || *rep.ActiveJobs != 0 || rep.QueuedJobs == nil || *rep.QueuedJobs != 0 {
			t.Fatalf("unexpected counts: active=%v queued=%v", rep.ActiveJobs, rep.QueuedJobs)
		}
		if rep.OldestQueueAgeSeconds == nil || *rep.OldestQueueAgeSeconds != 0 {
			t.Fatalf("oldest queue age = %v, want 0", rep.OldestQueueAgeSeconds)
		}
		if len(rep.TargetReleaseRuns) != 1 || rep.TargetReleaseRuns[0].ID != 101 {
			t.Fatalf("target release runs = %+v", rep.TargetReleaseRuns)
		}
	})

	t.Run("saturated_runway_protects_and_classifies", func(t *testing.T) {
		snap := Snapshot{
			Repo:           "owner/fak",
			CurrentHeadSHA: "sha-current",
			AncestryKnown:  true,
			Ancestors: map[string]bool{
				"sha-old-ancestor": true,
				"sha-current":      true,
				"sha-non-ancestor": false,
			},
			RunnerLimit:  &limit,
			APIAvailable: true,
			Runs: []RunRecord{
				{
					ID: 201, WorkflowName: "ci", HeadSHA: "sha-current", HeadBranch: "main",
					Status: "in_progress", CreatedAt: now.Add(-2 * time.Minute), JobsKnown: true,
					Jobs: []JobRecord{{ID: 1, Name: "test", Status: "in_progress", RunnerName: "runner-1"}},
				},
				{
					ID: 202, WorkflowName: "ci", HeadSHA: "sha-old-ancestor", HeadBranch: "main",
					Status: "queued", CreatedAt: now.Add(-30 * time.Minute), JobsKnown: true,
					Jobs: []JobRecord{{ID: 2, Name: "race", Status: "queued", CreatedAt: now.Add(-25 * time.Minute)}},
				},
				{
					ID: 203, WorkflowName: "security-audit", HeadSHA: "sha-old-ancestor", HeadBranch: "main",
					Status: "in_progress", CreatedAt: now.Add(-45 * time.Minute), JobsKnown: true,
					Jobs: []JobRecord{{ID: 3, Name: "scan", Status: "in_progress", RunnerName: "runner-2"}},
				},
				{
					ID: 204, WorkflowName: "deploy-docs", HeadSHA: "sha-old-ancestor", HeadBranch: "main",
					Status: "queued", CreatedAt: now.Add(-40 * time.Minute), JobsKnown: true,
					Jobs: []JobRecord{{ID: 4, Name: "deploy", Status: "queued", CreatedAt: now.Add(-40 * time.Minute)}},
				},
				{
					ID: 205, WorkflowName: "ci", HeadSHA: "sha-non-ancestor", HeadBranch: "feat/x",
					Status: "in_progress", CreatedAt: now.Add(-60 * time.Minute), JobsKnown: true,
					Jobs: []JobRecord{{ID: 5, Name: "build", Status: "in_progress", RunnerName: "runner-3"}},
				},
				{
					ID: 206, WorkflowName: "release-artifacts", HeadSHA: "sha-release", HeadBranch: "main",
					Status: "queued", CreatedAt: now.Add(-5 * time.Minute), JobsKnown: true,
					Jobs: []JobRecord{{ID: 6, Name: "artifacts", Status: "queued", CreatedAt: now.Add(-5 * time.Minute)}},
				},
			},
		}
		rep := Evaluate(snap, Query{ReleaseSHA: "sha-release", Demand: 1}, now)
		if rep.Decision != DecisionHoldCapacity {
			t.Fatalf("decision = %s, want %s", rep.Decision, DecisionHoldCapacity)
		}
		if rep.ActiveJobs == nil || *rep.ActiveJobs != 3 || rep.QueuedJobs == nil || *rep.QueuedJobs != 3 {
			t.Fatalf("counts: active=%v queued=%v", rep.ActiveJobs, rep.QueuedJobs)
		}
		if rep.Runners == nil || rep.Runners.Assigned != 3 || rep.Runners.Unassigned != 3 {
			t.Fatalf("runners = %+v, want 3/3", rep.Runners)
		}
		if rep.OldestQueueAgeSeconds == nil || *rep.OldestQueueAgeSeconds != 2400 {
			t.Fatalf("oldest queue age = %v, want 2400", rep.OldestQueueAgeSeconds)
		}
		if len(rep.Candidates) != 1 || rep.Candidates[0].ID != 202 || rep.Candidates[0].Reason != "superseded_old_ancestor" {
			t.Fatalf("candidates = %+v, want only run 202", rep.Candidates)
		}
		reasonsByID := map[int64]RunAssessment{}
		for _, r := range rep.ActiveRuns {
			reasonsByID[r.ID] = r
		}
		for _, id := range []int64{201, 203, 204, 205, 206} {
			if reasonsByID[id].Reclaimable {
				t.Fatalf("run %d must not be reclaimable: %+v", id, reasonsByID[id])
			}
		}
		if reasonsByID[203].Reason != "protected_workflow" || reasonsByID[204].Reason != "protected_workflow" || reasonsByID[206].Reason != "protected_workflow" {
			t.Fatalf("protected reasons mismatch: 203=%+v 204=%+v 206=%+v", reasonsByID[203], reasonsByID[204], reasonsByID[206])
		}
		if reasonsByID[205].Reason != "non_ancestor" {
			t.Fatalf("non-ancestor reason = %+v", reasonsByID[205])
		}
		if reasonsByID[201].Reason != "current_head" {
			t.Fatalf("current head reason = %+v", reasonsByID[201])
		}
	})

	t.Run("missing_fields_and_unknown_quota_stay_unknown", func(t *testing.T) {
		snap := Snapshot{
			Repo:          "owner/fak",
			AncestryKnown: false,
			APIAvailable:  true,
			Runs: []RunRecord{
				{ID: 301, WorkflowName: "ci", HeadSHA: "sha-a", Status: "queued", JobsKnown: false},
			},
		}
		rep := Evaluate(snap, Query{ReleaseSHA: "sha-release"}, now)
		if rep.Decision != DecisionUnknown || rep.QuotaState != "unknown" {
			t.Fatalf("got decision=%s quota=%s, want UNKNOWN/unknown", rep.Decision, rep.QuotaState)
		}
		if rep.ActiveJobs != nil || rep.QueuedJobs != nil || rep.OldestQueueAgeSeconds != nil || rep.RunnerLimit != nil {
			t.Fatalf("unknown fields must remain nil, not zero: %+v", rep)
		}
		if len(rep.Candidates) != 0 {
			t.Fatalf("unknown ancestry must yield 0 candidates, got %+v", rep.Candidates)
		}
	})

	t.Run("unavailable_api_fails_unknown", func(t *testing.T) {
		rep, err := Assess(context.Background(), stubClient{err: errors.New("gh api 503")}, Query{ReleaseSHA: "sha-release"}, now)
		if err == nil {
			t.Fatal("expected error from unavailable client")
		}
		if rep.Decision != DecisionUnknown || rep.APIState != "unavailable" || rep.ActiveJobs != nil || rep.RunnerLimit != nil {
			t.Fatalf("unavailable API report fabricated state: %+v", rep)
		}
	})
}
