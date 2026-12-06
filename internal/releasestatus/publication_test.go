package releasestatus

import (
	"testing"
	"time"
)

func TestEvaluatePublicationStateLifecycle(t *testing.T) {
	now := time.Date(2026, 12, 6, 12, 0, 0, 0, time.UTC)

	t.Run("queued_under_slo_is_published_pending_without_ok_signal", func(t *testing.T) {
		got := EvaluatePublicationState(PublicationInput{
			Tag:                 "v0.63.0",
			TargetSHA:           "abc123",
			Now:                 now,
			QueueStalledSLO:     15 * time.Minute,
			ExpectedAssets:      11,
			ReleaseKnown:        true,
			ReleasePresent:      true,
			IsLatest:            true,
			PresentAssets:       0,
			RunKnown:            true,
			RunID:               9001,
			RunAttempt:          1,
			RunStatus:           "queued",
			RunCreatedAt:        now.Add(-5 * time.Minute),
			RunnerAssignedKnown: true,
			RunnerAssigned:      false,
			VerifyVerdict:       "PENDING",
		})
		if got.State != PublicationPublishedPending || got.ShouldNotifyOK || got.ShouldNotifyAlert {
			t.Fatalf("got %+v, want PUBLISHED_PENDING with no OK/alert", got)
		}
		if got.RunID != 9001 || got.RunAttempt != 1 || got.QueueAgeSeconds != 300 || got.RunnerAssignment != "unassigned" {
			t.Fatalf("unexpected metadata: %+v", got)
		}
	})

	t.Run("queued_over_slo_fires_artifact_queue_stalled_once", func(t *testing.T) {
		in := PublicationInput{
			Tag:                 "v0.63.0",
			TargetSHA:           "abc123",
			Now:                 now,
			QueueStalledSLO:     10 * time.Minute,
			ExpectedAssets:      11,
			ReleaseKnown:        true,
			ReleasePresent:      true,
			IsLatest:            true,
			RunKnown:            true,
			RunID:               9002,
			RunAttempt:          2,
			RunStatus:           "queued",
			RunCreatedAt:        now.Add(-16 * time.Minute),
			RunnerAssignedKnown: true,
			RunnerAssigned:      false,
			VerifyVerdict:       "PENDING",
		}
		first := EvaluatePublicationState(in)
		if first.State != PublicationArtifactQueueStalled || first.ShouldNotifyOK || !first.ShouldNotifyAlert {
			t.Fatalf("first poll: got %+v, want ARTIFACT_QUEUE_STALLED alert", first)
		}
		in.PreviousAlertKey = first.AlertKey
		second := EvaluatePublicationState(in)
		if second.State != PublicationArtifactQueueStalled || second.ShouldNotifyAlert || second.ShouldNotifyOK {
			t.Fatalf("duplicate poll must deduplicate alert: got %+v", second)
		}
	})

	t.Run("terminal_failure_or_quarantine_reports_failed_quarantined", func(t *testing.T) {
		got := EvaluatePublicationState(PublicationInput{
			Tag:                 "v0.63.0",
			TargetSHA:           "abc123",
			Now:                 now,
			ExpectedAssets:      11,
			ReleaseKnown:        true,
			ReleasePresent:      true,
			IsPrerelease:        true,
			IsLatest:            false,
			PresentAssets:       4,
			RunKnown:            true,
			RunID:               9003,
			RunAttempt:          1,
			RunStatus:           "completed",
			RunConclusion:       "failure",
			RunCreatedAt:        now.Add(-20 * time.Minute),
			RunnerAssignedKnown: true,
			RunnerAssigned:      true,
			VerifyVerdict:       "FAIL",
		})
		if got.State != PublicationFailedQuarantined || got.ShouldNotifyOK || !got.ShouldNotifyAlert || got.LatestState != "prerelease" {
			t.Fatalf("got %+v, want FAILED_QUARANTINED", got)
		}
	})

	t.Run("exact_11_asset_verified_success_emits_ok_once", func(t *testing.T) {
		in := PublicationInput{
			Tag:                 "v0.63.0",
			TargetSHA:           "abc123",
			Now:                 now,
			ExpectedAssets:      11,
			ReleaseKnown:        true,
			ReleasePresent:      true,
			IsLatest:            true,
			PresentAssets:       11,
			RunKnown:            true,
			RunID:               9004,
			RunAttempt:          1,
			RunStatus:           "completed",
			RunConclusion:       "success",
			RunCreatedAt:        now.Add(-12 * time.Minute),
			RunnerAssignedKnown: true,
			RunnerAssigned:      true,
			VerifyVerdict:       "PASS",
		}
		first := EvaluatePublicationState(in)
		if first.State != PublicationVerifiedLatest || !first.ShouldNotifyOK || first.ShouldNotifyAlert || first.LatestState != "latest" {
			t.Fatalf("first poll: got %+v, want VERIFIED_LATEST with ShouldNotifyOK", first)
		}
		in.PreviousAlertKey = first.AlertKey
		second := EvaluatePublicationState(in)
		if second.ShouldNotifyOK || second.ShouldNotifyAlert {
			t.Fatalf("duplicate poll must not re-notify OK: got %+v", second)
		}
	})

	t.Run("missing_api_facts_render_unknown", func(t *testing.T) {
		got := EvaluatePublicationState(PublicationInput{
			Tag:            "v0.63.0",
			Now:            now,
			ReleaseKnown:   true,
			ReleasePresent: true,
			RunKnown:       false,
		})
		if got.State != PublicationUnknown || got.ShouldNotifyOK || got.ShouldNotifyAlert {
			t.Fatalf("missing run facts: got %+v, want UNKNOWN", got)
		}
		got2 := EvaluatePublicationState(PublicationInput{
			Tag:          "v0.63.0",
			Now:          now,
			ReleaseKnown: false,
		})
		if got2.State != PublicationUnknown || got2.LatestState != "unknown" {
			t.Fatalf("missing release facts: got %+v, want UNKNOWN", got2)
		}
	})
}
