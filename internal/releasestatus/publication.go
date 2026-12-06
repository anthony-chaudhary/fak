package releasestatus

import (
	"fmt"
	"strings"
	"time"
)

const (
	PublicationPublishedPending     = "PUBLISHED_PENDING"
	PublicationArtifactQueueStalled = "ARTIFACT_QUEUE_STALLED"
	PublicationFailedQuarantined    = "FAILED_QUARANTINED"
	PublicationVerifiedLatest       = "VERIFIED_LATEST"
	PublicationUnknown              = "UNKNOWN"

	DefaultArtifactQueueStalledSLO = 15 * time.Minute
	DefaultExpectedReleaseAssets   = 11
)

type PublicationInput struct {
	Tag                 string
	TargetSHA           string
	Now                 time.Time
	QueueStalledSLO     time.Duration
	ExpectedAssets      int
	ReleaseKnown        bool
	ReleasePresent      bool
	IsDraft             bool
	IsPrerelease        bool
	IsLatest            bool
	PresentAssets       int
	RunKnown            bool
	RunID               int64
	RunAttempt          int
	RunStatus           string
	RunConclusion       string
	RunCreatedAt        time.Time
	RunnerAssignedKnown bool
	RunnerAssigned      bool
	VerifyVerdict       string
	PreviousAlertKey    string
}

type PublicationState struct {
	State             string `json:"state"`
	Tag               string `json:"tag,omitempty"`
	TargetSHA         string `json:"target_sha,omitempty"`
	RunID             int64  `json:"run_id,omitempty"`
	RunAttempt        int    `json:"run_attempt,omitempty"`
	QueueAgeSeconds   int64  `json:"queue_age_seconds"`
	RunnerAssignment  string `json:"runner_assignment"`
	ExpectedAssets    int    `json:"expected_assets"`
	PresentAssets     int    `json:"present_assets"`
	VerifyVerdict     string `json:"verify_verdict"`
	LatestState       string `json:"latest_state"`
	ShouldNotifyOK    bool   `json:"should_notify_ok"`
	ShouldNotifyAlert bool   `json:"should_notify_alert"`
	AlertKey          string `json:"alert_key"`
	Reason            string `json:"reason"`
}

// EvaluatePublicationState classifies release publication, asset verification, and queue health.
func EvaluatePublicationState(in PublicationInput) PublicationState {
	slo := in.QueueStalledSLO
	if slo <= 0 {
		slo = DefaultArtifactQueueStalledSLO
	}
	expected := in.ExpectedAssets
	if expected <= 0 {
		expected = DefaultExpectedReleaseAssets
	}

	var queueAgeSec int64
	if !in.RunCreatedAt.IsZero() && !in.Now.IsZero() {
		if d := in.Now.Sub(in.RunCreatedAt); d > 0 {
			queueAgeSec = int64(d / time.Second)
		}
	}

	runnerAssign := "unknown"
	if in.RunnerAssignedKnown {
		if in.RunnerAssigned {
			runnerAssign = "assigned"
		} else {
			runnerAssign = "unassigned"
		}
	}

	latestState := "unknown"
	if in.ReleaseKnown {
		switch {
		case !in.ReleasePresent:
			latestState = "missing"
		case in.IsDraft:
			latestState = "draft"
		case in.IsPrerelease:
			latestState = "prerelease"
		case in.IsLatest:
			latestState = "latest"
		default:
			latestState = "not_latest"
		}
	}

	verify := strings.ToUpper(strings.TrimSpace(in.VerifyVerdict))
	if verify == "" {
		verify = "UNKNOWN"
	}

	status := strings.ToLower(strings.TrimSpace(in.RunStatus))
	concl := strings.ToLower(strings.TrimSpace(in.RunConclusion))

	state := PublicationUnknown
	reason := "missing release or artifact workflow evidence"

	switch {
	case !in.ReleaseKnown:
		state = PublicationUnknown
		reason = "release API evidence unavailable"
	case !in.ReleasePresent:
		state = PublicationUnknown
		reason = "GitHub release page not found for tag"
	case !in.RunKnown:
		state = PublicationUnknown
		reason = "artifact workflow run evidence unavailable"
	case concl == "failure" || concl == "cancelled" || concl == "timed_out" || verify == "FAIL" || in.IsPrerelease:
		state = PublicationFailedQuarantined
		reason = fmt.Sprintf("artifact workflow conclusion=%q verify=%s latest=%s", concl, verify, latestState)
	case status == "completed" && concl == "success":
		if verify == "PASS" && in.PresentAssets >= expected && in.IsLatest && !in.IsPrerelease && !in.IsDraft {
			state = PublicationVerifiedLatest
			reason = fmt.Sprintf("verified %d/%d assets and promoted Latest", in.PresentAssets, expected)
		} else if verify == "UNKNOWN" {
			state = PublicationUnknown
			reason = "verify-release job verdict unavailable"
		} else {
			state = PublicationFailedQuarantined
			reason = fmt.Sprintf("completed run incomplete: assets=%d/%d verify=%s latest=%s", in.PresentAssets, expected, verify, latestState)
		}
	case status == "queued" || status == "waiting" || status == "pending":
		if !in.RunnerAssignedKnown {
			state = PublicationUnknown
			reason = "artifact run runner assignment unknown"
		} else if !in.RunnerAssigned && !in.RunCreatedAt.IsZero() && !in.Now.IsZero() && in.Now.Sub(in.RunCreatedAt) > slo {
			state = PublicationArtifactQueueStalled
			reason = fmt.Sprintf("artifact run queued %ds without runner past SLO %s", queueAgeSec, slo)
		} else {
			state = PublicationPublishedPending
			reason = fmt.Sprintf("artifact run %s (%ds <= SLO %s)", status, queueAgeSec, slo)
		}
	case status == "in_progress":
		state = PublicationPublishedPending
		reason = fmt.Sprintf("artifact run in progress (%ds)", queueAgeSec)
	default:
		state = PublicationUnknown
		reason = fmt.Sprintf("unrecognized artifact workflow status %q", status)
	}

	alertKey := fmt.Sprintf("%s:%s:%d:%d", state, in.Tag, in.RunID, in.RunAttempt)
	deduped := in.PreviousAlertKey != "" && in.PreviousAlertKey == alertKey

	return PublicationState{
		State:             state,
		Tag:               in.Tag,
		TargetSHA:         in.TargetSHA,
		RunID:             in.RunID,
		RunAttempt:        in.RunAttempt,
		QueueAgeSeconds:   queueAgeSec,
		RunnerAssignment:  runnerAssign,
		ExpectedAssets:    expected,
		PresentAssets:     in.PresentAssets,
		VerifyVerdict:     verify,
		LatestState:       latestState,
		ShouldNotifyOK:    state == PublicationVerifiedLatest && !deduped,
		ShouldNotifyAlert: (state == PublicationArtifactQueueStalled || state == PublicationFailedQuarantined) && !deduped,
		AlertKey:          alertKey,
		Reason:            reason,
	}
}
