package actionsrunway

import (
	"context"
	"fmt"
	"sort"
	"strings"
	"time"
)

const (
	Schema               = "fak.actions-runway.v1"
	DecisionAdmit        = "ADMIT"
	DecisionHoldCapacity = "HOLD_CAPACITY"
	DecisionUnknown      = "UNKNOWN"
	DefaultMinReclaimAge = 15 * time.Minute
)

type Query struct {
	Repo               string
	ReleaseSHA         string
	Demand             int
	RunnerLimit        *int
	ProtectedWorkflows []string
	MinReclaimAge      time.Duration
}

type JobRecord struct {
	ID         int64     `json:"id"`
	Name       string    `json:"name"`
	Status     string    `json:"status"`
	Conclusion string    `json:"conclusion,omitempty"`
	RunnerName string    `json:"runner_name,omitempty"`
	StartedAt  time.Time `json:"started_at,omitempty"`
	CreatedAt  time.Time `json:"created_at,omitempty"`
}

type RunRecord struct {
	ID           int64       `json:"id"`
	Name         string      `json:"name"`
	WorkflowName string      `json:"workflow_name"`
	WorkflowPath string      `json:"workflow_path,omitempty"`
	HeadSHA      string      `json:"head_sha"`
	HeadBranch   string      `json:"head_branch,omitempty"`
	Event        string      `json:"event,omitempty"`
	Status       string      `json:"status"`
	Conclusion   string      `json:"conclusion,omitempty"`
	CreatedAt    time.Time   `json:"created_at,omitempty"`
	URL          string      `json:"url,omitempty"`
	Jobs         []JobRecord `json:"jobs,omitempty"`
	JobsKnown    bool        `json:"jobs_known"`
}

type Snapshot struct {
	Repo           string
	CurrentHeadSHA string
	Runs           []RunRecord
	Ancestors      map[string]bool
	AncestryKnown  bool
	RunnerLimit    *int
	APIAvailable   bool
	APIError       string
}

type Client interface {
	Fetch(ctx context.Context, q Query) (Snapshot, error)
}

type RunnerState struct {
	Assigned   int `json:"assigned"`
	Unassigned int `json:"unassigned"`
}

type TargetReleaseRun struct {
	ID         int64       `json:"id"`
	Workflow   string      `json:"workflow"`
	Status     string      `json:"status"`
	Conclusion string      `json:"conclusion,omitempty"`
	ActiveJobs int         `json:"active_jobs"`
	QueuedJobs int         `json:"queued_jobs"`
	Runners    RunnerState `json:"runners"`
	URL        string      `json:"url,omitempty"`
}

type RunAssessment struct {
	ID          int64  `json:"id"`
	Workflow    string `json:"workflow"`
	HeadSHA     string `json:"head_sha"`
	Status      string `json:"status"`
	AgeSeconds  *int64 `json:"age_seconds"`
	Protected   bool   `json:"protected"`
	Ancestor    *bool  `json:"ancestor"`
	Reclaimable bool   `json:"reclaimable"`
	Reason      string `json:"reason"`
}

type Report struct {
	Schema                string             `json:"schema"`
	GeneratedAt           time.Time          `json:"generated_at"`
	Repo                  string             `json:"repo,omitempty"`
	ReleaseSHA            string             `json:"release_sha"`
	Decision              string             `json:"decision"`
	APIState              string             `json:"api_state"`
	APIError              string             `json:"api_error,omitempty"`
	QuotaState            string             `json:"quota_state"`
	RunnerLimit           *int               `json:"runner_limit"`
	Demand                int                `json:"demand"`
	ActiveJobs            *int               `json:"active_jobs"`
	QueuedJobs            *int               `json:"queued_jobs"`
	OldestQueueAgeSeconds *int64             `json:"oldest_queue_age_seconds"`
	Runners               *RunnerState       `json:"runners"`
	TargetReleaseRuns     []TargetReleaseRun `json:"target_release_runs"`
	Candidates            []RunAssessment    `json:"candidates"`
	ActiveRuns            []RunAssessment    `json:"active_runs"`
	Reasons               []string           `json:"reasons"`
}

// Evaluate classifies read-only GitHub Actions release runway capacity deterministically.
func Evaluate(snap Snapshot, q Query, now time.Time) Report {
	if now.IsZero() {
		now = time.Unix(0, 0).UTC()
	} else {
		now = now.UTC()
	}
	demand := q.Demand
	if demand <= 0 {
		demand = 1
	}
	minAge := q.MinReclaimAge
	if minAge <= 0 {
		minAge = DefaultMinReclaimAge
	}
	limit := snap.RunnerLimit
	if q.RunnerLimit != nil {
		limit = q.RunnerLimit
	}
	repo := strings.TrimSpace(snap.Repo)
	if repo == "" {
		repo = strings.TrimSpace(q.Repo)
	}

	rep := Report{
		Schema:            Schema,
		GeneratedAt:       now,
		Repo:              repo,
		ReleaseSHA:        strings.TrimSpace(q.ReleaseSHA),
		Decision:          DecisionUnknown,
		APIState:          "available",
		APIError:          strings.TrimSpace(snap.APIError),
		QuotaState:        "unknown",
		RunnerLimit:       copyIntPtr(limit),
		Demand:            demand,
		TargetReleaseRuns: []TargetReleaseRun{},
		Candidates:        []RunAssessment{},
		ActiveRuns:        []RunAssessment{},
		Reasons:           []string{},
	}
	if limit != nil {
		rep.QuotaState = "known"
	}

	if rep.ReleaseSHA == "" {
		rep.APIState = "unavailable"
		rep.Reasons = append(rep.Reasons, "release_sha_missing")
		return rep
	}
	if !snap.APIAvailable {
		rep.APIState = "unavailable"
		rep.Reasons = append(rep.Reasons, "github_api_unavailable")
		return rep
	}

	runs := append([]RunRecord(nil), snap.Runs...)
	sort.Slice(runs, func(i, j int) bool {
		if !runs[i].CreatedAt.Equal(runs[j].CreatedAt) {
			return runs[i].CreatedAt.After(runs[j].CreatedAt)
		}
		return runs[i].ID > runs[j].ID
	})

	newestByKey := make(map[string]int64)
	for _, r := range runs {
		key := workflowRunKey(r)
		if _, exists := newestByKey[key]; !exists {
			newestByKey[key] = r.ID
		}
	}

	activeCount := 0
	queuedCount := 0
	jobsKnown := true
	runners := RunnerState{}
	var oldestQueueAge *int64
	queueAgeKnown := true
	sawQueued := false

	for _, r := range runs {
		activeLike := isActiveRunStatus(r.Status)
		if activeLike && !r.JobsKnown {
			jobsKnown = false
		}
		var runActive, runQueued int
		var runRunners RunnerState
		if r.JobsKnown {
			for _, j := range r.Jobs {
				switch normalizeStatus(j.Status) {
				case "in_progress":
					runActive++
					if strings.TrimSpace(j.RunnerName) != "" {
						runRunners.Assigned++
					} else {
						runRunners.Unassigned++
					}
				case "queued", "waiting", "pending", "requested":
					runQueued++
					sawQueued = true
					if strings.TrimSpace(j.RunnerName) != "" {
						runRunners.Assigned++
					} else {
						runRunners.Unassigned++
					}
					ts := j.CreatedAt
					if ts.IsZero() {
						ts = r.CreatedAt
					}
					if ts.IsZero() {
						queueAgeKnown = false
					} else {
						age := nonNegSeconds(now.Sub(ts))
						if oldestQueueAge == nil || age > *oldestQueueAge {
							oldestQueueAge = int64Ptr(age)
						}
					}
				}
			}
			activeCount += runActive
			queuedCount += runQueued
			runners.Assigned += runRunners.Assigned
			runners.Unassigned += runRunners.Unassigned
		} else if normalizeStatus(r.Status) == "queued" || normalizeStatus(r.Status) == "waiting" {
			sawQueued = true
			if r.CreatedAt.IsZero() {
				queueAgeKnown = false
			} else {
				age := nonNegSeconds(now.Sub(r.CreatedAt))
				if oldestQueueAge == nil || age > *oldestQueueAge {
					oldestQueueAge = int64Ptr(age)
				}
			}
		}

		if r.HeadSHA == rep.ReleaseSHA {
			rep.TargetReleaseRuns = append(rep.TargetReleaseRuns, TargetReleaseRun{
				ID:         r.ID,
				Workflow:   workflowLabel(r),
				Status:     normalizeStatus(r.Status),
				Conclusion: normalizeStatus(r.Conclusion),
				ActiveJobs: runActive,
				QueuedJobs: runQueued,
				Runners:    runRunners,
				URL:        r.URL,
			})
		}

		if !activeLike {
			continue
		}

		assess := assessRun(r, snap, q, rep.ReleaseSHA, newestByKey[workflowRunKey(r)] == r.ID, minAge, now)
		rep.ActiveRuns = append(rep.ActiveRuns, assess)
		if assess.Reclaimable {
			rep.Candidates = append(rep.Candidates, assess)
		}
	}

	if jobsKnown {
		rep.ActiveJobs = intPtr(activeCount)
		rep.QueuedJobs = intPtr(queuedCount)
		rep.Runners = &runners
	} else {
		rep.Reasons = append(rep.Reasons, "job_details_unknown")
	}

	if sawQueued {
		if queueAgeKnown {
			rep.OldestQueueAgeSeconds = oldestQueueAge
		} else {
			rep.Reasons = append(rep.Reasons, "queue_age_unknown")
		}
	} else if jobsKnown {
		rep.OldestQueueAgeSeconds = int64Ptr(0)
	}

	if !snap.AncestryKnown {
		rep.Reasons = append(rep.Reasons, "ancestry_unknown")
	}

	if !jobsKnown || (sawQueued && !queueAgeKnown) {
		rep.Decision = DecisionUnknown
		return rep
	}

	if queuedCount > 0 {
		rep.Decision = DecisionHoldCapacity
		rep.Reasons = append(rep.Reasons, fmt.Sprintf("queued_jobs=%d", queuedCount))
		return rep
	}

	if limit == nil {
		rep.Decision = DecisionUnknown
		rep.Reasons = append(rep.Reasons, "runner_quota_unknown")
		return rep
	}

	if activeCount+demand > *limit {
		rep.Decision = DecisionHoldCapacity
		rep.Reasons = append(rep.Reasons, fmt.Sprintf("capacity_saturated:active=%d,demand=%d,limit=%d", activeCount, demand, *limit))
		return rep
	}

	rep.Decision = DecisionAdmit
	rep.Reasons = append(rep.Reasons, fmt.Sprintf("capacity_available:active=%d,demand=%d,limit=%d", activeCount, demand, *limit))
	return rep
}

func Assess(ctx context.Context, client Client, q Query, now time.Time) (Report, error) {
	if client == nil {
		return Evaluate(Snapshot{Repo: q.Repo, APIAvailable: false, APIError: "missing GitHub Actions client"}, q, now), nil
	}
	snap, err := client.Fetch(ctx, q)
	if err != nil {
		if snap.APIError == "" {
			snap.APIError = err.Error()
		}
		snap.APIAvailable = false
		return Evaluate(snap, q, now), err
	}
	return Evaluate(snap, q, now), nil
}

func assessRun(r RunRecord, snap Snapshot, q Query, releaseSHA string, isNewest bool, minAge time.Duration, now time.Time) RunAssessment {
	wf := workflowLabel(r)
	protected := isProtectedWorkflow(r, q.ProtectedWorkflows)
	var agePtr *int64
	if !r.CreatedAt.IsZero() {
		agePtr = int64Ptr(nonNegSeconds(now.Sub(r.CreatedAt)))
	}
	var ancPtr *bool
	if snap.AncestryKnown {
		v := snap.Ancestors[r.HeadSHA]
		ancPtr = &v
	}

	out := RunAssessment{
		ID:         r.ID,
		Workflow:   wf,
		HeadSHA:    r.HeadSHA,
		Status:     normalizeStatus(r.Status),
		AgeSeconds: agePtr,
		Protected:  protected,
		Ancestor:   ancPtr,
	}

	switch {
	case protected:
		out.Reason = "protected_workflow"
	case r.HeadSHA == "":
		out.Reason = "missing_head_sha"
	case r.HeadSHA == releaseSHA:
		out.Reason = "target_release_sha"
	case snap.CurrentHeadSHA != "" && r.HeadSHA == snap.CurrentHeadSHA:
		out.Reason = "current_head"
	case !snap.AncestryKnown:
		out.Reason = "ancestry_unknown"
	case !snap.Ancestors[r.HeadSHA]:
		out.Reason = "non_ancestor"
	case isNewest:
		out.Reason = "newest_run"
	case r.CreatedAt.IsZero():
		out.Reason = "missing_created_at"
	case now.Sub(r.CreatedAt) < minAge:
		out.Reason = "within_min_reclaim_age"
	default:
		out.Reclaimable = true
		out.Reason = "superseded_old_ancestor"
	}
	return out
}

func isProtectedWorkflow(r RunRecord, extra []string) bool {
	combined := strings.ToLower(strings.TrimSpace(r.WorkflowName + " " + r.WorkflowPath + " " + r.Name))
	for _, token := range []string{"release", "security", "deploy", "publish", "tag"} {
		if strings.Contains(combined, token) {
			return true
		}
	}
	for _, pat := range extra {
		p := strings.ToLower(strings.TrimSpace(pat))
		if p != "" && strings.Contains(combined, p) {
			return true
		}
	}
	return false
}

func workflowRunKey(r RunRecord) string {
	wf := strings.ToLower(strings.TrimSpace(r.WorkflowPath))
	if wf == "" {
		wf = strings.ToLower(strings.TrimSpace(r.WorkflowName))
	}
	return wf + "\x00" + strings.TrimSpace(r.HeadBranch)
}

func workflowLabel(r RunRecord) string {
	if s := strings.TrimSpace(r.WorkflowName); s != "" {
		return s
	}
	if s := strings.TrimSpace(r.WorkflowPath); s != "" {
		return s
	}
	return strings.TrimSpace(r.Name)
}

func isActiveRunStatus(s string) bool {
	switch normalizeStatus(s) {
	case "queued", "in_progress", "waiting", "pending", "requested":
		return true
	default:
		return false
	}
}

func normalizeStatus(s string) string {
	return strings.ToLower(strings.TrimSpace(s))
}

func nonNegSeconds(d time.Duration) int64 {
	if d <= 0 {
		return 0
	}
	return int64(d / time.Second)
}

func intPtr(v int) *int { return &v }

func copyIntPtr(p *int) *int {
	if p == nil {
		return nil
	}
	v := *p
	return &v
}

func int64Ptr(v int64) *int64 { return &v }
