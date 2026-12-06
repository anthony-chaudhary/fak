package main

import (
	"bytes"
	"context"
	"encoding/json"
	"strings"
	"testing"
	"time"

	"github.com/anthony-chaudhary/fak/internal/actionsrunway"
)

func TestActionsRunwayCLIDeterministicJSON(t *testing.T) {
	fixedNow := func() time.Time {
		return time.Date(2026, 12, 6, 12, 0, 0, 0, time.UTC)
	}
	client := ghRunwayClient{
		repoRoot: t.TempDir(),
		execFn: func(_ context.Context, _ string, name string, args ...string) (string, int, error) {
			switch {
			case name == "git" && len(args) >= 2 && args[0] == "rev-parse":
				return "sha-head\n", 0, nil
			case name == "git" && len(args) >= 2 && args[0] == "merge-base":
				if args[2] == "sha-old" {
					return "", 0, nil
				}
				return "", 1, nil
			case name == "gh" && len(args) >= 4 && args[0] == "run" && args[1] == "list":
				if args[3] == "in_progress" {
					return `[{"databaseId":11,"name":"ci","workflowName":"ci","headSha":"sha-head","headBranch":"main","event":"push","status":"in_progress","conclusion":"","createdAt":"2026-12-06T11:55:00Z","url":"https://example.test/11"}]`, 0, nil
				}
				return `[{"databaseId":12,"name":"ci","workflowName":"ci","headSha":"sha-old","headBranch":"main","event":"push","status":"queued","conclusion":"","createdAt":"2026-12-06T11:30:00Z","url":"https://example.test/12"}]`, 0, nil
			case name == "gh" && len(args) >= 3 && args[0] == "run" && args[1] == "view":
				if args[2] == "11" {
					return `{"jobs":[{"databaseId":101,"name":"build","status":"in_progress","conclusion":"","runnerName":"ubuntu-1","startedAt":"2026-12-06T11:55:05Z"}]}`, 0, nil
				}
				return `{"jobs":[{"databaseId":102,"name":"build","status":"queued","conclusion":"","runnerName":""}]}`, 0, nil
			}
			return "", 1, nil
		},
	}

	var stdout, stderr bytes.Buffer
	code := runActionsRunway(&stdout, &stderr, []string{"--release-sha", "sha-release", "--runner-limit", "4", "--json"}, client, fixedNow)
	if code != 0 {
		t.Fatalf("code=%d stderr=%s", code, stderr.String())
	}
	var rep actionsrunway.Report
	if err := json.Unmarshal(stdout.Bytes(), &rep); err != nil {
		t.Fatalf("decode json: %v\n%s", err, stdout.String())
	}
	if rep.Schema != actionsrunway.Schema || rep.Decision != actionsrunway.DecisionHoldCapacity {
		t.Fatalf("unexpected report: %+v", rep)
	}
	if rep.ActiveJobs == nil || *rep.ActiveJobs != 1 || rep.QueuedJobs == nil || *rep.QueuedJobs != 1 {
		t.Fatalf("active=%v queued=%v", rep.ActiveJobs, rep.QueuedJobs)
	}
	if rep.OldestQueueAgeSeconds == nil || *rep.OldestQueueAgeSeconds != 1800 {
		t.Fatalf("oldest_queue_age_seconds = %v, want 1800", rep.OldestQueueAgeSeconds)
	}
	if len(rep.Candidates) != 1 || rep.Candidates[0].ID != 12 {
		t.Fatalf("candidates = %+v, want [12]", rep.Candidates)
	}
}

func TestActionsRunwayCLIRequiresReleaseSHA(t *testing.T) {
	var stdout, stderr bytes.Buffer
	code := runActionsRunway(&stdout, &stderr, []string{"--json"}, nil, time.Now)
	if code != 2 || !strings.Contains(stderr.String(), "--release-sha is required") {
		t.Fatalf("code=%d stderr=%q", code, stderr.String())
	}
}
