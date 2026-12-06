package main

import (
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"os/exec"
	"strconv"
	"strings"
	"time"

	"github.com/anthony-chaudhary/fak/internal/actionsrunway"
	"github.com/anthony-chaudhary/fak/internal/windowgate"
)

type ghCommandFunc func(ctx context.Context, dir string, name string, args ...string) (string, int, error)

type ghRunwayClient struct {
	repoRoot string
	execFn   ghCommandFunc
}

func runActions(stdout, stderr io.Writer, args []string) int {
	if len(args) == 0 || args[0] == "-h" || args[0] == "--help" || args[0] == "help" {
		actionsUsage(stdout)
		return 0
	}
	sub := args[0]
	rest := args[1:]
	switch sub {
	case "runway":
		return runActionsRunway(stdout, stderr, rest, nil, time.Now)
	default:
		fmt.Fprintf(stderr, "fak actions: unknown subcommand %q\n", sub)
		actionsUsage(stderr)
		return 2
	}
}

func actionsUsage(w io.Writer) {
	fmt.Fprint(w, `fak actions - read-only GitHub Actions release runway inspection

usage:
  fak actions runway --release-sha <sha> [--repo <owner/repo>] [--demand 1] [--runner-limit N] [--min-reclaim-age 15m] [--json]
`)
}

func runActionsRunway(stdout, stderr io.Writer, args []string, client actionsrunway.Client, nowFn func() time.Time) int {
	fs := flag.NewFlagSet("fak actions runway", flag.ContinueOnError)
	fs.SetOutput(stderr)
	releaseSHA := fs.String("release-sha", "", "target release commit SHA")
	repo := fs.String("repo", "", "GitHub repository (owner/name)")
	demand := fs.Int("demand", 1, "required concurrent runner slots")
	runnerLimit := fs.Int("runner-limit", -1, "known hosted runner concurrency limit (-1 => unknown)")
	minAge := fs.Duration("min-reclaim-age", actionsrunway.DefaultMinReclaimAge, "minimum age before superseded ancestor runs become reclaimable")
	asJSON := fs.Bool("json", false, "emit machine-readable JSON")
	if err := fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return 0
		}
		return 2
	}
	if strings.TrimSpace(*releaseSHA) == "" {
		fmt.Fprintln(stderr, "fak actions runway: --release-sha is required")
		return 2
	}
	if *demand <= 0 {
		fmt.Fprintln(stderr, "fak actions runway: --demand must be positive")
		return 2
	}
	var limitPtr *int
	if *runnerLimit >= 0 {
		v := *runnerLimit
		limitPtr = &v
	}
	if client == nil {
		client = ghRunwayClient{repoRoot: repoRoot(), execFn: defaultGHRunwayExec}
	}
	if nowFn == nil {
		nowFn = time.Now
	}

	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()
	q := actionsrunway.Query{
		Repo:          strings.TrimSpace(*repo),
		ReleaseSHA:    strings.TrimSpace(*releaseSHA),
		Demand:        *demand,
		RunnerLimit:   limitPtr,
		MinReclaimAge: *minAge,
	}
	rep, err := actionsrunway.Assess(ctx, client, q, nowFn())
	if *asJSON {
		if encErr := writeIndentedJSON(stdout, rep); encErr != nil {
			fmt.Fprintf(stderr, "fak actions runway: encode json: %v\n", encErr)
			return 1
		}
	} else {
		fmt.Fprintf(stdout, "decision=%s api=%s quota=%s demand=%d active=%s queued=%s candidates=%d\n",
			rep.Decision, rep.APIState, rep.QuotaState, rep.Demand, fmtIntPtr(rep.ActiveJobs), fmtIntPtr(rep.QueuedJobs), len(rep.Candidates))
	}
	if err != nil {
		return 1
	}
	return 0
}

func (c ghRunwayClient) Fetch(ctx context.Context, q actionsrunway.Query) (actionsrunway.Snapshot, error) {
	execFn := c.execFn
	if execFn == nil {
		execFn = defaultGHRunwayExec
	}
	snap := actionsrunway.Snapshot{
		Repo:         strings.TrimSpace(q.Repo),
		Ancestors:    map[string]bool{},
		APIAvailable: false,
	}
	if headOut, code, err := execFn(ctx, c.repoRoot, "git", "rev-parse", "HEAD"); err == nil && code == 0 {
		snap.CurrentHeadSHA = strings.TrimSpace(headOut)
	}

	for _, status := range []string{"in_progress", "queued"} {
		args := []string{"run", "list", "--status", status, "--limit", "50", "--json", "databaseId,name,workflowName,headSha,headBranch,event,status,conclusion,createdAt,url"}
		if snap.Repo != "" {
			args = append(args, "--repo", snap.Repo)
		}
		out, code, err := execFn(ctx, c.repoRoot, "gh", args...)
		if err != nil || code != 0 {
			snap.APIError = strings.TrimSpace(out)
			if err != nil {
				return snap, err
			}
			return snap, fmt.Errorf("gh run list --status %s exited %d", status, code)
		}
		var rows []struct {
			DatabaseID   int64     `json:"databaseId"`
			Name         string    `json:"name"`
			WorkflowName string    `json:"workflowName"`
			HeadSHA      string    `json:"headSha"`
			HeadBranch   string    `json:"headBranch"`
			Event        string    `json:"event"`
			Status       string    `json:"status"`
			Conclusion   string    `json:"conclusion"`
			CreatedAt    time.Time `json:"createdAt"`
			URL          string    `json:"url"`
		}
		if uErr := json.Unmarshal([]byte(out), &rows); uErr != nil {
			return snap, fmt.Errorf("decode gh run list: %w", uErr)
		}
		for _, r := range rows {
			rec := actionsrunway.RunRecord{
				ID:           r.DatabaseID,
				Name:         r.Name,
				WorkflowName: r.WorkflowName,
				HeadSHA:      r.HeadSHA,
				HeadBranch:   r.HeadBranch,
				Event:        r.Event,
				Status:       r.Status,
				Conclusion:   r.Conclusion,
				CreatedAt:    r.CreatedAt,
				URL:          r.URL,
			}
			jobArgs := []string{"run", "view", strconv.FormatInt(r.DatabaseID, 10), "--json", "jobs"}
			if snap.Repo != "" {
				jobArgs = append(jobArgs, "--repo", snap.Repo)
			}
			jOut, jCode, jErr := execFn(ctx, c.repoRoot, "gh", jobArgs...)
			if jErr == nil && jCode == 0 {
				var view struct {
					Jobs []struct {
						DatabaseID int64     `json:"databaseId"`
						Name       string    `json:"name"`
						Status     string    `json:"status"`
						Conclusion string    `json:"conclusion"`
						RunnerName string    `json:"runnerName"`
						StartedAt  time.Time `json:"startedAt"`
					} `json:"jobs"`
				}
				if json.Unmarshal([]byte(jOut), &view) == nil {
					rec.JobsKnown = true
					for _, j := range view.Jobs {
						rec.Jobs = append(rec.Jobs, actionsrunway.JobRecord{
							ID:         j.DatabaseID,
							Name:       j.Name,
							Status:     j.Status,
							Conclusion: j.Conclusion,
							RunnerName: j.RunnerName,
							StartedAt:  j.StartedAt,
						})
					}
				}
			}
			snap.Runs = append(snap.Runs, rec)
		}
	}

	if q.ReleaseSHA != "" {
		ancestryKnown := true
		for _, r := range snap.Runs {
			if r.HeadSHA == "" {
				continue
			}
			if _, seen := snap.Ancestors[r.HeadSHA]; seen {
				continue
			}
			_, code, err := execFn(ctx, c.repoRoot, "git", "merge-base", "--is-ancestor", r.HeadSHA, q.ReleaseSHA)
			if err != nil || (code != 0 && code != 1) {
				ancestryKnown = false
				break
			}
			snap.Ancestors[r.HeadSHA] = (code == 0)
		}
		snap.AncestryKnown = ancestryKnown
	}
	snap.APIAvailable = true
	return snap, nil
}

func defaultGHRunwayExec(ctx context.Context, dir, name string, args ...string) (string, int, error) {
	cmd := exec.CommandContext(ctx, name, args...)
	windowgate.ConfigureBackgroundCommand(cmd)
	if dir != "" {
		cmd.Dir = dir
	}
	out, err := cmd.CombinedOutput()
	if err == nil {
		return string(out), 0, nil
	}
	var ee *exec.ExitError
	if errors.As(err, &ee) {
		return string(out), ee.ExitCode(), nil
	}
	return string(out), -1, err
}

func fmtIntPtr(p *int) string {
	if p == nil {
		return "unknown"
	}
	return strconv.Itoa(*p)
}
