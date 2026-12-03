package main

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/anthony-chaudhary/fak/internal/treedoctor"
)

const (
	autoCleanupEnv             = "FAK_AUTO_CLEANUP"
	autoCleanupIntervalEnv     = "FAK_AUTO_CLEANUP_INTERVAL"
	autoCleanupBudgetEnv       = "FAK_AUTO_CLEANUP_BUDGET"
	defaultAutoCleanupInterval = 30 * time.Minute
	defaultAutoCleanupBudget   = 3 * time.Second
	autoCleanupStateRel        = ".fak/auto-cleanup/last-run.json"
)

// autoCleanupState records the last throttled automatic cleanup pass.
type autoCleanupState struct {
	LastRunAt         time.Time `json:"last_run_at"`
	DurationMs        int64     `json:"duration_ms"`
	CleanBinsRemoved  int       `json:"clean_bins_removed"`
	TreeDoctorActions int       `json:"tree_doctor_actions"`
}

// postCommitTreeDoctorFn is a test seam around treedoctor.Sweep.
var postCommitTreeDoctorFn = func(ctx context.Context, root string) ([]string, error) {
	docOpts := treedoctor.Options{
		RepoRoot:     root,
		Trunk:        "origin/main",
		WIP:          treedoctor.WIPOptions{},
		ProcessAlive: dispatchPIDAlive,
	}
	_, actions := treedoctor.Sweep(ctx, gitRunner, docOpts, true)
	return actions, nil
}

// postCommitCleanupFn is the package-level seam invoked after a successful `fak commit`.
var postCommitCleanupFn = postCommitAutoCleanup

func autoCleanupEnabled() bool {
	switch strings.ToLower(strings.TrimSpace(os.Getenv(autoCleanupEnv))) {
	case "off", "0", "false", "no":
		return false
	default:
		return true
	}
}

func autoCleanupInterval() time.Duration {
	raw := strings.TrimSpace(os.Getenv(autoCleanupIntervalEnv))
	if raw == "" {
		return defaultAutoCleanupInterval
	}
	if raw == "0" {
		return 0
	}
	d, err := time.ParseDuration(raw)
	if err != nil || d < 0 {
		return defaultAutoCleanupInterval
	}
	return d
}

func autoCleanupBudget() time.Duration {
	raw := strings.TrimSpace(os.Getenv(autoCleanupBudgetEnv))
	if raw == "" {
		return defaultAutoCleanupBudget
	}
	d, err := time.ParseDuration(raw)
	if err != nil || d <= 0 {
		return defaultAutoCleanupBudget
	}
	return d
}

func autoCleanupStatePath(root string) string {
	return filepath.Join(root, filepath.FromSlash(autoCleanupStateRel))
}

func loadAutoCleanupState(root string) (autoCleanupState, error) {
	var st autoCleanupState
	raw, err := os.ReadFile(autoCleanupStatePath(root))
	if os.IsNotExist(err) {
		return st, nil
	}
	if err != nil {
		return st, err
	}
	if err := json.Unmarshal(raw, &st); err != nil {
		return autoCleanupState{}, err
	}
	return st, nil
}

func saveAutoCleanupState(root string, st autoCleanupState) error {
	p := autoCleanupStatePath(root)
	if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
		return err
	}
	raw, err := json.MarshalIndent(st, "", "  ")
	if err != nil {
		return err
	}
	tmp := fmt.Sprintf("%s.tmp.%d", p, os.Getpid())
	if err := os.WriteFile(tmp, append(raw, '\n'), 0o644); err != nil {
		return err
	}
	return os.Rename(tmp, p)
}

// postCommitAutoCleanup runs bounded, throttled cleanup (`clean-bins` and
// `tree-doctor`) after a successful `fak commit`. It is strictly fail-open:
// errors never fail or slow down a commit beyond the configured budget.
func postCommitAutoCleanup(ctx context.Context, root string, stderr io.Writer) {
	if strings.TrimSpace(root) == "" || !autoCleanupEnabled() {
		return
	}
	if _, err := os.Stat(filepath.Join(root, ".git")); err != nil {
		return
	}
	interval := autoCleanupInterval()
	if interval <= 0 {
		return
	}
	now := time.Now().UTC()
	if prev, err := loadAutoCleanupState(root); err == nil && !prev.LastRunAt.IsZero() && now.Sub(prev.LastRunAt) < interval {
		return
	}
	// Stamp LastRunAt before running sweeps so concurrent commits do not stampede.
	_ = saveAutoCleanupState(root, autoCleanupState{LastRunAt: now})

	cctx, cancel := context.WithTimeout(ctx, autoCleanupBudget())
	defer cancel()

	start := time.Now()
	cleanRes := runCleanBins(cleanBinsOptions{
		Root:        root,
		Apply:       true,
		IncludeLive: false,
		CmdDirs:     cmdDirSet(root),
		IsIgnored:   func(name string) (bool, error) { return gitPathIgnored(root, name) },
	})

	var treeDoctorActions int
	if cctx.Err() == nil && postCommitTreeDoctorFn != nil {
		if actions, err := postCommitTreeDoctorFn(cctx, root); err == nil {
			treeDoctorActions = len(actions)
		}
	}

	_ = saveAutoCleanupState(root, autoCleanupState{
		LastRunAt:         now,
		DurationMs:        time.Since(start).Milliseconds(),
		CleanBinsRemoved:  len(cleanRes.Removed),
		TreeDoctorActions: treeDoctorActions,
	})

	if (len(cleanRes.Removed) > 0 || treeDoctorActions > 0) && stderr != nil {
		fmt.Fprintf(stderr, "auto-cleanup: clean_bins=%d, tree_doctor=%d\n", len(cleanRes.Removed), treeDoctorActions)
	}
}
