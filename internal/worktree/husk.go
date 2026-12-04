package worktree

import (
	"context"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"time"
)

type HuskPruneOptions struct {
	Apply         bool
	MaxCount      int
	TimeBudget    time.Duration
	AgeFloor      time.Duration
	Now           time.Time
	IsLive        func(path string) (bool, error)
	HasActiveWork func(path string) (bool, error)
}

type HuskItem struct {
	Path     string `json:"path"`
	Eligible bool   `json:"eligible"`
	Removed  bool   `json:"removed,omitempty"`
	Reason   string `json:"reason"`
}

type HuskPruneReport struct {
	ScannedCount  int        `json:"scanned_count"`
	EligibleCount int        `json:"eligible_count"`
	RemovedCount  int        `json:"removed_count"`
	KeptCount     int        `json:"kept_count"`
	Truncated     bool       `json:"truncated,omitempty"`
	Items         []HuskItem `json:"items,omitempty"`
	Errors        []string   `json:"errors,omitempty"`
}

func (m *Manager) PruneHuskDirs(ctx context.Context, opts HuskPruneOptions) (*HuskPruneReport, error) {
	worktreesRoot := m.worktreesDir
	if !filepath.IsAbs(worktreesRoot) {
		worktreesRoot = filepath.Join(m.repoRoot, m.worktreesDir)
	}

	report := &HuskPruneReport{}
	entries, err := os.ReadDir(worktreesRoot)
	if os.IsNotExist(err) {
		return report, nil
	}
	if err != nil {
		return nil, fmt.Errorf("worktree husk prune: read worktrees root: %w", err)
	}

	registered, err := m.registeredWorktreeSet(ctx)
	if err != nil {
		return nil, err
	}

	now := opts.Now
	if now.IsZero() {
		now = time.Now()
	}
	var deadline time.Time
	if opts.TimeBudget > 0 {
		deadline = time.Now().Add(opts.TimeBudget)
	}

	for _, entry := range entries {
		if !entry.IsDir() || strings.HasPrefix(entry.Name(), ".") {
			continue
		}
		if ctx.Err() != nil || (!deadline.IsZero() && time.Now().After(deadline)) {
			report.Truncated = true
			break
		}
		if opts.MaxCount > 0 && ((opts.Apply && report.RemovedCount >= opts.MaxCount) || (!opts.Apply && report.EligibleCount >= opts.MaxCount)) {
			report.Truncated = true
			break
		}

		dirPath := filepath.Join(worktreesRoot, entry.Name())
		report.ScannedCount++

		item := m.classifyHuskDir(dirPath, registered, now, opts)
		if item.Eligible {
			report.EligibleCount++
			if opts.Apply {
				if _, gitErr := os.Lstat(filepath.Join(dirPath, ".git")); !os.IsNotExist(gitErr) {
					item.Eligible = false
					item.Reason = "kept: git_marker_appeared"
					report.KeptCount++
				} else if rmErr := os.RemoveAll(dirPath); rmErr != nil {
					item.Reason = "failed: " + rmErr.Error()
					report.Errors = append(report.Errors, fmt.Sprintf("remove %s: %v", dirPath, rmErr))
					report.KeptCount++
				} else {
					item.Removed = true
					item.Reason = "removed: unregistered_husk"
					report.RemovedCount++
				}
			}
		} else {
			report.KeptCount++
		}
		report.Items = append(report.Items, item)
	}

	return report, nil
}

func (m *Manager) classifyHuskDir(dirPath string, registered map[string]bool, now time.Time, opts HuskPruneOptions) HuskItem {
	item := HuskItem{Path: filepath.ToSlash(dirPath)}
	if registered[canonicalHuskKey(dirPath)] {
		item.Reason = "kept: registered_worktree"
		return item
	}
	if _, err := os.Lstat(filepath.Join(dirPath, ".git")); err == nil {
		item.Reason = "kept: has_git_marker"
		return item
	} else if !os.IsNotExist(err) {
		item.Reason = "kept: git_marker_unreadable"
		return item
	}
	if hasTopLevelLockMarker(dirPath) {
		item.Reason = "kept: lock_marker_present"
		return item
	}
	if opts.AgeFloor > 0 {
		fi, err := os.Stat(dirPath)
		if err != nil {
			item.Reason = "kept: stat_error"
			return item
		}
		if now.Sub(fi.ModTime()) < opts.AgeFloor {
			item.Reason = "kept: below_age_floor"
			return item
		}
	}
	if opts.IsLive != nil {
		live, err := opts.IsLive(dirPath)
		if err != nil {
			item.Reason = "kept: liveness_probe_error"
			return item
		}
		if live {
			item.Reason = "kept: live_process_or_lock"
			return item
		}
	}
	if opts.HasActiveWork != nil {
		active, err := opts.HasActiveWork(dirPath)
		if err != nil || active {
			item.Reason = "kept: active_or_dirty_work"
			return item
		}
	}
	item.Eligible = true
	item.Reason = "eligible: unregistered_husk"
	return item
}

func (m *Manager) registeredWorktreeSet(ctx context.Context) (map[string]bool, error) {
	out, _, err := m.runner(ctx, m.repoRoot, nil, "worktree", "list", "--porcelain")
	if err != nil {
		return nil, fmt.Errorf("worktree husk prune: list registered worktrees: %w", err)
	}
	set := make(map[string]bool)
	for _, line := range strings.Split(out, "\n") {
		line = strings.TrimRight(line, "\r")
		if strings.HasPrefix(line, "worktree ") {
			p := strings.TrimSpace(strings.TrimPrefix(line, "worktree "))
			if p != "" {
				set[canonicalHuskKey(p)] = true
			}
		}
	}
	return set, nil
}

func canonicalHuskKey(p string) string {
	abs, err := filepath.Abs(p)
	if err == nil {
		p = abs
	}
	if resolved, err := filepath.EvalSymlinks(p); err == nil {
		p = resolved
	}
	clean := filepath.Clean(p)
	if runtime.GOOS == "windows" {
		return strings.ToLower(clean)
	}
	return clean
}

func hasTopLevelLockMarker(dirPath string) bool {
	entries, err := os.ReadDir(dirPath)
	if err != nil {
		return true
	}
	for _, entry := range entries {
		name := entry.Name()
		if name == "locked" || name == ".fak-worker-lease.json" || strings.HasSuffix(name, ".lock") {
			return true
		}
	}
	return false
}
