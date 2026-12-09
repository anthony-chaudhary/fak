package workerworktree

import (
	"context"
	"os"
	"path/filepath"
	"runtime"
	"sort"
	"strconv"
	"strings"
	"time"
)

const (
	opportunisticBirthReapLimit  = 2
	opportunisticBirthReapBudget = 5 * time.Second
)

// PrepareOptions configures optional checkout behavior for PrepareWithOptions and
// PrepareOwnedBoundedWithOptions.
type PrepareOptions struct {
	// Sparse enables non-cone sparse checkout using .worktreeinclude patterns
	// from the repo root (when present) after `worktree add --no-checkout`.
	Sparse bool
	// NoSparse disables automatic sparse checkout when .worktreeinclude exists.
	NoSparse bool
	// SparseCone specifies directory prefixes for cone-mode sparse checkout
	// (`git sparse-checkout init --cone` + `set`) after `worktree add --no-checkout`.
	SparseCone []string
	// Paths specifies target repo-relative files or directories used to
	// auto-derive minimal SparseCone directories when SparseCone is unset.
	Paths []string
}

func (o PrepareOptions) sparseEnabled() bool {
	return o.Sparse || len(o.SparseCone) > 0
}

func resolvePrepareOptions(root string, opts PrepareOptions) PrepareOptions {
	if opts.NoSparse {
		return opts
	}
	if len(opts.SparseCone) == 0 && !opts.Sparse && len(opts.Paths) > 0 {
		if cone, err := ResolveSparseConeClosure(root, opts.Paths); err == nil && len(cone) > 0 {
			opts.SparseCone = cone
		}
	}
	if len(opts.SparseCone) == 0 && !opts.Sparse && hasWorktreeInclude(root) {
		opts.Sparse = true
	}
	return opts
}

func hasWorktreeInclude(root string) bool {
	if root == "" {
		return false
	}
	fi, err := os.Stat(filepath.Join(root, ".worktreeinclude"))
	return err == nil && !fi.IsDir()
}

// PrepareWithOptions is Prepare with explicit PrepareOptions (e.g. --sparse / --sparse-cone).
func PrepareWithOptions(root, lane, key, baseSHA, wtRoot string, git GitRunner, opts PrepareOptions) Result {
	return prepareOwnedLockedWithOptions(nil, root, lane, key, baseSHA, wtRoot, git, defaultIsolationBackend, defaultOwnerStamp(lane), false, opts)
}

// PrepareOwnedBoundedWithOptions is PrepareOwnedBounded with explicit PrepareOptions.
func PrepareOwnedBoundedWithOptions(root, lane, key, baseSHA, wtRoot string, owner OwnerStamp, budget time.Duration, opts PrepareOptions) Result {
	if budget <= 0 {
		budget = DefaultPrepareBudget()
	}
	ctx, cancel := context.WithTimeout(context.Background(), budget)
	defer cancel()
	git := BoundedGitRunner(ctx)
	base := strings.TrimSpace(baseSHA)
	revision := "HEAD"
	if base != "" {
		revision = base + "^{commit}"
	}
	rc, out := run(git, root, []string{"rev-parse", revision})
	if rc == ReapTimeoutExitCode || ctx.Err() != nil {
		return prepareTimeoutResult(Path(lane, key, wtRoot), baseSHA, "resolving base", budget, ctx.Err())
	}
	if rc == 0 {
		base = strings.TrimSpace(out)
	}
	res := prepareOwnedLockedWithOptions(ctx, root, lane, key, base, wtRoot, git, defaultIsolationBackend, owner, true, opts)
	if ctx.Err() != nil && !res.OK && res.Code != PrepareCodeBusy && res.Code != "PREPARE_TIMEOUT" {
		out := prepareTimeoutResult(res.Path, base, "materialization/readiness", budget, ctx.Err())
		out.Reused = res.Reused
		out.Preserved = res.Reused
		return out
	}
	return res
}

// readWorktreeIncludePatterns reads non-empty, non-comment patterns from
// .worktreeinclude in wt (preferred) or root.
func readWorktreeIncludePatterns(root, wt string) []string {
	candidates := []string{
		filepath.Join(wt, ".worktreeinclude"),
		filepath.Join(root, ".worktreeinclude"),
	}
	for _, path := range candidates {
		data, err := os.ReadFile(path)
		if err != nil {
			continue
		}
		var patterns []string
		for _, raw := range strings.Split(string(data), "\n") {
			line := strings.TrimSpace(raw)
			if line == "" || strings.HasPrefix(line, "#") {
				continue
			}
			patterns = append(patterns, line)
		}
		return patterns
	}
	return nil
}

func sparseCheckoutWorkers() int {
	if raw := strings.TrimSpace(os.Getenv("FAK_WORKTREE_CHECKOUT_WORKERS")); raw != "" {
		if n, err := strconv.Atoi(raw); err == nil && n >= 1 {
			return n
		}
	}
	n := runtime.NumCPU()
	if n > 8 {
		n = 8
	}
	if n < 1 {
		n = 1
	}
	return n
}

func resolveSparseMode(opts PrepareOptions) string {
	if len(opts.SparseCone) > 0 {
		return "cone"
	}
	if opts.Sparse {
		return "no-cone"
	}
	return "full"
}

// applySparseCheckout configures sparse-checkout on wt (already created with
// --no-checkout) and checks out base. Returns true if sparse-checkout succeeded;
// on any error it disables sparse-checkout so the caller can fall back cleanly to
// a full checkout.
func applySparseCheckout(wt, root, base string, git GitRunner, opts PrepareOptions) (code, detail string) {
	var modeFlag string
	var patterns []string

	if len(opts.SparseCone) > 0 {
		for _, dir := range opts.SparseCone {
			d := strings.TrimSpace(dir)
			if d != "" {
				patterns = append(patterns, d)
			}
		}
		if len(patterns) > 0 {
			modeFlag = "--cone"
		}
	} else if opts.Sparse {
		patterns = readWorktreeIncludePatterns(root, wt)
		if len(patterns) > 0 {
			modeFlag = "--no-cone"
		}
	}

	if len(patterns) == 0 {
		return PrepareCodeSparseFailed, "sparse checkout requested but no patterns resolved (.worktreeinclude empty or no --sparse-cone); pass --no-sparse for an explicit full checkout"
	}

	if rc, out := run(git, wt, []string{"sparse-checkout", "init", modeFlag}); rc != 0 {
		_, _ = run(git, wt, []string{"sparse-checkout", "disable"})
		return sparseFailureCode(rc), "sparse-checkout init failed: " + tail(out, 300)
	}
	setArgs := append([]string{"sparse-checkout", "set"}, patterns...)
	if rc, out := run(git, wt, setArgs); rc != 0 {
		_, _ = run(git, wt, []string{"sparse-checkout", "disable"})
		return sparseFailureCode(rc), "sparse-checkout set failed: " + tail(out, 300)
	}
	if modeFlag == "--cone" {
		_, _ = run(git, root, []string{"config", "extensions.worktreeConfig", "true"})
		_, _ = run(git, wt, []string{"config", "--worktree", "index.sparse", "true"})
	}
	pinWorktreeLFCheckout(git, root, wt)
	if rc, out := run(git, wt, []string{"-c", "core.longpaths=true", "-c", "checkout.workers=" + strconv.Itoa(sparseCheckoutWorkers()), "checkout", "--force", base}); rc != 0 {
		_, _ = run(git, wt, []string{"sparse-checkout", "disable"})
		return sparseFailureCode(rc), "sparse checkout failed: " + tail(out, 300)
	}
	return "", ""
}

func pinWorktreeLFCheckout(git GitRunner, root, wt string) {
	_, _ = run(git, root, []string{"config", "extensions.worktreeConfig", "true"})
	_, _ = run(git, wt, []string{"config", "--worktree", "core.eol", "lf"})
	_, _ = run(git, wt, []string{"config", "--worktree", "core.autocrlf", "false"})
}

// sparseFailureCode maps a git exit code to a typed prepare code. A spent
// budget stays PREPARE_TIMEOUT; anything else is PREPARE_SPARSE_FAILED.
func sparseFailureCode(rc int) string {
	if rc == ReapTimeoutExitCode {
		return "PREPARE_TIMEOUT"
	}
	return PrepareCodeSparseFailed
}

func opportunisticBirthReap(ctx context.Context, root, target string, git GitRunner) int {
	return opportunisticBirthReapWithConfig(ctx, root, target, git, AdvisoryCapacitySetpoint, opportunisticBirthReapLimit, opportunisticBirthReapBudget, time.Now(), hasLiveWorkerOwner)
}

func opportunisticBirthReapWithConfig(ctx context.Context, root, target string, git GitRunner, setpoint, maxReap int, budget time.Duration, now time.Time, leaseLive LeaseLiveFn) int {
	if maxReap <= 0 || budget <= 0 || strings.TrimSpace(root) == "" {
		return 0
	}
	if ctx == nil {
		ctx = context.Background()
	}
	if ctx.Err() != nil {
		return 0
	}
	reapCtx, cancel := context.WithTimeout(ctx, budget)
	defer cancel()

	boundedGit := git
	if boundedGit == nil {
		boundedGit = BoundedGitRunner(reapCtx)
	} else {
		orig := boundedGit
		boundedGit = func(dir string, args []string) (int, string) {
			if reapCtx.Err() != nil {
				return ReapTimeoutExitCode, ""
			}
			return orig(dir, args)
		}
	}

	census := CapacityCensusFor(root, boundedGit)
	if !census.Known || len(census.Paths) <= setpoint || reapCtx.Err() != nil {
		return 0
	}

	items := ColdReapListWithOptions(root, boundedGit, now, DefaultColdAgeFloor, leaseLive, ColdReapOptions{
		Concurrency: 4,
		OwnerRoot:   root,
	})
	if reapCtx.Err() != nil {
		return 0
	}

	candidates := make([]ColdWorktree, 0, len(items))
	for _, item := range items {
		if reapCtx.Err() != nil {
			break
		}
		if target != "" && samePath(item.Path, target) {
			continue
		}
		if !item.Eligible && !item.LeaseLive && WorktreeAge(item.Path, now) >= DeadOwnerReapGrace && isEmptyIndexInitializingWorktree(item.Path, boundedGit) {
			item.Eligible = true
			item.Reason = "cold: empty-index initializing worktree"
		}
		if item.Eligible {
			candidates = append(candidates, item)
		}
	}
	if len(candidates) == 0 || reapCtx.Err() != nil {
		return 0
	}

	sort.Slice(candidates, func(i, j int) bool {
		if candidates[i].AgeSec != candidates[j].AgeSec {
			return candidates[i].AgeSec > candidates[j].AgeSec
		}
		return candidates[i].Path < candidates[j].Path
	})

	reaped := 0
	for _, cand := range candidates {
		if reaped >= maxReap || reapCtx.Err() != nil {
			break
		}
		var removed bool
		_ = withPrepareTargetLock(cand.Path, 0, func() {
			if reapCtx.Err() != nil {
				return
			}
			if res := ForceReap(root, cand.Path, boundedGit); res.Removed {
				removed = true
			}
		})
		if removed {
			reaped++
		}
	}
	return reaped
}
