// Package workerworktree is the native Go port of tools/worker_worktree.py: the
// per-worker git worktree isolation primitive that the live dispatch spawn wires
// in for #3168.
//
// THE PROBLEM (#1334 / #1333)
// Every dispatch worker launches with cwd = repo root, so N concurrent workers
// share ONE working tree, ONE index, and ONE Go build cache on the trunk: a
// worker mid-edit leaves a half-built package that reds another's `go build`, two
// `git commit -- <paths>` race on the shared index, and a stalled worker's WIP
// entangles the next worker's diff. That is the dominant throughput killer past
// ~4 concurrent workers.
//
// THE RECONCILIATION with the trunk-only commit rule (OFF_TRUNK):
//  1. Each worker EDITS in its own throwaway worktree at a DETACHED HEAD pinned to
//     the current trunk SHA (`git worktree add --detach <dir> <sha>`). A detached
//     worktree is not on `main` (git does not refuse it) and not on a feature
//     branch (it can never trip OFF_TRUNK); build directories are private by
//     default, with an explicit shared Go cache option and always-private temp.
//  2. The change LANDS on the trunk through a serialized commit-to-trunk step
//     (Land): the worktree's diff-since-base is applied to the trunk worktree and
//     committed there as a normal stamped, signed-off commit ON `main`. Nothing
//     commits off-trunk; the lane lease the dispatcher already holds serializes
//     the apply so two workers never touch the same leaf tree at once.
//
// SAFETY STANCE: everything here is FAIL-OPEN and idempotent — a git error is
// reported in the returned Result, never surfaced as a wedge, so wiring the
// isolation in can only ADD isolation, never break a spawn or a sweep. The path
// and environment planners (DirName/Path/WorktreeEnv/IsWorkerWorktree) are tested
// without git; Prepare/Land/Reap take an injectable GitRunner so the whole
// acquire→edit→land→reap path is exercised against a fake. See
// tools/worker_worktree.py for the reference implementation this mirrors 1:1.
package workerworktree

import (
	"bytes"
	"context"
	"crypto/sha1"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"math/rand"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
	"time"

	"github.com/anthony-chaudhary/fak/internal/computebuild/goenv"
	"github.com/anthony-chaudhary/fak/internal/gitbroker"
	"github.com/anthony-chaudhary/fak/internal/processalive"
	"github.com/anthony-chaudhary/fak/internal/strmatch"
	"github.com/anthony-chaudhary/fak/internal/windowgate"
	"github.com/anthony-chaudhary/fak/internal/worktreeprune"
)

const (
	// PrepareBudgetEnv overrides the default 2m prepare wall-clock budget.
	PrepareBudgetEnv = "FAK_WORKER_PREPARE_BUDGET"
	// DefaultPrepareBudgetDuration is the default prepare wall-clock budget.
	DefaultPrepareBudgetDuration = 2 * time.Minute
	// WorktreeRootEnv overrides where per-worker worktrees are created.
	WorktreeRootEnv = "FLEET_WORKER_WORKTREE_ROOT"
	// WorktreeMarker is the dir-name segment that identifies OUR worktrees, so an
	// auditor (and Reap's guardrail) recognizes them without any worker's
	// self-report. Matches tools/worker_worktree.py and worktree_doctor.py.
	WorktreeMarker = "fak-worker-wt"
	// WorktreeDirEnv is the child-side env naming the worktree the worker runs in
	// (distinct from the FLEET_WORKER_WORKTREE enable switch the cmd/fak gate reads,
	// so the switch is never overloaded as a path). The Python module reuses
	// FLEET_WORKER_WORKTREE as the path marker; the Go wiring keeps them separate.
	WorktreeDirEnv = "FLEET_WORKER_WORKTREE_DIR"
	// SharedGoCacheEnv opts workers into an operator-owned absolute Go build cache.
	// Empty or invalid values retain the default worktree-local cache.
	SharedGoCacheEnv = "FAK_SHARED_GOCACHE"
	// LandReadbackEnv makes Land re-read trunk HEAD after a path-scoped commit and
	// confirm it actually carries the worker's intended paths — turning the silent
	// shared-index-race false-success (#3547) into an honest LAND_READBACK_MISMATCH
	// refusal. DEFAULT ON since #3619 (the concurrent-land soak proved the layer-2
	// isolated path race-free; this layer-1 honest refusal rides on by default too);
	// set it to 0/false/off to force the pre-#3619 byte-for-byte baseline as an escape.
	LandReadbackEnv = "FAK_LAND_READBACK_VERIFY"
	// IsolatedLandEnv makes Land stage+commit through a THROWAWAY index (GIT_INDEX_FILE)
	// and move the branch with a compare-and-swap ref update, so a worker's change is
	// never in the SHARED index for a concurrent commit to sweep — the race-free layer-2
	// fix for #3547 (layer 1 is LandReadbackEnv's honest refusal). DEFAULT ON since #3619
	// (TestConcurrentLandSoakIsolatedIsRaceFree witnesses it clean under -race while the
	// baseline soak reproduces the sweep); on ANY hiccup (detached HEAD, apply conflict,
	// lost CAS, unresolved identity, git error) it FALLS BACK to the baseline shared path,
	// so it can only ever REDUCE race exposure, never do worse. Set 0/false/off to force
	// the shared-index baseline as an escape.
	IsolatedLandEnv = "FAK_LAND_ISOLATED_INDEX"
	// IsolatedLandRetryEnv bounds how many compare-and-swap attempts landIsolated
	// makes before giving up and falling back to the baseline shared path (#3570).
	// A lost CAS (a peer landed in the gap) re-resolves HEAD, re-seeds the throwaway
	// index from the new base, re-applies the captured diff and re-attempts the CAS
	// instead of dropping straight into the racy shared-index fallback — the fallback
	// #3547 exists to avoid, which under contention would fire on nearly every land.
	// Unset/invalid/<1 → defaultIsolatedLandRetry attempts.
	IsolatedLandRetryEnv = "FAK_LAND_ISOLATED_RETRY"
	// defaultIsolatedLandRetry is the total CAS attempts (first try + retries) when
	// IsolatedLandRetryEnv is unset. Small: each retry means a peer is actively
	// landing, and the baseline fallback below still exists as the final resort.
	defaultIsolatedLandRetry = 5
	// LandReadbackMismatchToken is the structured refusal token landReadbackVerify
	// stamps on Result.Reason when a path-scoped commit does not carry the worker's
	// intended paths (the #3547 shared-index sweep). Exported so the dispatch land
	// seam routes exactly this transient race class into a bounded re-land (#3613)
	// instead of matching free text.
	LandReadbackMismatchToken = "LAND_READBACK_MISMATCH"
	// ReapTimeoutExitCode is returned by BoundedGitRunner when the shared reap
	// deadline expires. It is intentionally distinct from ordinary git failures so
	// the CLI can emit a stable refusal instead of free-text diagnosis.
	ReapTimeoutExitCode = 124

	ReapCodeDirtyWorktreeRefused   = "DIRTY_WORKTREE_REFUSED"
	ReapCodeProofRefused           = "REAP_PROOF_REFUSED"
	ReapCodeVerifiedWorktreeReaped = "VERIFIED_WORKTREE_REAPED"
	ReapCodeTimeout                = "REAP_TIMEOUT"
	ReapCodeRemoved                = "WORKTREE_REAPED"
	ReapCodeReleased               = "WORKTREE_RELEASED"
	// ReapCodeContentProven is the read-only preview result: the source's tracked and
	// nonignored content is proven. It is not writer, lease or publication clearance.
	ReapCodeContentProven = "REAP_CONTENT_PROVEN"
	// ReapCodeUnanchoredTip refuses a source whose detached HEAD is reachable from no
	// durable owner ref. Its unique commits would be orphaned by release (clean or dirty).
	ReapCodeUnanchoredTip = "REAP_UNANCHORED_TIP"
	// ReapCodeInterruptedResidueReaped is the closed receipt for the exact-path
	// interrupted-reap recovery: a managed worker whose .git marker and Git
	// registration are gone but whose owner and pool sidecars remain, with a dead
	// owner and a released lease. The residue is archived-or-removed and its exact
	// sidecars cleared; every other state is refused and preserved.
	ReapCodeInterruptedResidueReaped = "INTERRUPTED_RESIDUE_REAPED"

	PrepareCodeOrphanTargetRefused = "ORPHAN_TARGET_REFUSED"
	RecoveryActionOrphanTarget     = "adjudicate ownership/liveness of orphan target before managed reap and retry"
	keyHashLen                     = 12
)

// GitRunner runs one `git` subcommand under root and returns (rc, stdout). It
// never raises: an exec failure is reported as a non-zero rc so every caller
// fails open. Injectable so the whole path is testable against a fake.
type GitRunner func(root string, args []string) (int, string)

// IsolationBackend materializes and releases a worker's private writable tree.
// Materialize must preserve git linkage so `git diff <baseSHA>` run in the
// returned path observes the worker's complete patch; Release must remove only
// that materialization. The seam exists so follow-on backends can attack the
// roughly 450 MB per-worker cost of detached git worktrees tracked by #3165.
type IsolationBackend interface {
	Materialize(root, lane, key, baseSHA, wtRoot string, git GitRunner) Result
	Release(root, wtPath string, git GitRunner) Result
}

// ownedIsolationBackend lets a backend persist the exact owner as part of an
// atomic lease reservation before it touches a pooled path. Backends that do not
// implement it retain the original Materialize contract and are stamped afterward.
type ownedIsolationBackend interface {
	MaterializeOwned(root, lane, key, baseSHA, wtRoot string, git GitRunner, owner OwnerStamp) Result
}

type gitWorktree struct{}

var defaultIsolationBackend IsolationBackend = nativeIsolationBackend()

// IsolationBackends returns all registered implementations for conformance tests.
func IsolationBackends() []IsolationBackend {
	backends := []IsolationBackend{gitWorktree{}}
	if _, ok := nativeIsolationBackend().(blockClone); ok {
		backends = append(backends, newBlockCloneBackend())
	}
	return backends
}

// Result is the fail-open outcome of a git-touching op. OK is the one bit callers
// branch on; the rest carries evidence for the record/log.
type Result struct {
	OK        bool   `json:"ok"`
	Code      string `json:"code,omitempty"`
	Backend   string `json:"backend,omitempty"`
	Path      string `json:"path,omitempty"`
	BaseSHA   string `json:"base_sha,omitempty"`
	Reused    bool   `json:"reused,omitempty"`
	Applied   bool   `json:"applied,omitempty"`
	Committed bool   `json:"committed,omitempty"`
	// CommitSHA is the exact commit accepted by the isolated-index CAS. A
	// committed result without this value is not enough to attribute work to a
	// particular queued attempt under concurrent same-issue landings.
	CommitSHA      string `json:"commit_sha,omitempty"`
	Removed        bool   `json:"removed,omitempty"`
	Preserved      bool   `json:"preserved,omitempty"`
	Reason         string `json:"reason,omitempty"`
	Detail         string `json:"detail,omitempty"`
	RecoveryAction string `json:"recovery_action,omitempty"`
	// SupersededBy is populated only after the named commit is proven to be on
	// current trunk ancestry and byte-equivalent to the managed worktree.
	SupersededBy string `json:"superseded_by,omitempty"`
	// DroppedOutOfLane is the number of changed worktree paths outside the
	// caller-declared lease tree. Path-scoped land commits omit those paths;
	// surfacing the count makes that otherwise-silent loss observable (#4599).
	DroppedOutOfLane int                      `json:"dropped_out_of_lane,omitempty"`
	Disambiguation   *DisambiguationWitnesses `json:"disambiguation,omitempty"`
	RecoveryRef      string                   `json:"recovery_ref,omitempty"`
	RemoteRecovery   *RemoteReadback          `json:"remote_recovery,omitempty"`
	// SharedSync is the post-CAS refresh of the shared root checkout for the
	// landed paths; a non-synced status comes with LandResultLandedSyncIncomplete.
	SharedSync *SharedSyncReceipt `json:"shared_sync,omitempty"`
	Cost       *LandCostReceipt   `json:"cost,omitempty"`
	// SymptomVerdict is the closed fix(*) symptom-witness token: SYMPTOM_CONFIRMED,
	// a SYMPTOM_ABSTAIN_* advisory (the land proceeds), or the refusal subtype
	// under Code SYMPTOM_UNWITNESSED. Empty when no symptom witness ran.
	SymptomVerdict string   `json:"symptom_verdict,omitempty"`
	SparseMode     string   `json:"sparse_mode,omitempty"`
	SparseCone     []string `json:"sparse_cone,omitempty"`
	SymptomAdvisory  string                 `json:"symptom_advisory,omitempty"`
	SymptomWitness   string                 `json:"symptom_witness,omitempty"`
	WitnessSnapshots []WitnessSnapshotEvent `json:"witness_snapshots,omitempty"`
	// pooled is internal lifecycle evidence: unlike generic same-key reuse, this
	// Prepare exclusively reserved an idle member and may safely destroy it if the
	// post-materialization owner/state write fails.
	pooled bool
}

// VerifyHook is a build/adjudication witness run IN the isolated worktree before
// anything is applied to the trunk. It receives the worktree path and returns
// (ok, detail); a non-ok result refuses the land. Nil skips the witness (the
// caller's downstream `dos commit-audit` is then the only arm) — the dispatcher
// passes nil initially, exactly as the Python CLI's default `--verify off`.
type VerifyHook func(wtPath string) (ok bool, detail string)

func neutralCaptureArgs(args ...string) []string {
	nullDev := "/dev/null"
	if runtime.GOOS == "windows" {
		nullDev = "NUL"
	}
	out := make([]string, 0, 10+len(args))
	out = append(out,
		"-c", "core.fsmonitor=false",
		"-c", "core.hooksPath="+nullDev,
		"-c", "diff.external=",
		"-c", "core.pager=cat",
		"-c", "color.ui=false",
	)
	return append(out, args...)
}

func isScrubbedGitEnvKey(key string) bool {
	upper := strings.ToUpper(key)
	switch upper {
	case "GIT_DIR",
		"GIT_WORK_TREE",
		"GIT_INDEX_FILE",
		"GIT_COMMON_DIR",
		"GIT_OBJECT_DIRECTORY",
		"GIT_ALTERNATE_OBJECT_DIRECTORIES",
		"GIT_PREFIX",
		"GIT_CONFIG_PARAMETERS",
		"GIT_CONFIG_COUNT",
		"GIT_EXTERNAL_DIFF",
		"GIT_PAGER":
		return true
	}
	return strings.HasPrefix(upper, "GIT_CONFIG_KEY_") || strings.HasPrefix(upper, "GIT_CONFIG_VALUE_")
}

func scrubbedGitEnv(environ []string, overlay map[string]string) []string {
	overlayKeys := make(map[string]struct{}, len(overlay))
	for k := range overlay {
		overlayKeys[strings.ToUpper(k)] = struct{}{}
	}
	out := make([]string, 0, len(environ)+len(overlay))
	for _, kv := range environ {
		k, _, ok := strings.Cut(kv, "=")
		if !ok {
			continue
		}
		if isScrubbedGitEnvKey(k) {
			continue
		}
		if _, overridden := overlayKeys[strings.ToUpper(k)]; overridden {
			continue
		}
		out = append(out, kv)
	}
	for k, v := range overlay {
		out = append(out, k+"="+v)
	}
	return out
}

// defaultGit shells `git` under root with the no-window flag on Windows, mirroring
// tools/worker_worktree.py._git. Never raises: an exec failure is rc 127.
func defaultGit(root string, args []string) (int, string) {
	cmd := exec.Command("git", args...)
	cmd.Dir = root
	cmd.Env = scrubbedGitEnv(os.Environ(), nil)
	windowgate.ConfigureBackgroundCommand(cmd)
	var stdout, stderr bytes.Buffer
	cmd.Stdout, cmd.Stderr = &stdout, &stderr
	err := cmd.Run()
	if err != nil {
		out := stdout.String() + stderr.String()
		if ee, ok := err.(*exec.ExitError); ok {
			return ee.ExitCode(), out
		}
		return 127, out
	}
	// Successful git commands may still emit advisory warnings on stderr (for
	// example core.autocrlf conversion notices). Machine-readable callers consume
	// stdout as names, SHAs, or patches, so mixing those warnings into success data
	// can corrupt a patch and invent paths. Preserve stderr only on failure.
	return 0, stdout.String()
}

// BoundedGitRunner binds every git subprocess to one caller-owned deadline. The
// shared context makes the whole checked reap bounded rather than granting each
// probe a fresh timeout. WaitDelay also closes inherited pipes after cancellation,
// so a stuck helper grandchild cannot keep CombinedOutput waiting indefinitely.
func BoundedGitRunner(ctx context.Context) GitRunner {
	return func(root string, args []string) (int, string) {
		if err := ctx.Err(); err != nil {
			return ReapTimeoutExitCode, err.Error()
		}
		cmd := exec.CommandContext(ctx, "git", args...)
		cmd.Dir = root
		cmd.Env = scrubbedGitEnv(os.Environ(), nil)
		cmd.WaitDelay = 100 * time.Millisecond
		windowgate.ConfigureBackgroundCommand(cmd)
		var stdout, stderr bytes.Buffer
		cmd.Stdout, cmd.Stderr = &stdout, &stderr
		err := cmd.Run()
		if ctx.Err() != nil {
			return ReapTimeoutExitCode, ctx.Err().Error()
		}
		if err != nil {
			out := stdout.String() + stderr.String()
			if ee, ok := err.(*exec.ExitError); ok {
				return ee.ExitCode(), out
			}
			return 127, out
		}
		return 0, stdout.String()
	}
}

func run(git GitRunner, root string, args []string) (int, string) {
	if git == nil {
		git = defaultGit
	}
	return git(root, args)
}

// GitEnvRunner is a GitRunner that also overlays environment variables. Only the
// opt-in isolated-index land path needs it — to set GIT_INDEX_FILE so staging lands
// in a throwaway index instead of the shared one. Kept as a separate type so every
// existing caller and the entire default land path stay byte-for-byte untouched.
type GitEnvRunner func(root string, env map[string]string, args []string) (int, string)

// defaultGitEnv is defaultGit plus KEY=VALUE overlays on the inherited environment.
func defaultGitEnv(root string, env map[string]string, args []string) (int, string) {
	cmd := exec.Command("git", args...)
	cmd.Dir = root
	cmd.Env = scrubbedGitEnv(os.Environ(), env)
	windowgate.ConfigureBackgroundCommand(cmd)
	var stdout, stderr bytes.Buffer
	cmd.Stdout, cmd.Stderr = &stdout, &stderr
	err := cmd.Run()
	if err != nil {
		out := stdout.String() + stderr.String()
		if ee, ok := err.(*exec.ExitError); ok {
			return ee.ExitCode(), out
		}
		return 127, out
	}
	return 0, stdout.String()
}

func runEnv(genv GitEnvRunner, root string, env map[string]string, args []string) (int, string) {
	if genv == nil {
		genv = defaultGitEnv
	}
	return genv(root, env, args)
}

// isolatedGitEnv is the env-aware runner Land's opt-in layer-2 path uses. A package
// seam (not a Land parameter) so the exported Land signature and all its dispatch
// callers stay unchanged; tests swap it to drive the isolated path against a fake.
var isolatedGitEnv GitEnvRunner = defaultGitEnv

// --------------------------------------------------------------------------- //
// PURE planners — path / name / env composition. Unit-tested without git.
// --------------------------------------------------------------------------- //

// safeKey hashes an arbitrary worker key (issue number, wave id, pid) to a flat
// path-safe token, so a hostile/odd key ("/", "\\", "..") can never escape the
// worktree root or collide a sibling.
func safeKey(key string) string {
	if key == "" {
		key = "worker"
	}
	sum := sha1.Sum([]byte(key))
	return hex.EncodeToString(sum[:])[:keyHashLen]
}

// DirName is the flat directory name for one worker's worktree:
// <marker>-<lane>-<hashed-key>. lane is sanitized to [A-Za-z0-9_.-]; the key is
// hashed, so the result is always one safe path segment.
func DirName(lane, key string) string {
	if lane == "" {
		lane = "lane"
	}
	var b strings.Builder
	for _, c := range lane {
		if (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_' || c == '.' || c == '-' {
			b.WriteRune(c)
		} else {
			b.WriteRune('-')
		}
	}
	safeLane := b.String()
	if safeLane == "" {
		safeLane = "lane"
	}
	return WorktreeMarker + "-" + safeLane + "-" + safeKey(key)
}

// DefaultRoot is the parent dir under which per-worker worktrees are created.
func DefaultRoot() string {
	return defaultRootForOS(runtime.GOOS, os.Getenv, os.TempDir)
}

func defaultRootForOS(goos string, getenv func(string) string, tempDir func() string) string {
	if override := strings.TrimSpace(getenv(WorktreeRootEnv)); override != "" {
		return override
	}
	if override := strings.TrimSpace(getenv("FAK_WORKER_WORKTREE_ROOT")); override != "" {
		return override
	}
	if goos != "windows" {
		if xdg := strings.TrimSpace(getenv("XDG_CACHE_HOME")); xdg != "" {
			return filepath.Join(xdg, "fak-wt")
		}
		if home := strings.TrimSpace(getenv("HOME")); home != "" {
			return filepath.Join(home, ".cache", "fak-wt")
		}
		return filepath.Join(tempDir(), "Fleet", "worker-worktrees")
	}
	base := ""
	if v := getenv("LOCALAPPDATA"); v != "" {
		base = v
	}
	if base == "" {
		base = tempDir()
	}
	return filepath.Join(base, "Fleet", "worker-worktrees")
}

// Path is the absolute path one worker's isolated worktree will live at. An empty
// root uses DefaultRoot().
func Path(lane, key, root string) string {
	if root == "" {
		root = DefaultRoot()
	}
	return filepath.Join(root, DirName(lane, key))
}

// WorktreeEnv layers the managed worker's build environment over base without
// mutating it. The cache is worktree-local unless SharedGoCacheEnv selects an
// absolute path. Temporary files and workspace identity always remain private.
func WorktreeEnv(base map[string]string, wtDir string) map[string]string {
	env := make(map[string]string, len(base)+4)
	for k, v := range base {
		env[k] = v
	}
	env["DISPATCH_WORKSPACE"] = wtDir
	env[WorktreeDirEnv] = wtDir
	env["GOCACHE"] = filepath.Join(wtDir, ".gocache")
	// A caller's explicit key wins even when empty or invalid: it can disable an
	// ambient opt-in without inheriting a different shared directory by accident.
	sharedCache, explicit := base[SharedGoCacheEnv]
	if !explicit {
		sharedCache = os.Getenv(SharedGoCacheEnv)
	}
	sharedCache = strings.TrimSpace(sharedCache)
	if filepath.IsAbs(sharedCache) && !strings.ContainsRune(sharedCache, '\x00') {
		env["GOCACHE"] = sharedCache
	}
	env["GOTMPDIR"] = filepath.Join(wtDir, ".gotmp")
	// Each worker worktree is a fresh directory, so without -trimpath its
	// compiles land under action IDs no other worktree can reuse.
	lookup := func(key string) (string, bool) {
		if v, ok := base[key]; ok {
			return v, true
		}
		return os.LookupEnv(key)
	}
	inherited, _ := lookup("GOFLAGS")
	if flags := goenv.GoFlags(inherited, lookup); flags != inherited {
		env["GOFLAGS"] = flags
	}
	return env
}

// EnsureBuildDirs recreates the Go build directories selected for a managed
// worktree and returns the matching child environment. An opted-in external
// cache remains operator-owned. Reapers or disk maintenance may remove a
// selected directory while the source worktree remains valid, so callers must
// run this immediately before invoking Go rather than relying on prepare-time
// state. The worktree itself must already exist: refusing to recreate it keeps
// a reaped checkout from being resurrected as an empty directory.
func EnsureBuildDirs(wtDir string) (map[string]string, error) {
	info, err := os.Stat(wtDir)
	if err != nil {
		return nil, fmt.Errorf("stat managed worktree %q: %w", wtDir, err)
	}
	if !info.IsDir() {
		return nil, fmt.Errorf("managed worktree %q is not a directory", wtDir)
	}

	env := WorktreeEnv(nil, wtDir)
	for _, name := range []string{"GOCACHE", "GOTMPDIR"} {
		path := env[name]
		if err := os.MkdirAll(path, 0o755); err != nil {
			return nil, fmt.Errorf("create %s directory %q: %w", name, path, err)
		}
	}
	return env, nil
}

// parseWorktreePaths extracts the worktree paths from `git worktree list
// --porcelain` output — the pure half of the tracked-check and enumeration.
func parseWorktreePaths(porcelain string) []string {
	var out []string
	for _, line := range strings.Split(porcelain, "\n") {
		if strings.HasPrefix(line, "worktree ") {
			out = append(out, strings.TrimSpace(line[len("worktree "):]))
		}
	}
	return out
}

// IsWorkerWorktree is true when path is one of OUR per-worker worktrees (its
// basename carries the marker), so Reap only ever removes our worktrees and an
// auditor can enumerate the live wave without trusting a self-report.
func IsWorkerWorktree(path string) bool {
	name := filepath.Base(filepath.Clean(path))
	return name == WorktreeMarker || strings.HasPrefix(name, WorktreeMarker+"-")
}

func samePath(a, b string) bool {
	return strings.EqualFold(canonicalComparisonPath(a), canonicalComparisonPath(b))
}

func canonicalComparisonPath(path string) string {
	clean := filepath.Clean(path)
	if resolved, err := filepath.EvalSymlinks(clean); err == nil {
		return filepath.Clean(resolved)
	}
	return clean
}

// --------------------------------------------------------------------------- //
// Git-touching create / reap / land — fail-open, injectable git runner.
// --------------------------------------------------------------------------- //

// TrunkHeadSHA is the current trunk HEAD sha to pin a detached worktree to, or ""
// on any git error (caller fails open: no worktree, worker runs in the shared
// trunk exactly as before).
func TrunkHeadSHA(root string, git GitRunner) string {
	rc, out := run(git, root, []string{"rev-parse", "HEAD"})
	sha := strings.TrimSpace(out)
	if rc == 0 && sha != "" {
		return sha
	}
	return ""
}

// Prepare creates ONE worker's isolated, DETACHED worktree at baseSHA (or trunk
// HEAD when baseSHA is empty). On OK the worker should run with cwd = Result.Path
// and the env from WorktreeEnv; on failure the dispatcher FAILS OPEN — runs the
// worker in the shared trunk exactly as before, so a worktree-layer fault never
// wedges a spawn. Detached on purpose: pinned to a SHA, never a branch, so git
// does not refuse it and it can never trip OFF_TRUNK. Idempotent: a target path
// already tracked as this worktree is reported Reused rather than re-added.
//
// With the warm pool on (PoolCapEnv, a small default; 0 disables) a miss on that same-key reuse
// falls to a POOL lease first: an idle worktree of this lane, re-pointed at base, also
// reported Reused — so a NEW worker can inherit a materialized tree, which the same-key
// check alone never allowed (#3572). Result.Path is authoritative; a leased member does
// NOT sit at Path(lane, key, wtRoot).
func Prepare(root, lane, key, baseSHA, wtRoot string, git GitRunner) Result {
	return PrepareOwnedWithBackend(root, lane, key, baseSHA, wtRoot, git, defaultIsolationBackend, defaultOwnerStamp(lane))
}

// PrepareOwned is Prepare with an explicit owner stamp. Dispatch/CLI seams that know
// the exact lease identity use this form; older callers retain Prepare's conservative
// coarse-lane stamp.
func PrepareOwned(root, lane, key, baseSHA, wtRoot string, git GitRunner, owner OwnerStamp) Result {
	return PrepareOwnedWithBackend(root, lane, key, baseSHA, wtRoot, git, defaultIsolationBackend, owner)
}

// DefaultPrepareBudget returns the configured prepare budget from
// FAK_WORKER_PREPARE_BUDGET when valid and positive, else DefaultPrepareBudgetDuration.
func DefaultPrepareBudget() time.Duration {
	if raw := strings.TrimSpace(os.Getenv(PrepareBudgetEnv)); raw != "" {
		if d, err := time.ParseDuration(raw); err == nil && d > 0 {
			return d
		}
	}
	return DefaultPrepareBudgetDuration
}

// PrepareOwnedBounded is the launch-facing prepare path. One total budget bounds
// materialization and readiness checks, and metadata is withheld until the detached
// checkout is proven complete and clean.
func PrepareOwnedBounded(root, lane, key, baseSHA, wtRoot string, owner OwnerStamp, budget time.Duration) Result {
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
	res := prepareOwnedLocked(ctx, root, lane, key, base, wtRoot, git, defaultIsolationBackend, owner, true)
	if ctx.Err() != nil && !res.OK && res.Code != PrepareCodeBusy {
		out := prepareTimeoutResult(res.Path, base, "materialization/readiness", budget, ctx.Err())
		out.Reused = res.Reused
		out.Preserved = res.Reused
		return out
	}
	return res
}

func prepareTimeoutResult(path, base, phase string, budget time.Duration, err error) Result {
	detail := "prepare deadline exceeded"
	if err != nil {
		detail = err.Error()
	}
	reason := "worker worktree prepare timed out during " + phase
	if budget > 0 {
		reason += " after " + budget.String()
	}
	reason += " - no ready receipt emitted"
	return Result{OK: false, Code: "PREPARE_TIMEOUT", Path: path, BaseSHA: base,
		Reason: reason,
		Detail: detail}
}

// PrepareWithBackend is the injectable form of Prepare.
func PrepareWithBackend(root, lane, key, baseSHA, wtRoot string, git GitRunner, backend IsolationBackend) Result {
	return PrepareOwnedWithBackend(root, lane, key, baseSHA, wtRoot, git, backend, defaultOwnerStamp(lane))
}

// PrepareOwnedWithBackend combines the backend seam with an explicit owner stamp.
func PrepareOwnedWithBackend(root, lane, key, baseSHA, wtRoot string, git GitRunner, backend IsolationBackend, owner OwnerStamp) Result {
	return prepareOwnedWithBackend(root, lane, key, baseSHA, wtRoot, git, backend, owner, false)
}

func prepareOwnedWithBackend(root, lane, key, baseSHA, wtRoot string, git GitRunner, backend IsolationBackend, owner OwnerStamp, verifyReady bool) Result {
	return prepareOwnedLocked(nil, root, lane, key, baseSHA, wtRoot, git, backend, owner, verifyReady)
}

// prepareOwnedLocked runs one prepare attempt while holding its target lock
// (prepare_lock.go). ctx is a bounded prepare's budget, nil when unbounded: it
// caps the lock wait and, once spent, lets the attempt remove a partial tree it
// created itself. That removal happens before the lock is released, so it can
// never delete a tree a later attempt has adopted.
func prepareOwnedLocked(ctx context.Context, root, lane, key, baseSHA, wtRoot string, git GitRunner, backend IsolationBackend, owner OwnerStamp, verifyReady bool) Result {
	return prepareOwnedLockedWithOptions(ctx, root, lane, key, baseSHA, wtRoot, git, backend, owner, verifyReady, PrepareOptions{})
}

func prepareOwnedLockedWithOptions(ctx context.Context, root, lane, key, baseSHA, wtRoot string, git GitRunner, backend IsolationBackend, owner OwnerStamp, verifyReady bool, opts PrepareOptions) Result {
	opts = resolvePrepareOptions(root, opts)
	target := Path(lane, key, wtRoot)
	if err := runPrepareCleanup(ctx, root, wtRoot, git); err != nil {
		return prepareTimeoutResult(target, baseSHA, "cleanup", 0, err)
	}
	opportunisticBirthReap(ctx, root, target, git)
	if backend == nil {
		backend = defaultIsolationBackend
	}
	owner = normalizeOwnerStamp(owner)
	wait := prepareLockWait()
	if ctx != nil {
		if deadline, ok := ctx.Deadline(); ok {
			wait = time.Until(deadline)
		}
	}
	var res Result
	lockErr := withPrepareTargetLock(target, wait, func() {
		res = prepareTargetWithOptions(root, lane, key, baseSHA, wtRoot, git, backend, owner, verifyReady, opts)
		if ctx != nil && !res.OK && res.Path != "" && !res.Reused && !res.Preserved &&
			(res.Code == "PREPARE_TIMEOUT" || ctx.Err() != nil) {
			// The bounded runner is spent; give removal of this attempt's own
			// partial tree a fresh budget.
			cleanupPartialPrepareBounded(root, res.Path)
			if _, statErr := os.Stat(res.Path); statErr == nil {
				writePartialPrepareMarker(res.Path, owner)
			}
		}
	})
	if lockErr == nil {
		return res
	}
	out := Result{OK: false, Code: PrepareCodeBusy, Path: target, BaseSHA: baseSHA, Preserved: true,
		Reason: "another prepare attempt holds this worker worktree target - nothing was touched; retry after it reports",
		Detail: lockErr.Error()}
	if !errors.Is(lockErr, errPrepareTargetBusy) {
		out.Code = ""
		out.Reason = "could not take the worker worktree prepare lock - fail open"
	}
	return out
}

// prepareTarget is one attempt's materialize → verify → stamp sequence. The
// caller holds the target lock.
func prepareTarget(root, lane, key, baseSHA, wtRoot string, git GitRunner, backend IsolationBackend, owner OwnerStamp, verifyReady bool) Result {
	return prepareTargetWithOptions(root, lane, key, baseSHA, wtRoot, git, backend, owner, verifyReady, PrepareOptions{})
}

func prepareTargetWithOptions(root, lane, key, baseSHA, wtRoot string, git GitRunner, backend IsolationBackend, owner OwnerStamp, verifyReady bool, opts PrepareOptions) Result {
	opts = resolvePrepareOptions(root, opts)
	var res Result
	if opts.sparseEnabled() && isGitWorktreeBackend(backend) {
		res = gitWorktree{}.materializeOwnedWithOptions(root, lane, key, baseSHA, wtRoot, git, owner, opts)
	} else if owned, ok := backend.(ownedIsolationBackend); ok {
		res = owned.MaterializeOwned(root, lane, key, baseSHA, wtRoot, git, owner)
	} else {
		res = backend.Materialize(root, lane, key, baseSHA, wtRoot, git)
	}
	if !res.OK || res.Path == "" {
		if verifyReady && res.Path != "" && res.Code == "PREPARE_TIMEOUT" {
			if !res.Reused && !isGitWorktreeBackend(backend) {
				cleanupPartialPrepare(root, res.Path, git)
			}
			out := prepareTimeoutResult(res.Path, res.BaseSHA, "materialization", 0, fmt.Errorf("%s", res.Detail))
			out.Reused = res.Reused
			out.Preserved = res.Reused
			return out
		}
		return res
	}
	if verifyReady {
		if ready := verifyPreparedWorktreeWithOptions(res, git, opts); !ready.OK {
			if !res.Reused {
				cleanupPartialPrepare(root, res.Path, git)
			}
			return ready
		}
	}
	metadataErr := writeOwnerStamp(res.Path, owner)
	if metadataErr == nil {
		sessionID := owner.LeaseID
		if sessionID == "" {
			sessionID = strings.TrimSpace(os.Getenv("FAK_SESSION_ID"))
		}
		if sessionID == "" {
			sessionID = lane + "-" + key
		}
		lease := WorkerLease{
			PID:         owner.PID,
			SessionID:   sessionID,
			CreatedAt:   owner.CreatedAt,
			HeartbeatTS: time.Now().UTC(),
		}
		if leaseErr := WriteWorkerLease(res.Path, lease); leaseErr != nil {
			metadataErr = leaseErr
		} else {
			ensureGitExclude(root, WorkerLeaseFileName)
		}
	}
	if metadataErr == nil && PoolCap() > 0 && isGitWorktreeBackend(backend) {
		metadataErr = recordPoolLease(res.Path, lane, owner)
	}
	if metadataErr != nil {
		// A newly-materialized worktree without its owner stamp is invisible to the
		// owner-dead GC, and a pooled tree without its leased state can be handed to a
		// second worker. Clean new or exclusively-reserved pool members at the source.
		// A generic same-key reuse may still carry live WIP, so fail toward keeping it.
		cleanupDetail := ""
		if !res.Reused || res.pooled {
			var cleanup Result
			if isGitWorktreeBackend(backend) {
				cleanup = ForceReap(root, res.Path, git)
			} else {
				cleanup = backend.Release(root, res.Path, git)
			}
			if !cleanup.Removed {
				cleanupDetail = "; cleanup failed: " + cleanup.Reason + " " + cleanup.Detail
			}
		}
		res.OK = false
		res.Reason = "could not persist worktree owner/pool metadata — fail open"
		res.Detail = metadataErr.Error() + cleanupDetail
		return res
	}
	if opts.sparseEnabled() {
		res.SparseMode = resolveSparseMode(opts)
		if len(opts.SparseCone) > 0 {
			res.SparseCone = append([]string(nil), opts.SparseCone...)
		}
	}
	if res.Reused && !res.pooled && isGitWorktreeBackend(backend) {
		return confirmReusedWorktree(root, res, git)
	}
	return res
}

// confirmReusedWorktree re-reads a same-key reuse after it was stamped, so a
// receipt never names a tree that a deleter outside the target lock (an orphaned
// git child of a killed command, a manual reap) removed while prepare ran.
func confirmReusedWorktree(root string, res Result, git GitRunner) Result {
	live, listOK := liveWorktreeRegistration(root, res.Path, git)
	if live {
		return res
	}
	out := Result{OK: false, Path: res.Path, BaseSHA: res.BaseSHA, Reused: true}
	if !listOK {
		out.Code = "PREPARE_NOT_READY"
		out.Preserved = true
		out.Reason = "reused worker worktree registration could not be read back - no ready receipt emitted"
		return out
	}
	out.Code = PrepareCodeReuseLost
	out.Reason = "reused worker worktree lost its checkout or git registration during prepare - no ready receipt emitted"
	out.Preserved = discardReuseMetadata(res.Path)
	return out
}

// discardReuseMetadata withdraws the lease, owner and pool records written for a
// reuse that could not be confirmed. WriteWorkerLease re-creates a vanished
// directory to hold lease.json, so a directory left empty is removed as well; any
// other remaining content is kept for orphan adjudication.
func discardReuseMetadata(wtPath string) (preserved bool) {
	_ = os.Remove(filepath.Join(wtPath, WorkerLeaseFileName))
	_ = os.Remove(filepath.Join(wtPath, WorkerLeaseFileName+".tmp"))
	removeOwnerStamp(wtPath)
	removePoolMemberState(wtPath)
	_ = os.Remove(wtPath)
	_, err := os.Stat(wtPath)
	return err == nil
}

func verifyPreparedWorktree(res Result, git GitRunner) Result {
	return verifyPreparedWorktreeWithOptions(res, git, PrepareOptions{})
}

// verifyPreparedWorktreeWithOptions fails closed. Beyond HEAD, clean status and
// the index lock, it requires a non-empty index that matches HEAD's tracked
// entry count, a materialized go.mod when HEAD tracks one, and every tracked
// entry under a sparse-cone directory to be materialized. Git reports a
// zero-entry or half-written index as clean, which is how a broken tree once
// verified ready.
func verifyPreparedWorktreeWithOptions(res Result, git GitRunner, opts PrepareOptions) Result {
	fail := func(code, reason, detail string) Result {
		return Result{OK: false, Code: code, Path: res.Path, BaseSHA: res.BaseSHA,
			Reused: res.Reused, Preserved: res.Reused,
			Reason: reason + " - no ready receipt emitted", Detail: detail}
	}
	if fi, err := os.Stat(res.Path); err != nil || !fi.IsDir() {
		return fail(PrepareCodeIncomplete, "worker worktree directory is missing after prepare", errString(err))
	}
	rc, out := run(git, res.Path, []string{"rev-parse", "HEAD"})
	if rc == ReapTimeoutExitCode {
		return fail("PREPARE_TIMEOUT", "worker worktree prepare timed out during HEAD verification", tail(out, 500))
	}
	if rc != 0 || strings.TrimSpace(out) != strings.TrimSpace(res.BaseSHA) {
		return fail("PREPARE_NOT_READY", "worker worktree HEAD does not match requested base", tail(out, 500))
	}
	rc, out = run(git, res.Path, []string{"status", "--porcelain"})
	if rc == ReapTimeoutExitCode {
		return fail("PREPARE_TIMEOUT", "worker worktree prepare timed out during clean-index verification", tail(out, 500))
	}
	if rc != 0 || strings.TrimSpace(out) != "" {
		return fail("PREPARE_NOT_READY", "worker worktree index or checkout is not clean", tail(out, 500))
	}
	rc, gitDir := run(git, res.Path, []string{"rev-parse", "--git-dir"})
	if rc != 0 {
		return fail("PREPARE_NOT_READY", "worker worktree git directory could not be resolved", tail(gitDir, 500))
	}
	gitDir = strings.TrimSpace(gitDir)
	if !filepath.IsAbs(gitDir) {
		gitDir = filepath.Join(res.Path, gitDir)
	}
	lock := filepath.Join(gitDir, "index.lock")
	var lockErr error
	if _, lockErr = os.Stat(lock); lockErr == nil || !os.IsNotExist(lockErr) {
		for attempt := 0; attempt < 5; attempt++ {
			time.Sleep(50 * time.Millisecond)
			if _, lockErr = os.Stat(lock); os.IsNotExist(lockErr) {
				break
			}
		}
	}
	if lockErr == nil {
		return fail("PREPARE_NOT_READY", "worker worktree index lock is still present", lock)
	} else if !os.IsNotExist(lockErr) {
		return fail("PREPARE_NOT_READY", "worker worktree index lock state is unknown", lockErr.Error())
	}
	// Completeness: one `ls-files -t` read gives every index entry and its
	// skip-worktree tag (S = intentionally not materialized by sparse checkout).
	rc, listing := run(git, res.Path, []string{"ls-files", "-t"})
	if rc == ReapTimeoutExitCode {
		return fail("PREPARE_TIMEOUT", "worker worktree prepare timed out during index completeness verification", tail(listing, 500))
	}
	if rc != 0 {
		return fail("PREPARE_NOT_READY", "worker worktree index could not be listed", tail(listing, 500))
	}
	tags := map[string]byte{}
	for _, line := range strings.Split(listing, "\n") {
		line = strings.TrimRight(line, "\r")
		if len(line) < 3 {
			continue
		}
		tags[line[2:]] = line[0]
	}
	if len(tags) == 0 {
		return fail(PrepareCodeIncomplete, "index tracks 0 entries; tracked-entry count must be greater than 0", "")
	}
	rc, treeListing := run(git, res.Path, []string{"ls-tree", "-r", "--name-only", "HEAD"})
	if rc == ReapTimeoutExitCode {
		return fail("PREPARE_TIMEOUT", "worker worktree prepare timed out listing HEAD for completeness", tail(treeListing, 500))
	}
	if rc != 0 {
		return fail("PREPARE_NOT_READY", "HEAD tree could not be listed for completeness", tail(treeListing, 500))
	}
	var treePaths []string
	for _, line := range strings.Split(treeListing, "\n") {
		if p := strings.TrimRight(line, "\r"); p != "" {
			treePaths = append(treePaths, p)
		}
	}
	if len(tags) != len(treePaths) {
		return fail(PrepareCodeIncomplete,
			fmt.Sprintf("index tracks %d entries but HEAD tracks %d - incomplete checkout", len(tags), len(treePaths)), "")
	}
	headHasGoMod := false
	for _, p := range treePaths {
		if p == "go.mod" {
			headHasGoMod = true
			break
		}
	}
	if headHasGoMod {
		if _, err := os.Stat(filepath.Join(res.Path, "go.mod")); err != nil {
			return fail(PrepareCodeIncomplete, "go.mod is tracked at HEAD but not materialized in the worktree", errString(err))
		}
	}
	for _, dir := range opts.SparseCone {
		d := strings.Trim(strings.TrimSpace(dir), "/")
		if d == "" {
			continue
		}
		prefix := d + "/"
		tracked, materialized := false, false
		for p, tag := range tags {
			if strings.HasPrefix(p, prefix) {
				tracked = true
				if tag != 'S' {
					materialized = true
				}
			}
		}
		if !tracked {
			continue
		}
		if fi, err := os.Stat(filepath.Join(res.Path, filepath.FromSlash(d))); err != nil || !fi.IsDir() || !materialized {
			return fail(PrepareCodeIncomplete, "sparse-cone path "+d+" is tracked at HEAD but not materialized", errString(err))
		}
	}
	res.OK = true
	return res
}

func errString(err error) string {
	if err == nil {
		return ""
	}
	return err.Error()
}

// cleanupPartialPrepare names only the path derived for this prepare attempt.
// It never scans or reaps neighboring worker trees.
func cleanupPartialPrepareBounded(root, path string) {
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()
	cleanupPartialPrepare(root, path, BoundedGitRunner(ctx))
}

func cleanupPartialPrepare(root, path string, git GitRunner) {
	if path == "" || !IsWorkerWorktree(path) {
		return
	}
	common := commonGitDirFor(root)
	_, _ = worktreeprune.UnlockInitializingForWorktree(common, path)
	unlockDeadInitializingWorktree(path)
	_, _ = run(git, root, []string{"worktree", "remove", "--force", path})
	if _, err := os.Stat(path); err == nil {
		_ = safeRemoveAll(path)
	}
	// Never broad-prune while an unverifiable foreign-platform registration is
	// present: it could remove that registration's shared admin dir (#11813).
	if !hasForeignPlatformRegistration(common) {
		_, _ = run(git, root, []string{"worktree", "prune"})
	} else if _, err := os.Stat(path); os.IsNotExist(err) {
		_, _ = worktreeprune.CleanupOwn(root, path)
	}
}

func partialPrepareMarkerPath(wtPath string) string {
	return OwnerStampPath(wtPath) + ".partial"
}

func writePartialPrepareMarker(wtPath string, owner OwnerStamp) {
	if wtPath == "" || !IsWorkerWorktree(wtPath) {
		return
	}
	p := partialPrepareMarkerPath(wtPath)
	if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
		return
	}
	b, err := json.Marshal(normalizeOwnerStamp(owner))
	if err != nil {
		return
	}
	_ = os.WriteFile(p, append(b, '\n'), 0o600)
}

func isOwnedTimedOutPartial(wtPath string, owner OwnerStamp) bool {
	if wtPath == "" || !IsWorkerWorktree(wtPath) {
		return false
	}
	b, err := os.ReadFile(partialPrepareMarkerPath(wtPath))
	if err != nil {
		return false
	}
	var marked OwnerStamp
	if err := json.Unmarshal(b, &marked); err != nil {
		return false
	}
	norm := normalizeOwnerStamp(owner)
	if norm.LeaseID != "" && marked.LeaseID != "" {
		return norm.LeaseID == marked.LeaseID
	}
	return norm.PID > 0 && marked.PID == norm.PID
}

func isGitWorktreeBackend(backend IsolationBackend) bool {
	switch backend.(type) {
	case gitWorktree, *gitWorktree, blockClone, *blockClone:
		return true
	default:
		return false
	}
}

func (gitWorktree) Materialize(root, lane, key, baseSHA, wtRoot string, git GitRunner) Result {
	return gitWorktree{}.MaterializeOwned(root, lane, key, baseSHA, wtRoot, git, defaultOwnerStamp(lane))
}

func (gitWorktree) MaterializeOwned(root, lane, key, baseSHA, wtRoot string, git GitRunner, owner OwnerStamp) Result {
	return gitWorktree{}.materializeOwnedWithOptions(root, lane, key, baseSHA, wtRoot, git, owner, PrepareOptions{})
}

func (gitWorktree) materializeOwnedWithOptions(root, lane, key, baseSHA, wtRoot string, git GitRunner, owner OwnerStamp, opts PrepareOptions) Result {
	base := baseSHA
	if base == "" {
		base = TrunkHeadSHA(root, git)
	}
	if base == "" {
		return Result{OK: false, Reason: "could not resolve trunk HEAD (git error) — fail open"}
	}
	wt := Path(lane, key, wtRoot)
	if _, err := os.Stat(wt); err == nil {
		// Already prepared (a retry / re-dispatch). Reuse only if git still tracks
		// it as a live checkout, rather than erroring on `worktree add` over an
		// existing dir. A listed-but-prunable registration is a gutted tree, not a
		// reusable one.
		if live, _ := liveWorktreeRegistration(root, wt, git); live {
			if PoolCap() > 0 {
				// An idle member at the same derived path is a NEW lease, not
				// the historical retry case: reserve and sanitize it first.
				if meta, err := readPoolMember(wt); err == nil && meta.State == poolStateIdle {
					if res, ok := leaseSpecificPooled(root, wt, base, git, owner); ok {
						return res
					}
					return Result{OK: false, Path: wt, BaseSHA: base,
						Reason: "same-key idle pool member could not be leased — fail open"}
				}
			}
			return Result{OK: true, Path: wt, BaseSHA: base, Reused: true}
		}
		if isOwnedTimedOutPartial(wt, owner) {
			ForceReap(root, wt, git)
			_ = safeRemoveAll(wt)
			_ = os.Remove(partialPrepareMarkerPath(wt))
		} else {
			return Result{
				OK:             false,
				Code:           PrepareCodeOrphanTargetRefused,
				Path:           wt,
				BaseSHA:        base,
				Preserved:      true,
				Reason:         "orphan target refused: target exists on disk but is not registered in git worktree list",
				Detail:         "managed ownership/liveness adjudication required before reap and retry; common git state preserved without mutation",
				RecoveryAction: RecoveryActionOrphanTarget,
			}
		}
	}
	// #3572 warm pool: hand this worker an ALREADY-materialized idle worktree of its
	// lane (a fast reset to the new base) instead of paying `worktree add`'s full
	// checkout. Runs AFTER the same-lane+key reuse check above, which is the cheaper
	// hit, and falls straight through to the create path below on any miss. Setting
	// PoolCapEnv=0 preserves the old create path without pool state or reset/clean.
	if k := PoolCap(); k > 0 {
		if res, ok := leasePooled(root, lane, base, wtRoot, git, owner); ok {
			return res
		}
	}
	if err := os.MkdirAll(filepath.Dir(wt), 0o755); err != nil {
		return Result{OK: false, Path: wt, BaseSHA: base,
			Reason: "could not create worktree root: " + err.Error() + " — fail open"}
	}
	if opts.sparseEnabled() {
		rc, out := run(git, root, []string{"-c", "core.longpaths=true", "worktree", "add", "--detach", "--no-checkout", wt, base})
		if rc != 0 && isIndexFailure(out) {
			for attempt := 0; attempt < 3; attempt++ {
				ForceReap(root, wt, git)
				_ = os.RemoveAll(wt)
				time.Sleep(time.Duration(50+rand.Intn(51)) * time.Millisecond)
				rc, out = run(git, root, []string{"-c", "core.longpaths=true", "worktree", "add", "--detach", "--no-checkout", wt, base})
				if rc == 0 || !isIndexFailure(out) {
					break
				}
			}
		}
		if rc == 0 {
			// No silent full-tree fallback: a failed sparse checkout used to run
			// `checkout --force` + `reset --hard` under the same budget, which both
			// stalled the prepare and could leave a half-written tree. Fail typed,
			// and remove the partial tree this attempt created.
			if code, detail := applySparseCheckout(wt, root, base, git, opts); code != "" {
				ForceReap(root, wt, git)
				_ = os.RemoveAll(wt)
				return Result{OK: false, Code: code, Path: wt, BaseSHA: base,
					Reason: "sparse checkout could not be applied - no full-tree fallback; pass --no-sparse to prepare an explicit full checkout",
					Detail: tail(detail, 500)}
			}
			return Result{OK: true, Path: wt, BaseSHA: base, Reused: false}
		}
		ForceReap(root, wt, git)
		_ = os.RemoveAll(wt)
		code := ""
		if rc == ReapTimeoutExitCode {
			code = "PREPARE_TIMEOUT"
		}
		return Result{OK: false, Code: code, Path: wt, BaseSHA: base,
			Reason: "git worktree add (--no-checkout) failed - fail open", Detail: tail(out, 500)}
	}
	rc, out := run(git, root, []string{"-c", "core.longpaths=true", "-c", "core.eol=lf", "-c", "core.autocrlf=false", "worktree", "add", "--detach", wt, base})
	if rc != 0 && isIndexFailure(out) {
		for attempt := 0; attempt < 3; attempt++ {
			ForceReap(root, wt, git)
			_ = os.RemoveAll(wt)
			time.Sleep(time.Duration(50+rand.Intn(51)) * time.Millisecond)
			rc, out = run(git, root, []string{"-c", "core.longpaths=true", "-c", "core.eol=lf", "-c", "core.autocrlf=false", "worktree", "add", "--detach", wt, base})
			if rc == 0 || !isIndexFailure(out) {
				break
			}
		}
	}
	if rc != 0 {
		if isIndexFailure(out) {
			ForceReap(root, wt, git)
			_ = os.RemoveAll(wt)
			rc2, out2 := run(git, root, []string{"-c", "core.longpaths=true", "worktree", "add", "--detach", "--no-checkout", wt, base})
			if rc2 == 0 {
				pinWorktreeLFCheckout(git, root, wt)
				rc3, out3 := run(git, wt, []string{"-c", "core.longpaths=true", "checkout", "--force", base})
				rc4, out4 := run(git, wt, []string{"-c", "core.longpaths=true", "reset", "--hard", base})
				if rc3 == 0 && rc4 == 0 {
					return Result{OK: true, Path: wt, BaseSHA: base, Reused: false}
				}
				ForceReap(root, wt, git)
				_ = os.RemoveAll(wt)
				code := ""
				if rc3 == ReapTimeoutExitCode || rc4 == ReapTimeoutExitCode {
					code = "PREPARE_TIMEOUT"
				}
				detail := out3
				if out4 != "" {
					if detail != "" {
						detail += "\n"
					}
					detail += out4
				}
				return Result{OK: false, Code: code, Path: wt, BaseSHA: base,
					Reason: "git checkout/reset failed after decoupled worktree add - fail open",
					Detail: tail(detail, 500)}
			}
			ForceReap(root, wt, git)
			_ = os.RemoveAll(wt)
			code := ""
			if rc2 == ReapTimeoutExitCode {
				code = "PREPARE_TIMEOUT"
			}
			return Result{OK: false, Code: code, Path: wt, BaseSHA: base,
				Reason: "git worktree add (--no-checkout) failed - fail open", Detail: tail(out2, 500)}
		}
		cleanupPartialPrepare(root, wt, git)
		code := ""
		if rc == ReapTimeoutExitCode {
			code = "PREPARE_TIMEOUT"
		}
		return Result{OK: false, Code: code, Path: wt, BaseSHA: base,
			Reason: "git worktree add failed - fail open", Detail: tail(out, 500)}
	}
	pinWorktreeLFCheckout(git, root, wt)
	return Result{OK: true, Path: wt, BaseSHA: base, Reused: false}
}

func isIndexFailure(out string) bool {
	lower := strings.ToLower(out)
	return strings.Contains(out, "Could not reset index file") ||
		strings.Contains(lower, "could not reset index") ||
		strings.Contains(lower, "index file") ||
		strings.Contains(lower, "reset index") ||
		strings.Contains(lower, "index.lock")
}

// Reap force-removes ONE worker's worktree after its change has LANDED (or it
// crashed). --force is honest: the worktree is throwaway editing space and its
// only durable output is the commit Land already placed on the trunk. Best-effort:
// a removal failure is reported, never raised, and a trailing `worktree prune`
// clears the admin record. Refuses any non-marker path as a guardrail.
//
// With the warm pool on (PoolCapEnv, small by default; 0 disables) the worktree is instead RETURNED
// to its lane's idle set while that lane is under the cap — reset clean and marked
// idle, so the next Prepare leases it rather than re-adding one (#3572). A return
// reports OK with Removed=false; overflow and every failure path force-remove as above.
func Reap(root, wtPath string, git GitRunner) Result {
	return ReapWithBackend(root, wtPath, git, defaultIsolationBackend)
}

func cleanStatusWithoutLease(status string) string {
	var clean []string
	for _, line := range strings.Split(status, "\n") {
		trimmed := strings.TrimSpace(line)
		if trimmed != "" &&
			!strings.HasSuffix(trimmed, WorkerLeaseFileName) &&
			!strings.HasSuffix(trimmed, WorkerLeaseFileName+".tmp") &&
			!strings.HasSuffix(trimmed, `"`+WorkerLeaseFileName+`"`) &&
			!strings.HasSuffix(trimmed, `"`+WorkerLeaseFileName+`.tmp"`) {
			clean = append(clean, line)
		}
	}
	return strings.Join(clean, "\n")
}

// ReapChecked is the path-local safety gate for the single-worktree CLI. A dirty
// worktree is preserved unless the caller names a commit that is independently
// proven to be on current trunk ancestry and to contain the exact checkout state.
// The caller supplies BoundedGitRunner when it needs a wall-clock deadline.
// Every source is re-proven immediately before release or removal.
func ReapChecked(root, wtPath, supersededBy string, git GitRunner) Result {
	proof, clean := proveReap(root, wtPath, supersededBy, git)
	if !proof.OK {
		return proof
	}
	wtPath = proof.Path
	if clean {
		res := Reap(root, wtPath, git)
		if res.Code == "" {
			switch {
			case res.OK && res.Removed:
				res.Code = ReapCodeRemoved
			case res.OK:
				res.Code = ReapCodeReleased
			default:
				res.Code = "REAP_FAILED"
			}
		}
		if !res.OK && !res.Removed {
			res.Preserved = true
		}
		return res
	}

	res := ForceReap(root, wtPath, git)
	if !res.OK {
		if res.Code == "" {
			res.Code = "REAP_FAILED"
		}
		res.Preserved = !res.Removed
		return res
	}
	res.Code = ReapCodeVerifiedWorktreeReaped
	res.SupersededBy = proof.SupersededBy
	return res
}

// InspectReap is the read-only preview of ReapChecked. It runs the identical proof
// and refusals but never calls a release, pool-return or removal primitive. It
// returns ReapCodeContentProven only when the source's content is proven; Preserved
// is always true and Removed is always false. Content proof is not writer, lease,
// consumer or publication clearance, which the apply route still requires.
func InspectReap(root, wtPath, supersededBy string, git GitRunner) Result {
	proof, _ := proveReap(root, wtPath, supersededBy, git)
	proof.Removed = false
	proof.Preserved = true
	if proof.OK {
		proof.Reason = "preview only: source preserved; content proof is not lease or publication clearance"
	}
	return proof
}

// proveReap is the shared read-only proof behind ReapChecked and InspectReap. It
// reports clean=true for a source with no tracked or untracked changes (release
// path) and clean=false for a dirty source proven by trunk supersession (force path).
// On success the returned Result has OK, ReapCodeContentProven, Path and Preserved
// set, plus SupersededBy for the dirty path.
func proveReap(root, wtPath, supersededBy string, git GitRunner) (Result, bool) {
	wtPath = filepath.Clean(strings.TrimSpace(wtPath))
	refuse := func(code, reason, detail string) (Result, bool) {
		return Result{
			OK: false, Code: code, Path: wtPath, Preserved: true,
			Reason: reason, Detail: strings.TrimSpace(detail),
		}, false
	}
	gitFailure := func(reason string, rc int, detail string) (Result, bool) {
		if rc == ReapTimeoutExitCode {
			return refuse(ReapCodeTimeout, "single-worktree reap deadline exceeded", detail)
		}
		return refuse(ReapCodeProofRefused, reason, detail)
	}
	if !IsWorkerWorktree(wtPath) {
		return refuse("REAP_PATH_REFUSED", "refusing to reap a non-worker worktree", "")
	}
	rc, status := run(git, wtPath, []string{"status", "--porcelain=v1", "--untracked-files=all"})
	if rc != 0 {
		return gitFailure("cannot inspect worktree status", rc, status)
	}
	// A detached tip reachable from no durable ref is the only anchor of its unique
	// commits. Refuse it for both clean and dirty sources before any release call.
	// The probe runs after the status read so a dirty source without supersession keeps
	// its cheaper refusal path inside the caller's shared deadline.
	if strings.TrimSpace(cleanStatusWithoutLease(status)) == "" {
		if !TipIsAnchored(git, root, wtPath) {
			return refuse(ReapCodeUnanchoredTip,
				"worktree HEAD is not reachable from a durable owner ref; unique commits would be orphaned", "")
		}
		return Result{OK: true, Code: ReapCodeContentProven, Path: wtPath, Preserved: true}, true
	}

	supersededBy = strings.TrimSpace(supersededBy)
	if supersededBy == "" {
		return refuse(ReapCodeDirtyWorktreeRefused,
			"dirty worktree preserved; pass --superseded-by only after its effect is independently present on trunk", "")
	}
	if !TipIsAnchored(git, root, wtPath) {
		return refuse(ReapCodeUnanchoredTip,
			"dirty worktree HEAD is not reachable from a durable owner ref; unique commits would be orphaned", "")
	}
	rc, resolved := run(git, root, []string{"rev-parse", "--verify", "--end-of-options", supersededBy + "^{commit}"})
	if rc != 0 {
		return gitFailure("supersession commit cannot be resolved", rc, resolved)
	}
	resolved = strings.TrimSpace(resolved)
	rc, detail := run(git, root, []string{"merge-base", "--is-ancestor", resolved, "HEAD"})
	if rc != 0 {
		if rc == ReapTimeoutExitCode {
			return gitFailure("supersession ancestry check timed out", rc, detail)
		}
		return refuse(ReapCodeProofRefused,
			"supersession commit is not on current trunk ancestry", detail)
	}
	rc, untracked := run(git, wtPath, []string{"ls-files", "--others", "--exclude-standard", "-z"})
	if rc != 0 {
		return gitFailure("cannot inspect untracked worktree paths", rc, untracked)
	}
	if rc, detail := proveReapUntracked(root, wtPath, resolved, untracked, git); rc != 0 {
		return gitFailure("untracked supersession proof refused", rc, detail)
	}
	// Compare only paths changed from this worker's pinned HEAD. The rest of its
	// checkout is intentionally stale and may differ from newer, unrelated trunk
	// commits. Keep rename detection off so a rename contributes both its deletion
	// and addition to the proof instead of hiding one side behind a similarity guess.
	rc, dirtyOutput := run(git, wtPath, []string{
		"diff", "--no-ext-diff", "--no-renames", "--name-only", "-z", "HEAD", "--",
	})
	if rc != 0 {
		return gitFailure("cannot identify tracked dirty worktree paths", rc, dirtyOutput)
	}
	dirtyPaths := splitNULPaths(dirtyOutput)
	if len(dirtyPaths) == 0 && len(untracked) == 0 {
		return refuse(ReapCodeProofRefused,
			"dirty worktree has no provable tracked path set", "")
	}
	compareArgs := []string{"diff", "--no-ext-diff", "--quiet", resolved, "--"}
	for _, path := range dirtyPaths {
		// Git still interprets pathspec magic after `--`; force every status-derived
		// name literal so a hostile filename cannot exclude another dirty path.
		compareArgs = append(compareArgs, ":(literal)"+path)
	}
	rc, detail = 0, ""
	if len(dirtyPaths) != 0 {
		rc, detail = run(git, wtPath, compareArgs)
	}
	if rc != 0 {
		if rc == ReapTimeoutExitCode {
			return gitFailure("supersession content check timed out", rc, detail)
		}
		if rc == 1 {
			return refuse(ReapCodeProofRefused,
				"worktree bytes differ from the supersession commit", "")
		}
		return refuse(ReapCodeProofRefused,
			"cannot compare worktree bytes to the supersession commit", detail)
	}

	// Repeat the path inventories and raw-content proof immediately before removal.
	// This is a point-in-time check, not an atomic filesystem lock: ownership must
	// already be quiescent under the caller's lifecycle admission.
	rc, again := run(git, wtPath, []string{"ls-files", "--others", "--exclude-standard", "-z"})
	if rc != 0 || again != untracked {
		return gitFailure("untracked inventory changed during proof", rcOrRefusal(rc), again)
	}
	if rc, detail := proveReapUntracked(root, wtPath, resolved, again, git); rc != 0 {
		return gitFailure("untracked supersession recheck refused", rc, detail)
	}
	rc, again = run(git, wtPath, []string{"diff", "--no-ext-diff", "--no-renames", "--name-only", "-z", "HEAD", "--"})
	if rc != 0 || again != dirtyOutput {
		return gitFailure("tracked inventory changed during proof", rcOrRefusal(rc), again)
	}
	if len(dirtyPaths) != 0 {
		if rc, detail := run(git, wtPath, compareArgs); rc != 0 {
			return gitFailure("tracked supersession recheck refused", rc, detail)
		}
	}

	return Result{OK: true, Code: ReapCodeContentProven, Path: wtPath, Preserved: true, SupersededBy: resolved}, false
}

func rcOrRefusal(rc int) int {
	if rc == 0 {
		return 1
	}
	return rc
}

// proveReapUntracked never stages files or applies clean filters. Only raw regular
// file bytes and their Git executable mode may be covered by the accepted commit.
func proveReapUntracked(root, wtPath, commit, inventory string, git GitRunner) (int, string) {
	rc, ignored := run(git, wtPath, []string{"ls-files", "--others", "--ignored", "--exclude-standard", "-z"})
	if rc != 0 {
		return rc, ignored
	}
	for _, path := range splitNULPaths(ignored) {
		if path != WorkerLeaseFileName {
			return 1, "unproven ignored path: " + path
		}
	}
	for _, path := range splitNULPaths(inventory) {
		if path == "" || filepath.IsAbs(path) || filepath.ToSlash(filepath.Clean(path)) != path || path == ".." || strings.HasPrefix(path, "../") || strings.Contains(path, "\\") {
			return 1, "unsafe untracked path"
		}
		full := wtPath
		parts := strings.Split(path, "/")
		var info os.FileInfo
		for i, part := range parts {
			full = filepath.Join(full, part)
			var err error
			info, err = os.Lstat(full)
			if err != nil || info.Mode()&os.ModeSymlink != 0 || (i < len(parts)-1 && !info.IsDir()) {
				return 1, "untracked path is missing or has a non-directory/symlink ancestor: " + path
			}
		}
		if !info.Mode().IsRegular() {
			return 1, "untracked path is not a regular file: " + path
		}
		mode := "100644"
		if info.Mode().Perm()&0o100 != 0 {
			mode = "100755"
		}
		rc, tree := run(git, root, []string{"ls-tree", "--full-tree", "-z", commit, "--", ":(literal)" + path})
		if rc != 0 {
			return rc, tree
		}
		entries := splitNULPaths(tree)
		if len(entries) != 1 {
			return 1, "untracked path absent or ambiguous in supersession: " + path
		}
		header, name, ok := strings.Cut(entries[0], "\t")
		fields := strings.Fields(header)
		if !ok || name != path || len(fields) != 3 || fields[0] != mode || fields[1] != "blob" {
			return 1, "untracked path type/mode differs from supersession: " + path
		}
		rc, hash := run(git, wtPath, []string{"hash-object", "--no-filters", "--", path})
		if rc != 0 {
			return rc, hash
		}
		if strings.TrimSpace(hash) != fields[2] {
			return 1, "untracked bytes differ from supersession: " + path
		}
		after, err := os.Lstat(full)
		if err != nil || !os.SameFile(info, after) || after.Mode() != info.Mode() || after.Size() != info.Size() || !after.ModTime().Equal(info.ModTime()) {
			return 1, "untracked file changed during proof: " + path
		}
	}
	return 0, ""
}

func splitNULPaths(output string) []string {
	fields := strings.Split(output, "\x00")
	paths := make([]string, 0, len(fields))
	for _, path := range fields {
		if path != "" {
			paths = append(paths, path)
		}
	}
	return paths
}

// ReapWithBackend is the injectable form of Reap.
func ReapWithBackend(root, wtPath string, git GitRunner, backend IsolationBackend) Result {
	if backend == nil {
		backend = defaultIsolationBackend
	}
	res := backend.Release(root, wtPath, git)
	if res.Removed {
		removeOwnerStamp(wtPath)
	}
	return res
}

func (gitWorktree) Release(root, wtPath string, git GitRunner) Result {
	if !IsWorkerWorktree(wtPath) {
		return Result{OK: false, Path: wtPath, Removed: false,
			Reason: "refusing to reap a non-worker worktree"}
	}
	// #3572 warm pool: RETURN the worktree to its lane's idle set instead of destroying
	// it, up to the cap; past the cap (or on any hiccup) it force-removes exactly as
	// below. Removed stays false for a return — the worktree really is still there, and
	// a caller counting reclaimed dirs must not be told otherwise.
	if k := PoolCap(); k > 0 {
		if res, ok, fallback := returnPooled(root, wtPath, k, git); ok {
			return res
		} else if fallback != "" {
			res := ForceReap(root, wtPath, git)
			if res.OK {
				res.Reason = "pool return skipped (" + fallback + "); force-removed"
			}
			return res
		}
	}
	return ForceReap(root, wtPath, git)
}

// ForceReap destroys one worker worktree even when the warm pool is enabled. Normal
//
// The .git pointer is removed LAST. If any earlier removal fails, the worktree
// keeps its .git marker and stays registered with Git, so a partial failure is
// reapable by a later pass instead of leaving an unregistered empty husk.
func safeRemoveAll(path string) error {
	return removeTreeGitLast(path, removeAllWithRetry)
}

// removeTreeGitLast removes the children of path (except a top-level .git) with
// remove, then removes .git, then the directory itself. The first failure stops
// the walk and is returned with the .git marker still in place.
func removeTreeGitLast(path string, remove func(string) error) error {
	entries, err := os.ReadDir(path)
	if os.IsNotExist(err) {
		return nil
	}
	if err != nil {
		return err
	}
	hasGit := false
	for _, e := range entries {
		if e.Name() == ".git" {
			hasGit = true
			continue
		}
		if err := remove(filepath.Join(path, e.Name())); err != nil {
			return err
		}
	}
	if hasGit {
		if err := remove(filepath.Join(path, ".git")); err != nil {
			return err
		}
	}
	return remove(path)
}

// removeAllWithRetry clears read-only bits under p and retries os.RemoveAll,
// which is flaky on Windows while antivirus or a handle holds a file open.
func removeAllWithRetry(p string) error {
	var err error
	for i := 0; i < 6; i++ {
		_ = filepath.Walk(p, func(q string, info os.FileInfo, err error) error {
			if err == nil {
				// Clear Windows read-only bits. Directories keep the owner
				// search bit: a 0666 directory cannot be opened on Unix, so
				// RemoveAll would fail with permission denied.
				mode := os.FileMode(0o666)
				if info.IsDir() {
					mode = 0o755
				}
				_ = os.Chmod(q, mode)
			}
			return nil
		})
		err = os.RemoveAll(p)
		if err == nil {
			return nil
		}
		time.Sleep(50 * time.Millisecond)
	}
	return err
}

// Reap preserves the pool's return-on-release behavior; owner-stamped GC uses this
// explicit destructive path because its selected member is old, owner-dead,
// lease-released, and clean. It also clears pool/owner sidecars after a successful
// removal so a collected member cannot remain advertised as reusable.
// unlockDeadInitializingWorktree removes a stale git "initializing" lock
// (<adminDir>/locked containing "initializing") when no live owner process holds
// the worktree, so `git worktree remove --force` can collect a worktree whose
// `git worktree add` died mid-checkout.
func unlockDeadInitializingWorktree(wtPath string) {
	b, err := os.ReadFile(filepath.Join(wtPath, ".git"))
	if err != nil {
		return
	}
	admin, found := strings.CutPrefix(strings.TrimSpace(string(b)), "gitdir:")
	if !found {
		return
	}
	admin = filepath.Clean(strings.TrimSpace(admin))
	if !filepath.IsAbs(admin) {
		admin = filepath.Join(wtPath, admin)
	}
	lockPath := filepath.Join(admin, "locked")
	lockBody, err := os.ReadFile(lockPath)
	if err != nil || strings.TrimSpace(string(lockBody)) != "initializing" {
		return
	}
	if live, ok := OwnerProcessLive(wtPath, processalive.Check); ok && live {
		return
	}
	_ = os.Remove(lockPath)
}

func ForceReap(root, wtPath string, git GitRunner) Result {
	if !IsWorkerWorktree(wtPath) {
		return Result{OK: false, Path: wtPath, Removed: false,
			Reason: "refusing to reap a non-worker worktree"}
	}
	_ = gitbroker.CloseAll()
	_ = os.Remove(filepath.Join(wtPath, WorkerLeaseFileName))
	_ = os.Remove(filepath.Join(wtPath, WorkerLeaseFileName+".tmp"))
	common := commonGitDirFor(root)
	_, _ = worktreeprune.UnlockInitializingForWorktree(common, wtPath)
	unlockDeadInitializingWorktree(wtPath)
	rc, out := run(git, root, []string{"worktree", "remove", "--force", wtPath})
	removed := rc == 0
	if !removed {
		_ = gitbroker.CloseAll()
		// On Windows, git worktree remove can fail with Permission denied if files
		// are marked read-only. Remove them directly and prune.
		_ = safeRemoveAll(wtPath)
		if _, statErr := os.Stat(wtPath); os.IsNotExist(statErr) {
			if !hasForeignPlatformRegistration(common) {
				run(git, root, []string{"worktree", "prune", "--expire", "now"})
			} else {
				_, _ = worktreeprune.CleanupOwn(root, wtPath)
			}
			removed = true
		}
	} else if !hasForeignPlatformRegistration(common) {
		run(git, root, []string{"worktree", "prune"})
	}
	res := Result{OK: removed, Path: wtPath, Removed: removed}
	if !removed {
		_, statErr := os.Stat(wtPath)
		res.Preserved = statErr == nil || !os.IsNotExist(statErr)
		if rc == ReapTimeoutExitCode {
			res.Code = ReapCodeTimeout
			res.Reason = "single-worktree reap deadline exceeded"
		}
		res.Detail = tail(out, 300)
		return res
	}
	removePoolMemberState(wtPath)
	removeOwnerStamp(wtPath)
	return res
}

func normalizeSlash(p string) string { return strings.ReplaceAll(p, "\\", "/") }

func shortSHA(s string) string {
	if len(s) > 12 {
		return s[:12]
	}
	return s
}

// Count enumerates the live per-worker worktrees from `git worktree list` — the
// direct check of the done-condition, read from git not a self-report.
func Count(root string, git GitRunner) (int, []string) {
	rc, out := run(git, root, []string{"worktree", "list", "--porcelain"})
	if rc != 0 {
		return 0, nil
	}
	var ours []string
	for _, p := range parseWorktreePaths(out) {
		if IsWorkerWorktree(p) {
			ours = append(ours, p)
		}
	}
	return len(ours), ours
}

// tail clamps a git/gh transcript to its last n bytes for a Result.Detail field —
// the diagnosis is at the END of a failing command's output. strmatch.Tail owns the
// one definition; `fak release status` carried a byte-identical private copy.
func tail(s string, n int) string { return strmatch.Tail(s, n) }

// LandOptions holds optional configuration for worker landing, including pathspec fencing.
type LandOptions struct {
	LeasedGlobs []string `json:"leased_globs,omitempty"`
}

// WithLandOptions configures Land with structured LandOptions.
func WithLandOptions(opts LandOptions) LandOption {
	return WithLeasedGlobs(opts.LeasedGlobs)
}

// LandChecked executes Land with pre-land audits and pathspec fencing.
func LandChecked(root, wtPath, baseSHA, commitMsgFile string, paths []string, verify VerifyHook, git GitRunner, opts ...LandOption) Result {
	return Land(root, wtPath, baseSHA, commitMsgFile, paths, verify, git, opts...)
}
