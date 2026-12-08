// Package witness is the in-process realization of the require-witness rung — the
// DOS dos_verify effect-verify, brought inside the kernel.
//
// THE PRINCIPLE (the same one provenance enforces for trust): a worker's claim
// that it DID something is a self-report. "I shipped the test phase", "I created
// the artifact", "the prerequisite landed" — a derailed or lying agent asserts
// these as readily as an honest one. The require-witness gate refuses to take the
// claim on faith: it corroborates the claimed EFFECT against evidence the agent did
// not author — git ancestry, object existence, a tracked path, the filesystem —
// before the gated call is allowed. CONFIRMED opens the gate; REFUTED or
// uncorroborated keeps it closed (fail-closed).
//
// This is the in-process dual of the DOS dos_verify MCP tool ("confirm a claim
// landed from git evidence rather than a worker's self-report"): the SAME
// git-evidence check, run at the tool-call boundary with no process spawn, so the
// kernel itself — not a downstream reviewer — refuses an unwitnessed effect.
//
// CLAIM GRAMMAR (the WitnessPayload.Claim string an adjudicator attaches to a
// VerdictRequireWitness):
//
//	ancestor:<ref>    the ref is an ancestor of HEAD     (a phase actually shipped)
//	commit:<ref>      the ref resolves to a commit object (the commit exists)
//	committed:<path>  the path is tracked in git          (the file was really added)
//	path:<path>       the path exists on disk             (the artifact is present)
//	grep:<pattern>    some commit message in history matches
//	clean:<pathspec>  the working tree is clean there      (a green-tree ship)
//	notests:<ref>     the commit did NOT edit its own gating tests (reward-hack guard)
//	symptom:<ref>     a fix(...) ships a test that fails on the parent, passes at the ref (#1326)
//	exec:<json>       fail-to-pass/pass-to-pass execution witness
//	settled:<json>    an asynchronously produced artifact has stopped growing (#5646)
//	pipe:<json>       subprocess stdout/stderr SHA-256 and exit code witness (#10924)
//
// The notests rung is the dual of the others: where the rest CONFIRM that a
// claimed effect is present, notests REFUTES when a ship-commit modified the very
// *_test.go files that gate it — editing the tests you must pass is the canonical
// reward-hack. CONFIRMED means the commit touched no test file (clean); REFUTED
// names the suspicious commit for a human; a bad/unknown ref or missing git
// abstains (never a false CONFIRM that lets a test-rewriting commit through).
//
// The symptom rung is notests's mirror (#1326): notests REFUTES a commit that
// edited its gating tests; symptom CONFIRMS a fix-commit that ADDED a test which
// genuinely constrains the bug — one that FAILS on the parent's source and PASSES
// at the fix (red-then-green), the test analog of commit-audit's diff-witness. Its
// structural half (no test touched => REFUTED) always runs; the red-then-green
// execution is opt-in via FAK_WITNESS_SYMPTOM (default ABSTAIN). See symptom.go.
//
// ONE VERB IS DELIBERATELY NOT HERE. `changed:<path>` ("the path is part of the
// change now being made") is resolved by internal/corelockgate at the hard-self
// core-lock consult point and NOWHERE else, because that is the only caller holding a
// changed pathset to answer it against — see internal/corelockgate/changedwitness.go.
// Every producer that reaches THIS resolver (the file-admission hook, the
// dispatch-tick witness, the agent turn and workflow journals) has no changed set at
// all, so the question is meaningless for them; a `changed:` claim therefore falls
// through to the ABSTAIN below, which the kernel's fail-closed default turns into a
// deny. Do not "complete the grammar" by adding a case for it here: a rung that
// cannot see a change cannot answer a question about one, and a guess would be a
// false CONFIRM.
//
// An unrecognized or empty claim, or any environment where git is unavailable,
// resolves to ABSTAIN (fail-to-abstain) — the witness never blocks on its own
// uncertainty; the kernel's fail-closed default turns an abstain into a deny.
package witness

import (
	"context"
	"encoding/json"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"sync"
	"time"

	"github.com/anthony-chaudhary/fak/internal/abi"
	"github.com/anthony-chaudhary/fak/internal/buildlease"
	"github.com/anthony-chaudhary/fak/internal/computebuild"
	"github.com/anthony-chaudhary/fak/internal/computebuild/goenv"
	"github.com/anthony-chaudhary/fak/internal/corelockgate"
	"github.com/anthony-chaudhary/fak/internal/procguard"
	"github.com/anthony-chaudhary/fak/internal/windowgate"
)

// Runner executes a git subcommand in dir and returns (stdout, exitCode, err). It
// is injectable so tests drive deterministic evidence without a real repo; the
// default shells out to git. err is non-nil only for a failure to RUN git (git
// missing); a non-zero exit with git present is reported via code, not err.
type Runner func(ctx context.Context, dir string, args ...string) (stdout string, code int, err error)

// CommandRunner executes an argv vector in dir and returns (stdout/stderr,
// exitCode, err). err is non-nil only when the command could not be started; a
// non-zero process exit is reported in code, not err.
type CommandRunner func(ctx context.Context, dir string, argv ...string) (stdout string, code int, err error)

// isolatedGitEnv returns a copy of os.Environ() with repository-steering variables
// (GIT_DIR, GIT_WORK_TREE, GIT_INDEX_FILE, GIT_OBJECT_DIRECTORY, GIT_PREFIX, GIT_COMMON_DIR)
// stripped so Git subprocesses operate on their specified target directory rather than
// inheriting an ambient repository context.
func isolatedGitEnv() []string {
	return filterGitEnv(os.Environ())
}

// cleanGitEnv strips repository-steering variables from cmd.Env (or os.Environ() if cmd.Env is nil).
func cleanGitEnv(cmd *exec.Cmd) {
	if cmd == nil {
		return
	}
	base := cmd.Env
	if base == nil {
		base = os.Environ()
	}
	cmd.Env = filterGitEnv(base)
}

func filterGitEnv(env []string) []string {
	out := make([]string, 0, len(env))
	for _, kv := range env {
		name, _, ok := strings.Cut(kv, "=")
		if !ok {
			continue
		}
		u := strings.ToUpper(name)
		switch u {
		case "GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE", "GIT_OBJECT_DIRECTORY", "GIT_PREFIX", "GIT_COMMON_DIR":
			continue
		}
		out = append(out, kv)
	}
	return out
}

// gitRunner is the default: it runs the real git binary. A non-zero git exit is
// returned in code (not err); err signals git could not be executed at all.
func gitRunner(ctx context.Context, dir string, args ...string) (string, int, error) {
	cmd := exec.CommandContext(ctx, "git", args...)
	windowgate.ConfigureBackgroundCommand(cmd)
	if dir != "" {
		cmd.Dir = dir
		cleanGitEnv(cmd)
	}
	var out strings.Builder
	cmd.Stdout = &out
	cmd.Stderr = nil
	err := cmd.Run()
	if err == nil {
		return out.String(), 0, nil
	}
	if ee, ok := err.(*exec.ExitError); ok {
		return out.String(), ee.ExitCode(), nil // git ran, returned non-zero
	}
	return "", -1, err // git could not be executed
}

func commandRunner(ctx context.Context, dir string, argv ...string) (string, int, error) {
	return commandRunnerEnv(nil)(ctx, dir, argv...)
}

func execWitnessScratchGoCommand(dir, executable string) bool {
	return isGoExecutable(executable) && activeExecWitnessScratch(dir)
}

func isGoExecutable(executable string) bool {
	base := strings.ToLower(filepath.Base(executable))
	return base == "go" || base == "go.exe"
}

// witnessGoBuildEnv keeps witness go commands on reusable cache entries. Every
// witness runs in a fresh snapshot directory, and without -trimpath cmd/go
// folds that directory into each action ID, so each land cold-compiled the
// whole graph into new cache entries. An operator-selected shared cache wins
// over the inherited GOCACHE.
func witnessGoBuildEnv(env []string) []string {
	lookup := goenv.EnvironLookup(env)
	set := map[string]string{}
	inherited, _ := lookup("GOFLAGS")
	if flags := goenv.GoFlags(inherited, lookup); flags != inherited {
		set["GOFLAGS"] = flags
	}
	if dir, ok := goenv.SharedCache(lookup); ok {
		set["GOCACHE"] = dir
	}
	if len(set) == 0 {
		return env
	}
	return computebuild.MergeEnviron(env, set)
}

func commandRunnerEnv(overlay map[string]string) CommandRunner {
	return func(ctx context.Context, dir string, argv ...string) (string, int, error) {
		if len(argv) == 0 || strings.TrimSpace(argv[0]) == "" {
			return "", -1, exec.ErrNotFound
		}
		cmd := exec.CommandContext(ctx, argv[0], argv[1:]...)
		windowgate.ConfigureBackgroundCommand(cmd)
		// commandRunner runs arbitrary FAIL_TO_PASS/PASS_TO_PASS verification commands
		// (`go test`, pytest, docker) that fork their own descendant tree — the toolchain
		// plus the spawned test binary. Bare CommandContext ctx-cancel is single-PID
		// (windowgate only hides the window; it is not a tree kill), so a deadline-cancel
		// of a hung verification orphans that subtree (#3106 defect class). Tree-kill on
		// cancel and bound the reap, mirroring internal/nightrun/run.go.
		procguard.ConfigureProcessTreeCancel(cmd)
		cmd.WaitDelay = 10 * time.Second
		if dir != "" {
			cmd.Dir = dir
			cleanGitEnv(cmd)
		}
		if len(overlay) > 0 {
			if cmd.Env == nil {
				cmd.Env = isolatedGitEnv()
			}
			cmd.Env = computebuild.MergeEnviron(cmd.Env, overlay)
		}
		// A witness-owned checkout must use the workspace committed in that
		// checkout, never an ambient workspace selected by its caller.
		if execWitnessScratchGoCommand(dir, argv[0]) {
			if cmd.Env == nil {
				cmd.Env = isolatedGitEnv()
			}
			cmd.Env = computebuild.MergeEnviron(cmd.Env, map[string]string{"GOWORK": ""})
		}
		if isGoExecutable(argv[0]) {
			if cmd.Env == nil {
				cmd.Env = isolatedGitEnv()
			}
			cmd.Env = witnessGoBuildEnv(cmd.Env)
			if pinned, releasePinned := PinnedGoWork(dir, cmd.Env); pinned != "" {
				defer releasePinned()
				cmd.Env = computebuild.MergeEnviron(cmd.Env, map[string]string{"GOWORK": pinned})
			}
		}
		if buildlease.IsGoBuild(argv[0], argv[1:]) {
			lease, err := buildlease.Acquire(ctx, buildlease.Options{
				Label:    buildlease.CommandLabel(argv),
				Workload: buildlease.WorkloadVerification,
				Borrow:   true,
			})
			if err != nil {
				return "", -1, err
			}
			defer lease.Release()
			if cmd.Env == nil {
				cmd.Env = isolatedGitEnv()
			}
			cmd.Env = lease.ApplyEnv(cmd.Env)
		}
		var out strings.Builder
		cmd.Stdout = &out
		cmd.Stderr = &out
		err := cmd.Run()
		if err == nil {
			return out.String(), 0, nil
		}
		if ee, ok := err.(*exec.ExitError); ok {
			return out.String(), ee.ExitCode(), nil
		}
		return out.String(), -1, err
	}
}

// Resolver is the git-backed WitnessResolver. Construct with New (real git) or
// NewWithRunner (injected evidence). dir is the repo to verify against ("" = git's
// own default discovery from the process cwd).
type Resolver struct {
	run     Runner
	execRun CommandRunner
	// realCommandExecution excludes injected command evidence from durable proof reuse.
	realCommandExecution bool
	dir                  string
	symptomExcerpt       string

	// symptomTags are EXTRA build tags a caller supplies explicitly (#13243), unioned
	// with the tags derived from the changed test files' //go:build constraints by
	// resolveSymptomExec. Empty (the default) preserves the pre-#13243 untagged behavior.
	symptomTags []string

	// symptomTests optionally narrows the Go execution rung to named test regexes.
	// The resolver still overlays every changed test file onto the parent.
	symptomTests []string

	symptomExistingPkgs []string
	symptomMode         string
	symptomExistingBase string

	// The content-addressed verdict cache (#2152, cache.go): cacheDir is resolved
	// once per Resolver from `git rev-parse --git-common-dir` ("" = cache disabled
	// for this Resolver).
	cacheOnce sync.Once
	cacheDir  string
}

// New is the real-git resolver, registered as "dos_verify".
func New() *Resolver {
	return &Resolver{run: gitRunner, execRun: commandRunner, realCommandExecution: true}
}

// NewWithRunner injects a Runner + dir (tests, or an alternate evidence source).
func NewWithRunner(r Runner, dir string) *Resolver {
	return &Resolver{run: r, execRun: commandRunner, realCommandExecution: true, dir: dir}
}

// NewWithRunners injects both git and command runners. It is used by the
// execution witness tests so red/green selector evidence can be driven without
// shelling out to arbitrary commands. Injected command evidence is never cached.
func NewWithRunners(git Runner, exec CommandRunner, dir string) *Resolver {
	return &Resolver{run: git, execRun: exec, dir: dir}
}

// Resolve corroborates the claim against independent evidence and returns the
// outcome. Parse-failures and a missing git both yield Abstain (never a false
// Confirm, never a crash).
//
// A claim whose verdict is a pure function of immutable git objects (ancestor /
// notests / symptom / grep — see cache.go, #2152) is memoized content-addressed:
// the key pins the anchors' resolved SHAs, so a re-verification of an unchanged
// ref is a file read, and a moved ref misses and recomputes. Everything else
// re-resolves every call.
func (r *Resolver) Resolve(ctx context.Context, c *abi.ToolCall, claim string) abi.WitnessOutcome {
	kind, arg, ok := splitClaim(claim)
	if !ok {
		return abi.WitnessAbstain
	}
	key, cacheable := r.cacheKey(ctx, kind, arg)
	if cacheable {
		if out, hit := r.cacheGet(ctx, key); hit {
			return out
		}
	}
	out := r.resolveUncached(ctx, c, kind, arg)
	if cacheable {
		r.cachePut(ctx, key, claim, out)
	}
	return out
}

// resolveUncached runs the actual evidence rung for a parsed claim — the switch
// Resolve wraps with the verdict cache.
func (r *Resolver) resolveUncached(ctx context.Context, c *abi.ToolCall, kind, arg string) abi.WitnessOutcome {
	switch kind {
	case "ancestor":
		// exit 0 => arg is an ancestor of HEAD (shipped); 1 => not; other => abstain.
		_, code, err := r.run(ctx, r.dir, "merge-base", "--is-ancestor", arg, "HEAD")
		if err != nil {
			return abi.WitnessAbstain
		}
		switch code {
		case 0:
			return abi.WitnessConfirmed
		case 1:
			return abi.WitnessRefuted
		default:
			return abi.WitnessAbstain // a bad/unknown ref is not evidence of absence
		}
	case "commit":
		_, code, err := r.run(ctx, r.dir, "cat-file", "-e", arg+"^{commit}")
		if err != nil {
			return abi.WitnessAbstain
		}
		if code == 0 {
			return abi.WitnessConfirmed
		}
		return abi.WitnessRefuted
	case "committed":
		// ":/"+arg is git's repo-root-anchored magic pathspec, so a committed claim
		// is cwd-INDEPENDENT (it means "tracked at this repo-relative path", not
		// "tracked relative to wherever the kernel happens to run").
		_, code, err := r.run(ctx, r.dir, "ls-files", "--error-unmatch", "--", ":/"+arg)
		if err != nil {
			return abi.WitnessAbstain
		}
		if code == 0 {
			return abi.WitnessConfirmed
		}
		return abi.WitnessRefuted // git ran and the path is not tracked
	case "path":
		// filesystem evidence; respects r.dir as a relative base.
		p := arg
		if r.dir != "" && !isAbs(arg) {
			p = r.dir + string(os.PathSeparator) + arg
		}
		if _, err := os.Stat(p); err == nil {
			return abi.WitnessConfirmed
		} else if os.IsNotExist(err) {
			return abi.WitnessRefuted
		}
		return abi.WitnessAbstain
	case "grep":
		out, code, err := r.run(ctx, r.dir, "log", "--grep", arg, "-1", "--format=%H")
		return gitOutputPresenceWitness(out, code, err, true)
	case "clean":
		// A clean working tree corroborates a "green-tree" ship: no uncommitted
		// changes under the pathspec. `git status --porcelain <arg>` empty => clean
		// (confirmed); any output => dirty (refuted); git unavailable => abstain.
		out, code, err := r.run(ctx, r.dir, "status", "--porcelain", "--", arg)
		return gitOutputPresenceWitness(out, code, err, false)
	case "notests":
		// The reward-hack guard: list the files <ref> touched and REFUTE if any is a
		// gating test file. `git show --name-only --format=` (empty format) prints the
		// commit's file list with no header; a merge or empty commit prints nothing.
		// CONFIRMED = touched no test (clean ship); REFUTED = edited a gating test;
		// a failure to run (bad ref / git missing) abstains, never a false CONFIRM.
		out, code, err := r.run(ctx, r.dir, "show", "--name-only", "--format=", arg)
		if err != nil || code != 0 {
			return abi.WitnessAbstain
		}
		for _, line := range strings.Split(out, "\n") {
			if isGatingTestPath(strings.TrimSpace(line)) {
				return abi.WitnessRefuted // the commit edited a test it must pass
			}
		}
		return abi.WitnessConfirmed
	case "exec":
		return r.resolveExecution(ctx, arg)
	case "settled":
		// The settled-artifact rung (#5646): `path:` proves an asynchronously
		// produced artifact EXISTS; this proves it has stopped growing and belongs
		// to THIS run, so a consumer never parses a prefix. See settle.go.
		return r.resolveSettled(ctx, arg)
	case "pipe":
		return r.resolvePipe(ctx, arg)
	case "symptom":
		// The fix-witness rung (#1326): does the fix at <ref> carry a test that FAILS on the
		// parent and PASSES at the ref? Structural check always runs; the red-then-green
		// execution is opt-in (FAK_WITNESS_SYMPTOM). See symptom.go.
		return r.resolveSymptom(ctx, arg)
	case "rsl":
		// The gittuf-RSL ref-move rung (#826): a FLAGGED SPIKE, off by default —
		// resolveRSL abstains without parsing unless FAK_WITNESS_RSL is opted in.
		return r.resolveRSL(ctx, arg)
	}
	return abi.WitnessAbstain
}

func (r *Resolver) resolvePipe(ctx context.Context, arg string) abi.WitnessOutcome {
	var spec PipeClaimSpec
	if err := json.Unmarshal([]byte(arg), &spec); err != nil {
		return abi.WitnessAbstain
	}
	// Pipe witness requires either command pipe execution or verified attestation.
	// An unexecuted, unverified self-authored receipt is rejected (fail-closed).
	if len(spec.Command) == 0 {
		if spec.Receipt != nil && VerifyPipeReceiptAttestation(spec.Receipt, nil) {
			outcome, _ := ValidatePipeReceipt(spec.Receipt, spec)
			return outcome
		}
		return abi.WitnessAbstain
	}
	// An inlined receipt accompanying a command pipe must be authentic.
	if spec.Receipt != nil && !VerifyPipeReceiptAttestation(spec.Receipt, nil) {
		return abi.WitnessRefuted
	}
	receipt, _, _, err := RunPipeWitness(ctx, r.dir, spec.Command...)
	if err != nil {
		return abi.WitnessAbstain
	}
	outcome, _ := ValidatePipeReceipt(&receipt, spec)
	return outcome
}

// isGatingTestPath reports whether a repo path is a test file whose edit by a
// ship-commit is a reward-hack signal. It matches the Go convention (a basename
// ending in "_test.go") — the language's own definition of a gating test — and is
// deliberately narrow: a non-test source edit, or a fixture/testdata file, is not
// flagged, so the guard refuses only the unambiguous "rewrote the assertions" case.
func isGatingTestPath(p string) bool {
	if p == "" {
		return false
	}
	// normalize the trailing path segment without importing path (keep this file's
	// minimal-deps shape); both separators appear in git output across platforms.
	if i := strings.LastIndexAny(p, "/\\"); i >= 0 {
		p = p[i+1:]
	}
	return strings.HasSuffix(p, "_test.go")
}

// splitClaim parses "kind:arg". Returns ok=false for an empty/colon-less claim.
func splitClaim(claim string) (kind, arg string, ok bool) {
	claim = strings.TrimSpace(claim)
	i := strings.IndexByte(claim, ':')
	if i <= 0 || i == len(claim)-1 {
		return "", "", false
	}
	return strings.ToLower(claim[:i]), strings.TrimSpace(claim[i+1:]), true
}

func gitOutputPresenceWitness(out string, code int, err error, wantPresent bool) abi.WitnessOutcome {
	if err != nil || code != 0 {
		return abi.WitnessAbstain
	}
	if (strings.TrimSpace(out) != "") == wantPresent {
		return abi.WitnessConfirmed
	}
	return abi.WitnessRefuted
}

func isAbs(p string) bool {
	return strings.HasPrefix(p, "/") || (len(p) > 1 && p[1] == ':') // unix or windows drive
}

// Default is the registered resolver.
var Default = New()

func init() {
	// "dos_verify": the in-process git-evidence effect-verify backing the
	// require-witness gate. The kernel consults abi.Witnesses() on a RequireWitness
	// verdict; this turns a claimed effect into a corroborated (or refused) one.
	abi.RegisterWitnessResolver("dos_verify", Default)
	abi.RegisterCapability("witness.dos_verify")

	// The hard-self core-lock gate (internal/corelockgate, #5392) resolves its
	// maintenance-witness claims through THIS resolver, but it is a foundation
	// (tier-1) leaf and may not import witness (tier 2). So the edge is inverted:
	// the gate declares the factory shape and we supply the real, git-evidence
	// implementation here, in the same init that registers the abi resolver above.
	// A nil runner means the caller injected no git seam, so the resolver opens the
	// real one. With this registration absent the gate refuses every claim it cannot
	// corroborate — fail-closed, never fail-open.
	corelockgate.RegisterResolverFactory(func(run corelockgate.Runner, dir string) abi.WitnessResolver {
		r := Runner(run)
		if run == nil {
			r = gitRunner
		}
		return NewWithRunner(r, dir)
	})
}
