package main

import (
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"sort"
	"strings"
	"time"

	"github.com/anthony-chaudhary/fak/internal/branchrole"
	"github.com/anthony-chaudhary/fak/internal/hooks"
	"github.com/anthony-chaudhary/fak/internal/pathutil"
	"github.com/anthony-chaudhary/fak/internal/safesync"
)

const (
	syncExitOK       = 0
	syncExitUsage    = 2
	syncExitRefused  = 3
	syncExitInternal = 4
)

var syncAheadAudit = defaultSyncAheadAudit
var syncWorktree = defaultSyncWorktree
var (
	syncAssess                    = safesync.Assess
	syncSafePush                  = safesync.SafePush
	syncRouteReconciliation       = safesync.RouteReconciliation
	syncBuildReconciliationPacket = safesync.BuildReconciliationPacket
	syncExecutePacket             = safesync.ExecutePacket
	syncHeal                      = safesync.Heal
	syncCaptureSource             = func(repo string) (string, error) { return gitOut(repo, "rev-parse", "HEAD") }
	// syncBranchTip proves the local tip of an explicit --branch target by ref
	// lookup only: no object reads, no fetch, no fallback to the captured HEAD.
	syncBranchTip = func(repo, branch string) (string, error) {
		out, err := gitOut(repo, "rev-parse", "--verify", "refs/heads/"+branch)
		return strings.TrimSpace(out), err
	}
)

// The failure envelope intentionally excludes raw errors and assessment details:
// they can contain arbitrary Git output, paths or caller-supplied credentials.
// Existing stderr diagnostics and exit codes remain the text-mode contract.
type syncReconcileFailure struct {
	Schema          string                           `json:"schema"`
	Error           string                           `json:"error"`
	AssessmentKnown bool                             `json:"assessment_known"`
	Phase           string                           `json:"phase"`
	PhaseEvidence   *safesync.ReconcilePhaseEvidence `json:"phase_evidence,omitempty"`
}

func runSync(stdout, stderr io.Writer, argv []string) int {
	command := "check"
	if len(argv) > 0 {
		switch argv[0] {
		case "check", "apply", "push", "drain", "reconcile", "packet", "execute", "heal":
			command = argv[0]
			argv = argv[1:]
		case "help", "-h", "--help":
			syncUsage(stdout)
			return syncExitOK
		default:
			if !strings.HasPrefix(argv[0], "-") {
				fmt.Fprintf(stderr, "fak sync: unknown command %q (want check, apply, push, drain, reconcile, packet, execute, or heal)\n", argv[0])
				syncUsage(stderr)
				return syncExitUsage
			}
		}
	}

	fs := flag.NewFlagSet("sync "+command, flag.ContinueOnError)
	fs.SetOutput(stderr)
	verbFlagUsage(fs, "sync")
	repo := fs.String("repo", ".", "repo path (default: cwd)")
	remote := fs.String("remote", "origin", "remote name")
	branch := fs.String("branch", "", "branch to sync (default: current branch)")
	sourceCommit := fs.String("source-commit", "", "push: exact ancestor commit for an explicit handoff/... branch; never grants publication authority")
	fetch := fs.Bool("fetch", false, "git fetch <remote> <branch> before assessing")
	fetchDepth := fs.Int("fetch-depth", 0, "check/apply/reconcile: bounded history depth, not a byte cap; requires fetch and base/target pins")
	fetchBase := fs.String("fetch-base", "", "bounded fetch: required original full merge-base object ID")
	fetchTarget := fs.String("fetch-target", "", "bounded fetch: planned immutable remote branch object ID")
	fetchAfterBase := fs.String("fetch-after-base", "", "bounded fetch: optional exact post-fetch merge-base; requires proven advancement from fetch-base and ancestry of HEAD")
	retries := fs.Int("retries", 3, "push: total attempts before giving up on a moving trunk")
	noFetchOnFailure := fs.Bool("no-fetch-on-failure", false, "push: stop on failure without retry/fetch; reconcile exact remote effect separately")
	queueFile := fs.String("queue-file", "", "drain: stranded-commit queue file (default: <repo>/.fak/sync-drain-queue.json)")
	budgetDefault := 60 * time.Second
	budgetHelp := "drain: trunk-green build budget for the window verdict"
	if command == "push" {
		budgetDefault = safesync.DefaultPushVelocityBudget
		budgetHelp = "push: responsiveness budget used for the safety-qualified velocity score"
	}
	if command == "apply" {
		budgetDefault = safesync.DefaultPushVelocityBudget
		budgetHelp = "apply: responsiveness budget used for the effect-qualified velocity score"
	}
	budget := fs.Duration("budget", budgetDefault, budgetHelp)
	quarantineScratch := fs.Bool("quarantine-scratch", true, "shift-left untracked artifact isolation: safely isolate and restore untracked files colliding with incoming fast-forward additions (#10913)")
	asJSON := fs.Bool("json", false, "emit the assessment as JSON")
	dryRun := fs.Bool("dry-run", false, "heal: inspect and report phantom deletions without modifying index or worktree")
	resumeToken := fs.String("resume-token", "", "check: operation-bound token emitted by a blocked PUBLIC_LEAK preflight")
	defaultDev := "main"
	if roles, err := branchrole.Load(""); err == nil && roles.DevelopmentBranch != "" {
		defaultDev = roles.DevelopmentBranch
	}
	goal := fs.String("goal", "publish", fmt.Sprintf("reconcile: target goal: publish (default publish HEAD), publish <sha>, integrate (default integrate origin/%s)", defaultDev))
	applyFlag := fs.Bool("apply", false, "reconcile: execute the selected safe primitive")
	executeFlag := fs.Bool("execute", false, "reconcile: execute reconciliation packet with independent graph readback")
	emitPacket := fs.Bool("emit-packet", false, "reconcile: emit owner-aware reconciliation packet")
	packetFile := fs.String("packet", "", "execute: path to reconciliation packet JSON file")
	sessionFlag := fs.String("session", "", "reconcile: session id for suspended paths")
	var suspendPaths pathList
	fs.Var(&suspendPaths, "suspend-paths", "reconcile: paths to suspend and reapply across integration (repeatable)")
	var conceptFlags conceptUnionFlags
	fs.BoolVar(&conceptFlags.enabled, "concept-union", false, "execute: explicit opt-in to the review-only concept union planner before any write (fail-closed)")
	fs.StringVar(&conceptFlags.baseRef, "concept-base-ref", "", "execute --concept-union: base ref, resolved natively")
	fs.StringVar(&conceptFlags.oursRef, "concept-ours-ref", "", "execute --concept-union: ours ref, resolved natively")
	fs.StringVar(&conceptFlags.theirsRef, "concept-theirs-ref", "", "execute --concept-union: theirs ref, resolved natively")
	fs.StringVar(&conceptFlags.observedBase, "concept-observed-base", "", "execute --concept-union: base tree the packet was read against")
	fs.StringVar(&conceptFlags.observedOurs, "concept-observed-ours", "", "execute --concept-union: ours tree the packet was read against")
	fs.StringVar(&conceptFlags.observedTheirs, "concept-observed-theirs", "", "execute --concept-union: theirs tree the packet was read against")
	fs.StringVar(&conceptFlags.observedIndex, "concept-observed-index", "", "execute --concept-union: index tree the packet was read against")
	fs.StringVar(&conceptFlags.generatorPath, "concept-generator-path", "", "execute --concept-union: generator source path, must match on ours and theirs")
	fs.BoolVar(&conceptFlags.apply, "concept-apply", false, "execute --concept-union: write a clean union plan, commit it as a local merge, then publish it with remote readback (interrupted-state receipt kept)")
	fs.BoolVar(&conceptFlags.ackDebt, "concept-ack-verification-debt", false, "execute --concept-union: acknowledge that required witnesses are deferred; the merge SHA and checks are bound through the native waiver hook before push")
	fs.Var(&conceptFlags.paths, "concept-path", "execute --concept-union: kind:path registration, kind = generated|append-only|source (repeatable)")
	var recheckPaths pathList
	fs.Var(&recheckPaths, "recheck-path", "check: recheck PUBLIC_LEAK only for this repo-relative repair path (repeatable)")
	if err := fs.Parse(argv); err != nil {
		return syncExitUsage
	}
	sourceSpecified := false
	fs.Visit(func(f *flag.Flag) { sourceSpecified = sourceSpecified || f.Name == "source-commit" })
	selectedBranch, normalizedRecheckPaths, exitCode := validateSyncFlags(fs, command, *branch, *sourceCommit, sourceSpecified, *noFetchOnFailure, *fetch, *dryRun, *fetchDepth, *fetchBase, *fetchTarget, *fetchAfterBase, *resumeToken, recheckPaths, conceptFlags, stdout, stderr, *asJSON)
	if exitCode != 0 {
		return exitCode
	}
	recheckPaths = normalizedRecheckPaths

	switch command {
	case "push":
		return runSyncPush(stdout, stderr, *repo, *remote, *branch, *sourceCommit, sourceSpecified, selectedBranch, *retries, *noFetchOnFailure, *asJSON, *budget)
	case "drain":
		repoPath := pathutil.ExpandTilde(*repo)
		qp := *queueFile
		if strings.TrimSpace(qp) == "" {
			qp = filepath.Join(repoPath, ".fak", "sync-drain-queue.json")
		}
		return runSyncDrain(stdout, stderr, syncDrainConfig{
			repo: repoPath, remote: *remote, branch: *branch, queuePath: qp, asJSON: *asJSON, budget: *budget,
		})
	case "reconcile":
		return runSyncReconcile(stdout, stderr, *repo, *remote, *branch, *goal, *sessionFlag, *fetchBase, *fetchAfterBase, *fetchTarget, *applyFlag, *executeFlag, *fetch, *emitPacket, *asJSON, *fetchDepth, suspendPaths)
	case "packet":
		return runSyncPacket(stdout, stderr, *repo, *remote, *branch, *sessionFlag, *fetch, *asJSON, suspendPaths)
	case "execute":
		return runSyncExecute(stdout, stderr, *repo, *remote, *branch, *packetFile, *sessionFlag, *fetch, *asJSON, *budget, suspendPaths, conceptFlags)
	case "heal":
		return runSyncHeal(stdout, stderr, *repo, *dryRun, *asJSON)
	}

	opts := safesync.Options{
		Repo: pathutil.ExpandTilde(*repo), Remote: *remote, Branch: *branch, Fetch: *fetch,
		FetchDepth: *fetchDepth, FetchBase: *fetchBase, FetchAfterBase: *fetchAfterBase, FetchTarget: *fetchTarget,
		ApplyVelocityBudget: *budget, QuarantineScratch: *quarantineScratch,
	}
	var (
		info safesync.Assessment
		err  error
	)
	if command == "apply" {
		info, err = safesync.Apply(context.Background(), opts)
	} else {
		info, err = syncAssess(context.Background(), opts)
	}
	if err != nil {
		fmt.Fprintf(stderr, "fak sync: %v\n", err)
		return syncExitInternal
	}
	if info.State == safesync.StateAhead {
		info = annotateAheadPushAudit(context.Background(), info, pathutil.ExpandTilde(*repo), *remote)
	}
	info = annotateSyncWorktree(context.Background(), info, pathutil.ExpandTilde(*repo))

	var publicLeak *syncPublicLeakPreflight
	if command == "check" {
		repoPath := pathutil.ExpandTilde(*repo)
		expectedToken := syncPublicLeakOperationToken(repoPath, *remote, info)
		if *resumeToken != "" && *resumeToken != expectedToken {
			fmt.Fprintln(stderr, "fak sync: PUBLIC_LEAK resume token does not match this repo, branch, HEAD, and remote target; rerun `fak sync check` to start a new operation")
			return syncExitRefused
		}
		preflight, scanErr := assessSyncPublicLeak(repoPath, *remote, info, recheckPaths)
		if scanErr != nil {
			fmt.Fprintf(stderr, "fak sync: PUBLIC_LEAK preflight: %v\n", scanErr)
			return syncExitInternal
		}
		preflight.ResumeValidated = *resumeToken != ""
		publicLeak = &preflight
	}

	return outputSyncResult(stdout, stderr, command, *asJSON, info, publicLeak, recheckPaths)
}

func validateSyncFlags(fs *flag.FlagSet, command, branch, sourceCommit string, sourceSpecified, noFetchOnFailure, fetch, dryRun bool, fetchDepth int, fetchBase, fetchTarget, fetchAfterBase, resumeToken string, recheckPaths pathList, conceptFlags conceptUnionFlags, stdout, stderr io.Writer, asJSON bool) (string, pathList, int) {
	if !conceptFlags.enabled {
		if stray := conceptStrayFlags(fs); len(stray) > 0 {
			fmt.Fprintf(stderr, "--%s requires --concept-union\n", stray[0])
			return "", nil, syncExitUsage
		}
	}
	selectedBranch := ""
	if sourceSpecified {
		if command != "push" {
			return "", nil, refuseSyncPushSelection(stdout, stderr, asJSON, "SOURCE_COMMIT_UNSUPPORTED", "--source-commit is push-only")
		}
		var err error
		selectedBranch, err = syncHandoffBranch(branch)
		if err != nil {
			return "", nil, refuseSyncPushSelection(stdout, stderr, asJSON, "SOURCE_COMMIT_UNSUPPORTED", err.Error())
		}
		if !syncFullCommitID(sourceCommit) {
			return "", nil, refuseSyncPushSelection(stdout, stderr, asJSON, "SOURCE_COMMIT_INVALID", "source must be one complete lowercase Git object ID, not a ref or revision expression")
		}
	}
	if noFetchOnFailure && command != "push" {
		fmt.Fprintln(stderr, "--no-fetch-on-failure requires push")
		return "", nil, syncExitUsage
	}
	if fetchDepth != 0 || fetchBase != "" || fetchTarget != "" || fetchAfterBase != "" {
		if !fetch || fetchDepth <= 0 || fetchBase == "" || fetchTarget == "" || (command != "check" && command != "apply" && command != "reconcile") {
			fmt.Fprintln(stderr, "bounded fetch requires check/apply/reconcile, --fetch, positive --fetch-depth, --fetch-base and --fetch-target; admit disk lifetime separately")
			return "", nil, syncExitUsage
		}
	}
	if command == "push" && dryRun {
		fmt.Fprintln(stderr, "fak sync push: --dry-run is not supported; no push was attempted")
		return "", nil, syncExitUsage
	}
	if command != "check" && (resumeToken != "" || len(recheckPaths) > 0) {
		fmt.Fprintf(stderr, "fak sync: --resume-token and --recheck-path are check-only options\n")
		return "", nil, syncExitUsage
	}
	normalizedRecheckPaths, normalizeErr := normalizeSyncRecheckPaths(recheckPaths)
	if normalizeErr != nil {
		fmt.Fprintf(stderr, "fak sync: %v\n", normalizeErr)
		return "", nil, syncExitUsage
	}
	return selectedBranch, normalizedRecheckPaths, 0
}

func runSyncPush(stdout, stderr io.Writer, repo, remote, branch, sourceCommit string, sourceSpecified bool, selectedBranch string, retries int, noFetchOnFailure, asJSON bool, budget time.Duration) int {
	if err := validatePushVelocityBudget(budget); err != nil {
		fmt.Fprintf(stderr, "fak sync: %v\n", err)
		return syncExitUsage
	}
	repoPath := pathutil.ExpandTilde(repo)
	sourceSHA, err := syncCaptureSource(repoPath)
	if err != nil || strings.TrimSpace(sourceSHA) == "" {
		fmt.Fprintf(stderr, "fak sync: capture push source: %v\n", err)
		return syncExitInternal
	}
	pushBranch := branch
	if sourceSpecified {
		if reason, err := validateSyncPushSource(repoPath, sourceCommit, strings.TrimSpace(sourceSHA), selectedBranch); err != nil {
			return refuseSyncPushSelection(stdout, stderr, asJSON, reason, err.Error())
		}
		sourceSHA, pushBranch = sourceCommit, selectedBranch
	} else if rawBranch := strings.TrimSpace(branch); rawBranch != "" {
		pushBranch = strings.TrimPrefix(rawBranch, "refs/heads/")
		tip, tipErr := syncBranchTip(repoPath, pushBranch)
		if tipErr != nil {
			return refuseSyncPushSelection(stdout, stderr, asJSON, "SOURCE_BRANCH_UNAVAILABLE",
				fmt.Sprintf("cannot prove the local tip of branch %q: %v; no publication attempted", pushBranch, tipErr))
		}
		if !syncFullCommitID(tip) {
			return refuseSyncPushSelection(stdout, stderr, asJSON, "SOURCE_BRANCH_UNAVAILABLE",
				fmt.Sprintf("branch %q did not resolve to a complete object ID; no publication attempted", pushBranch))
		}
		sourceSHA = tip
	}
	syncDuplicateFixAdvisory(stderr, repoPath, remote, pushBranch)
	res, err := syncSafePush(context.Background(), safesync.PushOptions{
		Repo: repoPath, Remote: remote, Branch: pushBranch,
		SourceRef: strings.TrimSpace(sourceSHA), TargetRef: syncTargetRef(pushBranch),
		MaxRetries: retries, NoFetchOnFailure: noFetchOnFailure, VelocityBudget: budget,
	})
	res = annotatePushWorktree(context.Background(), res, repoPath)
	if err != nil {
		if asJSON {
			if writeErr := writeIndentedJSON(stdout, res); writeErr != nil {
				fmt.Fprintf(stderr, "fak sync: %v\n", writeErr)
				return syncExitInternal
			}
		} else {
			renderSyncPush(stdout, res)
		}
		fmt.Fprintf(stderr, "fak sync: %v\n", err)
		return syncExitInternal
	}
	if asJSON {
		if err := writeIndentedJSON(stdout, res); err != nil {
			fmt.Fprintf(stderr, "fak sync: %v\n", err)
			return syncExitInternal
		}
	} else {
		renderSyncPush(stdout, res)
	}
	if res.Pushed {
		return syncExitOK
	}
	return syncExitRefused
}

func runSyncReconcile(stdout, stderr io.Writer, repo, remote, branch, goal, sessionFlag, fetchBase, fetchAfterBase, fetchTarget string, applyFlag, executeFlag, fetch, emitPacket, asJSON bool, fetchDepth int, suspendPaths pathList) int {
	repoPath := pathutil.ExpandTilde(repo)
	sess := strings.TrimSpace(sessionFlag)
	if sess == "" {
		sess = firstNonEmpty(os.Getenv("CLAUDE_CODE_SESSION_ID"), os.Getenv("FAK_SESSION_ID"), "sync-reconcile")
	}
	opts := safesync.ReconcileOptions{
		Repo: repoPath, Remote: remote, Branch: branch, Goal: goal,
		Apply: applyFlag, Execute: executeFlag, Fetch: fetch, FetchDepth: fetchDepth,
		FetchBase: fetchBase, FetchAfterBase: fetchAfterBase, FetchTarget: fetchTarget,
		SuspendPaths: suspendPaths, Session: sess, EmitPacket: emitPacket || executeFlag,
	}
	assessment, err := syncRouteReconciliation(context.Background(), opts)
	if err != nil {
		fmt.Fprintf(stderr, "fak sync reconcile: %v\n", err)
		if asJSON {
			report := syncReconcileFailure{
				Schema: "fak.sync.reconcile.error.v1", Error: "RECONCILE_FAILED",
				AssessmentKnown: assessment.Schema == safesync.ReconcileSchema, Phase: "unknown",
			}
			if evidence := assessment.PhaseEvidence; evidence != nil && len(evidence.Phases) > 0 {
				report.PhaseEvidence = evidence
				report.Phase = evidence.Phases[len(evidence.Phases)-1].Phase
			}
			if writeErr := writeIndentedJSON(stdout, report); writeErr != nil {
				fmt.Fprintf(stderr, "fak sync: %v\n", writeErr)
			}
		}
		return syncExitInternal
	}
	if asJSON {
		if err := writeIndentedJSON(stdout, assessment); err != nil {
			fmt.Fprintf(stderr, "fak sync: %v\n", err)
			return syncExitInternal
		}
	} else {
		renderSyncReconcile(stdout, assessment)
	}
	if executeFlag {
		if assessment.ExecuteReceipt != nil && assessment.ExecuteReceipt.Status == safesync.ExecuteStatusExecuted {
			return syncExitOK
		}
		return syncExitRefused
	}
	if applyFlag {
		if assessment.Route == safesync.RouteNoop || assessment.Applied {
			return syncExitOK
		}
		return syncExitRefused
	}
	if assessment.OK {
		return syncExitOK
	}
	return syncExitRefused
}

func runSyncPacket(stdout, stderr io.Writer, repo, remote, branch, sessionFlag string, fetch, asJSON bool, suspendPaths pathList) int {
	repoPath := pathutil.ExpandTilde(repo)
	sess := strings.TrimSpace(sessionFlag)
	if sess == "" {
		sess = firstNonEmpty(os.Getenv("CLAUDE_CODE_SESSION_ID"), os.Getenv("FAK_SESSION_ID"), "sync-packet")
	}
	pkt, err := syncBuildReconciliationPacket(context.Background(), safesync.PacketOptions{
		Repo: repoPath, Remote: remote, Branch: branch, Fetch: fetch, Session: sess, SuspendPaths: suspendPaths,
	})
	if err != nil {
		fmt.Fprintf(stderr, "fak sync packet: %v\n", err)
		return syncExitInternal
	}
	if asJSON {
		if err := writeIndentedJSON(stdout, pkt); err != nil {
			fmt.Fprintf(stderr, "fak sync: %v\n", err)
			return syncExitInternal
		}
	} else {
		renderSyncPacket(stdout, pkt)
	}
	if pkt.Dispatchable {
		return syncExitOK
	}
	return syncExitRefused
}

func runSyncExecute(stdout, stderr io.Writer, repo, remote, branch, packetFile, sessionFlag string, fetch, asJSON bool, budget time.Duration, suspendPaths pathList, conceptFlags conceptUnionFlags) int {
	repoPath := pathutil.ExpandTilde(repo)
	var pkt *safesync.ReconciliationPacket
	if packetFile != "" {
		var data []byte
		var err error
		if packetFile == "-" {
			data, err = io.ReadAll(os.Stdin)
		} else {
			data, err = os.ReadFile(pathutil.ExpandTilde(packetFile))
		}
		if err != nil {
			fmt.Fprintf(stderr, "fak sync execute: read packet file: %v\n", err)
			return syncExitInternal
		}
		pkt = &safesync.ReconciliationPacket{}
		if err := json.Unmarshal(data, pkt); err != nil {
			fmt.Fprintf(stderr, "fak sync execute: unmarshal packet: %v\n", err)
			return syncExitInternal
		}
	} else {
		sess := strings.TrimSpace(sessionFlag)
		if sess == "" {
			sess = firstNonEmpty(os.Getenv("CLAUDE_CODE_SESSION_ID"), os.Getenv("FAK_SESSION_ID"), "sync-execute")
		}
		var err error
		pkt, err = syncBuildReconciliationPacket(context.Background(), safesync.PacketOptions{
			Repo: repoPath, Remote: remote, Branch: branch, Fetch: fetch, Session: sess, SuspendPaths: suspendPaths,
		})
		if err != nil {
			fmt.Fprintf(stderr, "fak sync execute: build packet: %v\n", err)
			return syncExitInternal
		}
	}
	if conceptFlags.enabled {
		safesync.MarkConceptPacket(pkt)
	}
	receipt, err := syncExecutePacket(context.Background(), pkt, safesync.ExecuteOptions{
		Repo: repoPath, Remote: remote, Branch: branch, WriterLeaseTTL: safesync.DefaultWriterLeaseTTL,
		PushVelocityBudget: budget, SuspendPaths: suspendPaths, ConceptUnion: conceptFlags.input(repoPath),
		ConceptApply: conceptFlags.enabled && conceptFlags.apply, VerificationWaiver: conceptFlags.verificationWaiver(repoPath, stderr),
	})
	if asJSON {
		if receipt != nil {
			if writeErr := writeIndentedJSON(stdout, receipt); writeErr != nil {
				fmt.Fprintf(stderr, "fak sync: %v\n", writeErr)
				return syncExitInternal
			}
		} else {
			errMsg := ""
			if err != nil {
				errMsg = err.Error()
			}
			if writeErr := writeIndentedJSON(stdout, map[string]string{"error": errMsg}); writeErr != nil {
				fmt.Fprintf(stderr, "fak sync: %v\n", writeErr)
				return syncExitInternal
			}
		}
	} else {
		renderSyncExecute(stdout, receipt, err)
	}
	if err != nil || receipt == nil || receipt.Status != safesync.ExecuteStatusExecuted {
		return syncExitRefused
	}
	return syncExitOK
}

func runSyncHeal(stdout, stderr io.Writer, repo string, dryRun, asJSON bool) int {
	repoPath := pathutil.ExpandTilde(repo)
	res, err := syncHeal(context.Background(), safesync.HealOptions{Repo: repoPath, DryRun: dryRun})
	if err != nil {
		if asJSON {
			_ = writeIndentedJSON(stdout, map[string]string{"error": err.Error()})
		}
		fmt.Fprintf(stderr, "fak sync heal: %v\n", err)
		return syncExitInternal
	}
	if asJSON {
		if err := writeIndentedJSON(stdout, res); err != nil {
			fmt.Fprintf(stderr, "fak sync: %v\n", err)
			return syncExitInternal
		}
	} else {
		printSyncHeal(stdout, res)
	}
	if res.OK {
		return syncExitOK
	}
	return syncExitRefused
}

func outputSyncResult(stdout, stderr io.Writer, command string, asJSON bool, info safesync.Assessment, publicLeak *syncPublicLeakPreflight, recheckPaths []string) int {
	if asJSON {
		var report any = info
		if publicLeak != nil {
			r := syncCheckReport{Assessment: info}
			// Emit timing only when real measurements are attached; absent timing keeps the report deterministic.
			if publicLeak.Timing != (hooks.PublicLeakTreeTiming{}) {
				r.PublicLeakTiming = &publicLeak.Timing
			}
			if len(publicLeak.Findings) > 0 || len(recheckPaths) > 0 || publicLeak.ResumeValidated {
				r.PublicLeak = publicLeak
			}
			report = r
		}
		if err := writeIndentedJSON(stdout, report); err != nil {
			fmt.Fprintf(stderr, "fak sync: %v\n", err)
			return syncExitInternal
		}
	} else {
		renderSync(stdout, command, info)
		if publicLeak != nil && (len(publicLeak.Findings) > 0 || len(recheckPaths) > 0 || publicLeak.ResumeValidated) {
			renderSyncPublicLeak(stdout, *publicLeak)
		}
	}

	// A targeted recheck answers only whether the named repair paths are now clean. It
	// deliberately does not reinterpret the branch-sync state; the emitted resume command
	// performs a fresh whole-candidate scan before returning to the original operation.
	if command == "check" && len(recheckPaths) > 0 {
		if publicLeak != nil && publicLeak.BlockingCount > 0 {
			return syncExitRefused
		}
		return syncExitOK
	}
	if publicLeak != nil && publicLeak.BlockingCount > 0 {
		return syncExitRefused
	}

	if info.State == safesync.StateInSync {
		return syncExitOK
	}
	if command == "apply" {
		if info.Applied {
			return syncExitOK
		}
		return syncExitRefused
	}
	if info.OK {
		return syncExitOK
	}
	return syncExitRefused
}

// syncHandoffBranch confines the optional source selector to topic handoffs.
// Trunk hooks still have HEAD-based rungs; selected-source trunk publication is
// deliberately unsupported until every such guard is independently source-bound.
func syncHandoffBranch(raw string) (string, error) {
	if raw == "" || raw != strings.TrimSpace(raw) {
		return "", fmt.Errorf("source selection requires an explicit handoff/... branch")
	}
	branch := strings.TrimPrefix(raw, "refs/heads/")
	if !strings.HasPrefix(branch, "handoff/") || len(branch) == len("handoff/") {
		return "", fmt.Errorf("source selection supports only handoff/... branches, not trunk or other destinations")
	}
	return branch, nil
}

func syncFullCommitID(value string) bool {
	if len(value) != 40 && len(value) != 64 {
		return false
	}
	for _, c := range value {
		if !(c >= '0' && c <= '9') && !(c >= 'a' && c <= 'f') {
			return false
		}
	}
	return true
}

// validateSyncPushSource is read-only. No fetch, replacement-object view,
// checkout or fallback may turn an unproved source into a publication request.
func validateSyncPushSource(repo, source, capturedHead, branch string) (string, error) {
	if !syncFullCommitID(capturedHead) {
		return "SOURCE_COMMIT_UNAVAILABLE", fmt.Errorf("captured HEAD is not a complete object ID")
	}
	if _, err := gitOut(repo, "check-ref-format", "refs/heads/"+branch); err != nil {
		return "SOURCE_COMMIT_INVALID", fmt.Errorf("handoff branch is not a valid literal Git branch")
	}
	globals := []string{"--no-lazy-fetch", "--no-replace-objects"}
	read := func(_ bool, args ...string) (string, error) {
		out, err := gitOut(repo, append(append([]string(nil), globals...), args...)...)
		return strings.TrimSpace(out), err
	}
	if _, err := read(false, "version"); err != nil {
		var exit *exec.ExitError
		if !errors.As(err, &exit) || exit.ExitCode() != 129 {
			return "SOURCE_COMMIT_UNAVAILABLE", fmt.Errorf("read-only object validation is unavailable")
		}
		// Older Git lacks --no-lazy-fetch. Reuse the existing native proof:
		// no promisor config/pack means these object reads cannot hydrate.
		globals = globals[1:]
		if !prepushCannotLazyFetch(read, repo) {
			return "SOURCE_COMMIT_UNAVAILABLE", fmt.Errorf("Git cannot disable lazy fetch for this repository; no publication attempted")
		}
	}
	kind, err := read(true, "cat-file", "-t", source)
	if err != nil || strings.TrimSpace(kind) != "commit" {
		return "SOURCE_COMMIT_UNAVAILABLE", fmt.Errorf("selected source is not a readable commit object")
	}
	if _, err := read(false, "merge-base", "--is-ancestor", source, capturedHead); err != nil {
		return "SOURCE_COMMIT_NOT_ANCESTOR", fmt.Errorf("selected source is not proved an ancestor of captured HEAD; no publication attempted")
	}
	return "", nil
}

func refuseSyncPushSelection(stdout, stderr io.Writer, asJSON bool, reason, detail string) int {
	if asJSON {
		if err := writeIndentedJSON(stdout, safesync.PushResult{Reason: reason, Detail: detail}); err != nil {
			fmt.Fprintf(stderr, "fak sync: %v\n", err)
			return syncExitInternal
		}
	} else {
		fmt.Fprintf(stderr, "fak sync: %s: %s\n", reason, detail)
	}
	return syncExitRefused
}

func syncTargetRef(branch string) string {
	branch = strings.TrimSpace(branch)
	if branch == "" {
		return ""
	}
	return "refs/heads/" + branch
}

func syncUsage(w io.Writer) {
	fmt.Fprint(w, `usage:
  fak sync [check]   [--repo DIR] [--remote origin] [--branch B] [--fetch] [--json]
                        [--recheck-path PATH ...] [--resume-token TOKEN]
  fak sync apply     [--repo DIR] [--remote origin] [--branch B] [--fetch] [--json]
  fak sync push      [--repo DIR] [--remote origin] [--branch B] [--retries N] [--budget 5s] [--json]
                        [--source-commit FULL_OID --branch handoff/NAME]
  fak sync drain     [--repo DIR] [--remote origin] [--branch B] [--queue-file F] [--budget D] [--json]
  fak sync reconcile [--repo DIR] [--remote origin] [--branch B] [--goal G] [--apply] [--fetch] [--json] [--emit-packet] [--execute]
  fak sync packet    [--repo DIR] [--remote origin] [--branch B] [--fetch] [--json]
  fak sync execute   [--packet FILE] [--repo DIR] [--remote origin] [--branch B] [--json]
  fak sync heal      [--repo DIR] [--dry-run] [--json]

Safe shared-trunk git for dirty worktrees. check is read-only except for optional
--fetch. It runs PUBLIC_LEAK before commit time, classifies candidate findings against
the remote baseline, and emits collision-safe repair slices, a targeted recheck, and an
operation-bound resume token. A resume always reruns the whole gate; the token cannot
bypass or soften it. apply runs the fast-forward only when every path Git would write is clean at
HEAD or already byte-identical to the remote-tracking version. push pushes the branch
and retries a TRANSIENT non-fast-forward race (a peer landed between fetch and push,
but HEAD already contains origin); on a genuine behind/diverged state it stops with a
clear integrate-then-push next step. With an explicit --branch B the pinned source is B's local tip, proved once before transport and refused as SOURCE_BRANCH_UNAVAILABLE when it cannot be proved; without --branch the captured HEAD publishes to the current branch. Its velocity evidence scores only a published
safe push against the declared --budget; refusals/errors retain timing but are UNSCORED.
The optional --source-commit pins a readable full commit that is already an ancestor
of the captured HEAD, and requires an explicit handoff/... destination (the fully
qualified refs/heads/handoff/... spelling is also accepted). It does not change HEAD,
ownership, hook settings or authorization. Non-HEAD trunk publication is unsupported;
omitting the selector keeps the existing captured-HEAD behavior. Refusals never fall
back to HEAD, and an existing publication denial still requires its original approval.
apply uses only git merge --ff-only
--no-autostash --no-overwrite-ignore against the immutable SHA that check assessed;
a last-moment worktree change is a refusal, never pre-cleaned. drain is the release valve for commits stranded by
a red-trunk push refusal: it queues the ahead commits, polls the trunk-green quiescent
window (reusing the pre-push build witness), flushes in one push when green, and backs
off — not blind-retries — while red. reconcile is the typed shared-trunk reconciliation
router that inspects repo state and routes to a safe primitive (ROUTE_NOOP, ROUTE_PUSH,
ROUTE_APPLY, ROUTE_HOLD_DIRTY_COLLISION, ROUTE_SUPERSET_MERGE, ROUTE_DISJOINT_INTEGRATE,
ROUTE_RECONCILE_PACKET, ROUTE_HOLD_MERGE_ACTIVE, ROUTE_DRAIN). heal restores missing
files from HEAD that were deleted in the index or working tree, un-stages phantom
deletions in .git/index, and refreshes the index while strictly preserving uncommitted edits
in existing dirty files. None of these run git pull, stash, reset --hard,
clean, add, a non-fast-forward merge, or --force.
`)
}

func printSyncHeal(w io.Writer, res safesync.HealResult) {
	prefix := "fak sync heal:"
	if res.DryRun {
		prefix = "fak sync heal (dry-run):"
	}
	if res.HealedCount == 0 {
		fmt.Fprintf(w, "%s %s\n", prefix, res.Message)
	} else if res.DryRun {
		fmt.Fprintf(w, "%s found %d phantom deletion(s) to heal (%d un-staged, %d staged)\n",
			prefix, res.HealedCount, len(res.UnstagedDeleted), len(res.StagedDeleted))
	} else {
		fmt.Fprintf(w, "%s restored %d missing file(s) from HEAD (un-staged %d phantom deletion(s))\n",
			prefix, res.HealedCount, len(res.StagedDeleted))
	}
	if len(res.RestoredFiles) > 0 {
		for _, f := range res.RestoredFiles {
			fmt.Fprintf(w, "  restored: %s\n", f)
		}
	}
	if len(res.PreservedDirty) > 0 {
		fmt.Fprintf(w, "  preserved dirty files: %s\n", pathPreview(res.PreservedDirty, 5))
	}
}

func renderSyncReconcile(w io.Writer, info safesync.ReconcileAssessment) {
	switch info.Route {
	case safesync.RouteNoop:
		fmt.Fprintf(w, "[%s] in sync: %s\n", info.Route, info.Reason)
	case safesync.RoutePush:
		fmt.Fprintf(w, "[%s] ahead: %s\n", info.Route, info.Reason)
		if info.Primitive != "" {
			fmt.Fprintf(w, "  primitive: %s\n", info.Primitive)
		}
	case safesync.RouteApply:
		fmt.Fprintf(w, "[%s] behind: %s\n", info.Route, info.Reason)
		if info.Primitive != "" {
			fmt.Fprintf(w, "  primitive: %s\n", info.Primitive)
		}
	case safesync.RouteHoldDirtyCollision:
		fmt.Fprintf(w, "[%s] behind: %s\n", info.Route, info.Detail)
		if info.Reason != "" {
			fmt.Fprintf(w, "  reason: %s\n", info.Reason)
		}
		if len(info.CollidingPaths) > 0 {
			fmt.Fprintf(w, "  colliding: %s\n", pathPreview(info.CollidingPaths, 5))
		}
	case safesync.RouteSupersetMerge:
		fmt.Fprintf(w, "[%s] diverged: %s\n", info.Route, info.Reason)
		if info.Primitive != "" {
			fmt.Fprintf(w, "  primitive: %s\n", info.Primitive)
		}
	case safesync.RouteDisjointIntegrate:
		fmt.Fprintf(w, "[%s] diverged: %s\n", info.Route, info.Detail)
		if info.Primitive != "" {
			fmt.Fprintf(w, "  primitive: %s\n", info.Primitive)
		}
	case safesync.RouteReconcilePacket:
		fmt.Fprintf(w, "[%s] diverged: %s\n", info.Route, info.Detail)
		if info.Reason != "" {
			fmt.Fprintf(w, "  reason: %s\n", info.Reason)
		}
		if len(info.CollidingPaths) > 0 {
			fmt.Fprintf(w, "  conflicts: %s\n", pathPreview(info.CollidingPaths, 5))
		}
	case safesync.RouteHoldMergeActive:
		fmt.Fprintf(w, "[%s] merge active: %s\n", info.Route, info.Detail)
		if info.Reason != "" {
			fmt.Fprintf(w, "  reason: %s\n", info.Reason)
		}
	case safesync.RouteDrain:
		fmt.Fprintf(w, "[%s] contention: %s\n", info.Route, info.Detail)
		if info.Reason != "" {
			fmt.Fprintf(w, "  reason: %s\n", info.Reason)
		}
		if info.Primitive != "" {
			fmt.Fprintf(w, "  primitive: %s\n", info.Primitive)
		}
	default:
		fmt.Fprintf(w, "[%s] %s: %s\n", info.Route, info.State, info.Reason)
	}

	if info.Head != "" && info.Target != "" {
		fmt.Fprintf(w, "  HEAD: %s  Target: %s (%s)\n", short(info.Head), short(info.Target), info.TargetRef)
	}
	if info.Execution != nil {
		status := "FAILED"
		if info.Execution.Success {
			status = "SUCCESS"
		}
		fmt.Fprintf(w, "  execution: [%s] primitive %q\n", status, info.Execution.Primitive)
		if info.Execution.NewHead != "" {
			fmt.Fprintf(w, "    new HEAD: %s\n", short(info.Execution.NewHead))
		}
		if info.Execution.Detail != "" {
			fmt.Fprintf(w, "    detail: %s\n", info.Execution.Detail)
		}
		if info.Execution.Error != "" {
			fmt.Fprintf(w, "    error: %s\n", info.Execution.Error)
		}
	}
	if info.Park != nil {
		fmt.Fprintf(w, "  park: session=%s status=%s (%d selected paths, %d effects)\n", info.Park.Session, info.Park.Status, len(info.Park.SelectedPaths), len(info.Park.Effects))
	}
	if info.ExecuteReceipt != nil {
		fmt.Fprintf(w, "  execute: status=%s pushed=%v new_head=%s\n", info.ExecuteReceipt.Status, info.ExecuteReceipt.Pushed, short(info.ExecuteReceipt.NewHEAD))
	}
	if info.Packet != nil {
		fmt.Fprintln(w)
		renderSyncPacket(w, info.Packet)
	}
}

func renderSyncExecute(w io.Writer, receipt *safesync.ExecutionReceipt, err error) {
	if receipt == nil {
		if err != nil {
			fmt.Fprintf(w, "[FAILED] execution error: %v\n", err)
		}
		return
	}
	switch receipt.Status {
	case safesync.ExecuteStatusExecuted:
		fmt.Fprintf(w, "[%s] reconciliation packet executed: new HEAD %s (target %s)\n", receipt.Status, short(receipt.NewHEAD), short(receipt.TargetSHA))
		fmt.Fprintf(w, "  pushed: %v, local commits contained: %v, peer bytes preserved: %v\n", receipt.Pushed, receipt.LocalCommitsContained, receipt.PeerBytesPreserved)
	case safesync.ExecuteStatusRefused:
		fmt.Fprintf(w, "[%s] reconciliation packet refused: %s\n", receipt.Status, receipt.Reason)
		if receipt.Detail != "" {
			fmt.Fprintf(w, "  detail: %s\n", receipt.Detail)
		}
	default:
		fmt.Fprintf(w, "[%s] reconciliation packet execution: %s\n", receipt.Status, receipt.Reason)
		if receipt.Detail != "" {
			fmt.Fprintf(w, "  detail: %s\n", receipt.Detail)
		}
		if err != nil {
			fmt.Fprintf(w, "  error: %v\n", err)
		}
	}
}

func renderSyncPacket(w io.Writer, pkt *safesync.ReconciliationPacket) {
	if pkt == nil {
		return
	}
	fmt.Fprintf(w, "[%s] reconciliation packet\n", pkt.Schema)
	fmt.Fprintf(w, "  disposition:  %s (dispatchable: %v)\n", pkt.Disposition, pkt.Dispatchable)
	fmt.Fprintf(w, "  head:         %s\n", short(pkt.LocalHead))
	fmt.Fprintf(w, "  target:       %s (%s)\n", pkt.TargetRef, short(pkt.TargetSHA))
	if pkt.MergeBase != "" {
		fmt.Fprintf(w, "  merge base:   %s\n", short(pkt.MergeBase))
	}
	fmt.Fprintf(w, "  preview:      clean=%v superset=%v conflicts=%d\n", pkt.MergePreview.Clean, pkt.MergePreview.Superset, len(pkt.MergePreview.Conflicts))
	for _, c := range pkt.MergePreview.Conflicts {
		fmt.Fprintf(w, "    conflict: %s\n", c)
	}
	if len(pkt.LocalCommits) > 0 {
		fmt.Fprintf(w, "  local commits (%d):\n", len(pkt.LocalCommits))
		for _, c := range pkt.LocalCommits {
			fmt.Fprintf(w, "    - %s %s (%s)\n", short(c.SHA), c.Subject, strings.Join(c.Paths, ", "))
		}
	}
	if len(pkt.RemoteCommits) > 0 {
		fmt.Fprintf(w, "  remote commits (%d):\n", len(pkt.RemoteCommits))
		for _, c := range pkt.RemoteCommits {
			fmt.Fprintf(w, "    - %s %s (%s)\n", short(c.SHA), c.Subject, strings.Join(c.Paths, ", "))
		}
	}
	if len(pkt.DirtyPaths) > 0 {
		fmt.Fprintf(w, "  dirty paths (%d):\n", len(pkt.DirtyPaths))
		for _, p := range pkt.DirtyPaths {
			fmt.Fprintf(w, "    - %s\n", p)
		}
	}
	if len(pkt.PathOwnership) > 0 {
		fmt.Fprintf(w, "  path ownership (%d):\n", len(pkt.PathOwnership))
		keys := make([]string, 0, len(pkt.PathOwnership))
		for k := range pkt.PathOwnership {
			keys = append(keys, k)
		}
		sort.Strings(keys)
		for _, k := range keys {
			owner := pkt.PathOwnership[k]
			status := "inactive"
			if owner.Active {
				status = "active"
			}
			details := []string{fmt.Sprintf("lane=%s", owner.Lane), fmt.Sprintf("status=%s", status)}
			if owner.Owner != "" {
				details = append(details, fmt.Sprintf("owner=%s", owner.Owner))
			}
			if owner.SessionID != "" {
				details = append(details, fmt.Sprintf("session=%s", owner.SessionID))
			}
			fmt.Fprintf(w, "    - %s: %s\n", k, strings.Join(details, " "))
		}
	}
	if len(pkt.RequiredWitnesses) > 0 {
		fmt.Fprintf(w, "  required witnesses: %s\n", strings.Join(pkt.RequiredWitnesses, ", "))
	}
}

// renderSyncPush is the human view of a SafePush outcome.
func renderSyncPush(w io.Writer, res safesync.PushResult) {
	if res.Pushed {
		attempts := "1 attempt"
		if res.Attempts != 1 {
			attempts = fmt.Sprintf("%d attempts", res.Attempts)
		}
		fmt.Fprintf(w, "pushed %s -> %s/%s (%s)\n", res.Branch, res.Remote, res.Branch, attempts)
		renderSyncPushVelocity(w, res.Velocity)
		renderWorktree(w, res.Worktree)
		return
	}
	label := "REFUSED"
	if res.Reason == safesync.PushReasonInternal {
		label = "ERROR"
	}
	fmt.Fprintf(w, "[%s] not pushed (%s): %s\n", label, res.Reason, res.Detail)
	renderSyncPushVelocity(w, res.Velocity)
	renderWorktree(w, res.Worktree)
}

func renderSync(w io.Writer, command string, info safesync.Assessment) {
	defer func() {
		if command == "apply" {
			renderSyncApplyVelocity(w, info.ApplyVelocity)
		}
	}()
	switch info.State {
	case safesync.StateInSync:
		fmt.Fprintln(w, "in sync: local branch already matches the remote; nothing to do")
		renderSyncWorktree(w, info)
	case safesync.StateAhead:
		fmt.Fprintf(w, "%s: %s\n", info.State, info.Reason)
		if info.PushAudit != nil && !info.PushAudit.OK {
			fmt.Fprintf(w, "  pre-push audit: BLOCKED (%d residual claim(s) in %s)\n", len(info.PushAudit.Residuals), info.PushAudit.Range)
			for _, r := range info.PushAudit.Residuals {
				subject := r.Subject
				if subject == "" {
					subject = "(subject unavailable)"
				}
				fmt.Fprintf(w, "    RESIDUAL  %s  %s  %s\n", short(r.SHA), r.Witness, subject)
				if r.Reason != "" {
					fmt.Fprintf(w, "              %s\n", r.Reason)
				}
			}
		}
		renderSyncWorktree(w, info)
	case safesync.StateDiverged, safesync.StateNoRemoteRef:
		fmt.Fprintf(w, "%s: %s\n", info.State, info.Reason)
		renderSyncWorktree(w, info)
	case safesync.StateBehind:
		status := "REFUSED"
		if info.Applied {
			status = "applied"
		} else if info.OK && command == "check" {
			status = "SAFE"
		}
		fmt.Fprintf(w, "[%s] behind %s: %d fast-forward path(s), %d identical, %d divergent\n",
			status, info.TargetRef, info.WriteCount, len(info.Identical), len(info.Divergent))
		if info.Reason != "" {
			fmt.Fprintf(w, "  %s\n", info.Reason)
		}
		for _, e := range info.Divergent {
			fmt.Fprintf(w, "    DIVERGES  %s  %s\n", e.Status, e.Path)
		}
		if !info.Applied && len(info.Divergent) > 0 {
			fmt.Fprintln(w, "  remedy: suspend divergent local paths across integration via `fak sync reconcile --goal integrate --apply` or `fak wip park`, then re-apply; never `git stash` or `git pull` on shared trunk")
		}
		if info.Applied {
			fmt.Fprintf(w, "  HEAD -> %s (novel local work on other paths preserved)\n", short(info.NewHead))
		}
		if info.Quarantine != nil && info.Quarantine.QuarantinedCount > 0 {
			fmt.Fprintf(w, "  quarantine: %d untracked file(s) isolated (%d identical verified, %d restored, %d relocated)\n",
				info.Quarantine.QuarantinedCount, info.Quarantine.IdenticalCount, info.Quarantine.RestoredCount, info.Quarantine.RelocatedCount)
		}
		renderSyncWorktree(w, info)
	default:
		fmt.Fprintf(w, "%s: %s\n", info.State, info.Reason)
		renderSyncWorktree(w, info)
	}
}

func renderSyncWorktree(w io.Writer, info safesync.Assessment) {
	renderWorktree(w, info.Worktree)
}

func renderWorktree(w io.Writer, wt *safesync.Worktree) {
	if wt == nil || !wt.Dirty {
		return
	}
	fmt.Fprintf(w, "worktree dirty: %d path(s) across %d lane(s), %d no-lane, %d junk\n",
		wt.TotalDirty, wt.Lanes, wt.NoLane, wt.Junk)
	if len(wt.JunkPaths) > 0 {
		fmt.Fprintf(w, "  junk: %s\n", pathPreview(wt.JunkPaths, 5))
	}
	if wt.NextAction != "" {
		fmt.Fprintf(w, "  next: %s\n", wt.NextAction)
	}
}

func pathPreview(paths []string, limit int) string {
	if limit <= 0 || len(paths) <= limit {
		return strings.Join(paths, ", ")
	}
	return fmt.Sprintf("%s, +%d more", strings.Join(paths[:limit], ", "), len(paths)-limit)
}

func annotateSyncWorktree(ctx context.Context, info safesync.Assessment, repo string) safesync.Assessment {
	wt := lookupSyncWorktree(ctx, repo)
	if wt == nil {
		return info
	}
	info.Worktree = wt
	return info
}

func annotatePushWorktree(ctx context.Context, res safesync.PushResult, repo string) safesync.PushResult {
	wt := lookupSyncWorktree(ctx, repo)
	if wt == nil {
		return res
	}
	res.Worktree = wt
	return res
}

func lookupSyncWorktree(ctx context.Context, repo string) *safesync.Worktree {
	wt, ok := syncWorktree(ctx, repo)
	if !ok || wt.TotalDirty == 0 {
		return nil
	}
	return &wt
}

func defaultSyncWorktree(ctx context.Context, repo string) (safesync.Worktree, bool) {
	entries, err := gitStatusDirty(ctx, repo)
	if err != nil {
		return safesync.Worktree{}, false
	}
	if len(entries) == 0 {
		return safesync.Worktree{}, true
	}
	plan := classifyDirty(entries, hooksLaneResolver(repo), originProbeFor(ctx, repo))
	return safesync.Worktree{
		Dirty:        true,
		TotalDirty:   plan.TotalDirty,
		Stampable:    stampableCount(plan),
		Lanes:        len(plan.Groups),
		NoLane:       len(plan.NoLane),
		Junk:         len(plan.Junk),
		JunkPaths:    sweepEntryPaths(plan.Junk),
		OldestPath:   plan.OldestDirtyPath,
		OldestAgeSec: plan.OldestDirtyAgeSeconds,
		NextAction:   plan.NextAction,
	}, true
}

func sweepEntryPaths(entries []sweepEntry) []string {
	if len(entries) == 0 {
		return nil
	}
	paths := make([]string, 0, len(entries))
	for _, e := range entries {
		paths = append(paths, e.Path)
	}
	return paths
}

func annotateAheadPushAudit(ctx context.Context, info safesync.Assessment, repo, remote string) safesync.Assessment {
	audit, ok := syncAheadAudit(ctx, repo, info.TargetRef)
	if !ok {
		return info
	}
	info.PushAudit = &audit
	if !audit.OK && len(audit.Residuals) > 0 {
		branch := info.Branch
		if branch == "" {
			branch = "main"
		}
		if remote == "" {
			remote = "origin"
		}
		info.Reason = fmt.Sprintf("local branch is ahead of remote, but the pre-push audit would block on %d residual claim(s); repair or get an operator decision before running `fak sync push --remote %s --branch %s`", len(audit.Residuals), remote, branch)
	}
	return info
}

type syncCommitAuditRow struct {
	SHA       string `json:"sha"`
	Verdict   string `json:"verdict"`
	ClaimKind string `json:"claim_kind"`
	Witness   string `json:"witness"`
	Reason    string `json:"reason"`
}

func defaultSyncAheadAudit(ctx context.Context, repo, targetRef string) (safesync.PushAudit, bool) {
	if strings.TrimSpace(repo) == "" {
		repo = "."
	}
	if _, err := os.Stat(filepath.Join(repo, "dos.toml")); err != nil {
		return safesync.PushAudit{}, false
	}
	if _, err := exec.LookPath("dos"); err != nil {
		return safesync.PushAudit{}, false
	}
	rangeSpec := targetRef + "..HEAD"
	cmd := exec.CommandContext(ctx, "dos", "commit-audit", "--json", rangeSpec)
	cmd.Dir = repo
	configureDispatchHelperCommand(cmd)
	out, err := cmd.Output()
	if err != nil {
		if exit, ok := err.(*exec.ExitError); ok && len(out) == 0 {
			out = exit.Stderr
		}
	}
	rows, ok := parseSyncCommitAuditRows(out)
	if !ok {
		return safesync.PushAudit{}, false
	}
	audit := safesync.PushAudit{OK: true, Range: rangeSpec}
	for _, row := range rows {
		if row.Verdict != "CLAIM_UNWITNESSED" {
			continue
		}
		audit.OK = false
		audit.Residuals = append(audit.Residuals, safesync.PushAuditResidual{
			SHA:       row.SHA,
			Subject:   syncCommitSubject(ctx, repo, row.SHA),
			Verdict:   row.Verdict,
			ClaimKind: row.ClaimKind,
			Witness:   row.Witness,
			Reason:    row.Reason,
		})
	}
	return audit, true
}

func parseSyncCommitAuditRows(raw []byte) ([]syncCommitAuditRow, bool) {
	raw = []byte(strings.TrimSpace(string(raw)))
	if len(raw) == 0 {
		return nil, false
	}
	var rows []syncCommitAuditRow
	if err := json.Unmarshal(raw, &rows); err == nil {
		return rows, true
	}
	var one syncCommitAuditRow
	if err := json.Unmarshal(raw, &one); err == nil {
		return []syncCommitAuditRow{one}, true
	}
	return nil, false
}

func syncCommitSubject(ctx context.Context, repo, sha string) string {
	if strings.TrimSpace(sha) == "" {
		return ""
	}
	cmd := exec.CommandContext(ctx, "git", "log", "-1", "--format=%s", sha)
	cmd.Dir = repo
	configureDispatchHelperCommand(cmd)
	out, err := cmd.Output()
	if err != nil {
		return ""
	}
	return strings.TrimSpace(string(out))
}
