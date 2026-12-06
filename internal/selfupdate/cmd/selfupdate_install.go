package selfupdatecmd

import (
	"context"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"time"

	"github.com/anthony-chaudhary/fak/internal/safecommit"
	"github.com/anthony-chaudhary/fak/internal/selfinstall"
	"github.com/anthony-chaudhary/fak/internal/selfupdate"
)

func performSelfUpdate(repoRoot, headRev string, target *string, companionPaths []string, artifact *selfUpdateArtifactTarget, metadataGeneration uint64, signedVersion string, handoffSession string, handoffTimeout time.Duration, successorArgs []string) {
	performSelfUpdateWithFallback(repoRoot, headRev, false, target, companionPaths, artifact, metadataGeneration, signedVersion, handoffSession, handoffTimeout, successorArgs)
}

func performSelfUpdateWithFallback(repoRoot, headRev string, allowGreenFallback bool, target *string, companionPaths []string, artifact *selfUpdateArtifactTarget, metadataGeneration uint64, signedVersion string, handoffSession string, handoffTimeout time.Duration, successorArgs []string) {
	setSelfUpdateCandidateCacheDisposition(selfUpdateCandidateCacheDisposition{State: selfUpdateCandidateCacheDisabled})
	reportSelfUpdateProgress(20, "acquiring self-update lock")
	installTarget := strings.TrimSpace(*target)
	if installTarget == "" {
		exe, err := os.Executable()
		if err != nil || strings.TrimSpace(exe) == "" {
			fmt.Fprintln(os.Stderr, "self-update: cannot resolve this binary's own path (pass --target):", err)
			os.Exit(1)
		}
		installTarget = exe
	}

	// Single-flight: only one self-update may BUILD at a time on this host. A second
	// invocation (e.g. the scheduled tick firing while a slow build from the last tick is
	// still going on a saturated box) exits immediately rather than stacking another
	// expensive origin checkout + build. The lock is released on return (or process exit).
	release, lerr := selfinstall.TrySingleFlight("")
	if lerr != nil {
		clearSelfUpdateProgressBar()
		if lerr == selfinstall.ErrBusy {
			fmt.Fprintln(selfUpdateProgress, "self-update: another self-update is already building — skipping this run.")
			emitSelfUpdateOutcome(outcomeBusy, installTarget, "single-flight lock held")
			return
		}
		fmt.Fprintln(os.Stderr, "self-update: lock error:", lerr)
		os.Exit(1)
	}
	identityPath := selfinstall.IdentityStatePath(installTarget)
	priorIdentity, identityErr := selfinstall.ReadInstallIdentity(identityPath)
	if identityErr != nil {
		detail := "identity: " + identityErr.Error()
		emitSelfUpdateOutcome(outcomeGateFailed, installTarget, detail)
		release()
		os.Exit(1)
	}
	defer release()

	// Build from a PRISTINE detached selected-commit checkout, never the live (peer-dirty)
	// tree: that gives a clean VCS stamp on the installed binary and guarantees we install
	// exactly the verified selection, not a build contaminated with peers' work-in-progress.
	ctx := context.Background()
	var stopHeartbeat func()
	reportSelfUpdateProgress(25, "cleaning stale self-update artifacts")

	// Self-heal first: collect build worktrees leaked by PRIOR self-update ticks that
	// were killed before their source cleanup ran. This is an explicit apply of a
	// dry-run-by-default GC: exact temp-root shape + old age + dead owner + no process
	// command line + clean tree + no unpushed commit are all rechecked immediately
	// before directory-first removal. That preserves #6510's external-process rule:
	// an active or undeleted tree is never unregistered.
	buildGC := selfinstall.GarbageCollectStaleBuilds(ctx, selfinstall.RealRunner, repoRoot, selfinstall.BuildGCOptions{
		Now:          time.Now(),
		MinAge:       selfinstall.DefaultBuildGCMinAge,
		Apply:        true,
		SelfPID:      os.Getpid(),
		TempRoot:     os.TempDir(),
		BaseRef:      "origin/main",
		ProcessAlive: safecommit.ProcessAlive,
	})
	reaped := selfinstall.ReapStaleAsides(installTarget, os.Getpid(), safecommit.ProcessAlive)
	if !isInteractiveProgressBar() {
		if buildGC.Reaped > 0 {
			fmt.Fprintf(selfUpdateProgress, "self-update: reaped %d stale build worktree(s) leaked by killed prior runs\n", buildGC.Reaped)
		}
		if len(buildGC.Failures) > 0 {
			fmt.Fprintf(selfUpdateProgress, "self-update: kept %d stale-build candidate(s) after apply-time revalidation/removal failure\n", len(buildGC.Failures))
		}
		if len(reaped) > 0 {
			fmt.Fprintf(selfUpdateProgress, "self-update: reaped %d stale swap-aside binary file(s) leaked by prior swaps\n", len(reaped))
		}
		if fp := selfinstall.MeasureAsides(installTarget, os.Getpid(), safecommit.ProcessAlive); fp.Count >= 8 {
			fmt.Fprintf(selfUpdateProgress, "self-update: NOTE — %d swap-aside file(s) still next to the binary (%s); %d reclaimable once their owners exit\n",
				fp.Count, humanBytes(fp.Bytes), fp.DeadCount)
		}
	}

	// The build worktree must live OUTSIDE .git (git refuses `worktree add` to a path
	// inside the git dir) and outside the live tree (so it never shows up as peer churn).
	// A per-invocation temp dir under the OS temp root satisfies both. BuildDirName encodes
	// our PID so a future run's reaper can tell a live build from a leaked corpse.
	var cleanup = func() {}
	buildRunner := selfinstall.RealRunner
	var cleanupBuildCache = func() {}
	var companionBinary string
	cleanupAttempt := func() {
		if companionBinary != "" {
			_ = os.Remove(companionBinary)
		}
		cleanupBuildCache()
		cleanup()
	}

	census := selfinstall.Census(selfUpdateHost(repoRoot), selfUpdateProbe)
	reportSelfUpdateProgress(48, "selecting installed targets")
	staleSiblings := []string{}
	candidate := ""
	candidateEphemeral := false
	var res selfinstall.Result
	if artifact != nil {
		for _, sib := range selfUpdateSiblings(repoRoot, installTarget) {
			if selfinstall.NeedsConverge(census, sib, headRev) {
				staleSiblings = append(staleSiblings, sib)
			}
		}
		if !isInteractiveProgressBar() {
			fmt.Fprintf(selfUpdateProgress, "self-update: acquiring signed artifact for %d target(s) …\n", 1+len(staleSiblings))
		}
		stopHeartbeat = startSelfUpdateHeartbeat(55, "acquiring signed fak artifact")
		downloaded, transfer, err := acquireSelfUpdateArtifact(ctx, selfinstall.RealRunner, installTarget, *artifact, os.TempDir())
		stopHeartbeat()
		selfUpdateReceiptTransfer = &transfer
		if err == nil {
			defer os.Remove(downloaded)
			stopHeartbeat = startSelfUpdateHeartbeat(78, "provenance-verifying signed fak artifact")
			err = selfinstall.VerifyTarget(ctx, selfinstall.RealRunner, downloaded, repoRoot, selfinstall.VerifiedTarget{
				MetadataGeneration: metadataGeneration, SourceCommit: artifact.SourceRevision,
				ArtifactDigest: artifact.SHA256, ArtifactSize: artifact.Size, AppVersion: artifact.AppVersion,
			})
			stopHeartbeat()
		}
		if err == nil {
			candidate, err = selfinstall.StoreVerifiedSlot(installTarget, downloaded, selfinstall.VerifiedTarget{
				MetadataGeneration: metadataGeneration, SourceCommit: artifact.SourceRevision,
				ArtifactDigest: artifact.SHA256, ArtifactSize: artifact.Size, AppVersion: artifact.AppVersion,
			})
		}
		if err != nil {
			res = selfinstall.Result{Stage: selfinstall.StageSmoke, Detail: err.Error()}
		} else {
			res = selfinstall.Result{
				Installed: true, Stage: selfinstall.StageSmoke, Detail: "verified signed artifact target",
				SourceCommit: artifact.SourceRevision, ArtifactSourceCommit: artifact.SourceRevision,
				BuildInputDigest: selfUpdateArtifactBindingDigest(*artifact, metadataGeneration),
				BuildEnvelope:    map[string]string{"acquisition": "signed_artifact_" + transfer.ChosenPath, "metadata_generation": fmt.Sprint(metadataGeneration)},
				ArtifactDigest:   artifact.SHA256, ArtifactSize: artifact.Size, AppVersion: artifact.AppVersion,
			}
		}
	} else {
		var cacheErr error
		buildRunner, cleanupBuildCache, cacheErr = selfinstall.NewSelfUpdateRunnerWithReporter(reportSelfUpdateGoCacheOutcome)
		if cacheErr != nil {
			clearSelfUpdateProgressBar()
			detail := "prepare update-owned Go build cache: " + cacheErr.Error()
			fmt.Fprintln(os.Stderr, "self-update:", detail)
			emitSelfUpdateOutcome(outcomeGateFailed, installTarget, detail)
			os.Exit(1)
		}
		defer cleanupBuildCache()

		outcome, bErr := buildSourceWithGreenFallback(ctx, selfinstall.RealRunner, buildRunner, repoRoot, os.TempDir(), installTarget, headRev, companionPaths, allowGreenFallback, selfinstall.Install)
		cleanup = outcome.cleanup
		companionBinary = outcome.companionBinary
		companionPaths = outcome.companionPaths
		if cleanup != nil {
			defer cleanup()
		}
		if companionBinary != "" {
			defer os.Remove(companionBinary)
		} else {
			reportSelfUpdateProgress(46, "no fak-dev companion installed; continuing")
		}
		if bErr != nil {
			clearSelfUpdateProgressBar()
			fmt.Fprintln(os.Stderr, "self-update:", bErr)
			emitSelfUpdateOutcome(outcome.outcome, installTarget, bErr.Error())
			cleanupAttempt()
			os.Exit(1)
		}
		headRev = outcome.selectedRev
		selfUpdateReceiptNewRevision = headRev
		res = outcome.result
		candidate = outcome.candidate
		candidateEphemeral = true
		for _, sib := range selfUpdateSiblings(repoRoot, installTarget) {
			if selfinstall.NeedsConverge(census, sib, headRev) {
				staleSiblings = append(staleSiblings, sib)
			}
		}
	}
	if res.Installed {
		if metadataGeneration != 0 && strings.TrimSpace(res.AppVersion) != strings.TrimSpace(signedVersion) {
			res = selfinstall.Result{Stage: selfinstall.StageSmoke, Detail: fmt.Sprintf("signed app version mismatch: candidate reports %q want %q", res.AppVersion, signedVersion)}
		}
	}
	if res.Installed {
		selfUpdateReceiptBuildProvenance = &selfUpdateBuildProvenance{
			SourceCommit: res.SourceCommit, ArtifactSourceCommit: res.ArtifactSourceCommit,
			BuildInputDigest: res.BuildInputDigest, BuildEnvelope: res.BuildEnvelope,
			ArtifactDigest: res.ArtifactDigest, ArtifactSize: res.ArtifactSize, AppVersion: res.AppVersion, Reused: res.Reused,
		}
	}
	if !res.Installed || candidate == "" {
		detail := string(res.Stage) + ": " + res.Detail
		if candidate == "" && res.Installed {
			detail = "swap: gated candidate was not captured"
		}
		emitSelfUpdateOutcome(outcomeGateFailed, installTarget, detail)
		if companionBinary != "" {
			_ = os.Remove(companionBinary)
		}
		cleanupAttempt() // os.Exit skips deferred functions; owned cache/source cleanup must run first.
		os.Exit(1)
	}
	if candidateEphemeral {
		defer os.Remove(candidate)
	}
	removeCandidate := func() {
		if candidateEphemeral {
			_ = os.Remove(candidate)
		}
	}
	primaryEqual, identityErr := selfinstall.ArtifactsEqual(candidate, installTarget)
	if identityErr != nil {
		detail := "identity: compare current artifact: " + identityErr.Error()
		emitSelfUpdateOutcome(outcomeGateFailed, installTarget, detail)
		cleanupAttempt()
		os.Exit(1)
	}

	components := make([]selfinstall.Component, 0, 1+len(staleSiblings)+len(companionPaths))
	components = append(components, selfinstall.Component{Name: "primary", Source: candidate, Target: installTarget, CompatibilityGroup: "launcher", Acquisition: selfinstall.ComponentTransferOrBuild})
	for _, target := range staleSiblings {
		components = append(components, selfinstall.Component{Name: "hot_copy", Source: candidate, Target: target, CompatibilityGroup: "launcher", Acquisition: selfinstall.ComponentReuse})
	}
	for _, target := range companionPaths {
		components = append(components, selfinstall.Component{Name: "companion", Source: companionBinary, Target: target, CompatibilityGroup: "launcher", Acquisition: selfinstall.ComponentTransferOrBuild})
	}
	componentPlan, planErr := selfinstall.PlanComponents(components)
	if planErr != nil {
		emitSelfUpdateOutcome(outcomeGateFailed, installTarget, "component plan: "+planErr.Error())
		cleanupAttempt()
		os.Exit(1)
	}
	copies := selfinstall.CopiesForActivation(components, componentPlan)
	selfUpdateReceiptTargets = make([]selfUpdateReceiptTarget, 0, len(componentPlan))
	for _, plan := range componentPlan {
		selfUpdateReceiptTargets = append(selfUpdateReceiptTargets, selfUpdateReceiptTarget{
			Role: plan.Name, Path: filepath.Clean(plan.Target), CompatibilityGroup: plan.CompatibilityGroup,
			DesiredArtifactDigest: plan.DesiredArtifactDigest, InstalledArtifactDigest: plan.InstalledArtifactDigest,
			Acquisition: string(plan.Acquisition), Activation: string(plan.Activation), Rollback: plan.Rollback,
		})
	}
	selfUpdateReceiptAttempted = len(componentPlan)
	stopHeartbeat = startSelfUpdateHeartbeat(82, "installing verified binaries")
	transactionLaunchTarget := installTarget
	if len(copies) > 0 && primaryEqual {
		transactionLaunchTarget = copies[0].Target
	}
	var transaction selfinstall.TransactionResult
	if len(copies) == 0 {
		transaction = selfinstall.Updated{Attempted: len(componentPlan)}
	} else {
		transaction = selfinstall.RunLaunchTransaction(copies, transactionLaunchTarget, selfinstall.OSSwap)
	}
	stopHeartbeat()
	switch result := transaction.(type) {
	case selfinstall.Updated:
		selfUpdateReceiptAttempted, selfUpdateReceiptChanged = result.Attempted, result.Changed
		if !isInteractiveProgressBar() {
			fmt.Fprintf(selfUpdateProgress, "self-update: updated %d target(s)\n", result.Changed)
		}
	case selfinstall.RolledBack:
		selfUpdateReceiptAttempted, selfUpdateReceiptChanged = result.Attempted, result.Changed
		detail := selfUpdateTransactionDetail(result.Err, result.RollbackErrors)
		emitSelfUpdateOutcome(outcomeRolledBack, installTarget, detail)
		removeCandidate()
		if companionBinary != "" {
			_ = os.Remove(companionBinary)
		}
		cleanupAttempt()
		os.Exit(1)
	case selfinstall.RollbackFailed:
		selfUpdateReceiptAttempted, selfUpdateReceiptChanged = result.Attempted, result.Changed
		detail := selfUpdateTransactionDetail(result.Err, result.RollbackErrors)
		emitSelfUpdateOutcome(outcomeRollbackFailed, installTarget, detail)
		removeCandidate()
		if companionBinary != "" {
			_ = os.Remove(companionBinary)
		}
		cleanupAttempt()
		os.Exit(1)
	default:
		emitSelfUpdateOutcome(outcomeRollbackFailed, installTarget, "unknown transaction result")
		removeCandidate()
		if companionBinary != "" {
			_ = os.Remove(companionBinary)
		}
		cleanupAttempt()
		os.Exit(1)
	}
	activeIdentityPath := selfUpdateActiveIdentityPath(artifact != nil, primaryEqual, installTarget, candidate)
	_, identityErr = selfinstall.AdvanceInstallIdentity(identityPath, priorIdentity, selfinstall.StateUpdate{
		SignedMetadataGeneration: metadataGeneration,
		SelectedSourceCommit:     res.SourceCommit, ArtifactSourceCommit: res.ArtifactSourceCommit,
		BuildInputDigest: res.BuildInputDigest, ArtifactDigest: res.ArtifactDigest,
		ArtifactSize: res.ArtifactSize, AppVersion: res.AppVersion,
	}, activeIdentityPath, selfinstall.LaunchPriorPath(installTarget), !primaryEqual)
	if identityErr != nil {
		emitSelfUpdateOutcome(outcomeHotCopyDivergent, installTarget, "binary transaction completed but identity persistence failed: "+identityErr.Error())
		return
	}
	if primaryEqual {
		res.Detail = strings.TrimSpace(res.Detail + "; selected-source metadata advanced without app-version change or primary activation")
	}
	// Re-census and AUDIT: every configured hot copy is either converged above or named here with
	// the build it is stuck on. The audit-only role (the repo-root gate binary, a hand-build in a
	// shared dirty checkout that may be held live) is never swapped unattended — so an explicit,
	// greppable audit line is the only thing that keeps it from drifting unnoticed.
	stopHeartbeat = startSelfUpdateHeartbeat(92, "verifying installed hot copies")
	audit := selfUpdateAudit(repoRoot, headRev, installTarget)
	stopHeartbeat()
	printHotCopyAudit(audit)
	posture := selfupdate.ClassifyInstall(audit.Partition())
	if !posture.Completed {
		emitSelfUpdateOutcome(outcomeHotCopyDivergent, installTarget,
			"target installed; convergeable hot copies still need repair: "+strings.Join(audit.Lines(), " | "))
		return
	}
	if posture.AuditOnlyAttention {
		attention := "automatic targets converged; audit-only hot copies need manual attention: " + strings.Join(audit.Lines(), " | ")
		if strings.TrimSpace(res.Detail) == "" {
			res.Detail = attention
		} else {
			res.Detail = strings.TrimSpace(res.Detail) + "; " + attention
		}
	}
	if handoffSession != "" && !primaryEqual {
		ctx, cancel := context.WithTimeout(context.Background(), handoffTimeout)
		defer cancel()
		stopHeartbeat = startSelfUpdateHeartbeat(97, "handing off to updated binary")
		handoff := runSelfUpdateHandoff(ctx, installTarget, handoffSession, headRev, successorArgs)
		stopHeartbeat()
		selfUpdateReceiptHandoff = &handoff
		if handoff.State == selfinstall.HandoffRefused {
			emitSelfUpdateOutcome(outcomeHandoffRefused, installTarget, handoff.Detail)
			return
		}
		res.Detail = strings.TrimSpace(res.Detail + "; session " + handoffSession + " handed off to " + headRev)
	}
	if selfUpdateReceiptChanged == 0 {
		emitSelfUpdateOutcome(outcomeMetadataOnly, installTarget, res.Detail)
	} else {
		emitSelfUpdateOutcome(outcomeInstalled, installTarget, res.Detail)
	}

}

func selfUpdateActiveIdentityPath(hasArtifact, primaryEqual bool, installTarget, candidate string) string {
	if hasArtifact && !primaryEqual {
		return candidate
	}
	return installTarget
}

// prepareSelfUpdateAttempt materializes the immutable commit selected by the admission
// fetch. Passing origin/main here would recreate the TOCTOU window where that mutable ref
// can advance between selection and build; a full commit also tells PrepareOrigin that no
// second fetch is needed for this transaction.
func prepareSelfUpdateAttempt(ctx context.Context, runner selfinstall.Runner, repoRoot, expectedCommit, buildDir string) (string, func(), error) {
	expectedCommit = strings.TrimSpace(expectedCommit)
	if expectedCommit == "" {
		return "", func() {}, fmt.Errorf("selected revision is empty (target commit not resolved in %s)", repoRoot)
	}
	if !isFullGitCommit(expectedCommit) {
		if resolved, ok := runner(ctx, repoRoot, "git", "rev-parse", "--verify", "--quiet", expectedCommit+"^{commit}"); ok && isFullGitCommit(strings.TrimSpace(resolved)) {
			expectedCommit = strings.TrimSpace(resolved)
		} else {
			return "", func() {}, fmt.Errorf("selected revision %q is not a full 40-hex commit and could not be resolved", expectedCommit)
		}
	}
	return selfinstall.PrepareOrigin(ctx, runner, repoRoot, expectedCommit, buildDir)
}

type selfUpdateCandidateCacheOutcomeCounts struct {
	Success int
	Refusal int
	Error   int
}

type selfUpdateCandidateCacheState string

const (
	selfUpdateCandidateCacheDisabled selfUpdateCandidateCacheState = "disabled"
	selfUpdateCandidateCacheMiss     selfUpdateCandidateCacheState = "miss"
	selfUpdateCandidateCacheHit      selfUpdateCandidateCacheState = "hit"
	selfUpdateCandidateCacheRejected selfUpdateCandidateCacheState = "rejected"

	selfUpdateCandidateCacheReasonMax = 160
)

type selfUpdateCandidateCacheDisposition struct {
	State  selfUpdateCandidateCacheState `json:"state"`
	Reason string                        `json:"reason,omitempty"`
}

var selfUpdateCandidateCacheOutcomes struct {
	sync.Mutex
	counts      selfUpdateCandidateCacheOutcomeCounts
	disposition selfUpdateCandidateCacheDisposition
}

func selfUpdateCandidateCacheEntryPresent(cacheDir string) bool {
	if strings.TrimSpace(cacheDir) == "" {
		return false
	}
	_, err := os.Stat(filepath.Join(cacheDir, "manifest.json"))
	return err == nil
}

func deriveSelfUpdateCandidateCacheDisposition(result selfinstall.Result, cacheDir string, cacheEntryPresent bool) selfUpdateCandidateCacheDisposition {
	if strings.TrimSpace(cacheDir) == "" {
		return selfUpdateCandidateCacheDisposition{State: selfUpdateCandidateCacheDisabled}
	}
	if result.Reused {
		return selfUpdateCandidateCacheDisposition{State: selfUpdateCandidateCacheHit}
	}
	if cacheEntryPresent {
		return selfUpdateCandidateCacheDisposition{
			State:  selfUpdateCandidateCacheRejected,
			Reason: boundedSelfUpdateCandidateCacheReason("preexisting cache entry was stale or otherwise not reusable"),
		}
	}
	disposition := selfUpdateCandidateCacheDisposition{State: selfUpdateCandidateCacheMiss}
	if !result.Installed {
		disposition.Reason = boundedSelfUpdateCandidateCacheReason("cold cache was not populated because candidate gating failed")
	}
	return disposition
}

func boundedSelfUpdateCandidateCacheReason(reason string) string {
	reason = strings.TrimSpace(reason)
	if len(reason) <= selfUpdateCandidateCacheReasonMax {
		return reason
	}
	return strings.TrimSpace(reason[:selfUpdateCandidateCacheReasonMax])
}

func setSelfUpdateCandidateCacheDisposition(disposition selfUpdateCandidateCacheDisposition) {
	disposition.Reason = boundedSelfUpdateCandidateCacheReason(disposition.Reason)
	selfUpdateCandidateCacheOutcomes.Lock()
	selfUpdateCandidateCacheOutcomes.disposition = disposition
	selfUpdateCandidateCacheOutcomes.Unlock()
}

func selfUpdateCandidateCacheDispositionSnapshot() selfUpdateCandidateCacheDisposition {
	selfUpdateCandidateCacheOutcomes.Lock()
	disposition := selfUpdateCandidateCacheOutcomes.disposition
	selfUpdateCandidateCacheOutcomes.Unlock()
	return disposition
}

func reportSelfUpdateCandidateCacheOutcome(result selfinstall.Result, cacheDir string, cacheEntryPresent bool) {
	disposition := deriveSelfUpdateCandidateCacheDisposition(result, cacheDir, cacheEntryPresent)
	setSelfUpdateCandidateCacheDisposition(disposition)
	if disposition.State == selfUpdateCandidateCacheDisabled {
		return
	}

	selfUpdateCandidateCacheOutcomes.Lock()
	switch {
	case result.Installed && result.Reused:
		selfUpdateCandidateCacheOutcomes.counts.Success++
	case result.Installed:
		selfUpdateCandidateCacheOutcomes.counts.Refusal++
	default:
		selfUpdateCandidateCacheOutcomes.counts.Error++
	}
	counts := selfUpdateCandidateCacheOutcomes.counts
	selfUpdateCandidateCacheOutcomes.Unlock()

	if !isInteractiveProgressBar() {
		fmt.Fprintf(selfUpdateProgress, "self-update: candidate-cache outcomes success=%d refusal=%d error=%d\n",
			counts.Success, counts.Refusal, counts.Error)
	}
}

func reportSelfUpdateGoCacheOutcome(counts selfinstall.GoCacheOutcomeCounts) {
	if !isInteractiveProgressBar() {
		WriteSelfUpdateLog(selfUpdateProgress, selfinstall.FormatGoCacheOutcomeCounts(counts))
	}
}

func resetSelfUpdateCandidateCacheOutcomesForTest() {
	selfUpdateCandidateCacheOutcomes.Lock()
	selfUpdateCandidateCacheOutcomes.counts = selfUpdateCandidateCacheOutcomeCounts{}
	selfUpdateCandidateCacheOutcomes.disposition = selfUpdateCandidateCacheDisposition{}
	selfUpdateCandidateCacheOutcomes.Unlock()
}

func selfUpdateAttemptOptions(buildDir, installTarget, expectedCommit string) selfinstall.Options {
	return selfinstall.Options{
		RepoRoot:       buildDir,
		Target:         installTarget,
		CacheDir:       selfinstall.CandidateCacheDir(discoverGitCommonDir(buildDir)),
		ExpectedCommit: strings.TrimSpace(expectedCommit),
	}
}

type selfUpdateInstallFunc func(ctx context.Context, runner selfinstall.Runner, swap selfinstall.Swapper, opts selfinstall.Options) selfinstall.Result

type selfUpdateGreenBuildOutcome struct {
	selectedRev     string
	fallbackFrom    string
	result          selfinstall.Result
	candidate       string
	companionBinary string
	companionPaths  []string
	cleanup         func()
	outcome         selfUpdateOutcome
}

func buildSourceWithGreenFallback(
	ctx context.Context,
	gitRunner, buildRunner selfinstall.Runner,
	repoRoot, tempRoot, installTarget, headRev string,
	companionPaths []string,
	allowGreenFallback bool,
	installFn selfUpdateInstallFunc,
) (selfUpdateGreenBuildOutcome, error) {
	if installFn == nil {
		installFn = selfinstall.Install
	}
	selectedRev := headRev
	fallbackFrom := ""
	if allowGreenFallback {
		if verdicts, err := selfupdate.LoadTrunkVerdicts(repoRoot); err == nil {
			if rec, ok := verdicts[strings.ToLower(strings.TrimSpace(headRev))]; ok && rec.Verdict == selfupdate.TrunkVerdictRed {
				if greenRev, found, _ := selfupdate.NewestGreenAncestor(ctx, gitRunner, repoRoot, headRev, 64); found {
					selectedRev = greenRev
					fallbackFrom = headRev
				}
			}
		}
	}

	attempt := func(rev, tag string) (selfUpdateGreenBuildOutcome, string, selfUpdateOutcome) {
		buildDir := filepath.Join(tempRoot, selfinstall.BuildDirName(os.Getpid())+tag)
		stopHeartbeat := startSelfUpdateHeartbeat(30, "preparing pristine selected-commit worktree")
		_, preparedCleanup, perr := prepareSelfUpdateAttempt(ctx, gitRunner, repoRoot, rev, buildDir)
		stopHeartbeat()
		if perr != nil {
			return selfUpdateGreenBuildOutcome{selectedRev: rev}, perr.Error(), outcomePrepareFailed
		}

		compBin, compPaths, compErr := prepareFakDevUpdate(ctx, buildRunner, buildDir, companionPaths, rev)
		if compErr != nil {
			preparedCleanup()
			return selfUpdateGreenBuildOutcome{selectedRev: rev}, compErr.Error(), outcomeGateFailed
		}

		if !isInteractiveProgressBar() {
			fmt.Fprintf(selfUpdateProgress, "self-update: building and gating %s for %s …\n", rev, filepath.Base(installTarget))
		}
		attemptOptions := selfUpdateAttemptOptions(buildDir, installTarget, rev)
		cacheEntryPresent := selfUpdateCandidateCacheEntryPresent(attemptOptions.CacheDir)
		candidate := ""
		res := installFn(ctx, selfUpdateGateRunner(buildRunner), func(source, _ string) error {
			candidate = source
			return nil
		}, attemptOptions)
		reportSelfUpdateCandidateCacheOutcome(res, attemptOptions.CacheDir, cacheEntryPresent)
		if !res.Installed || candidate == "" {
			if compBin != "" {
				_ = os.Remove(compBin)
			}
			preparedCleanup()
			detail := string(res.Stage) + ": " + res.Detail
			if candidate == "" && res.Installed {
				detail = "swap: gated candidate was not captured"
			}
			return selfUpdateGreenBuildOutcome{selectedRev: rev, result: res}, detail, outcomeGateFailed
		}
		return selfUpdateGreenBuildOutcome{
			selectedRev:     rev,
			result:          res,
			candidate:       candidate,
			companionBinary: compBin,
			companionPaths:  compPaths,
			cleanup:         preparedCleanup,
		}, "", outcomeInstalled
	}

	out, detail, failOutcome := attempt(selectedRev, "")
	if detail == "" {
		_ = selfupdate.RecordTrunkVerdict(repoRoot, selectedRev, selfupdate.TrunkVerdictGreen, string(out.result.Stage), out.result.Detail, time.Now())
		if fallbackFrom != "" {
			out.fallbackFrom = fallbackFrom
			out.result.Detail = strings.TrimSpace(out.result.Detail + fmt.Sprintf("; fallback to green ancestor %s from red trunk %s", selectedRev, fallbackFrom))
		}
		return out, nil
	}

	if failOutcome == outcomeGateFailed {
		stage := string(out.result.Stage)
		if stage == "" {
			stage = string(selfinstall.StageBuild)
		}
		_ = selfupdate.RecordTrunkVerdict(repoRoot, selectedRev, selfupdate.TrunkVerdictRed, stage, detail, time.Now())
	}
	if !allowGreenFallback || fallbackFrom != "" || failOutcome != outcomeGateFailed {
		out.outcome = failOutcome
		return out, fmt.Errorf("%s", detail)
	}

	greenRev, found, _ := selfupdate.NewestGreenAncestor(ctx, gitRunner, repoRoot, selectedRev, 64)
	if !found {
		out.outcome = outcomeGateFailed
		return out, fmt.Errorf("%s (no green ancestor found for red trunk %s)", detail, selectedRev)
	}

	gOut, gDetail, gFail := attempt(greenRev, "-green")
	if gDetail != "" {
		if gFail == outcomeGateFailed {
			_ = selfupdate.RecordTrunkVerdict(repoRoot, greenRev, selfupdate.TrunkVerdictRed, string(gOut.result.Stage), gDetail, time.Now())
		}
		gOut.outcome = gFail
		return gOut, fmt.Errorf("green ancestor %s failed (%s) after red trunk %s (%s)", greenRev, gDetail, selectedRev, detail)
	}
	_ = selfupdate.RecordTrunkVerdict(repoRoot, greenRev, selfupdate.TrunkVerdictGreen, string(gOut.result.Stage), "fallback from red "+selectedRev, time.Now())
	gOut.fallbackFrom = selectedRev
	gOut.result.Detail = strings.TrimSpace(gOut.result.Detail + fmt.Sprintf("; fallback to green ancestor %s from red trunk %s", greenRev, selectedRev))
	return gOut, nil
}
