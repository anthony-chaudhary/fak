package selfupdatecmd

import (
	"context"
	"debug/buildinfo"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"runtime/debug"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/anthony-chaudhary/fak/internal/binstamp"
	"github.com/anthony-chaudhary/fak/internal/safecommit"
	"github.com/anthony-chaudhary/fak/internal/selfinstall"
	"github.com/anthony-chaudhary/fak/internal/selfupdate"
	"github.com/anthony-chaudhary/fak/internal/versionskew"
	"github.com/anthony-chaudhary/fak/internal/windowgate"
)

// cmdSelfUpdate — `fak self-update`: converge THIS install on the latest VERIFIED fak.
//
// It is the durable answer to "the running fak/guard is stale": instead of waiting for a
// crash-and-relaunch (which on its own changes nothing, because relaunch re-execs the SAME
// stale file), a watchdog tick — or an operator — runs this. It:
//  1. reads the repo HEAD and compares it to THIS binary's embedded VCS revision
//     (binstamp): nothing to do unless the binary is provably Stale;
//  2. rebuilds fak, then GATES the candidate (vet + a `version` smoke run) and only then
//     atomically swaps it over this binary's path (selfinstall). A tree that is not green
//     is never installed.
//
// --check reports the freshness verdict and exits without building. --force installs even
// when freshness is Unknown/Fresh (e.g. to pick up an uncommitted local build) but STILL
// runs the full gate — force bypasses the staleness check, never the green gate.
const buildWorktreeGCReceiptSchema = "fak.self-update.build-gc/v1"

type buildWorktreeGCReceipt struct {
	Schema string                    `json:"schema"`
	Mode   string                    `json:"mode"`
	Report selfinstall.BuildGCReport `json:"report"`
}

var collectBuildWorktreeGC = selfinstall.GarbageCollectStaleBuilds

func runBuildWorktreeGC(ctx context.Context, out io.Writer, repoRoot string, apply bool, now time.Time) error {
	mode := "plan"
	if apply {
		mode = "apply"
	}
	report := collectBuildWorktreeGC(ctx, selfinstall.RealRunner, repoRoot, selfinstall.BuildGCOptions{
		Now:          now,
		MinAge:       selfinstall.DefaultBuildGCMinAge,
		Apply:        apply,
		SelfPID:      os.Getpid(),
		TempRoot:     os.TempDir(),
		BaseRef:      "origin/main",
		ProcessAlive: safecommit.ProcessAlive,
	})
	return json.NewEncoder(out).Encode(buildWorktreeGCReceipt{
		Schema: buildWorktreeGCReceiptSchema,
		Mode:   mode,
		Report: report,
	})
}

func Run(argv []string) {
	fs := flag.NewFlagSet("self-update", flag.ExitOnError)
	verbFlagUsage(fs, "self-update") // #2232: overview verb -> deep help above the flag dump
	check := fs.Bool("check", false, "report freshness against the selected source and exit (no fetch or build)")
	sourceRef := fs.String("ref", "origin/main", "origin branch or tag to build (mutually exclusive with --revision)")
	sourceRevision := fs.String("revision", "", "full 40-hex source commit to build (mutually exclusive with --ref)")
	buildGC := fs.Bool("build-gc", false, "plan stale self-update build-worktree GC and exit (JSON; dry-run by default)")
	scoreCandidateCache := fs.String("score-candidate-cache", "", "score self-update candidate cache adoption/health from a JSONL receipts file and exit (JSON)")
	recoverIdentity := fs.Bool("recover-identity", false, "quarantine malformed install identity under the normal self-update lock and exit (JSON)")
	applyBuildGC := fs.Bool("apply", false, "apply --build-gc removals after conservative revalidation")
	manifestURL := fs.String("manifest-url", "", "opt in to signed conditional update selection from this HTTPS endpoint")
	manifestID := fs.String("manifest-id", "fak-stable", "expected signed manifest identity")
	manifestStatePath := fs.String("manifest-cache", defaultSelfUpdateManifestStatePath(), "authenticated manifest cache path")
	manifestChannel := fs.String("manifest-channel", "stable", "signed manifest channel identity")
	manifestCohort := fs.String("manifest-cohort", "default", "signed manifest cohort identity")
	offline := fs.Bool("offline", false, "use only a valid authenticated manifest cache; perform no manifest HTTP request")
	installer := fs.String("installer", "", "update installer: native (default) or msix; FAK_SELF_UPDATE_INSTALLER is used when omitted")
	msixURI := fs.String("msix-appinstaller-uri", "", "signed HTTPS .appinstaller URI (requires --installer msix)")
	msixPackage := fs.String("msix-package", "", "MSIX package identity Name from AppxManifest.xml")
	msixPublisher := fs.String("msix-publisher", "", "expected signed package publisher")
	msixArtifact := fs.String("msix-artifact-digest", "", "FAK artifact digest carried by signed package provenance")
	msixFullArtifact := fs.String("msix-full-artifact-digest", "", "full-fallback artifact digest carried by signed package provenance")
	msixSource := fs.String("msix-source-revision", "", "FAK source revision carried by signed package provenance")
	msixInstalledVersion := fs.String("msix-installed-version", "", "installed package version used for downgrade policy")
	msixTargetVersion := fs.String("msix-target-version", "", "signed target package version used for downgrade policy")
	msixFullFallback := fs.String("msix-full-fallback-uri", "", "signed HTTPS full-package URI when differential delivery is unavailable")
	msixRepair := fs.Bool("msix-repair", false, "repair the installed MSIX package instead of updating it")
	msixUninstall := fs.Bool("msix-uninstall", false, "uninstall the installed MSIX package")
	msixAllowDowngrade := fs.Bool("msix-allow-downgrade", false, "allow an explicitly signed MSIX downgrade")
	force := fs.Bool("force", false, "build+gate+install even if not provably stale (still runs the green gate)")
	jsonMode := fs.Bool("json", false, "emit one versioned JSON receipt")
	handoffSession := fs.String("handoff-session", "", "after installation, launch the successor with this stable session identity")
	handoffTimeout := fs.Duration("handoff-timeout", 30*time.Second, "maximum time for graceful handoff (requires --handoff-session)")
	root := fs.String("root", "", "repo root to build from (default: discover from cwd)")
	target := fs.String("target", "", "binary path to replace (default: this binary's own path). Lets a scheduler update the FLEET binary regardless of which fak it invokes.")
	pinnedBin := fs.String("pinned-bin", "", "the binary path a scheduled-task registration REVIEWED and pinned; refuse to run when the executing binary has drifted from it (#6508)")
	verbose := fs.Bool("verbose", false, "verbose progress and diagnostics logging")
	fs.BoolVar(verbose, "v", false, "verbose progress and diagnostics logging (shorthand)")
	_ = fs.Parse(argv)
	isVerbose := *verbose
	if !isVerbose {
		if v := os.Getenv("FAK_SELF_UPDATE_VERBOSE"); v != "" {
			if b, err := strconv.ParseBool(v); err == nil {
				isVerbose = b
			} else {
				isVerbose = true
			}
		}
	}
	setSelfUpdateVerbose(isVerbose)
	beginSelfUpdateOutput(*jsonMode)
	defer clearSelfUpdateProgressBar()
	if *recoverIdentity {
		conflicting := false
		fs.Visit(func(f *flag.Flag) {
			switch f.Name {
			case "recover-identity", "target", "json", "verbose", "v":
			default:
				conflicting = true
			}
		})
		if conflicting || fs.NArg() != 0 {
			fmt.Fprintln(os.Stderr, "self-update: --recover-identity is an exclusive operation")
			os.Exit(2)
		}
		installTarget := installTargetOr(*target)
		release, err := selfinstall.TrySingleFlight("")
		if err != nil {
			fmt.Fprintln(os.Stderr, "self-update: identity recovery lock:", err)
			os.Exit(1)
		}
		defer release()
		receipt, err := selfinstall.RecoverInstallIdentity(installTarget)
		if err != nil {
			fmt.Fprintln(os.Stderr, "self-update:", err)
			os.Exit(1)
		}
		if err := json.NewEncoder(os.Stdout).Encode(receipt); err != nil {
			fmt.Fprintln(os.Stderr, "self-update: encode identity recovery receipt:", err)
			os.Exit(1)
		}
		return
	}
	sourceOptions, sourceErr := selfUpdateSourceFlags(fs, *sourceRef, *sourceRevision, *installer, os.Getenv("FAK_SELF_UPDATE_INSTALLER"))
	if sourceErr != nil {
		fmt.Fprintln(os.Stderr, "self-update:", sourceErr)
		emitSelfUpdateOutcome(outcomePrepareFailed, installTargetOr(*target), sourceErr.Error())
		os.Exit(2)
	}
	if strings.TrimSpace(*scoreCandidateCache) != "" {
		if code := runSelfUpdateCandidateCacheScorecard(*scoreCandidateCache, os.Stdout, os.Stderr); code != 0 {
			os.Exit(code)
		}
		return
	}
	if handleBuildGC(*root, *buildGC, *applyBuildGC, *check) {
		return
	}
	if handled, err := runSelfUpdateMSIX(selfUpdateMSIXOptions{
		CLIInstaller: *installer, ConfigInstaller: os.Getenv("FAK_SELF_UPDATE_INSTALLER"),
		AppInstallerURI: *msixURI, FullFallbackURI: *msixFullFallback,
		PackageIdentity: *msixPackage, Publisher: *msixPublisher,
		ArtifactIdentity: *msixArtifact, FullArtifactIdentity: *msixFullArtifact, SourceIdentity: *msixSource,
		InstalledVersion: *msixInstalledVersion, TargetVersion: *msixTargetVersion,
		Repair: *msixRepair, Uninstall: *msixUninstall, Check: *check,
		AllowDowngrade: *msixAllowDowngrade, Offline: *offline, JSON: *jsonMode,
	}); handled {
		if err != nil {
			fmt.Fprintln(os.Stderr, "self-update: MSIX adapter refused:", err)
		}
		return
	}
	reportSelfUpdateProgress(5, "checking installed binary provenance")

	// Scheduled-task provenance skew, checked BEFORE anything else: the task pinned one
	// reviewed absolute path at registration, and a tick executing anything else — or executing
	// that path after it turned into an unattestable / `+uncommitted` build — is adjudicating
	// the fleet's binary with code nobody reviewed. Refuse instead of converging from it.
	if strings.TrimSpace(*pinnedBin) != "" {
		if skew, why := selfinstall.PinSkew(selfinstall.Pin{Path: *pinnedBin}, selfUpdateInvoker()); skew {
			clearSelfUpdateProgressBar()
			fmt.Fprintln(os.Stderr, "self-update: PIN_SKEW —", why)
			emitSelfUpdateOutcome(outcomePinSkew, *pinnedBin, why)
			os.Exit(2)
		}
	}

	// Reject malformed local identity after scheduled-task provenance is proved,
	// but before fetching or materializing any source. The locked preflight in
	// performSelfUpdate repeats this read so a later change still fails closed.
	if !*check {
		if _, err := selfinstall.ReadInstallIdentity(selfinstall.IdentityStatePath(installTargetOr(*target))); err != nil {
			detail := "identity: " + err.Error()
			emitSelfUpdateOutcome(outcomeGateFailed, installTargetOr(*target), detail)
			os.Exit(1)
		}
	}

	repoRoot := strings.TrimSpace(*root)
	if repoRoot == "" {
		repoRoot = discoverRepoRoot()
	}
	if repoRoot == "" {
		clearSelfUpdateProgressBar()
		fmt.Fprintln(os.Stderr, "self-update: could not resolve a git repo root (pass --root)")
		emitSelfUpdateOutcome(outcomePrepareFailed, installTargetOr(*target), "could not resolve a git repo root")
		os.Exit(2)
	}

	// Conditional selection is intentionally before any git fetch/build/install. With no
	// manifest URL configured this block is skipped, preserving the legacy path byte-for-byte.
	manifestSelection, ok := selectSelfUpdateManifest(*manifestURL, *manifestID, *manifestStatePath, *manifestChannel, *manifestCohort, *target, *offline, *force)
	if !ok {
		clearSelfUpdateProgressBar()
		return
	}

	// Selection never builds from the live peer-dirty checkout. Capture one immutable
	// commit before comparison, audit, admission, or worktree preparation.
	reportSelfUpdateProgress(10, "reading selected revision")
	source, sourceErr := resolveSelfUpdateSource(context.Background(), selfinstall.RealRunner, repoRoot, sourceOptions, manifestSelection, *check)
	if sourceErr != nil {
		clearSelfUpdateProgressBar()
		fmt.Fprintln(os.Stderr, "self-update:", sourceErr)
		emitSelfUpdateOutcome(outcomePrepareFailed, installTargetOr(*target), sourceErr.Error())
		os.Exit(1)
	}
	headRev := source.Revision

	// Whose freshness are we judging? When --target names a DIFFERENT binary (the scheduler
	// case: a dev fak invokes self-update to converge the FLEET binary), read the TARGET's
	// embedded stamp — not this invoking binary's. Otherwise the dirty dev binary's "Unknown"
	// would short-circuit the update and the stale fleet binary would never get replaced.
	selfStamp := binstamp.Self() // ALWAYS the invoking binary's own stamp (see convergeInvoker)
	stamp := selfStamp
	subject := "running"
	fleetTarget := false // --target names a DIFFERENT binary (the scheduler/fleet case)
	if t := strings.TrimSpace(*target); t != "" && !sameBinary(t) {
		subject = "target"
		fleetTarget = true
		if ts, ok := stampOfBinary(t); ok {
			stamp = ts
		}
		// If the target can't self-report, stamp stays as Self() but fleetTarget forces the
		// build below regardless — a fleet binary we cannot prove current gets refreshed.
	}
	stamp = selfUpdateIdentityAwareStamp(installTargetOr(*target), stamp)
	verdict := binstamp.Compare(stamp, headRev)

	// Use the captured commit for ancestry too: re-reading a mutable ref here could
	// authorize a downgrade using a different source than the one actually built.
	reportSelfUpdateProgress(15, "comparing installed and selected revisions")
	skew := versionskew.AssessStamp(context.Background(), selfinstall.RealRunner, repoRoot, headRev, stamp)

	stampRev := stamp.Revision
	selfUpdateReceiptOldRevision = stampRev
	selfUpdateReceiptNewRevision = headRev
	if stampRev == "" {
		stampRev = "(unstamped)"
	} else if len(stampRev) > 12 {
		stampRev = stampRev[:12]
	}
	if !isInteractiveProgressBar() {
		fmt.Fprintf(selfUpdateProgress, "%s: %s%s   source=%s revision=%s   => %s (skew: %s)\n",
			subject, stampRev, dirtyMark(stamp.Dirty), source.Selector, headRev, verdict, skew.Verdict)
	}

	if *check {
		runSelfUpdateCheck(repoRoot, headRev, *target, source.Selector, verdict, skew)
		return
	}
	// Decide whether to build (see selfUpdateShouldBuild for the SELF/FLEET asymmetry). An
	// already-current fak must still run the cycle when its installed fak-dev companion lags.
	companionPaths := selfUpdateFakDevTargets(repoRoot, installTargetOr(*target))
	selectedArtifact := usableSelfUpdateArtifact(manifestSelection, companionPaths)
	if manifestSelection.Artifact != nil && selectedArtifact == nil {
		if !isInteractiveProgressBar() {
			fmt.Fprintln(selfUpdateProgress, "self-update: signed catalog has no fak-dev companion target; using full source-build fallback")
		}
		selectedArtifact = nil
		selfUpdateFetchOrigin(context.Background(), selfinstall.RealRunner, repoRoot, *check)
	}
	companionStale := selfUpdateFakDevNeedsConverge(companionPaths, headRev, selfUpdateProbe)
	manifestSelectedUpdate := strings.TrimSpace(*manifestURL) != "" && manifestSelection.Disposition == "update"
	proceed := manifestSelectedUpdate || selfUpdateShouldBuild(*force, fleetTarget, verdict, skew.Verdict) || companionStale
	if !proceed {
		reportSelfUpdateSkipped(fleetTarget, skew.Verdict, *target, source.Selector)
		return
	}

	allowGreenFallback := !sourceOptions.RefSet && !sourceOptions.RevisionSet && manifestSelection.Disposition != "update"
	performSelfUpdateWithFallback(repoRoot, headRev, allowGreenFallback, target, companionPaths, selectedArtifact, manifestSelection.MetadataGeneration, manifestSelection.TargetVersion, strings.TrimSpace(*handoffSession), *handoffTimeout, fs.Args())
}

func handleBuildGC(rootFlag string, buildGC, applyBuildGC, check bool) bool {
	if applyBuildGC && !buildGC {
		fmt.Fprintln(os.Stderr, "self-update: --apply requires --build-gc")
		return true
	}
	if !buildGC {
		return false
	}
	if check {
		fmt.Fprintln(os.Stderr, "self-update: --build-gc and --check are mutually exclusive")
		return true
	}
	repoRoot := strings.TrimSpace(rootFlag)
	if repoRoot == "" {
		repoRoot = discoverRepoRoot()
	}
	if repoRoot == "" {
		fmt.Fprintln(os.Stderr, "self-update: could not resolve a git repo root (pass --root)")
		return true
	}
	if err := runBuildWorktreeGC(context.Background(), os.Stdout, repoRoot, applyBuildGC, time.Now()); err != nil {
		fmt.Fprintln(os.Stderr, "self-update: build-worktree GC:", err)
	}
	return true
}

func selectSelfUpdateManifest(manifestURL, manifestID, manifestStatePath, manifestChannel, manifestCohort, target string, offline, force bool) (selfUpdateManifestSelection, bool) {
	if strings.TrimSpace(manifestURL) == "" {
		return selfUpdateManifestSelection{}, true
	}
	installed := selfUpdateInstalledIdentity(strings.TrimSpace(target))
	installedState, err := selfinstall.ReadInstallIdentity(selfinstall.IdentityStatePath(installTargetOr(target)))
	if err != nil {
		fmt.Fprintln(os.Stderr, "self-update: installed identity refused:", err)
		return selfUpdateManifestSelection{}, false
	}
	installedVersion := installedState.AppVersion
	if strings.TrimSpace(installedVersion) == "" {
		installedVersion = selfUpdateBinaryVersion(installTargetOr(target))
	}
	manifestSelection, err := selfUpdateManifestSelect(context.Background(), selfUpdateManifestRequest{
		URL: manifestURL, ManifestID: manifestID, CachePath: manifestStatePath, Channel: manifestChannel,
		Cohort: manifestCohort, Platform: runtime.GOOS, Architecture: runtime.GOARCH,
		InstalledIdentity: installed, InstalledVersion: installedVersion,
		InstalledGeneration: installedState.SignedMetadataGeneration, Offline: offline, Force: force,
	})
	if err != nil {
		fmt.Fprintln(os.Stderr, "self-update: signed manifest refused:", err)
		return selfUpdateManifestSelection{}, false
	}
	if manifestSelection.Disposition != "update" {
		fmt.Fprintln(os.Stderr, "self-update:", manifestSelection.Disposition)
		return manifestSelection, false
	}
	return manifestSelection, true
}

func runSelfUpdateCheck(repoRoot, headRev, target, source string, verdict binstamp.Freshness, skew versionskew.Assessment) {
	clearSelfUpdateProgressBar()
	reportAsideFootprint(installTargetOr(target))
	audit := selfUpdateAudit(repoRoot, headRev, installTargetOr(target))
	printHotCopyAudit(audit)
	emitSelfUpdateCheckOutcome(installTargetOr(target), fmt.Sprintf("%s/%s source=%s revision=%s", verdict, skew.Verdict, source, headRev), verdict, audit.Partition())
}

func reportSelfUpdateSkipped(fleetTarget bool, skewVerdict versionskew.Verdict, target, source string) {
	clearSelfUpdateProgressBar()
	emitSelfUpdateOutcome(selfUpdateSkipOutcome(fleetTarget, skewVerdict), installTargetOr(target), fmt.Sprintf("%s", skewVerdict))
	switch {
	case fleetTarget:
		fmt.Fprintln(selfUpdateProgress, "self-update: target already current — nothing to do.")
	case skewVerdict == versionskew.Ahead:
		fmt.Fprintf(selfUpdateProgress, "self-update: running binary is AHEAD of %s — not rebuilding (pass --force to build+gate+install the selected source anyway).\n", source)
	case skewVerdict == versionskew.Fresh:
		fmt.Fprintln(selfUpdateProgress, "self-update: already current — nothing to do.")
	case skewVerdict == versionskew.Dirty, skewVerdict == versionskew.Unstamped, skewVerdict == versionskew.Diverged:
		fmt.Fprintf(selfUpdateProgress, "self-update: running binary is %s vs %s — not auto-rebuilding a local/off-trunk build (pass --force to build+gate+install the selected source).\n", skewVerdict, source)
	default:
		fmt.Fprintln(selfUpdateProgress, "self-update: freshness unknown — not rebuilding (pass --force to build+gate+install anyway).")
	}
}

func usableSelfUpdateArtifact(selection selfUpdateManifestSelection, companionPaths []string) *selfUpdateArtifactTarget {
	if selection.Disposition != "update" || selection.Artifact == nil || len(companionPaths) != 0 {
		return nil
	}
	return selection.Artifact
}

func selfUpdateInstalledIdentity(target string) string {
	if target != "" && !sameBinary(target) {
		if stamp, ok := stampOfBinary(target); ok && strings.TrimSpace(stamp.Revision) != "" {
			return stamp.Revision
		}
	}
	return binstamp.Self().Revision
}

func selfUpdateBinaryVersion(target string) string {
	if strings.TrimSpace(target) == "" {
		return ""
	}
	out, ok := selfinstall.RealRunner(context.Background(), "", target, "version", "--json")
	if !ok {
		return ""
	}
	var identity struct {
		AppVersion string `json:"app_version"`
	}
	if json.Unmarshal([]byte(out), &identity) != nil {
		return ""
	}
	return strings.TrimSpace(identity.AppVersion)
}

// selfUpdateFetchOrigin refreshes the remote-tracking ref only for an update run. A fetch writes
// Git metadata even when the worktree is untouched, so --check deliberately observes the current
// origin/main ref without fetching and remains strictly non-mutating.
func selfUpdateFetchOrigin(ctx context.Context, runner selfinstall.Runner, repoRoot string, checkOnly bool) {
	if checkOnly {
		return
	}
	_, _ = runner(ctx, repoRoot, "git", "fetch", "origin", "--quiet")
}

// selfUpdateHost roots the hot-copy role table on this host: the checkout we build from, the
// user home dir the installed/Go-bin copies live under, and the binary actually running this
// tick (which under a scheduled task is the path its registration pinned).
func selfUpdateHost(repoRoot string) selfinstall.Host {
	exe, _ := os.Executable()
	home, _ := os.UserHomeDir()
	h := selfinstall.Host{RepoRoot: repoRoot, Home: home, PathDirs: filepath.SplitList(os.Getenv("PATH"))}
	// Only a running fak build is a fak copy: as the standalone fak-selfupdate helper, naming
	// itself here would get it audited as stale fak and overwritten with the fak binary.
	if runningAsFak() {
		h.Scheduled = exe
	}
	// Derived from home, not the LOCALAPPDATA variable, so a run that isolates the home dir can
	// never reach the real per-user install.
	if runtime.GOOS == "windows" && home != "" {
		h.LocalAppData = filepath.Join(home, "AppData", "Local")
	}
	return h
}

// runningAsFak reports whether this process is the cmd/fak main package.
func runningAsFak() bool {
	bi, ok := debug.ReadBuildInfo()
	return ok && bi.Path == fakMainPackage
}

const fakMainPackage = "github.com/anthony-chaudhary/fak/cmd/fak"

// selfUpdateProbe reads one deployed binary's VCS provenance from its path. This includes our
// own path: after a Windows swap the mapped process still carries the old stamp while the file
// already contains the new build, so an in-process answer would fabricate post-update skew.
func selfUpdateProbe(path string) (string, bool, bool) {
	s, ok := stampOfBinary(path)
	return s.Revision, s.Dirty, ok
}

// selfUpdateInvoker is the hot copy for the binary running this tick — what the scheduled-task
// pin is checked against.
func selfUpdateInvoker() selfinstall.HotCopy {
	exe, err := os.Executable()
	c := selfinstall.HotCopy{Role: selfinstall.RoleScheduled, Path: exe}
	if err != nil || strings.TrimSpace(exe) == "" {
		c.Err = "cannot resolve this binary's own path"
		return c
	}
	if st, serr := os.Stat(exe); serr == nil && !st.IsDir() {
		c.Present = true
	}
	s := binstamp.Self()
	c.Build, c.Dirty = s.Revision, s.Dirty
	c.Attested = s.HasVCS && strings.TrimSpace(s.Revision) != ""
	return c
}

// selfUpdateIdentitySource resolves digest-bound source freshness for one installed artifact.
// Missing, malformed, or digest-mismatched state returns no evidence and leaves the embedded
// build stamp authoritative.
func selfUpdateIdentitySource(identityTarget, artifactPath string) (string, bool) {
	state, err := selfinstall.ReadInstallIdentity(selfinstall.IdentityStatePath(identityTarget))
	if err != nil {
		return "", false
	}
	return selfinstall.SelectedSourceForArtifact(state, artifactPath)
}

func selfUpdateIdentityAwareStamp(target string, stamp binstamp.Stamp) binstamp.Stamp {
	if stamp.Dirty || !stamp.HasVCS || strings.TrimSpace(stamp.Revision) == "" {
		return stamp
	}
	if source, ok := selfUpdateIdentitySource(target, target); ok {
		stamp.Revision, stamp.HasVCS = source, true
	}
	return stamp
}

func selfUpdateIdentityAwareCopies(copies []selfinstall.HotCopy, identityTarget string) []selfinstall.HotCopy {
	selectedSource, identityOK := selfUpdateIdentitySource(identityTarget, identityTarget)
	if !identityOK {
		return copies
	}
	for i := range copies {
		copy := &copies[i]
		if !copy.Present || copy.Dirty || !copy.Attested {
			continue
		}
		equal, err := selfinstall.ArtifactsEqual(identityTarget, copy.Path)
		if err == nil && equal {
			copy.Build, copy.Attested, copy.Err = selectedSource, true, ""
		}
	}
	return copies
}

// selfUpdateAudit grades every declared hot copy against the selected commit. A clean copy whose bytes
// exactly match the target's verified current artifact inherits its selected source revision;
// dirty copies retain their embedded provenance and remain fail-closed.
func selfUpdateAudit(repoRoot, headRev, identityTarget string) selfinstall.Audit {
	copies := selfinstall.Census(selfUpdateHost(repoRoot), selfUpdateProbe)
	return selfinstall.AuditCopies(selfUpdateIdentityAwareCopies(copies, identityTarget), headRev)
}

// printHotCopyAudit prints one greppable line per hot copy plus the verdict.
func printHotCopyAudit(a selfinstall.Audit) {
	for _, line := range a.Lines() {
		fmt.Fprintln(selfUpdateProgress, "self-update: "+line)
	}
}

// selfUpdateSiblings lists the OTHER fak binaries on this host that a fleet consumer resolves
// but no updater targets — the binary running this command, the in-tree
// <root>/tools/.bin/fak[.exe] that dispatch_worker.resolve_fak_bin prefers ahead of PATH, the
// installed <home>/bin copy, and the <home>/go/bin copy scheduled tasks execute.
//
// The set is the CONVERGEABLE half of internal/selfinstall's declared role table (#6508), not an
// ad-hoc list here: one place declares which binary fills which role, and the repo-root gate
// binary is deliberately excluded from unattended swaps (it is a hand-build in a shared dirty
// checkout, audited every tick instead). Paths that do not exist are skipped — we converge
// binaries, never create new install locations — as is anything equal to the primary target.
// Order is stable and deduped case-insensitively so a Windows host does not swap the same file
// twice.
func selfUpdateSiblings(repoRoot, target string) []string {
	return selfinstall.ConvergeTargets(selfinstall.Roles(selfUpdateHost(repoRoot)), target)
}

// selfUpdateFakDevTargets returns existing fak-dev companions beside converged fak copies.
// Absence is intentional: self-update maintains an installed dev artifact but never creates one
// on product-only hosts.
func selfUpdateFakDevTargets(repoRoot, target string) []string {
	name := "fak-dev"
	if runtime.GOOS == "windows" {
		name += ".exe"
	}
	seen := map[string]bool{}
	out := []string{}
	for _, fakPath := range append([]string{target}, selfUpdateSiblings(repoRoot, target)...) {
		candidate := filepath.Join(filepath.Dir(fakPath), name)
		key := strings.ToLower(filepath.Clean(candidate))
		if seen[key] {
			continue
		}
		seen[key] = true
		if info, err := os.Stat(candidate); err == nil && !info.IsDir() {
			out = append(out, candidate)
		}
	}
	return out
}

func selfUpdateFakDevNeedsConverge(targets []string, headRev string, probe selfinstall.StampProbe) bool {
	headRev = strings.TrimSpace(headRev)
	if headRev == "" || !isFullGitCommit(headRev) {
		return false
	}
	for _, target := range targets {
		revision, dirty, attested := probe(target)
		if !attested || dirty || !strings.EqualFold(strings.TrimSpace(revision), headRev) {
			return true
		}
	}
	return false
}

// prepareFakDevUpdate builds and smokes the dev companion before the primary fak swap. This
// keeps the update fail-closed: a broken fak-dev build cannot leave fak current while the
// already-installed repository tool remains on an older local revision.
func prepareFakDevUpdate(ctx context.Context, runner selfinstall.Runner, buildDir string, targets []string, headRev string) (string, []string, error) {
	if len(targets) == 0 {
		return "", nil, nil
	}
	candidate := filepath.Join(os.TempDir(), fmt.Sprintf("fak-dev-selfupdate-%d%s", os.Getpid(), filepath.Ext(targets[0])))
	_ = os.Remove(candidate)
	stamp := "-X github.com/anthony-chaudhary/fak/internal/appversion.BuildCommit=" + headRev
	stopHeartbeat := startSelfUpdateHeartbeat(40, "building fak-dev companion")
	if out, ok := runner(ctx, buildDir, "go", "build", "-trimpath", "-buildvcs=true", "-ldflags", stamp, "-o", candidate, "./cmd/fak-dev"); !ok {
		stopHeartbeat()
		return "", nil, fmt.Errorf("build fak-dev companion: %s", strings.TrimSpace(out))
	}
	stopHeartbeat()
	stopHeartbeat = startSelfUpdateHeartbeat(46, "verifying fak-dev companion")
	out, ok := runner(ctx, buildDir, candidate, "version")
	stopHeartbeat()
	if !ok || !strings.Contains(out, "build: "+headRev) {
		_ = os.Remove(candidate)
		return "", nil, fmt.Errorf("smoke fak-dev companion: expected build %s, got %q", headRev, strings.TrimSpace(out))
	}
	return candidate, targets, nil
}

// selfUpdateGateRunner exposes the gated install ladder's actual blocking operation instead
// of flattening build, vet, and smoke into one long ambiguous wait.
func selfUpdateGateRunner(runner selfinstall.Runner) selfinstall.Runner {
	return func(ctx context.Context, dir, name string, args ...string) (string, bool) {
		percent := 0
		operation := ""
		phase := selfUpdatePhase("")
		switch {
		case name == "go" && len(args) > 0 && args[0] == "build":
			percent, operation = 55, "building fak candidate"
			phase = selfUpdatePhaseBuild
		case name == "go" && len(args) > 0 && args[0] == "vet":
			percent, operation = 70, "vetting fak candidate"
			phase = selfUpdatePhaseVet
		case len(args) >= 1 && args[0] == "version":
			percent, operation = 78, "smoke-verifying fak candidate"
			phase = selfUpdatePhaseSmoke
		}
		if percent == 0 {
			return runner(ctx, dir, name, args...)
		}
		startSelfUpdatePhase(phase)
		stopHeartbeat := startSelfUpdateHeartbeat(percent, operation)
		out, ok := runner(ctx, dir, name, args...)
		stopHeartbeat()
		return out, ok
	}
}

// selfUpdateOutcome is the closed vocabulary of self-update tick outcomes.
//
// The scheduler observes ONLY the process exit code, and rc=0 is identical for "installed a
// fresh build", "target already current", "another build was in flight", and "--check". So a
// host whose binary has not advanced in nine hours is indistinguishable from one that is
// perfectly converged — the success code is decoupled from whether an update happened. Every
// exit path therefore emits exactly one greppable `self-update: outcome=<cause>` line, so the
// tick leaves a durable, machine-readable record of WHICH of those four things it did.
type selfUpdateOutcome = selfupdate.Outcome

const (
	outcomeInstalled        selfUpdateOutcome = selfupdate.OutcomeInstalled
	outcomeMetadataOnly     selfUpdateOutcome = selfupdate.OutcomeMetadataOnly
	outcomeTargetCurrent    selfUpdateOutcome = selfupdate.OutcomeTargetCurrent
	outcomeSelfFresh        selfUpdateOutcome = selfupdate.OutcomeSelfFresh
	outcomeSelfAhead        selfUpdateOutcome = selfupdate.OutcomeSelfAhead
	outcomeSelfLocal        selfUpdateOutcome = selfupdate.OutcomeSelfLocal
	outcomeSelfUnknown      selfUpdateOutcome = selfupdate.OutcomeSelfUnknown
	outcomeBusy             selfUpdateOutcome = selfupdate.OutcomeBusy
	outcomeCheckOnly        selfUpdateOutcome = selfupdate.OutcomeCheckOnly
	outcomeGateFailed       selfUpdateOutcome = selfupdate.OutcomeGateFailed
	outcomePrepareFailed    selfUpdateOutcome = selfupdate.OutcomePrepareFailed
	outcomeRolledBack       selfUpdateOutcome = selfupdate.OutcomeRolledBack
	outcomeRollbackFailed   selfUpdateOutcome = selfupdate.OutcomeRollbackFailed
	outcomeHandoffRefused   selfUpdateOutcome = selfupdate.OutcomeHandoffRefused
	outcomeHotCopyDivergent selfUpdateOutcome = selfupdate.OutcomeHotCopyDivergent
	outcomePinSkew          selfUpdateOutcome = selfupdate.OutcomePinSkew
)

func selfUpdateTransactionDetail(err error, rollbackErrors []error) string {
	detail := "transaction failed"
	if err != nil {
		detail = err.Error()
	}
	if len(rollbackErrors) == 0 {
		return detail
	}
	parts := make([]string, 0, len(rollbackErrors))
	for _, rollbackErr := range rollbackErrors {
		if rollbackErr != nil {
			parts = append(parts, rollbackErr.Error())
		}
	}
	if len(parts) == 0 {
		return detail
	}
	return detail + "; rollback: " + strings.Join(parts, "; ")
}

// emitSelfUpdateOutcome prints the single machine-readable outcome line for this tick. It
// carries its own UTC timestamp so the record is self-describing wherever it is captured — the
// scheduler's "Last Result" is one overwritten integer with no history, so a tick that leaves
// only an exit code cannot answer "when did the fleet binary last actually advance?".
func emitSelfUpdateOutcome(cause selfUpdateOutcome, target, detail string) {
	finishSelfUpdateProgress(cause)
	timing := finishSelfUpdateTiming()
	reportSelfUpdateTiming(timing)
	if selfUpdateJSON != nil {
		receipt := newSelfUpdateReceiptWithTiming(cause, target, detail, timing)
		_ = json.NewEncoder(selfUpdateJSON).Encode(receipt)
		selfUpdateJSON = nil
		return
	}
	line := fmt.Sprintf("self-update: at=%s outcome=%s target=%s",
		time.Now().UTC().Format(time.RFC3339), cause, target)
	if d := strings.TrimSpace(detail); d != "" {
		line += " detail=" + strconv.Quote(d)
	}
	fmt.Fprintln(selfUpdateProgress, line)
}

// emitSelfUpdateCheckOutcome keeps the human outcome vocabulary stable while making the JSON
// receipt stateful: "current" is reserved for a fresh target and a converged hot-copy audit.
func emitSelfUpdateCheckOutcome(target, detail string, freshness binstamp.Freshness, audit selfinstall.AuditPartition) {
	if selfUpdateJSON == nil {
		emitSelfUpdateOutcome(outcomeCheckOnly, target, detail)
		return
	}
	finishSelfUpdateProgress(outcomeCheckOnly)
	timing := finishSelfUpdateTiming()
	reportSelfUpdateTiming(timing)
	posture := selfupdate.ClassifyCheck(freshness, audit)
	receipt := newSelfUpdateReceiptWithTiming(outcomeCheckOnly, target, detail, timing)
	receipt.Status = string(posture.Status)
	receipt.NextCommand = posture.NextCommand
	_ = json.NewEncoder(selfUpdateJSON).Encode(receipt)
	selfUpdateJSON = nil
}

const selfUpdateReceiptSchema = selfupdate.ReceiptSchema

type selfUpdateReceipt = selfupdate.Receipt
type selfUpdateReceiptTarget = selfupdate.ReceiptTarget
type selfUpdateBuildProvenance = selfupdate.BuildProvenance
type selfUpdatePhaseMS = selfupdate.PhaseMS
type selfUpdatePhase = selfupdate.Phase

const (
	selfUpdatePhaseCheck     selfUpdatePhase = selfupdate.PhaseCheck
	selfUpdatePhaseLock      selfUpdatePhase = selfupdate.PhaseLock
	selfUpdatePhaseCleanup   selfUpdatePhase = selfupdate.PhaseCleanup
	selfUpdatePhasePrepare   selfUpdatePhase = selfupdate.PhasePrepare
	selfUpdatePhaseCompanion selfUpdatePhase = selfupdate.PhaseCompanion
	selfUpdatePhaseBuild     selfUpdatePhase = selfupdate.PhaseBuild
	selfUpdatePhaseVet       selfUpdatePhase = selfupdate.PhaseVet
	selfUpdatePhaseSmoke     selfUpdatePhase = selfupdate.PhaseSmoke
	selfUpdatePhaseInstall   selfUpdatePhase = selfupdate.PhaseInstall
	selfUpdatePhaseVerify    selfUpdatePhase = selfupdate.PhaseVerify
	selfUpdatePhaseHandoff   selfUpdatePhase = selfupdate.PhaseHandoff
)

var selfUpdatePhaseOrder = selfupdate.PhaseOrder

type selfUpdateTimingSnapshot struct {
	totalMS       int64
	phaseMS       selfUpdatePhaseMS
	dominantPhase selfUpdatePhase
	dominantMS    int64
}

var selfUpdateProgress io.Writer = os.Stderr
var selfUpdateJSON io.Writer
var selfUpdateCorrelationID = randomSelfUpdateCorrelationID
var selfUpdateReceiptOldRevision string
var selfUpdateReceiptNewRevision string
var selfUpdateReceiptTargets []selfUpdateReceiptTarget
var selfUpdateReceiptAttempted int
var selfUpdateReceiptChanged int
var selfUpdateReceiptHandoff *selfUpdateHandoffReceipt
var selfUpdateReceiptBuildProvenance *selfUpdateBuildProvenance
var selfUpdateReceiptTransfer *selfUpdateTransferReceipt

// selfUpdateTimingNow is the deterministic wall-clock seam for timing receipts. It is kept
// separate from outcome timestamps and cleanup-age decisions so tests can control cost
// attribution without changing production semantics elsewhere in the command.
var selfUpdateTimingNow = time.Now

type selfUpdateTimingTracker struct {
	sync.Mutex
	initialized  bool
	finished     bool
	started      time.Time
	phaseStarted time.Time
	active       selfUpdatePhase
	elapsed      map[selfUpdatePhase]time.Duration
	snapshot     selfUpdateTimingSnapshot
}

var selfUpdateTimingState selfUpdateTimingTracker

var selfUpdateProgressState struct {
	sync.Mutex
	percent   int
	operation string
	barDrawn  bool
}

const selfUpdateHeartbeatInterval = 15 * time.Second

// selfUpdateHeartbeatWait is a seam for deterministic captured tests. Production waits at
// most once per interval; tests can release exact ticks without sleeping.
var selfUpdateHeartbeatWait = func(stop <-chan struct{}, interval time.Duration) bool {
	timer := time.NewTimer(interval)
	defer timer.Stop()
	select {
	case <-timer.C:
		return true
	case <-stop:
		return false
	}
}

func beginSelfUpdateTiming() {
	now := selfUpdateTimingNow()
	selfUpdateTimingState.Lock()
	selfUpdateTimingState.initialized = true
	selfUpdateTimingState.finished = false
	selfUpdateTimingState.started = now
	selfUpdateTimingState.phaseStarted = now
	selfUpdateTimingState.active = selfUpdatePhaseCheck
	selfUpdateTimingState.elapsed = make(map[selfUpdatePhase]time.Duration, len(selfUpdatePhaseOrder))
	selfUpdateTimingState.snapshot = selfUpdateTimingSnapshot{}
	selfUpdateTimingState.Unlock()
}

// startSelfUpdatePhase closes the previous phase and starts the named one. Re-entering a phase
// accumulates its duration, which lets "prepare" cover both worktree preparation and the later
// target census without inventing an unstable one-off phase name.
func startSelfUpdatePhase(phase selfUpdatePhase) {
	now := selfUpdateTimingNow()
	selfUpdateTimingState.Lock()
	defer selfUpdateTimingState.Unlock()
	if !selfUpdateTimingState.initialized || selfUpdateTimingState.finished {
		return
	}
	selfUpdateTimingState.recordActive(now)
	selfUpdateTimingState.active = phase
}

func (s *selfUpdateTimingTracker) recordActive(now time.Time) {
	if s.active != "" && !now.Before(s.phaseStarted) {
		s.elapsed[s.active] += now.Sub(s.phaseStarted)
	}
	s.phaseStarted = now
}

func finishSelfUpdateTiming() selfUpdateTimingSnapshot {
	now := selfUpdateTimingNow()
	selfUpdateTimingState.Lock()
	defer selfUpdateTimingState.Unlock()
	if !selfUpdateTimingState.initialized {
		return selfUpdateTimingSnapshot{}
	}
	if selfUpdateTimingState.finished {
		return selfUpdateTimingState.snapshot
	}
	selfUpdateTimingState.recordActive(now)

	var phaseMS selfUpdatePhaseMS
	dominant := selfUpdatePhaseOrder[0]
	dominantDuration := selfUpdateTimingState.elapsed[dominant]
	for _, phase := range selfUpdatePhaseOrder {
		elapsed := selfUpdateTimingState.elapsed[phase]
		phaseMS.Set(phase, elapsed.Milliseconds())
		if elapsed > dominantDuration {
			dominant = phase
			dominantDuration = elapsed
		}
	}
	total := time.Duration(0)
	if !now.Before(selfUpdateTimingState.started) {
		total = now.Sub(selfUpdateTimingState.started)
	}
	selfUpdateTimingState.snapshot = selfUpdateTimingSnapshot{
		totalMS:       total.Milliseconds(),
		phaseMS:       phaseMS,
		dominantPhase: dominant,
		dominantMS:    dominantDuration.Milliseconds(),
	}
	selfUpdateTimingState.finished = true
	return selfUpdateTimingState.snapshot
}

func reportSelfUpdateTiming(timing selfUpdateTimingSnapshot) {
	if isInteractiveProgressBar() {
		return
	}
	fmt.Fprintf(selfUpdateProgress, "self-update: timing total_ms=%d dominant_phase=%s dominant_ms=%d\n",
		timing.totalMS, timing.dominantPhase, timing.dominantMS)
}

// reportSelfUpdateProgress emits a useful current operation with an honest overall estimate.
// Ordinary work is capped below 100; only finishSelfUpdateProgress may publish completion.
func reportSelfUpdateProgress(percent int, operation string) {
	selfUpdateProgressState.Lock()
	defer selfUpdateProgressState.Unlock()
	if percent > 99 {
		percent = 99
	}
	if percent < selfUpdateProgressState.percent {
		return
	}
	operation = strings.TrimSpace(operation)
	if percent == selfUpdateProgressState.percent && operation == selfUpdateProgressState.operation {
		return
	}
	selfUpdateProgressState.percent = percent
	selfUpdateProgressState.operation = operation
	if isInteractiveProgressBar() {
		drawSelfUpdateProgressBar(selfUpdateProgress, percent, operation)
		return
	}
	fmt.Fprintf(selfUpdateProgress, "self-update: progress=%d%% operation=%q\n", percent, operation)
}

func finishSelfUpdateProgress(cause selfUpdateOutcome) {
	selfUpdateProgressState.Lock()
	defer selfUpdateProgressState.Unlock()
	if selfUpdateProgressState.percent == 100 {
		return
	}
	selfUpdateProgressState.percent = 100
	selfUpdateProgressState.operation = "terminal outcome: " + string(cause)
	if isInteractiveProgressBar() {
		clearSelfUpdateProgressBarLocked()
		return
	}
	fmt.Fprintf(selfUpdateProgress, "self-update: progress=100%% operation=%q\n", selfUpdateProgressState.operation)
}

// startSelfUpdateHeartbeat holds the current percent steady while a blocking operation runs.
// The fixed 15-second lower bound keeps the signal useful without turning slow builds into spam.
func startSelfUpdateHeartbeat(percent int, operation string) func() {
	reportSelfUpdateProgress(percent, operation)
	stop := make(chan struct{})
	done := make(chan struct{})
	go func() {
		defer close(done)
		for selfUpdateHeartbeatWait(stop, selfUpdateHeartbeatInterval) {
			selfUpdateProgressState.Lock()
			currentPercent := selfUpdateProgressState.percent
			currentOperation := selfUpdateProgressState.operation
			if currentPercent == percent && currentOperation == strings.TrimSpace(operation) {
				if isInteractiveProgressBar() {
					drawSelfUpdateProgressBar(selfUpdateProgress, currentPercent, currentOperation)
				} else {
					fmt.Fprintf(selfUpdateProgress, "self-update: progress=%d%% operation=%q heartbeat=true\n", currentPercent, currentOperation)
				}
			}
			selfUpdateProgressState.Unlock()
		}
	}()
	var once sync.Once
	return func() {
		once.Do(func() {
			close(stop)
			<-done
		})
	}
}

func beginSelfUpdateOutput(enabled bool, verbose ...bool) {
	selfUpdateProgress = os.Stderr
	selfUpdateJSON = nil
	selfUpdateProgressState.Lock()
	selfUpdateProgressState.percent = 0
	selfUpdateProgressState.operation = ""
	selfUpdateProgressState.barDrawn = false
	selfUpdateProgressState.Unlock()
	if len(verbose) > 0 {
		setSelfUpdateVerbose(verbose[0])
	}
	selfUpdateReceiptOldRevision = ""
	selfUpdateReceiptNewRevision = ""
	selfUpdateReceiptTargets = nil
	selfUpdateReceiptAttempted = 0
	selfUpdateReceiptChanged = 0
	selfUpdateReceiptHandoff = nil
	selfUpdateReceiptBuildProvenance = nil
	selfUpdateReceiptTransfer = nil
	beginSelfUpdateTiming()
	if enabled {
		selfUpdateJSON = os.Stdout
	}
}

func randomSelfUpdateCorrelationID() string {
	return selfupdate.RandomCorrelationID()
}

func newSelfUpdateReceipt(cause selfUpdateOutcome, target, detail string) selfUpdateReceipt {
	return newSelfUpdateReceiptWithTiming(cause, target, detail, selfUpdateTimingSnapshot{})
}

func newSelfUpdateReceiptWithTiming(cause selfUpdateOutcome, target, detail string, timing selfUpdateTimingSnapshot) selfUpdateReceipt {
	builder := selfupdate.NewBuilder().
		SetCorrelationID(selfUpdateCorrelationID()).
		SetRevisions(selfUpdateReceiptOldRevision, selfUpdateReceiptNewRevision).
		SetTargets(selfUpdateReceiptTargets).
		SetCounts(selfUpdateReceiptAttempted, selfUpdateReceiptChanged).
		SetHandoff(selfUpdateReceiptHandoff).
		SetBuildProvenance(selfUpdateReceiptBuildProvenance).
		SetTransfer(selfUpdateReceiptTransfer)

	disposition := selfUpdateCandidateCacheDispositionSnapshot()
	if disposition.State != "" {
		builder.SetCandidateCache(&selfupdate.CandidateCacheDisposition{
			State:  selfupdate.CandidateCacheState(disposition.State),
			Reason: disposition.Reason,
		})
	}

	return builder.BuildWithTiming(cause, target, detail, timing.totalMS, timing.phaseMS)
}

// selfUpdateSkipOutcome names WHY a tick decided not to build, mirroring the branches of the
// message switch so the greppable outcome and the human sentence can never drift apart.
func selfUpdateSkipOutcome(fleetTarget bool, skew versionskew.Verdict) selfUpdateOutcome {
	if fleetTarget {
		return outcomeTargetCurrent
	}
	switch skew {
	case versionskew.Ahead:
		return outcomeSelfAhead
	case versionskew.Fresh:
		return outcomeSelfFresh
	case versionskew.Dirty, versionskew.Unstamped, versionskew.Diverged:
		return outcomeSelfLocal
	default:
		return outcomeSelfUnknown
	}
}

// selfUpdateShouldBuild decides whether self-update proceeds to build+gate+install. The two
// modes consult DIFFERENT witnesses on purpose:
//   - FLEET (--target names a different binary): rebuild unless binstamp can PROVE the target
//     is the trunk tip (Fresh). Anything short of proof — including an unresolvable Unknown —
//     rebuilds, because a cheap gated swap is the right default for a binary the fleet runs.
//   - SELF (updating our own binary): rebuild ONLY when versionskew proves the running binary
//     is a strict ANCESTOR of origin/main (Skewed). This is the fix for the case binstamp
//     collapses: a clean local build that is AHEAD of origin/main reads as binstamp.Stale
//     (rev differs) and the old `verdict == Stale` rule would rebuild origin/main straight
//     OVER — downgrading — that newer binary. versionskew keeps Ahead (and Diverged / Dirty /
//     Unstamped) distinct from Skewed, so SELF mode never downgrades a developer's build out
//     from under them; --force is the deliberate escape for those cases.
//
// --force builds in either mode (force bypasses only the staleness check, never the green gate).
func selfUpdateShouldBuild(force, fleetTarget bool, bin binstamp.Freshness, skew versionskew.Verdict) bool {
	if force {
		return true
	}
	if fleetTarget {
		return bin != binstamp.Fresh
	}
	return skew == versionskew.Skewed
}

// installTargetOr resolves the binary path --check should inspect: the explicit --target, or
// this binary's own path. Mirrors the resolution in the main flow so --check reports the same
// target a real self-update would swap (and thus the same install dir the reaper cleans).
func installTargetOr(target string) string {
	if t := strings.TrimSpace(target); t != "" {
		return t
	}
	if exe, err := os.Executable(); err == nil {
		return exe
	}
	return ""
}

// reportAsideFootprint prints a one-line summary of the swap-aside files sitting next to the
// target binary, so `self-update --check` surfaces a leak while it is 5 files instead of 500.
// A clean install dir prints nothing (no noise on the healthy path).
func reportAsideFootprint(target string) {
	if strings.TrimSpace(target) == "" || isInteractiveProgressBar() {
		return
	}
	fp := selfinstall.MeasureAsides(target, os.Getpid(), safecommit.ProcessAlive)
	if fp.Count == 0 {
		return
	}
	fmt.Fprintf(selfUpdateProgress, "self-update: swap-aside footprint next to %s — %d file(s), %s (%d reclaimable, %s); the next self-update reaps the reclaimable ones\n",
		filepath.Base(target), fp.Count, humanBytes(fp.Bytes), fp.DeadCount, humanBytes(fp.DeadBytes))
}

// sameBinary reports whether path refers to this running executable (so --target pointing
// at ourselves falls back to the in-process binstamp.Self()).
func sameBinary(path string) bool {
	exe, err := os.Executable()
	if err != nil {
		return false
	}
	a, _ := filepath.Abs(filepath.Clean(path))
	b, _ := filepath.Abs(filepath.Clean(exe))
	return strings.EqualFold(a, b)
}

// stampOfBinary reads another fak binary's embedded VCS stamp by running `<bin> version` and
// parsing the "build: <rev>[ +uncommitted]" line cmdVersion prints. A binary too old to have
// that line (or that errors) yields ok=false; the caller treats that as "cannot prove fresh"
// which, in --target mode, correctly lets the update proceed (a fak that cannot self-report
// its build is by definition not the current one).
func isFakBinary(bi *buildinfo.BuildInfo) bool {
	if bi == nil {
		return false
	}
	if strings.Contains(bi.Path, "internal/") || strings.HasSuffix(bi.Path, ".test") {
		return false
	}
	return true
}

func stampOfBinary(path string) (binstamp.Stamp, bool) {
	var stamp binstamp.Stamp
	bi, err := buildinfo.ReadFile(path)
	if err == nil {
		stamp = binstamp.FromBuildInfo(bi)
	}
	if !stamp.HasVCS && isFakBinary(bi) {
		ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()
		cmd := exec.CommandContext(ctx, path, "version", "--json")
		windowgate.ConfigureBackgroundCommand(cmd)
		if out, err := cmd.Output(); err == nil {
			var id struct {
				Commit  string `json:"commit"`
				Dirty   bool   `json:"dirty"`
				Stamped bool   `json:"stamped"`
			}
			if json.Unmarshal(out, &id) == nil && id.Stamped && id.Commit != "" {
				stamp.Revision = id.Commit
				stamp.HasVCS = true
				stamp.Dirty = id.Dirty
			}
		}
	}
	return stamp, stamp.HasVCS
}

// repoRevOf returns the full SHA a ref resolves to in the repo at root, or "" on error.
func repoRevOf(root, ref string) string {
	ref = strings.TrimSpace(ref)
	if ref == "" {
		return ""
	}
	out, ok := selfinstall.RealRunner(context.Background(), root, "git", "rev-parse", "--verify", "--quiet", ref+"^{commit}")
	if !ok {
		out, ok = selfinstall.RealRunner(context.Background(), root, "git", "rev-parse", ref)
		if !ok {
			return ""
		}
	}
	return strings.TrimSpace(out)
}

func dirtyMark(dirty bool) string {
	if dirty {
		return " +uncommitted"
	}
	return ""
}
