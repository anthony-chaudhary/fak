package branchrole

import (
	"bufio"
	"io"
	"io/fs"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"strings"

	"github.com/anthony-chaudhary/fak/internal/windowgate"
)

const (
	RefClassUnclassified      = "unclassified"
	RefClassDevelopmentSource = "development-source"
	RefClassWorkflowCovered   = "workflow-covered"
	RefClassAuditDoc          = "audit-doc"
	RefClassHistorical        = "historical"
	RefClassFixture           = "fixture"
	RefClassPublicGuard       = "public-link-guard"
	RefClassPublicFrontDoor   = "public-front-door"
)

var hardcodedRefPatterns = []*regexp.Regexp{
	regexp.MustCompile(`\borigin/(main|master)\b`),
	regexp.MustCompile(`\brefs/heads/(main|master)\b`),
	regexp.MustCompile(`github\.ref_name\s*==\s*['"](main|master)['"]`),
	regexp.MustCompile(`github\.ref\s*==\s*['"]refs/heads/(main|master)['"]`),
	regexp.MustCompile(`\bbranch\s*==\s*['"](main|master)['"]`),
	regexp.MustCompile(`['"]branch['"]\s*:\s*['"](main|master)['"]`),
	regexp.MustCompile(`\bgit\s+switch\s+(main|master)\b`),
	regexp.MustCompile(`\bon-master\b`),
	regexp.MustCompile(`\b--master-ref\b`),
	regexp.MustCompile(`\bworktree_master_ref\b`),
	regexp.MustCompile(`\bDEFAULT_WORKTREE_MASTER_REF\b`),
}

// RefFinding is one hard-coded branch reference classified by the branch-role audit.
type RefFinding struct {
	Path  string
	Line  int
	Class string
	Text  string
}

// AuditHardcodedRefs scans tracked-source-like files for main/master branch refs
// that are not covered by workflowaudit. It classifies known intentional families
// and leaves anything else unclassified so tests can fail closed.
//
// "Tracked" is load-bearing, not decorative. This runs as a live-tree gate inside a
// shared multi-session checkout, so the walk is pruned to what git actually tracks
// (plus whatever is already staged) -- see gitUntrackedPaths for why anything else
// is not this audit's business.
func AuditHardcodedRefs(root string) ([]RefFinding, error) {
	if root == "" {
		var err error
		root, err = FindRoot("")
		if err != nil {
			return nil, err
		}
	}
	var findings []RefFinding
	// The audit walks the filesystem, so without git-awareness it descends everything
	// git does NOT track: gitignored scratch (.fak, scratchpad, .dispatch-runs,
	// tools/_registry, ...) and, on this shared trunk checkout, a peer session's
	// uncommitted in-flight files. Both flag refs in content that is not on the trunk
	// as unclassified -- reddening the gate on any working tree that has scratch dirs,
	// and (worse) reddening MY gate for a file only a PEER can classify. Prune to what
	// git tracks; best-effort, so a git failure just falls back to the static skip
	// list below.
	untracked := gitUntrackedPaths(root)
	err := filepath.WalkDir(root, func(path string, d fs.DirEntry, err error) error {
		if err != nil {
			return err
		}
		rel, relErr := filepath.Rel(root, path)
		if relErr != nil {
			return relErr
		}
		rel = filepath.ToSlash(rel)
		if d.IsDir() {
			if rel != "." && untracked[rel] {
				return filepath.SkipDir
			}
			if skipRefAuditDir(rel) {
				return filepath.SkipDir
			}
			return nil
		}
		if untracked[rel] {
			return nil
		}
		if !scanRefAuditFile(rel) {
			return nil
		}
		rows, scanErr := scanHardcodedRefFile(path, rel)
		if scanErr != nil {
			return scanErr
		}
		findings = append(findings, rows...)
		return nil
	})
	return findings, err
}

// gitUntrackedPaths returns the set of repo-relative paths git does not track under
// root -- gitignored scratch AND untracked in-flight files alike -- collapsed to
// directories where git can (`ls-files --directory`).
//
// Omitting --exclude-standard is the deliberate part: with it, `--others` reports
// only NON-ignored untracked paths, so one flag change makes a single call cover both
// families instead of two calls covering one each.
//
// What stays audited is the point: anything in the index is not "other", so a staged
// new file is still scanned and the worker actually committing a fresh unclassified
// ref is still gated by it. Only content nobody has committed or staged -- which no
// worker but its author can classify, and which may never land at all -- drops out.
//
// Best-effort: a git failure (not a repo, git missing) yields nil so the audit still
// runs, just without git-awareness. NUL-delimited so paths with odd characters are
// exact, not git-quoted.
func gitUntrackedPaths(root string) map[string]bool {
	cmd := exec.Command("git", "-C", root, "ls-files", "--others", "--directory", "-z")
	windowgate.ConfigureBackgroundCommand(cmd)
	out, err := cmd.Output()
	if err != nil {
		return nil
	}
	set := map[string]bool{}
	for _, entry := range strings.Split(string(out), "\x00") {
		entry = strings.TrimSuffix(filepath.ToSlash(strings.TrimSpace(entry)), "/")
		if entry != "" {
			set[entry] = true
		}
	}
	return set
}

func scanHardcodedRefFile(path, rel string) ([]RefFinding, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	var out []RefFinding
	// bufio.Scanner caps a token at 64 KiB and fails "token too long" on any
	// longer line; the audit walks generated data files (.json/.jsonl/.txt) that
	// can carry a single multi-KB line, so read with an unbounded bufio.Reader
	// instead and keep the newline-stripping / 1-based line-number semantics.
	reader := bufio.NewReader(f)
	lineNo := 0
	for {
		line, readErr := reader.ReadString('\n')
		if len(line) > 0 {
			lineNo++
			text := strings.TrimRight(line, "\r\n")
			if hardcodedRefLine(text) {
				out = append(out, RefFinding{
					Path:  rel,
					Line:  lineNo,
					Class: ClassifyHardcodedRef(rel, text),
					Text:  strings.TrimSpace(text),
				})
			}
		}
		if readErr != nil {
			if readErr == io.EOF {
				return out, nil
			}
			return out, readErr
		}
	}
}

func hardcodedRefLine(line string) bool {
	for _, pattern := range hardcodedRefPatterns {
		if pattern.MatchString(line) {
			return true
		}
	}
	return false
}

// refClassByExactPath classifies the exact-path occurrences the audit knows by name.
// Consulted before the prefix rules, preserving the precedence these paths had as
// switch arms — e.g. the branch-regime docs stay audit-doc, not the docs/ historical
// family a prefix rule would assign.
var refClassByExactPath = map[string]string{
	"cmd/fak/codex_freshness.go":                         RefClassDevelopmentSource,
	"cmd/fak/debtlane.go":                                RefClassDevelopmentSource,
	"internal/devcmd/extend_preflight.go":                RefClassDevelopmentSource,
	"internal/treedoctor/fleet_doctor.go":                RefClassDevelopmentSource,
	"cmd/fak/verbs_gen.go":                               RefClassDevelopmentSource,
	"cmd/fak/stallscan_skew.go":                          RefClassDevelopmentSource,
	"cmd/fak/sweep_parked.go":                            RefClassDevelopmentSource,
	"cmd/fak/post_commit_cleanup.go":                     RefClassDevelopmentSource,
	"cmd/fak/sync.go":                                    RefClassDevelopmentSource,
	"cmd/fak/trunk_red_claim.go":                         RefClassDevelopmentSource,
	"cmd/fak/wip_park.go":                                RefClassDevelopmentSource,
	"cmd/microcontextdemo/natural_multitool.go":          RefClassFixture,
	"internal/devcmd/ci_preflight.go":                    RefClassDevelopmentSource,
	"internal/safesync/duplicatefix.go":                  RefClassDevelopmentSource,
	"internal/safesync/executor.go":                      RefClassDevelopmentSource,
	"internal/safesync/park.go":                          RefClassDevelopmentSource,
	"internal/safesync/reconcile.go":                     RefClassDevelopmentSource,
	"internal/selfinstall/roles.go":                      RefClassPublicFrontDoor,
	"internal/workdelivery/testdata/e2e/happy-path.json": RefClassFixture,
	"docs/branch-regime-hardcoded-ref-audit.md":          RefClassAuditDoc,
	"docs/branch-regime.md":                              RefClassAuditDoc,
	"docs/ci/workflow-branch-audit.md":                   RefClassAuditDoc,

	".github/branch-integration-closeout.md": RefClassHistorical,
	"BENCHMARK-GOVERNANCE.md":                RefClassHistorical,
	"GPU.md":                                 RefClassHistorical,
	"goals/GOAL-inference-defaults-11580.md": RefClassHistorical,
	"tools/release_cut.py":                   RefClassHistorical,
	"tools/release_next.py":                  RefClassHistorical,

	"AGENTS.md":                                   RefClassDevelopmentSource,
	"CONTRIBUTING.md":                             RefClassDevelopmentSource,
	"cmd/fak/dup.go":                              RefClassDevelopmentSource,
	"tools/issue_resolve_dispatch.py":             RefClassDevelopmentSource,
	"tools/dispatch_worker.py":                    RefClassDevelopmentSource,
	"tools/extend_preflight.py":                   RefClassDevelopmentSource,
	"tools/fleet_control_pane.py":                 RefClassDevelopmentSource,
	"tools/fleet_control_pane_test.py":            RefClassDevelopmentSource,
	"cmd/conceptbench/spine.go":                   RefClassDevelopmentSource,
	"cmd/fak/affected.go":                         RefClassDevelopmentSource,
	"cmd/fak/ci_preflight.go":                     RefClassDevelopmentSource,
	"cmd/fak/doctor.go":                           RefClassDevelopmentSource,
	"cmd/fak/prepush_build.go":                    RefClassDevelopmentSource,
	"cmd/fak/treedoctor.go":                       RefClassDevelopmentSource,
	"cmd/fak/worktree.go":                         RefClassDevelopmentSource,
	"internal/corelockaudit/corelockaudit.go":     RefClassDevelopmentSource,
	"internal/corelockgate/corelockgate.go":       RefClassDevelopmentSource,
	"internal/gitgate/gitgate.go":                 RefClassDevelopmentSource,
	"internal/safecommit/lockcontention.go":       RefClassDevelopmentSource,
	"internal/releasestatus/releasestatus.go":     RefClassDevelopmentSource,
	"internal/treedoctor/treedoctor.go":           RefClassDevelopmentSource,
	"internal/treedoctor/reflocks.go":             RefClassDevelopmentSource,
	"internal/worktreewitness/worktreewitness.go": RefClassDevelopmentSource,
	"tools/issue_resolve_witnessed.py":            RefClassDevelopmentSource,
	"tools/auto_push_on_lag.py":                   RefClassDevelopmentSource,
	"tools/register_push_lag_pusher.ps1":          RefClassDevelopmentSource,
	"tools/register_worktree_doctor.ps1":          RefClassDevelopmentSource,
	"tools/worktree_doctor.py":                    RefClassDevelopmentSource,

	"INDEX.md":                                                       RefClassDevelopmentSource,
	"LEARNING-PATH.md":                                               RefClassDevelopmentSource,
	"cmd/fak/accounts_launch.go":                                     RefClassDevelopmentSource,
	"cmd/fak/benchloop_" + "fleet_dispatch.go":                       RefClassDevelopmentSource,
	"cmd/fak/dispatch_acceptance_resolve.go":                         RefClassDevelopmentSource,
	"cmd/fak/dispatch_order.go":                                      RefClassDevelopmentSource,
	"cmd/fak/guard_skew.go":                                          RefClassDevelopmentSource,
	"cmd/fak/guard_startup.go":                                       RefClassDevelopmentSource,
	"cmd/fak/hygiene_push_scope.go":                                  RefClassDevelopmentSource,
	"cmd/fak/info_lanetag.go":                                        RefClassDevelopmentSource,
	"cmd/fak/sync_drain.go":                                          RefClassDevelopmentSource,
	"cmd/fak/validate.go":                                            RefClassDevelopmentSource,
	"internal/appversion/pathscan.go":                                RefClassDevelopmentSource,
	"internal/cadencereport/collect.go":                              RefClassDevelopmentSource,
	"internal/closureaudit/acceptance.go":                            RefClassDevelopmentSource,
	"internal/fleettrend/fleettrend.go":                              RefClassDevelopmentSource,
	"internal/rsl/rsl.go":                                            RefClassDevelopmentSource,
	"internal/validate/validate.go":                                  RefClassDevelopmentSource,
	"internal/versionskew/versionskew.go":                            RefClassDevelopmentSource,
	"internal/workerworktree/land.go":                                RefClassDevelopmentSource,
	"internal/workerworktree/trunk_unpublished.go":                   RefClassDevelopmentSource,
	"tools/fleet_control_pane_core.py":                               RefClassDevelopmentSource,
	"tools/fleet_control_pane_git.py":                                RefClassDevelopmentSource,
	"tools/issue_resolve_dispatch_witness.py":                        RefClassDevelopmentSource,
	"internal/modelroute/testdata/issue_audit_bundle_real_3851.json": RefClassFixture,
	"tools/concept_disambiguation_scorecard.data/rows-witness-proof-20260709.json": RefClassFixture,

	"cmd/fak/hooks_popup_scan.go":                   RefClassDevelopmentSource,
	"cmd/fak/guard_freshness.go":                    RefClassPublicFrontDoor,
	"cmd/fak/help.go":                               RefClassPublicFrontDoor,
	"cmd/fak/release.go":                            RefClassPublicFrontDoor,
	"cmd/fak/release_status.go":                     RefClassPublicFrontDoor,
	"cmd/fak/releasestale.go":                       RefClassPublicFrontDoor,
	"cmd/fak/selfupdate.go":                         RefClassPublicFrontDoor,
	"cmd/fak/selfupdate_install.go":                 RefClassPublicFrontDoor,
	"internal/selfupdate/cmd/selfupdate.go":         RefClassPublicFrontDoor,
	"internal/selfupdate/cmd/selfupdate_install.go": RefClassPublicFrontDoor,
	"scripts/overnight-check.sh":                    RefClassDevelopmentSource,
	"cmd/fak/usage.go":                              RefClassPublicFrontDoor,
	"internal/devindex/verbs.go":                    RefClassPublicFrontDoor,
	"internal/releasestale/releasestale.go":         RefClassPublicFrontDoor,
	"internal/selfinstall/reap.go":                  RefClassPublicFrontDoor,
	"internal/selfinstall/selfinstall.go":           RefClassPublicFrontDoor,
	"tools/glm_witness_record.py":                   RefClassPublicFrontDoor,
	"tools/install_self_update_schedule.ps1":        RefClassPublicFrontDoor,
	"tools/release_status.py":                       RefClassPublicFrontDoor,
	"tools/issue_resolve_progress.py":               RefClassDevelopmentSource,

	"tools/demo_robustness_scorecard.py": RefClassPublicGuard,

	"cmd/fak/completion.go":            RefClassPublicFrontDoor,
	"cmd/fak/garden_loop.go":           RefClassDevelopmentSource,
	"internal/macbench/agentic_mtp.go": RefClassDevelopmentSource,
	"internal/macbench/validation.go":  RefClassDevelopmentSource,

	// Lane wiring-audit record: its single trunk ref is dated witness prose
	// ("local as of <date>, not yet on origin/main") stating where everyday
	// work lands — the same development-source operator law as AGENTS.md.
	"internal/worktree/WIRING-AUDIT.md": RefClassDevelopmentSource,

	// cifastshard local runner: the default -base is the merge-base of HEAD and
	// origin/main, and its flag help and error text name that trunk ref so an
	// operator knows where the lane is compared — development-source operator
	// law, not a hard-coded branch policy.
	"cmd/cifastshard/local.go": RefClassDevelopmentSource,

	"tools/bench_node.README.md": RefClassFixture,
	"tools/gcp_bench.py":         RefClassFixture,
}

// ClassifyHardcodedRef classifies a single hard-coded branch ref occurrence.
func ClassifyHardcodedRef(path, line string) string {
	p := filepath.ToSlash(path)
	if class, ok := refClassByExactPath[p]; ok {
		return class
	}
	switch {
	case strings.HasPrefix(p, ".github/workflows/"):
		return RefClassWorkflowCovered
	case strings.HasPrefix(p, "internal/branchrole/"):
		return RefClassAuditDoc
	case strings.HasPrefix(p, ".agents/skills/"):
		// Agent skill docs are operational prompt text: their git-workflow
		// instructions (sync, review, worktree) land everyday work on the trunk,
		// the same development-source family as AGENTS.md / CONTRIBUTING.md.
		return RefClassDevelopmentSource
	case strings.HasSuffix(p, "/WIRING-AUDIT.md"):
		// Lane wiring-audit records (debt-wave tickets, internal/* and pkg/*): dated
		// witness prose naming the trunk where work lands or pinning a past trunk
		// state for re-run reproducibility — the same development-source operator law
		// as internal/worktree/WIRING-AUDIT.md. A per-file exact-path entry kept
		// redding the gate on every new lane audit (#1701 recurrence).
		return RefClassDevelopmentSource
	case strings.HasPrefix(p, "docs/stable-releases/") ||
		strings.HasPrefix(p, "docs/_audits/") ||
		strings.HasPrefix(p, "docs/"):
		return RefClassHistorical
	case strings.HasPrefix(p, "tools/dgx_") ||
		strings.HasPrefix(p, "tools/forge-rulesets/"):
		return RefClassPublicFrontDoor
	case strings.HasPrefix(p, "internal/workflowaudit/"):
		return RefClassFixture
	case strings.HasPrefix(p, "tools/bench_migrate") ||
		strings.HasPrefix(p, "tools/schemas/") ||
		strings.HasPrefix(p, "experiments/") ||
		strings.HasSuffix(p, "_test.go") ||
		strings.HasSuffix(p, "_test.py"):
		return RefClassFixture
	default:
		_ = line
		return RefClassUnclassified
	}
}

func skipRefAuditDir(rel string) bool {
	switch rel {
	// ".tmp" is the root session-scratch dir (fs dumps, pin-check checkout
	// copies). It is gitignored, but keep the static skip too so the gate stays
	// green when ignore-awareness is unavailable (git missing / not a repo).
	case ".git", ".idea", ".vscode", ".claude", ".tmp", "node_modules", "vendor":
		return true
	default:
		return strings.HasPrefix(rel, "docs/vendor/")
	}
}

func scanRefAuditFile(rel string) bool {
	if rel == "llms-full.txt" {
		return false
	}
	switch filepath.Ext(rel) {
	case ".go", ".py", ".ps1", ".sh", ".md", ".yml", ".yaml", ".toml", ".txt", ".json":
		return true
	default:
		return false
	}
}
