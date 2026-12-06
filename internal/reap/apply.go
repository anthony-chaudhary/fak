package reap

import (
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"time"

	"github.com/anthony-chaudhary/fak/pkg/sysproc"
)

type fileSnapshot struct {
	rel  string
	abs  string
	data []byte
	mode os.FileMode
}

func PlanDelete(opts DeleteOptions, targets []string) (DeletePlan, error) {
	root := resolveRoot(opts.Root)
	if len(targets) == 0 {
		return DeletePlan{}, errors.New("reap: at least one target is required")
	}

	checks, err := CheckTargets(CheckOptions{Root: root, PeerRoot: opts.PeerRoot}, targets)
	if err != nil {
		return DeletePlan{}, err
	}

	files, err := collectTargetFiles(root, targets)
	if err != nil {
		return DeletePlan{}, err
	}

	hashes := make(map[string]string, len(files))
	for _, rel := range files {
		data, err := os.ReadFile(filepath.Join(root, filepath.FromSlash(rel)))
		if err != nil {
			return DeletePlan{}, err
		}
		hashes[rel] = sha256Hex(data)
	}

	normTargets := make([]string, 0, len(targets))
	for _, t := range targets {
		normTargets = append(normTargets, normalizeRelPath(root, t))
	}

	overall := worstVerdict(checks)
	blocked := isDeleteBlocked(overall, opts)
	companions := dedupeCompanions(checks)

	return DeletePlan{
		Targets:       normTargets,
		Verdict:       overall,
		Blocked:       blocked,
		Results:       checks,
		ContentHashes: hashes,
		Companions:    companions,
		RollbackCmd:   buildRollbackCmd(normTargets),
	}, nil
}

func ApplyDelete(opts DeleteOptions, targets []string) (ApplyReceipt, error) {
	root := resolveRoot(opts.Root)
	plan, err := PlanDelete(opts, targets)
	if err != nil {
		return ApplyReceipt{}, err
	}

	if plan.Verdict == VerdictBlocked && !opts.AllowFrozenABI {
		return ApplyReceipt{}, fmt.Errorf("apply: blocked by frozen ABI or hard gate (%s)", summarizeBlockedReasons(plan.Results))
	}
	if plan.Verdict == VerdictHold && strings.TrimSpace(opts.ForceReason) == "" {
		return ApplyReceipt{}, fmt.Errorf("apply: held by anti-trap (%s); provide ForceReason to override", summarizeHoldReasons(plan.Results))
	}

	files, err := collectTargetFiles(root, targets)
	if err != nil {
		return ApplyReceipt{}, err
	}

	snapshots := make([]fileSnapshot, 0, len(files))
	for _, rel := range files {
		abs := filepath.Join(root, filepath.FromSlash(rel))
		data, err := os.ReadFile(abs)
		if err != nil {
			return ApplyReceipt{}, err
		}
		info, err := os.Stat(abs)
		if err != nil {
			return ApplyReceipt{}, err
		}
		snapshots = append(snapshots, fileSnapshot{
			rel:  rel,
			abs:  abs,
			data: data,
			mode: info.Mode().Perm(),
		})
	}

	receipt := ApplyReceipt{
		Schema:        SchemaWitness,
		DryRun:        opts.DryRun,
		Reachability:  fmt.Sprintf("checked=%d verdict=%s", len(plan.Results), plan.Verdict),
		BuildVet:      "skipped",
		Tests:         "skipped",
		RollbackCmd:   plan.RollbackCmd,
		ContentHashes: plan.ContentHashes,
		RemovedFiles:  files,
		Timestamp:     time.Now().UTC().Format(time.RFC3339),
	}

	if opts.DryRun {
		if opts.WitnessOut != "" {
			if err := writeWitness(root, opts.WitnessOut, receipt); err != nil {
				return receipt, err
			}
		}
		return receipt, nil
	}

	for _, snap := range snapshots {
		if err := os.Remove(snap.abs); err != nil {
			return receipt, err
		}
	}
	pruneEmptyDirs(root, files)

	var architestBackup *fileSnapshot
	if opts.CleanupArchitest {
		backup, edited, err := cleanupArchitestEntries(root, files)
		if err != nil {
			if opts.RollbackOnFail {
				_ = restoreSnapshots(snapshots, architestBackup)
			}
			return receipt, err
		}
		architestBackup = backup
		if edited != "" {
			receipt.CompanionEdits = append(receipt.CompanionEdits, edited)
		}
	}

	if opts.Verify {
		verr := runDeleteVerify(root, opts.VerifyCmd, files)
		if verr != nil {
			if opts.RollbackOnFail {
				_ = restoreSnapshots(snapshots, architestBackup)
				receipt.BuildVet = "rolled_back: " + verr.Error()
			} else {
				receipt.BuildVet = "fail: " + verr.Error()
			}
			if opts.WitnessOut != "" {
				_ = writeWitness(root, opts.WitnessOut, receipt)
			}
			return receipt, verr
		}
		receipt.BuildVet = "pass"
	}

	if opts.RecordTombstone || strings.TrimSpace(opts.Reason) != "" {
		edits, terr := recordApplyTombstones(root, opts, plan.Targets, files)
		if terr != nil {
			return receipt, terr
		}
		receipt.CompanionEdits = append(receipt.CompanionEdits, edits...)
	}

	if opts.WitnessOut != "" {
		if err := writeWitness(root, opts.WitnessOut, receipt); err != nil {
			return receipt, err
		}
	}
	return receipt, nil
}

func worstVerdict(checks []CheckResult) Verdict {
	rank := func(v Verdict) int {
		switch v {
		case VerdictBlocked:
			return 4
		case VerdictHold:
			return 3
		case VerdictAllowR1:
			return 2
		case VerdictAllowR0:
			return 1
		default:
			return 0
		}
	}
	worst := VerdictAllowR0
	for _, c := range checks {
		if rank(c.Verdict) > rank(worst) {
			worst = c.Verdict
		}
	}
	return worst
}

func isDeleteBlocked(v Verdict, opts DeleteOptions) bool {
	if v == VerdictBlocked && !opts.AllowFrozenABI {
		return true
	}
	if v == VerdictHold && strings.TrimSpace(opts.ForceReason) == "" {
		return true
	}
	return false
}

func dedupeCompanions(checks []CheckResult) []CompanionSite {
	seen := make(map[string]struct{})
	var out []CompanionSite
	for _, c := range checks {
		for _, comp := range c.Companions {
			key := fmt.Sprintf("%s|%s|%d|%s", comp.Kind, comp.File, comp.Line, comp.Detail)
			if _, ok := seen[key]; ok {
				continue
			}
			seen[key] = struct{}{}
			out = append(out, comp)
		}
	}
	return out
}

func buildRollbackCmd(targets []string) string {
	quoted := make([]string, 0, len(targets))
	for _, t := range targets {
		quoted = append(quoted, fmt.Sprintf("%q", filepath.ToSlash(t)))
	}
	return "git checkout -- " + strings.Join(quoted, " ")
}

func summarizeBlockedReasons(checks []CheckResult) string {
	var parts []string
	for _, c := range checks {
		if c.Verdict == VerdictBlocked {
			parts = append(parts, fmt.Sprintf("%s: %s", c.Target, c.Reason))
		}
	}
	return strings.Join(parts, "; ")
}

func summarizeHoldReasons(checks []CheckResult) string {
	var parts []string
	for _, c := range checks {
		if c.Verdict == VerdictHold {
			parts = append(parts, fmt.Sprintf("%s: %s", c.Target, c.Reason))
		}
	}
	return strings.Join(parts, "; ")
}

func cleanupArchitestEntries(root string, removedFiles []string) (*fileSnapshot, string, error) {
	pkgs := removedInternalPkgs(root, removedFiles)
	if len(pkgs) == 0 {
		return nil, "", nil
	}

	archRel := "internal/architest/architest_test.go"
	archAbs := filepath.Join(root, filepath.FromSlash(archRel))
	info, err := os.Stat(archAbs)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return nil, "", nil
		}
		return nil, "", err
	}
	origData, err := os.ReadFile(archAbs)
	if err != nil {
		return nil, "", err
	}

	backup := &fileSnapshot{
		rel:  archRel,
		abs:  archAbs,
		data: origData,
		mode: info.Mode().Perm(),
	}

	content := strings.ReplaceAll(string(origData), "\r\n", "\n")
	lines := strings.Split(content, "\n")
	kept := make([]string, 0, len(lines))
	removedCount := 0

	for _, line := range lines {
		trimmed := strings.TrimSpace(line)
		matched := false
		for _, pkg := range pkgs {
			if strings.HasPrefix(trimmed, fmt.Sprintf("%q:", pkg)) {
				matched = true
				break
			}
		}
		if matched {
			removedCount++
			continue
		}
		kept = append(kept, line)
	}

	if removedCount == 0 {
		return nil, "", nil
	}
	if err := os.WriteFile(archAbs, []byte(strings.Join(kept, "\n")), backup.mode); err != nil {
		return backup, "", err
	}
	return backup, fmt.Sprintf("%s: removed %d tier entry(s) for %s", archRel, removedCount, strings.Join(pkgs, ",")), nil
}

func removedInternalPkgs(root string, removedFiles []string) []string {
	candidates := make(map[string]struct{})
	for _, rel := range removedFiles {
		norm := filepath.ToSlash(rel)
		if !strings.HasPrefix(norm, "internal/") {
			continue
		}
		rest := strings.TrimPrefix(norm, "internal/")
		parts := strings.Split(rest, "/")
		if len(parts) < 2 {
			continue
		}
		pkg := parts[0]
		if pkg == "" || pkg == "architest" {
			continue
		}
		candidates[pkg] = struct{}{}
	}

	var out []string
	for pkg := range candidates {
		pkgDir := filepath.Join(root, "internal", pkg)
		if !dirHasGoFiles(pkgDir) {
			out = append(out, pkg)
		}
	}
	sort.Strings(out)
	return out
}

func dirHasGoFiles(dir string) bool {
	entries, err := os.ReadDir(dir)
	if err != nil {
		return false
	}
	for _, e := range entries {
		if !e.IsDir() && strings.HasSuffix(e.Name(), ".go") {
			return true
		}
	}
	return false
}

func restoreSnapshots(snapshots []fileSnapshot, architestBackup *fileSnapshot) error {
	for _, snap := range snapshots {
		if err := os.MkdirAll(filepath.Dir(snap.abs), 0o755); err != nil {
			return err
		}
		if err := os.WriteFile(snap.abs, snap.data, snap.mode); err != nil {
			return err
		}
	}
	if architestBackup != nil {
		if err := os.MkdirAll(filepath.Dir(architestBackup.abs), 0o755); err != nil {
			return err
		}
		if err := os.WriteFile(architestBackup.abs, architestBackup.data, architestBackup.mode); err != nil {
			return err
		}
	}
	return nil
}

func runDeleteVerify(root string, verifyCmd []string, removedFiles []string) error {
	if len(verifyCmd) > 0 {
		cmd := exec.Command(verifyCmd[0], verifyCmd[1:]...)
		cmd.Dir = root
		out, err := cmd.CombinedOutput()
		if err != nil {
			return fmt.Errorf("%w: %s", err, strings.TrimSpace(string(out)))
		}
		return nil
	}

	pkgs := affectedGoPackages(root, removedFiles)
	if len(pkgs) == 0 {
		pkgs = []string{"./..."}
	}

	buildArgs := append([]string{"build"}, pkgs...)
	buildCmd := exec.Command("go", buildArgs...)
	sysproc.ConfigureBackground(buildCmd)
	buildCmd.Dir = root
	if out, err := buildCmd.CombinedOutput(); err != nil {
		return fmt.Errorf("go build failed: %w: %s", err, strings.TrimSpace(string(out)))
	}

	vetArgs := append([]string{"vet"}, pkgs...)
	vetCmd := exec.Command("go", vetArgs...)
	sysproc.ConfigureBackground(vetCmd)
	vetCmd.Dir = root
	if out, err := vetCmd.CombinedOutput(); err != nil {
		return fmt.Errorf("go vet failed: %w: %s", err, strings.TrimSpace(string(out)))
	}
	return nil
}

func affectedGoPackages(root string, removedFiles []string) []string {
	dirs := make(map[string]struct{})
	for _, rel := range removedFiles {
		if !strings.HasSuffix(rel, ".go") {
			continue
		}
		d := filepath.ToSlash(filepath.Dir(rel))
		absDir := filepath.Join(root, filepath.FromSlash(d))
		if dirHasGoFiles(absDir) {
			dirs["./"+strings.TrimPrefix(d, "./")] = struct{}{}
		}
	}
	out := make([]string, 0, len(dirs))
	for d := range dirs {
		out = append(out, d)
	}
	sort.Strings(out)
	return out
}

func writeWitness(root, witnessOut string, receipt ApplyReceipt) error {
	outPath := resolvePathUnderRoot(root, witnessOut)
	return writeJSONFile(outPath, receipt)
}

func recordApplyTombstones(root string, opts DeleteOptions, targets, removedFiles []string) ([]string, error) {
	parentCommit := gitHeadSHA(root)
	reason := strings.TrimSpace(opts.Reason)
	if reason == "" {
		reason = "verified dead via fak reap apply"
	}
	now := time.Now().UTC()
	for _, target := range targets {
		normTarget := strings.TrimSuffix(filepath.ToSlash(target), "/")
		if normTarget == "" {
			continue
		}
		fileCount := countTargetRemovedFiles(normTarget, removedFiles)
		summary := strings.TrimSpace(opts.Summary)
		if summary == "" {
			summary = "Reaped " + normTarget + " (" + strconv.Itoa(fileCount) + " file(s))"
		}
		if _, err := RecordTombstone(TombstoneOptions{
			Root:          root,
			Registry:      opts.TombstoneRegistry,
			Target:        normTarget,
			ParentCommit:  parentCommit,
			Summary:       summary,
			Reason:        reason,
			Replacement:   opts.Replacement,
			ReusableValue: opts.ReusableValue,
			References:    opts.References,
			FilesCount:    fileCount,
			Now:           now,
		}); err != nil {
			return nil, err
		}
	}
	regRel := DefaultTombstoneRegistryRel
	if strings.TrimSpace(opts.TombstoneRegistry) != "" {
		regRel = normalizeRelPath(root, opts.TombstoneRegistry)
	}
	return []string{regRel, DefaultTombstoneMarkdownRel}, nil
}

func countTargetRemovedFiles(normTarget string, removedFiles []string) int {
	n := 0
	for _, f := range removedFiles {
		nf := filepath.ToSlash(f)
		if nf == normTarget || strings.HasPrefix(nf, normTarget+"/") {
			n++
		}
	}
	if n == 0 {
		return len(removedFiles)
	}
	return n
}

func gitHeadSHA(root string) string {
	cmd := exec.Command("git", "-C", root, "rev-parse", "HEAD")
	sysproc.ConfigureBackground(cmd)
	out, err := cmd.Output()
	if err != nil {
		return ""
	}
	return strings.TrimSpace(string(out))
}
