package workerworktree

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	pathpkg "path"
	"path/filepath"
	"sort"
	"strings"
	"time"
)

const (
	preparedLandTTL        = 14 * 24 * time.Hour
	preparedLandMaxEntries = 500
)

const (
	PreparedLandSchema       = "fak.prepared-land/v1"
	PreparedLandGateContract = "workerworktree-exact-candidate/v1"

	LandResultPrepared          = "prepared"
	LandResultPreparedMismatch  = "prepared-land-mismatch"
	LandResultPreparedReprepare = "prepared-land-reprepare"
)

type ProspectiveVerificationBinding struct {
	Command string   `json:"command"`
	Tags    []string `json:"tags,omitempty"`
}

type PreparedLandReceipt struct {
	SourceLease         *SourceLeaseFence              `json:"source_lease,omitempty"`
	Schema              string                         `json:"schema"`
	GateContract        string                         `json:"gate_contract"`
	ReceiptID           string                         `json:"receipt_id"`
	TargetRef           string                         `json:"target_ref"`
	ParentSHA           string                         `json:"parent_sha"`
	TreeSHA             string                         `json:"tree_sha"`
	CandidateSHA        string                         `json:"candidate_sha"`
	PathsDigest         string                         `json:"paths_digest"`
	VerifyCommandDigest string                         `json:"verify_command_digest"`
	TagsDigest          string                         `json:"tags_digest"`
	Verdict             string                         `json:"verdict"`
	RecoveryRef         string                         `json:"recovery_ref"`
	Paths               []string                       `json:"paths"`
	CandidatePaths      []string                       `json:"candidate_paths"`
	Verification        ProspectiveVerificationBinding `json:"verification"`
	Disambiguation      PreparedLandDisambiguation     `json:"disambiguation"`
}

// PreparedLandDisambiguation binds the prepared candidate to the exact three
// Git trees and analyzer contract that produced its whole-tree verdict. Accept
// can therefore prove that the prepared verdict is still applicable without
// repeating the analyzer. The outer receipt hash covers every field.
type PreparedLandDisambiguation struct {
	Required               bool   `json:"required"`
	Applicable             bool   `json:"applicable"`
	RootTreeSHA            string `json:"root_tree_sha"`
	WorktreeTreeSHA        string `json:"worktree_tree_sha"`
	CandidateTreeSHA       string `json:"candidate_tree_sha"`
	AnalyzerIdentity       string `json:"analyzer_identity"`
	RootCacheIdentity      string `json:"root_cache_identity,omitempty"`
	WorktreeCacheIdentity  string `json:"worktree_cache_identity,omitempty"`
	CandidateCacheIdentity string `json:"candidate_cache_identity,omitempty"`
	Verdict                string `json:"verdict"`
}

type PreparedLandExpectation struct {
	ReceiptID    string
	Paths        []string
	Verification ProspectiveVerificationBinding
}

type preparedLandCapture struct {
	sourceLease *SourceLeaseFence
	binding     ProspectiveVerificationBinding
	paths       []string
	receipt     PreparedLandReceipt
}

func PrepareProspectiveLand(root, wtPath, baseSHA, msgFile string, paths []string, binding ProspectiveVerificationBinding, verify VerifyHook, prospectiveVerify ProspectiveVerifyHook, git GitRunner, opts ...LandOption) (PreparedLandReceipt, Result) {
	if prospectiveVerify == nil {
		return PreparedLandReceipt{}, Result{OK: false, Code: LandResultPreparedMismatch, Preserved: true, Reason: "prospective verifier is required"}
	}
	normalizedPaths, err := normalizePreparedPaths(paths)
	if err != nil || len(normalizedPaths) == 0 {
		return PreparedLandReceipt{}, Result{OK: false, Code: LandResultPreparedMismatch, Preserved: true, Reason: "explicit prepared landing paths are required", Detail: errorDetail(err)}
	}
	normalizedBinding, err := normalizeVerificationBinding(binding)
	if err != nil {
		return PreparedLandReceipt{}, Result{OK: false, Code: LandResultPreparedMismatch, Preserved: true, Reason: "invalid prospective verification binding", Detail: err.Error()}
	}
	capture := &preparedLandCapture{binding: normalizedBinding, paths: normalizedPaths, sourceLease: newLandConfig(opts).sourceLease}
	res := landPrepared(root, wtPath, baseSHA, msgFile, paths, verify, prospectiveVerify, capture, git, opts...)
	return capture.receipt, res
}

func AcceptPreparedLand(root, wtPath string, expected PreparedLandExpectation, git GitRunner, opts ...LandOption) Result {
	cfg := newLandConfig(opts)
	expectedID := strings.ToLower(strings.TrimSpace(expected.ReceiptID))
	if !validReceiptID(expectedID) {
		return preparedMismatch("invalid prepared landing receipt ID", "")
	}
	expectedPaths, err := normalizePreparedPaths(expected.Paths)
	if err != nil || len(expectedPaths) == 0 {
		return preparedMismatch("invalid expected prepared landing paths", errorDetail(err))
	}
	expectedBinding, err := normalizeVerificationBinding(expected.Verification)
	if err != nil {
		return preparedMismatch("invalid expected verification binding", err.Error())
	}
	path, err := PreparedLandReceiptPath(root, expectedID, git)
	if err != nil {
		return preparedReprepare("prepared landing receipt is unavailable", err.Error())
	}
	data, err := os.ReadFile(path)
	if err != nil {
		return preparedReprepare("prepared landing receipt is unavailable", err.Error())
	}
	var receipt PreparedLandReceipt
	if err := json.Unmarshal(data, &receipt); err != nil {
		return preparedMismatch("prepared landing receipt is malformed", err.Error())
	}
	if receipt.ReceiptID != expectedID || receipt.Schema != PreparedLandSchema ||
		receipt.GateContract != PreparedLandGateContract || receipt.Verdict != "verified" {
		return preparedMismatch("prepared landing receipt contract mismatch", "")
	}
	canonicalID, err := preparedReceiptID(receipt)
	if err != nil || canonicalID != expectedID {
		return preparedMismatch("prepared landing receipt integrity mismatch", errorDetail(err))
	}
	if !sameSourceLease(receipt.SourceLease, cfg.sourceLease) {
		return sourceFenceRefusal("prepared source lease does not match presented source tuple", "")
	}
	if _, refusal := landSourceSnapshot(root, cfg, git); refusal != nil {
		return *refusal
	}
	var mismatches []string
	if receipt.PathsDigest != digestStrings(expectedPaths) {
		mismatches = append(mismatches, "paths")
	}
	if receipt.VerifyCommandDigest != digestStrings([]string{expectedBinding.Command}) {
		mismatches = append(mismatches, "verification_command")
	}
	if receipt.TagsDigest != digestStrings(expectedBinding.Tags) {
		mismatches = append(mismatches, "tags")
	}
	if len(mismatches) > 0 {
		return preparedMismatch("prepared landing expectations do not match receipt", strings.Join(mismatches, ","))
	}
	receiptPaths, err := normalizePreparedPaths(receipt.Paths)
	if err != nil || len(receiptPaths) == 0 || digestStrings(receiptPaths) != receipt.PathsDigest {
		return preparedMismatch("prepared landing receipt path binding mismatch", errorDetail(err))
	}
	storedBinding, err := normalizeVerificationBinding(receipt.Verification)
	if err != nil || digestStrings([]string{storedBinding.Command}) != receipt.VerifyCommandDigest || digestStrings(storedBinding.Tags) != receipt.TagsDigest {
		return preparedMismatch("prepared landing receipt verification binding mismatch", errorDetail(err))
	}
	if got, err := normalizePreparedPaths(receipt.CandidatePaths); err != nil || len(got) == 0 {
		return preparedMismatch("prepared landing receipt has invalid candidate paths", errorDetail(err))
	} else {
		receipt.CandidatePaths = got
	}
	if rc, out := run(git, root, []string{"rev-parse", "--verify", receipt.CandidateSHA + "^{commit}"}); rc != 0 || strings.TrimSpace(out) != receipt.CandidateSHA {
		return preparedReprepare("prepared candidate commit is unavailable", tail(out, 200))
	}
	if rc, out := run(git, root, []string{"rev-parse", "--verify", receipt.CandidateSHA + "^{tree}"}); rc != 0 || strings.TrimSpace(out) != receipt.TreeSHA {
		return preparedMismatch("prepared candidate tree mismatch", tail(out, 200))
	}
	if rc, out := run(git, root, []string{"rev-parse", "--verify", receipt.RecoveryRef + "^{commit}"}); rc != 0 || strings.TrimSpace(out) != receipt.CandidateSHA {
		return preparedMismatch("prepared recovery reference is unavailable", tail(out, 200))
	}
	rc, current := run(git, root, []string{"rev-parse", "--verify", receipt.TargetRef + "^{commit}"})
	if rc != 0 {
		return preparedReprepare("prepared target moved; prepare again", tail(current, 200))
	}
	currentTarget := strings.TrimSpace(current)
	if currentTarget == receipt.CandidateSHA {
		rc, head := run(git, root, []string{"rev-parse", "--verify", "HEAD^{commit}"})
		if rc != 0 || strings.TrimSpace(head) != receipt.CandidateSHA {
			return preparedReprepare("prepared target moved; prepare again", tail(head, 200))
		}
		if refusal := validatePreparedLandDisambiguationAt(root, wtPath, receipt, receipt.ParentSHA, git); !refusal.OK {
			return refusal
		}
		if refusal := revalidatePreparedLandForRootSync(root, wtPath, receipt, cfg, git); !refusal.OK {
			return refusal
		}
		sync := syncSharedCheckout(git, root, receipt.ParentSHA, receipt.CandidateSHA, receipt.CandidatePaths)
		return withSharedSync(Result{OK: true, Code: LandResultSuccess, Applied: true, Committed: true, CommitSHA: receipt.CandidateSHA,
			Reason: "resumed shared-root sync for accepted verified prospective landing " + shortSHA(receipt.CandidateSHA),
			Detail: "recovery-ref=" + receipt.RecoveryRef, RecoveryRef: receipt.RecoveryRef}, sync, receipt.CandidateSHA)
	}
	if currentTarget != receipt.ParentSHA {
		return preparedReprepare("prepared target moved; prepare again", tail(current, 200))
	}
	if refusal := validatePreparedLandDisambiguation(root, wtPath, receipt, git); !refusal.OK {
		return refusal
	}
	if refusal := revalidatePreparedLand(root, wtPath, receipt, cfg, git); !refusal.OK {
		return refusal
	}
	rc, out, fenceRefusal := landCompareAndSwap(root, receipt.TargetRef, receipt.CandidateSHA, receipt.ParentSHA, cfg, git)
	if fenceRefusal != nil {
		return *fenceRefusal
	}
	if rc != 0 {
		return preparedReprepare("prepared target changed during acceptance; prepare again", tail(out, 200))
	}
	sync := syncSharedCheckout(git, root, receipt.ParentSHA, receipt.CandidateSHA, receipt.CandidatePaths)
	return withSharedSync(Result{OK: true, Code: LandResultSuccess, Applied: true, Committed: true, CommitSHA: receipt.CandidateSHA,
		Reason: "accepted verified prospective landing " + shortSHA(receipt.CandidateSHA),
		Detail: "recovery-ref=" + receipt.RecoveryRef, RecoveryRef: receipt.RecoveryRef}, sync, receipt.CandidateSHA)
}

func revalidatePreparedLand(root, wtPath string, receipt PreparedLandReceipt, cfg landConfig, git GitRunner) Result {
	return revalidatePreparedLandWithRootState(root, wtPath, receipt, cfg, false, git)
}

func revalidatePreparedLandForRootSync(root, wtPath string, receipt PreparedLandReceipt, cfg landConfig, git GitRunner) Result {
	return revalidatePreparedLandWithRootState(root, wtPath, receipt, cfg, true, git)
}

func revalidatePreparedLandWithRootState(root, wtPath string, receipt PreparedLandReceipt, cfg landConfig, rootSyncRecovery bool, git GitRunner) Result {
	if info, err := os.Stat(wtPath); err != nil || !info.IsDir() {
		return preparedReprepare("prepared worktree is unavailable", errorDetail(err))
	}
	if rc, out := run(git, wtPath, []string{"rev-parse", "--is-inside-work-tree"}); rc != 0 || strings.TrimSpace(out) != "true" {
		return preparedReprepare("prepared worktree metadata is unavailable", tail(out, 200))
	}
	rootCommon, rootErr := preparedGitCommonDir(root, git)
	worktreeCommon, worktreeErr := preparedGitCommonDir(wtPath, git)
	if rootErr != nil || worktreeErr != nil || !preparedCommonDirMatches(rootCommon, worktreeCommon, wtPath) {
		return preparedReprepare("prepared worktree belongs to a different repository", "")
	}
	// The checked-out-branch equality is only meaningful for the default land,
	// which targets whatever the root checkout has checked out. With an explicit
	// branch ref the land targets that ref regardless of the root's HEAD, so the
	// equality is not required (and would wrongly refuse a main-based land while
	// the root sits on a peer branch).
	if cfg.branchRef == "" {
		rc, branch := run(git, root, []string{"symbolic-ref", "--quiet", "HEAD"})
		if rc != 0 || strings.TrimSpace(branch) != receipt.TargetRef {
			return preparedReprepare("checked-out target branch changed; prepare again", tail(branch, 200))
		}
	}
	rc, parent := run(git, root, []string{"rev-parse", "--verify", receipt.CandidateSHA + "^1"})
	if rc != 0 || strings.TrimSpace(parent) != receipt.ParentSHA {
		return preparedMismatch("prepared candidate parent mismatch", tail(parent, 200))
	}
	// The name list must enumerate the SAME path sides prepare recorded:
	// expandLandPaths builds CandidatePaths with --no-ext-diff --no-renames, so a
	// rename lands as two entries (source deletion + destination addition). Git's
	// default rename detection would collapse each pair to its destination only,
	// making every rename-bearing candidate fail this digest check.
	rc, names := run(git, root, []string{"diff", "--no-ext-diff", "--no-textconv", "--no-renames", "--name-only", "-z", receipt.ParentSHA, receipt.CandidateSHA})
	if rc != 0 {
		return preparedMismatch("could not read prepared candidate paths", tail(names, 200))
	}
	nameParts := strings.Split(names, "\x00")
	actualPaths := make([]string, 0, len(nameParts))
	for _, name := range nameParts {
		if name != "" {
			actualPaths = append(actualPaths, strings.ReplaceAll(name, "\\", "/"))
		}
	}
	actualPaths = normalizeStrings(actualPaths)
	if digestStrings(actualPaths) != digestStrings(receipt.CandidatePaths) {
		return preparedMismatch("prepared candidate changed-path set mismatch", "")
	}
	if len(cfg.LeasedGlobs) > 0 {
		if err := ValidateWorkerTreeDisjointness(actualPaths, cfg.LeasedGlobs); err != nil {
			return preparedMismatch("prepared candidate is outside the accepted lease", err.Error())
		}
	}
	if rootSyncRecovery {
		if err := validatePreparedRootSyncPaths(root, receipt, git); err != nil {
			return preparedReprepare("shared checkout has overlapping local changes", err.Error())
		}
	} else {
		statusArgs := append([]string{"status", "--porcelain", "--"}, receipt.CandidatePaths...)
		if rc, out := run(git, root, statusArgs); rc != 0 || strings.TrimSpace(out) != "" {
			return preparedReprepare("shared checkout has overlapping local changes", tail(out, 200))
		}
	}
	rc, diff := run(git, root, neutralCaptureArgs("diff", "--no-ext-diff", "--no-textconv", "--binary", receipt.ParentSHA, receipt.CandidateSHA))
	if rc != 0 {
		return preparedMismatch("could not read prepared candidate diff", tail(diff, 200))
	}
	rc, message := run(git, root, []string{"show", "-s", "--format=%B", receipt.CandidateSHA})
	if rc != 0 {
		return preparedMismatch("could not read prepared candidate message", tail(message, 200))
	}
	msg, err := os.CreateTemp("", "fak-prepared-msg-*.txt")
	if err != nil {
		return preparedReprepare("could not stage prepared message for policy admission", err.Error())
	}
	msgPath := msg.Name()
	defer os.Remove(msgPath)
	if _, err := msg.WriteString(message); err != nil {
		_ = msg.Close()
		return preparedReprepare("could not stage prepared message for policy admission", err.Error())
	}
	if err := msg.Close(); err != nil {
		return preparedReprepare("could not stage prepared message for policy admission", err.Error())
	}
	if refusal, fired := coreLockLandGate(root, strings.Join(actualPaths, "\n"), diff, msgPath, cfg, git); fired {
		refusal.Preserved = true
		return refusal
	}
	return Result{OK: true}
}

func validatePreparedRootSyncPaths(root string, receipt PreparedLandReceipt, git GitRunner) error {
	for _, path := range receipt.CandidatePaths {
		hidden, err := preparedPathHasHiddenIndexFlag(root, path, git)
		if err != nil {
			return err
		}
		if hidden {
			return fmt.Errorf("sealed candidate path %q has an index flag that hides worktree changes", path)
		}
		indexParent, err := preparedIndexMatchesRevision(root, receipt.ParentSHA, path, git)
		if err != nil {
			return err
		}
		indexCandidate, err := preparedIndexMatchesRevision(root, receipt.CandidateSHA, path, git)
		if err != nil {
			return err
		}
		worktreeParent, err := preparedWorktreeMatchesRevision(root, receipt.ParentSHA, path, git)
		if err != nil {
			return err
		}
		worktreeCandidate, err := preparedWorktreeMatchesRevision(root, receipt.CandidateSHA, path, git)
		if err != nil {
			return err
		}
		if (!indexParent && !indexCandidate) || (!worktreeParent && !worktreeCandidate) {
			return fmt.Errorf("sealed candidate path %q is neither parent nor candidate state", path)
		}
	}
	return nil
}

func preparedPathHasHiddenIndexFlag(root, path string, git GitRunner) (bool, error) {
	rc, out := run(git, root, []string{"ls-files", "-v", "-z", "--", path})
	if rc != 0 {
		return false, fmt.Errorf("could not inspect sealed index flags for %q: %s", path, tail(out, 200))
	}
	for _, entry := range strings.Split(out, "\x00") {
		if len(entry) < 3 || entry[1] != ' ' || syncPathKey(entry[2:]) != syncPathKey(path) {
			continue
		}
		tag := entry[0]
		return tag == 'S' || tag >= 'a' && tag <= 'z', nil
	}
	return false, nil
}

func preparedIndexMatchesRevision(root, revision, path string, git GitRunner) (bool, error) {
	rc, out := run(git, root, []string{"diff", "--cached", "--quiet", "--no-ext-diff", "--no-textconv", revision, "--", path})
	switch rc {
	case 0:
		return true, nil
	case 1:
		return false, nil
	default:
		return false, fmt.Errorf("could not compare sealed index path %q: %s", path, tail(out, 200))
	}
}

func preparedWorktreeMatchesRevision(root, revision, path string, git GitRunner) (bool, error) {
	present, err := preparedRevisionHasPath(root, revision, path, git)
	if err != nil {
		return false, err
	}
	if !present {
		_, err := os.Lstat(filepath.Join(root, filepath.FromSlash(path)))
		if os.IsNotExist(err) {
			return true, nil
		}
		if err != nil {
			return false, fmt.Errorf("could not inspect sealed worktree path %q: %w", path, err)
		}
		return false, nil
	}
	rc, out := run(git, root, []string{"diff", "--quiet", "--no-ext-diff", "--no-textconv", revision, "--", path})
	switch rc {
	case 0:
		return true, nil
	case 1:
		return false, nil
	default:
		return false, fmt.Errorf("could not compare sealed worktree path %q: %s", path, tail(out, 200))
	}
}

func preparedRevisionHasPath(root, revision, path string, git GitRunner) (bool, error) {
	rc, out := run(git, root, []string{"ls-tree", "-z", revision, "--", path})
	if rc != 0 {
		return false, fmt.Errorf("could not inspect sealed revision path %q: %s", path, tail(out, 200))
	}
	for _, entry := range strings.Split(out, "\x00") {
		_, name, ok := strings.Cut(entry, "\t")
		if ok && syncPathKey(name) == syncPathKey(path) {
			return true, nil
		}
	}
	return false, nil
}

const (
	preparedDisambiguationVerified     = "verified"
	preparedDisambiguationInapplicable = "verified-inapplicable"
	preparedDisambiguationNotRequired  = "not-required"
)

func bindPreparedLandDisambiguation(root, wtPath, rootRevision, candidateTree string, paths []string, witnesses *DisambiguationWitnesses, git GitRunner) (PreparedLandDisambiguation, error) {
	rootTree, err := preparedLandTreeSHA(root, rootRevision, git)
	if err != nil {
		return PreparedLandDisambiguation{}, fmt.Errorf("bind root disambiguation tree: %w", err)
	}
	worktreeTree, err := preparedLandTreeSHA(wtPath, "HEAD", git)
	if err != nil {
		return PreparedLandDisambiguation{}, fmt.Errorf("bind worker disambiguation tree: %w", err)
	}
	candidateTree, err = preparedLandTreeSHA(root, candidateTree, git)
	if err != nil {
		return PreparedLandDisambiguation{}, fmt.Errorf("bind candidate disambiguation tree: %w", err)
	}
	binding := PreparedLandDisambiguation{
		Required:         disambiguationRelevant(paths),
		RootTreeSHA:      rootTree,
		WorktreeTreeSHA:  worktreeTree,
		CandidateTreeSHA: candidateTree,
		AnalyzerIdentity: preparedDisambiguationAnalyzerIdentity(),
	}
	if !binding.Required {
		if witnesses != nil {
			return PreparedLandDisambiguation{}, errors.New("unexpected disambiguation witness for an irrelevant candidate")
		}
		binding.Verdict = preparedDisambiguationNotRequired
		return binding, nil
	}
	applicable, err := preparedDisambiguationApplicable(root, binding)
	if err != nil {
		return PreparedLandDisambiguation{}, fmt.Errorf("bind disambiguation applicability: %w", err)
	}
	if applicable != (witnesses != nil) {
		return PreparedLandDisambiguation{}, errors.New("disambiguation applicability changed while preparing receipt")
	}
	if witnesses == nil {
		binding.Verdict = preparedDisambiguationInapplicable
		return binding, nil
	}
	binding.Applicable = true
	binding.RootCacheIdentity = witnesses.Before.CacheIdentity
	binding.WorktreeCacheIdentity = witnesses.Worktree.CacheIdentity
	binding.CandidateCacheIdentity = witnesses.PostApply.CacheIdentity
	if err := validatePreparedDisambiguationCacheIdentities(binding); err != nil {
		return PreparedLandDisambiguation{}, err
	}
	binding.Verdict = preparedDisambiguationVerified
	return binding, nil
}

func validatePreparedLandDisambiguation(root, wtPath string, receipt PreparedLandReceipt, git GitRunner) Result {
	return validatePreparedLandDisambiguationAt(root, wtPath, receipt, "HEAD", git)
}

func validatePreparedLandDisambiguationAt(root, wtPath string, receipt PreparedLandReceipt, rootRevision string, git GitRunner) Result {
	binding := receipt.Disambiguation
	if binding.AnalyzerIdentity != preparedDisambiguationAnalyzerIdentity() ||
		binding.CandidateTreeSHA != receipt.TreeSHA || binding.Required != disambiguationRelevant(receipt.CandidatePaths) {
		return preparedMismatch("prepared disambiguation binding mismatch", "")
	}
	rootTree, err := preparedLandTreeSHA(root, rootRevision, git)
	if err != nil {
		return preparedReprepare("could not recheck prepared disambiguation root", err.Error())
	}
	worktreeTree, err := preparedLandTreeSHA(wtPath, "HEAD", git)
	if err != nil {
		return preparedReprepare("could not recheck prepared disambiguation worktree", err.Error())
	}
	if rootTree != binding.RootTreeSHA || worktreeTree != binding.WorktreeTreeSHA {
		return preparedReprepare("prepared disambiguation input trees changed", "prepare again on the current root and worker trees")
	}
	if !binding.Required {
		if binding.Applicable || binding.Verdict != preparedDisambiguationNotRequired || preparedDisambiguationHasCacheIdentity(binding) {
			return preparedMismatch("prepared disambiguation binding mismatch", "irrelevant candidate carried an oracle verdict")
		}
		return Result{OK: true}
	}
	applicable, err := preparedDisambiguationApplicable(root, binding)
	if err != nil {
		return withPreparedDisambiguationTimeout(preparedReprepare("could not recheck prepared disambiguation applicability", err.Error()), err)
	}
	if applicable != binding.Applicable {
		return preparedMismatch("prepared disambiguation applicability mismatch", "")
	}
	if !binding.Applicable {
		if binding.Verdict != preparedDisambiguationInapplicable || preparedDisambiguationHasCacheIdentity(binding) {
			return preparedMismatch("prepared disambiguation binding mismatch", "inapplicable oracle carried a cache verdict")
		}
		return Result{OK: true}
	}
	if binding.Verdict != preparedDisambiguationVerified {
		return preparedMismatch("prepared disambiguation verdict mismatch", "")
	}
	if err := validatePreparedDisambiguationCacheIdentities(binding); err != nil {
		return preparedMismatch("prepared disambiguation cache binding mismatch", err.Error())
	}
	return Result{OK: true}
}

func preparedLandTreeSHA(repo, revision string, git GitRunner) (string, error) {
	rc, out := run(git, repo, []string{"rev-parse", "--verify", strings.TrimSpace(revision) + "^{tree}"})
	if rc != 0 {
		return "", errors.New(tail(out, 200))
	}
	tree := strings.TrimSpace(out)
	if raw, err := hex.DecodeString(tree); err != nil || (len(raw) != 20 && len(raw) != sha256.Size) {
		return "", fmt.Errorf("invalid tree identity %q", tree)
	}
	return tree, nil
}

func preparedDisambiguationAnalyzerIdentity() string {
	return digestStrings([]string{
		disambiguationCacheSchema,
		disambiguationAnalyzerConfig,
		disambiguationAnalyzerVersion,
		disambiguationAnalyzerSources,
		disambiguationAnalyzerContractPath,
	})
}

func preparedDisambiguationHasCacheIdentity(binding PreparedLandDisambiguation) bool {
	return binding.RootCacheIdentity != "" || binding.WorktreeCacheIdentity != "" || binding.CandidateCacheIdentity != ""
}

func validatePreparedDisambiguationCacheIdentities(binding PreparedLandDisambiguation) error {
	want := []string{
		disambiguationCacheKey(binding.RootTreeSHA),
		disambiguationCacheKey(binding.WorktreeTreeSHA),
		disambiguationCacheKey(binding.CandidateTreeSHA),
	}
	got := []string{binding.RootCacheIdentity, binding.WorktreeCacheIdentity, binding.CandidateCacheIdentity}
	for i := range want {
		if got[i] != want[i] {
			return fmt.Errorf("view %d cache identity does not match its tree", i)
		}
	}
	return nil
}

// preparedDisambiguationTimeoutError retains the command cause through receipt
// binding wrappers without changing the durable prepared-receipt contract.
type preparedDisambiguationTimeoutError struct {
	cause     error
	witnesses *DisambiguationWitnesses
}

func (e *preparedDisambiguationTimeoutError) Error() string { return e.witnesses.Before.Detail }
func (e *preparedDisambiguationTimeoutError) Unwrap() error { return e.cause }

func withPreparedDisambiguationTimeout(result Result, err error) Result {
	var timeout *preparedDisambiguationTimeoutError
	if errors.As(err, &timeout) {
		result.Disambiguation = timeout.witnesses
		result.RecoveryAction = timeout.witnesses.Before.Diagnostic.Recovery
	}
	return result
}

func preparedDisambiguationApplicable(root string, binding PreparedLandDisambiguation) (bool, error) {
	timeoutReceipt, timeout, configErr := resolveDisambiguationTimeout(os.LookupEnv)
	if configErr != nil {
		// This recheck does not rerun the oracle. Preserve its existing default
		// probe when an invalid oracle-only override accompanies a bound verdict.
		timeoutReceipt, timeout, _ = resolveDisambiguationTimeout(func(string) (string, bool) { return "", false })
	}
	ctx, cancel := context.WithTimeout(context.Background(), timeout)
	defer cancel()
	for _, tree := range []string{binding.RootTreeSHA, binding.WorktreeTreeSHA, binding.CandidateTreeSHA} {
		present, err := hasDisambiguationContract(ctx, root, tree)
		// CommandContext may report the killed Git process rather than the
		// deadline. Keep both identities, even if the probe returned a result.
		if ctx.Err() != nil {
			err = errors.Join(err, ctx.Err())
		}
		if err != nil {
			if errors.Is(err, context.DeadlineExceeded) {
				witnesses := newDisambiguationWitnesses(binding.CandidateTreeSHA, timeoutReceipt)
				witnesses.Before = timeoutResult(tree, "prepared-applicability", "contract-probe", timeout, err)
				return false, &preparedDisambiguationTimeoutError{cause: err, witnesses: witnesses}
			}
			return false, err
		}
		if present {
			return true, nil
		}
	}
	return false, nil
}

func persistPreparedLand(root, wtPath, targetRef, parentSHA, treeSHA, candidateSHA string, candidatePaths []string, recoveryRef string, disambiguation *DisambiguationWitnesses, capture *preparedLandCapture, git GitRunner) (PreparedLandReceipt, error) {
	paths, err := normalizePreparedPaths(candidatePaths)
	if err != nil {
		return PreparedLandReceipt{}, fmt.Errorf("candidate paths: %w", err)
	}
	if len(paths) == 0 {
		return PreparedLandReceipt{}, errors.New("candidate paths are empty")
	}
	binding, err := normalizeVerificationBinding(capture.binding)
	if err != nil {
		return PreparedLandReceipt{}, err
	}
	disambiguationBinding, err := bindPreparedLandDisambiguation(root, wtPath, parentSHA, treeSHA, paths, disambiguation, git)
	if err != nil {
		return PreparedLandReceipt{}, err
	}
	receipt := PreparedLandReceipt{
		SourceLease: capture.sourceLease,
		Schema:      PreparedLandSchema, GateContract: PreparedLandGateContract,
		TargetRef: strings.TrimSpace(targetRef), ParentSHA: strings.TrimSpace(parentSHA),
		TreeSHA: strings.TrimSpace(treeSHA), CandidateSHA: strings.TrimSpace(candidateSHA),
		PathsDigest:         digestStrings(capture.paths),
		VerifyCommandDigest: digestStrings([]string{binding.Command}), TagsDigest: digestStrings(binding.Tags),
		Verdict: "verified", RecoveryRef: strings.TrimSpace(recoveryRef),
		Paths: capture.paths, CandidatePaths: paths, Verification: binding, Disambiguation: disambiguationBinding,
	}
	receipt.ReceiptID, err = preparedReceiptID(receipt)
	if err != nil {
		return PreparedLandReceipt{}, err
	}
	path, err := PreparedLandReceiptPath(root, receipt.ReceiptID, git)
	if err != nil {
		return PreparedLandReceipt{}, err
	}
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return PreparedLandReceipt{}, err
	}
	data, err := json.MarshalIndent(receipt, "", "  ")
	if err != nil {
		return PreparedLandReceipt{}, err
	}
	data = append(data, '\n')
	if existing, readErr := os.ReadFile(path); readErr == nil {
		if string(existing) == string(data) {
			return receipt, nil
		}
		return PreparedLandReceipt{}, errors.New("canonical prepared receipt already exists with different content")
	} else if !os.IsNotExist(readErr) {
		return PreparedLandReceipt{}, readErr
	}
	tmp, err := os.CreateTemp(filepath.Dir(path), ".prepared-land-*.tmp")
	if err != nil {
		return PreparedLandReceipt{}, err
	}
	tmpName := tmp.Name()
	defer os.Remove(tmpName)
	if _, err = tmp.Write(data); err == nil {
		err = tmp.Close()
	} else {
		_ = tmp.Close()
	}
	if err != nil {
		return PreparedLandReceipt{}, err
	}
	if err := os.Rename(tmpName, path); err != nil {
		return PreparedLandReceipt{}, err
	}
	prunePreparedLandDir(filepath.Dir(path), filepath.Base(path), time.Now(), preparedLandTTL, preparedLandMaxEntries)
	return receipt, nil
}

func prunePreparedLandDir(dir, keepName string, now time.Time, ttl time.Duration, maxEntries int) int {
	entries, err := os.ReadDir(dir)
	if err != nil {
		return 0
	}
	type jsonFile struct {
		name    string
		path    string
		modTime time.Time
	}
	var survivors []jsonFile
	removed := 0
	for _, entry := range entries {
		if entry.IsDir() || !strings.HasSuffix(entry.Name(), ".json") {
			continue
		}
		info, err := entry.Info()
		if err != nil {
			continue
		}
		name := entry.Name()
		fullPath := filepath.Join(dir, name)
		if name != keepName && ttl > 0 && now.Sub(info.ModTime()) > ttl {
			if os.Remove(fullPath) == nil {
				removed++
			}
			continue
		}
		survivors = append(survivors, jsonFile{name: name, path: fullPath, modTime: info.ModTime()})
	}
	if maxEntries > 0 && len(survivors) > maxEntries {
		sort.Slice(survivors, func(i, j int) bool {
			if survivors[i].name == keepName && survivors[j].name != keepName {
				return true
			}
			if survivors[j].name == keepName && survivors[i].name != keepName {
				return false
			}
			if !survivors[i].modTime.Equal(survivors[j].modTime) {
				return survivors[i].modTime.After(survivors[j].modTime)
			}
			return survivors[i].name > survivors[j].name
		})
		for _, f := range survivors[maxEntries:] {
			if f.name == keepName {
				continue
			}
			if os.Remove(f.path) == nil {
				removed++
			}
		}
	}
	return removed
}

// PreparedLandReceiptPath returns the canonical repository-local receipt path.
func PreparedLandReceiptPath(root, receiptID string, git GitRunner) (string, error) {
	id := strings.ToLower(strings.TrimSpace(receiptID))
	if !validReceiptID(id) {
		return "", errors.New("invalid receipt ID")
	}
	common, err := preparedGitCommonDir(root, git)
	if err != nil {
		return "", err
	}
	return filepath.Join(filepath.Clean(common), "fak-prepared-land", id+".json"), nil
}

func preparedGitCommonDir(root string, git GitRunner) (string, error) {
	rc, out := run(git, root, []string{"rev-parse", "--git-common-dir"})
	if rc != 0 || strings.TrimSpace(out) == "" {
		return "", errors.New("could not resolve git common directory")
	}
	common := strings.TrimSpace(out)
	if !filepath.IsAbs(common) {
		common = filepath.Join(root, common)
	}
	abs, err := filepath.Abs(common)
	if err != nil {
		return "", err
	}
	return filepath.Clean(abs), nil
}

func preparedCommonDirMatches(rootCommon, worktreeCommon, wtPath string) bool {
	rootInfo, rootErr := os.Stat(rootCommon)
	worktreeInfo, worktreeErr := os.Stat(worktreeCommon)
	if rootErr == nil && worktreeErr == nil && os.SameFile(rootInfo, worktreeInfo) {
		return true
	}
	return preparedLocalizedWorktreeMatches(rootCommon, worktreeCommon, wtPath)
}

func preparedLocalizedWorktreeMatches(rootCommon, worktreeCommon, wtPath string) bool {
	rootCanonical, rootInfo, err := preparedCanonicalExistingPath(rootCommon)
	if err != nil || !rootInfo.IsDir() {
		return false
	}
	worktreeCanonical, worktreeInfo, err := preparedCanonicalExistingPath(wtPath)
	if err != nil || !worktreeInfo.IsDir() {
		return false
	}

	localizedPath := filepath.Join(worktreeCanonical, ".gitdir")
	localizedCanonical, localizedInfo, err := preparedCanonicalExistingPath(localizedPath)
	if err != nil || !localizedInfo.IsDir() || !preparedDirectChild(worktreeCanonical, localizedCanonical) {
		return false
	}
	if info, err := os.Lstat(localizedPath); err != nil || info.Mode()&os.ModeSymlink != 0 {
		return false
	}
	_, commonInfo, err := preparedCanonicalExistingPath(worktreeCommon)
	if err != nil || !commonInfo.IsDir() || !os.SameFile(localizedInfo, commonInfo) {
		return false
	}

	markerPath := filepath.Join(localizedCanonical, "original_gitdir")
	if info, err := os.Lstat(markerPath); err != nil || info.Mode()&os.ModeSymlink != 0 || !info.Mode().IsRegular() {
		return false
	}
	marker, err := os.ReadFile(markerPath)
	if err != nil {
		return false
	}
	originalPath := strings.TrimSpace(string(marker))
	if !filepath.IsAbs(originalPath) || preparedHasParentTraversal(originalPath) {
		return false
	}
	originalPath = filepath.Clean(originalPath)
	if info, err := os.Lstat(originalPath); err != nil || info.Mode()&os.ModeSymlink != 0 || !info.IsDir() {
		return false
	}
	originalCanonical, originalInfo, err := preparedCanonicalExistingPath(originalPath)
	if err != nil || !originalInfo.IsDir() {
		return false
	}

	worktreesPath := filepath.Join(rootCanonical, "worktrees")
	if info, err := os.Lstat(worktreesPath); err != nil || info.Mode()&os.ModeSymlink != 0 || !info.IsDir() {
		return false
	}
	worktreesCanonical, worktreesInfo, err := preparedCanonicalExistingPath(worktreesPath)
	if err != nil || !worktreesInfo.IsDir() || !preparedDirectChild(worktreesCanonical, originalCanonical) {
		return false
	}

	reciprocalPath := filepath.Join(originalCanonical, "gitdir")
	if info, err := os.Lstat(reciprocalPath); err != nil || info.Mode()&os.ModeSymlink != 0 || !info.Mode().IsRegular() {
		return false
	}
	reciprocal, err := os.ReadFile(reciprocalPath)
	if err != nil {
		return false
	}
	reciprocalTarget := strings.TrimSpace(string(reciprocal))
	if !filepath.IsAbs(reciprocalTarget) || preparedHasParentTraversal(reciprocalTarget) {
		return false
	}
	_, reciprocalInfo, err := preparedCanonicalExistingPath(reciprocalTarget)
	if err != nil {
		return false
	}
	dotGitPath := filepath.Join(worktreeCanonical, ".git")
	if info, err := os.Lstat(dotGitPath); err != nil || info.Mode()&os.ModeSymlink != 0 || !info.Mode().IsRegular() {
		return false
	}
	dotGitCanonical, dotGitInfo, err := preparedCanonicalExistingPath(dotGitPath)
	return err == nil && preparedDirectChild(worktreeCanonical, dotGitCanonical) && os.SameFile(reciprocalInfo, dotGitInfo)
}

func preparedCanonicalExistingPath(path string) (string, os.FileInfo, error) {
	abs, err := filepath.Abs(filepath.Clean(path))
	if err != nil {
		return "", nil, err
	}
	canonical, err := filepath.EvalSymlinks(abs)
	if err != nil {
		return "", nil, err
	}
	canonical, err = filepath.Abs(filepath.Clean(canonical))
	if err != nil {
		return "", nil, err
	}
	info, err := os.Stat(canonical)
	return filepath.Clean(canonical), info, err
}

func preparedDirectChild(parent, child string) bool {
	rel, err := filepath.Rel(parent, child)
	return err == nil && rel != "." && rel != ".." && !filepath.IsAbs(rel) && filepath.Dir(rel) == "."
}

func preparedHasParentTraversal(path string) bool {
	for _, part := range strings.FieldsFunc(path, func(r rune) bool { return r == '/' || r == '\\' }) {
		if part == ".." {
			return true
		}
	}
	return false
}

func preparedReceiptID(receipt PreparedLandReceipt) (string, error) {
	receipt.ReceiptID = ""
	data, err := json.Marshal(receipt)
	if err != nil {
		return "", err
	}
	sum := sha256.Sum256(data)
	return hex.EncodeToString(sum[:]), nil
}

func normalizeVerificationBinding(binding ProspectiveVerificationBinding) (ProspectiveVerificationBinding, error) {
	binding.Command = strings.TrimSpace(binding.Command)
	if binding.Command == "" {
		return ProspectiveVerificationBinding{}, errors.New("verification command is required")
	}
	binding.Tags = normalizeStrings(binding.Tags)
	return binding, nil
}

func normalizePreparedPaths(paths []string) ([]string, error) {
	out := make([]string, 0, len(paths))
	for _, raw := range paths {
		raw = strings.TrimSpace(raw)
		// Receipts move between Windows and Linux hosts, so reject rooted,
		// UNC-style, and drive-letter paths (including drive-relative "C:foo")
		// on every host, not only where filepath recognizes them.
		if strings.IndexByte(raw, 0) >= 0 || filepath.IsAbs(raw) || filepath.VolumeName(raw) != "" ||
			hasDriveLetterPrefix(raw) || strings.HasPrefix(raw, "/") || strings.HasPrefix(raw, `\`) {
			return nil, fmt.Errorf("unsafe path %q", raw)
		}
		p := pathpkg.Clean(strings.ReplaceAll(raw, "\\", "/"))
		if p == "" || p == "." || p == ".." || strings.HasPrefix(p, "../") {
			return nil, fmt.Errorf("unsafe path %q", raw)
		}
		out = append(out, p)
	}
	return normalizeStrings(out), nil
}

func normalizeStrings(values []string) []string {
	seen := make(map[string]bool, len(values))
	out := make([]string, 0, len(values))
	for _, raw := range values {
		value := strings.TrimSpace(raw)
		if value == "" || seen[value] {
			continue
		}
		seen[value] = true
		out = append(out, value)
	}
	sort.Strings(out)
	return out
}

func digestStrings(values []string) string {
	sum := sha256.Sum256([]byte(strings.Join(values, "\x00")))
	return hex.EncodeToString(sum[:])
}

func validReceiptID(id string) bool {
	if len(id) != sha256.Size*2 {
		return false
	}
	_, err := hex.DecodeString(id)
	return err == nil
}

func preparedMismatch(reason, detail string) Result {
	return Result{OK: false, Code: LandResultPreparedMismatch, Preserved: true, Reason: reason, Detail: detail}
}

func preparedReprepare(reason, detail string) Result {
	return Result{OK: false, Code: LandResultPreparedReprepare, Preserved: true, Reason: reason, Detail: detail}
}

func errorDetail(err error) string {
	if err == nil {
		return ""
	}
	return err.Error()
}
