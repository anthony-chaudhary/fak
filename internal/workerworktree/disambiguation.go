package workerworktree

import (
	"archive/tar"
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/json"
	"errors"
	"fmt"
	"hash"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"reflect"
	"runtime"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"
	"unicode"
	"unicode/utf8"

	"github.com/anthony-chaudhary/fak/internal/committedtree"
	"github.com/anthony-chaudhary/fak/internal/conceptcatalog"
	"github.com/anthony-chaudhary/fak/internal/conceptcatalog/scorecard"
	"github.com/anthony-chaudhary/fak/internal/gitbroker"
	"github.com/anthony-chaudhary/fak/internal/processalive"
	"github.com/anthony-chaudhary/fak/internal/processstart"
	"github.com/anthony-chaudhary/fak/internal/windowgate"
)

const (
	// DisambiguationTimeoutEnv is the explicit bootstrap-only recovery knob for a
	// cold whole-tree oracle. It changes only the shared deadline around the same
	// three witnesses; it never skips, retries, or weakens one.
	DisambiguationTimeoutEnv = "FAK_WORKTREE_DISAMBIGUATION_TIMEOUT_MS"

	// DisambiguationTimeoutCode is the stable machine-readable diagnosis for a
	// whole-tree witness that exceeded the single pre-CAS deadline.
	DisambiguationTimeoutCode = "DISAMBIGUATION_TIMEOUT"

	// DisambiguationApplicabilityCode identifies a pre-CAS failure while
	// deciding whether the selected Git trees carry the analyzer contract.
	DisambiguationApplicabilityCode = "DISAMBIGUATION_APPLICABILITY"

	// One deadline covers all three whole-tree witnesses together. The work is
	// intentionally bounded well below the 20+ minute stalls seen in #9579 while
	// leaving ample room for the normal full-corpus scan on a busy workstation.
	defaultDisambiguationTimeout = 2 * time.Minute
	maxDisambiguationTimeout     = 15 * time.Minute
)

const disambiguationAnalyzerContractPath = "tools/concept_disambiguation_scorecard.py"

var disambiguationCacheLockStripes = func() (stripes [64]chan struct{}) {
	for i := range stripes {
		stripes[i] = make(chan struct{}, 1)
	}
	return stripes
}()

const (
	disambiguationRecoveryDefault  = "default"
	disambiguationRecoveryExplicit = "explicit_bounded_override"
	disambiguationRecoveryInvalid  = "invalid_explicit_override"
)

// DisambiguationDiagnostic identifies the exact witness and expensive subphase
// that stopped a land. It is nested in the existing witness receipt so callers
// gain typed detail without weakening or bypassing any invariant.
type DisambiguationDiagnostic struct {
	Code      string `json:"code"`
	Witness   string `json:"witness"`
	Subphase  string `json:"subphase"`
	TimeoutMS int64  `json:"timeout_ms,omitempty"`
	// Recoverable names an incomplete deadline result, never an oracle verdict
	// or permission to retry automatically. Recovery preserves every witness.
	Recoverable bool   `json:"recoverable,omitempty"`
	Recovery    string `json:"recovery,omitempty"`
}

// DisambiguationTimeoutReceipt makes the deadline authority explicit on every
// whole-tree witness result. RequestedTimeoutMS is null on the ordinary path
// and when a malformed request cannot be safely represented as an integer.
type DisambiguationTimeoutReceipt struct {
	DefaultTimeoutMS   int64  `json:"default_timeout_ms"`
	RequestedTimeoutMS *int64 `json:"requested_timeout_ms"`
	EffectiveTimeoutMS int64  `json:"effective_timeout_ms"`
	RecoveryMode       string `json:"recovery_mode"`
}

// DisambiguationWitness is one independently materialized view used by land.
type DisambiguationWitness struct {
	Tree           string                    `json:"tree"`
	Fresh          bool                      `json:"fresh"`
	SemanticValid  bool                      `json:"semantic_valid"`
	CriticalClean  bool                      `json:"critical_clean"`
	ClarityDebt    int                       `json:"clarity_debt"`
	Coverage       float64                   `json:"coverage"`
	CoverageDebt   int                       `json:"coverage_debt"`
	FamilyCoverage map[string]float64        `json:"family_coverage,omitempty"`
	Detail         string                    `json:"detail,omitempty"`
	Diagnostic     *DisambiguationDiagnostic `json:"diagnostic,omitempty"`
	CacheIdentity  string                    `json:"cache_identity,omitempty"`
	CacheState     string                    `json:"cache_state,omitempty"`
	CacheReason    string                    `json:"cache_reason,omitempty"`
	// ScratchCleanup reports a scratch tree that could not be removed; it does
	// not affect the verdict and is never cached.
	ScratchCleanup string `json:"scratch_cleanup,omitempty"`
}
type DisambiguationWitnesses struct {
	Timeout   DisambiguationTimeoutReceipt `json:"timeout"`
	Before    DisambiguationWitness        `json:"before"`
	Worktree  DisambiguationWitness        `json:"worktree"`
	PostApply DisambiguationWitness        `json:"post_apply"`
}

type disambiguationLockOwner struct {
	PID                  int    `json:"pid"`
	ProcessStartIdentity string `json:"process_start_identity"`
}

const disambiguationLockOwnerFile = "owner.json"

func currentDisambiguationLockOwner() (disambiguationLockOwner, bool) {
	started, ok := processstart.Start(os.Getpid())
	if !ok || started.IsZero() {
		return disambiguationLockOwner{}, false
	}
	return disambiguationLockOwner{
		PID:                  os.Getpid(),
		ProcessStartIdentity: started.UTC().Format(time.RFC3339Nano),
	}, true
}

func tryAcquireDisambiguationLock(lock string) (bool, error) {
	owner, ok := currentDisambiguationLockOwner()
	if !ok {
		return false, errors.New("process-start identity unavailable")
	}
	if err := os.Mkdir(lock, 0o700); err != nil {
		if errors.Is(err, os.ErrExist) {
			return false, nil
		}
		return false, err
	}
	raw, err := json.Marshal(owner)
	if err != nil {
		_ = os.Remove(lock)
		return false, err
	}
	if err := os.WriteFile(filepath.Join(lock, disambiguationLockOwnerFile), raw, 0o600); err != nil {
		_ = os.Remove(lock)
		return false, err
	}
	return true, nil
}

func readDisambiguationLockOwner(lock string) (disambiguationLockOwner, error) {
	raw, err := os.ReadFile(filepath.Join(lock, disambiguationLockOwnerFile))
	if err != nil {
		return disambiguationLockOwner{}, err
	}
	var owner disambiguationLockOwner
	if err := json.Unmarshal(raw, &owner); err != nil {
		return disambiguationLockOwner{}, err
	}
	if owner.PID <= 0 || strings.TrimSpace(owner.ProcessStartIdentity) == "" {
		return disambiguationLockOwner{}, errors.New("invalid disambiguation lock owner")
	}
	return owner, nil
}

func disambiguationLockOwnerStale(owner disambiguationLockOwner) bool {
	if !processalive.Check(owner.PID) {
		return true
	}
	started, ok := processstart.Start(owner.PID)
	if !ok || started.IsZero() {
		return false
	}
	return started.UTC().Format(time.RFC3339Nano) != owner.ProcessStartIdentity
}

// tryReclaimDisambiguationLock removes only a lock whose stamped owner is
// provably dead or whose PID now names a different process. The exclusive claim
// serializes competing reclaimers; re-reading after the claim closes the ABA
// window where another caller may already have published a new live lock.
func tryReclaimDisambiguationLock(cacheRoot, lock, key string) (bool, error) {
	owner, err := readDisambiguationLockOwner(lock)
	if err != nil || !disambiguationLockOwnerStale(owner) {
		return false, nil
	}
	claim := filepath.Join(lock, ".reclaim")
	f, err := os.OpenFile(claim, os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0o600)
	if err != nil {
		if errors.Is(err, os.ErrExist) || errors.Is(err, os.ErrNotExist) {
			return false, nil
		}
		return false, err
	}
	_ = f.Close()
	defer os.Remove(claim)
	owner, err = readDisambiguationLockOwner(lock)
	if err != nil || !disambiguationLockOwnerStale(owner) {
		return false, nil
	}
	tombstone, err := os.MkdirTemp(cacheRoot, "."+key+".lock-reclaim-")
	if err != nil {
		return false, err
	}
	if err := os.Remove(tombstone); err != nil {
		return false, err
	}
	if err := os.Rename(lock, tombstone); err != nil {
		return false, nil
	}
	if err := os.RemoveAll(tombstone); err != nil {
		return false, err
	}
	return true, nil
}

func releaseDisambiguationLock(lock string) {
	parent := filepath.Dir(lock)
	tombstone, err := os.MkdirTemp(parent, "."+filepath.Base(lock)+".release-")
	if err != nil {
		return
	}
	if err := os.Remove(tombstone); err != nil {
		return
	}
	if err := os.Rename(lock, tombstone); err != nil {
		return
	}
	_ = os.RemoveAll(tombstone)
}

func disambiguationCacheReason(reason, recovery string) string {
	if recovery == "" {
		return reason
	}
	if reason == "" {
		return recovery
	}
	return reason + "; " + recovery
}

func disambiguationRelevant(paths []string) bool {
	for _, p := range paths {
		p = filepath.ToSlash(p)
		if conceptcatalog.RelevantPath(p) {
			return true
		}
		if strings.HasPrefix(p, "internal/") || strings.HasPrefix(p, "cmd/") || strings.HasPrefix(p, "docs/") || strings.HasPrefix(p, "tools/") {
			if strings.HasSuffix(p, ".go") || strings.HasSuffix(p, ".md") || strings.HasSuffix(p, ".json") {
				return true
			}
		}
	}
	return false
}

type boundedReader func(context.Context, string, string, func(string)) DisambiguationWitness

type disambiguationArchiveStream struct {
	Reader io.ReadCloser
	Wait   func() error
}

var (
	readDisambiguation = boundedReader(readDisambiguationWitness)

	newDeadline = func(timeout time.Duration) (context.Context, context.CancelFunc) {
		return context.WithTimeout(context.Background(), timeout)
	}

	// These narrow seams keep tree resolution, enumeration, and object reads
	// cancellable and let tests prove that irrelevant blobs are never fetched.
	resolveDisambiguationTree = func(ctx context.Context, repo, tree string) (string, error) {
		cmd := exec.CommandContext(ctx, "git", "rev-parse", tree+"^{tree}")
		cmd.Dir = repo
		windowgate.ConfigureBackgroundCommand(cmd)
		out, err := cmd.Output()
		return strings.TrimSpace(string(out)), err
	}
	hasDisambiguationContract = func(ctx context.Context, repo, tree string) (bool, error) {
		treeID, err := resolveDisambiguationTree(ctx, repo, tree)
		if err != nil {
			return false, err
		}
		cmd := exec.CommandContext(ctx, "git", "ls-tree", "--name-only", treeID, "--", disambiguationAnalyzerContractPath)
		cmd.Dir = repo
		windowgate.ConfigureBackgroundCommand(cmd)
		out, err := cmd.Output()
		if err != nil {
			return false, err
		}
		return strings.TrimSpace(string(out)) == disambiguationAnalyzerContractPath, nil
	}
	listDisambiguationTree = func(ctx context.Context, repo, tree string) ([]byte, error) {
		cmd := exec.CommandContext(ctx, "git", "ls-tree", "-r", "-z", "-l", tree)
		cmd.Dir = repo
		windowgate.ConfigureBackgroundCommand(cmd)
		return cmd.Output()
	}
	readDisambiguationObject = func(ctx context.Context, repo, objectID string) ([]byte, error) {
		info, data, err := gitbroker.Shared().ObjectBytes(ctx, repo, objectID)
		if err != nil {
			return nil, err
		}
		if info.Type != "blob" {
			return nil, fmt.Errorf("disambiguation object %s is %s, want blob", objectID, info.Type)
		}
		return data, nil
	}
	// committedtree.WriteTar keeps export-ignored paths, which git archive
	// would strip from the snapshot.
	runDisambiguationArchive = func(ctx context.Context, repo, tree string) (disambiguationArchiveStream, error) {
		pr, pw := io.Pipe()
		produced := make(chan error, 1)
		go func() {
			// committedtree keeps git's stderr in its error text, so the
			// snapshot's failure stays diagnosable without re-reading stderr here.
			err := committedtree.WriteTar(ctx, repo, tree, pw)
			if err != nil {
				err = fmt.Errorf("snapshot tree %s: %w", tree, err)
			}
			_ = pw.CloseWithError(err)
			produced <- err
		}()
		return disambiguationArchiveStream{
			Reader: pr,
			Wait:   func() error { return <-produced },
		}, nil
	}
	runAnalyzer                   = defaultDisambiguationAnalyzer
	disambiguationCacheSchema     = "disambiguation-witness-v2"
	disambiguationAnalyzerConfig  = "json+markdown;catalog-invariant-v1"
	disambiguationAnalyzerVersion = "concept-disambiguation-scorecard-go-v2"
	// The analyzer is compiled in, so its own sources are part of the witness
	// identity: a tree-keyed entry must not outlive the code that computed it.
	disambiguationAnalyzerSources = scorecard.SourceDigest()
	disambiguationCacheRoot       = func(repo string) (string, error) {
		cmd := exec.Command("git", "rev-parse", "--git-common-dir")
		cmd.Dir = repo
		windowgate.ConfigureBackgroundCommand(cmd)
		out, err := cmd.Output()
		if err != nil {
			return "", err
		}
		common := strings.TrimSpace(string(out))
		if !filepath.IsAbs(common) {
			common = filepath.Join(repo, common)
		}
		return filepath.Join(filepath.Clean(common), "fak-cache", "disambiguation"), nil
	}
)

func verifyAppliedDisambiguation(root, wtPath, treeSHA string) (*DisambiguationWitnesses, bool) {
	timeoutReceipt, timeout, err := resolveDisambiguationTimeout(os.LookupEnv)
	if err != nil {
		all := newDisambiguationWitnesses(treeSHA, timeoutReceipt)
		all.Before.Diagnostic = &DisambiguationDiagnostic{
			Code: DisambiguationTimeoutCode, Witness: "configuration", Subphase: "timeout-config",
		}
		all.Before.Detail = fmt.Sprintf("%s: witness=configuration subphase=timeout-config: %v", DisambiguationTimeoutCode, err)
		return all, false
	}
	ctx, cancel := newDeadline(timeout)
	defer cancel()
	return verifyWithinDeadline(ctx, root, wtPath, treeSHA, timeoutReceipt)
}

func verifyApplicableDisambiguation(root, wtPath, treeSHA string) (*DisambiguationWitnesses, bool) {
	timeoutReceipt, timeout, configErr := resolveDisambiguationTimeout(os.LookupEnv)
	if configErr != nil {
		// Oracle-only configuration must not reject a root that never carried
		// the contract. Probe with the default, then let the oracle reject an
		// invalid override if any of the three trees makes it applicable.
		timeout = defaultDisambiguationTimeout
		timeoutReceipt = DisambiguationTimeoutReceipt{
			DefaultTimeoutMS:   timeout.Milliseconds(),
			EffectiveTimeoutMS: timeout.Milliseconds(),
			RecoveryMode:       disambiguationRecoveryDefault,
		}
	}
	ctx, cancel := context.WithTimeout(context.Background(), timeout)
	applicable, err := disambiguationApplicable(ctx, root, wtPath, treeSHA)
	// CommandContext can return an exit error after killing a timed-out Git
	// probe. Preserve that evidence while retaining the deadline's identity.
	if ctx.Err() != nil {
		err = errors.Join(err, ctx.Err())
	}
	cancel()
	if err != nil {
		all := newDisambiguationWitnesses(treeSHA, timeoutReceipt)
		if errors.Is(err, context.DeadlineExceeded) {
			all.Before = timeoutResult("HEAD", "applicability", "contract-probe", timeout, err)
			return all, false
		}
		all.Before.Detail = fmt.Sprintf("%s: witness=applicability subphase=contract-probe: %v", DisambiguationApplicabilityCode, err)
		all.Before.Diagnostic = &DisambiguationDiagnostic{
			Code: DisambiguationApplicabilityCode, Witness: "applicability", Subphase: "contract-probe",
		}
		return all, false
	}
	if !applicable {
		return nil, true
	}
	return verifyAppliedDisambiguation(root, wtPath, treeSHA)
}

func resolveDisambiguationTimeout(lookup func(string) (string, bool)) (DisambiguationTimeoutReceipt, time.Duration, error) {
	receipt := DisambiguationTimeoutReceipt{
		DefaultTimeoutMS:   defaultDisambiguationTimeout.Milliseconds(),
		EffectiveTimeoutMS: defaultDisambiguationTimeout.Milliseconds(),
		RecoveryMode:       disambiguationRecoveryDefault,
	}
	raw, present := lookup(DisambiguationTimeoutEnv)
	raw = strings.TrimSpace(raw)
	if !present {
		return receipt, defaultDisambiguationTimeout, nil
	}
	requestedMS, err := strconv.ParseInt(raw, 10, 64)
	if err == nil {
		receipt.RequestedTimeoutMS = &requestedMS
	}
	if err != nil || requestedMS < 1 || requestedMS > maxDisambiguationTimeout.Milliseconds() {
		receipt.EffectiveTimeoutMS = 0
		receipt.RecoveryMode = disambiguationRecoveryInvalid
		return receipt, 0, fmt.Errorf("%s must be an integer in [1,%d]", DisambiguationTimeoutEnv, maxDisambiguationTimeout.Milliseconds())
	}
	receipt.EffectiveTimeoutMS = requestedMS
	receipt.RecoveryMode = disambiguationRecoveryExplicit
	return receipt, time.Duration(requestedMS) * time.Millisecond, nil
}

func newDisambiguationWitnesses(treeSHA string, timeout DisambiguationTimeoutReceipt) *DisambiguationWitnesses {
	return &DisambiguationWitnesses{
		Timeout:   timeout,
		Before:    DisambiguationWitness{Tree: "HEAD"},
		Worktree:  DisambiguationWitness{Tree: "HEAD"},
		PostApply: DisambiguationWitness{Tree: treeSHA},
	}
}

// verifyWithinDeadline keeps the entire three-witness sweep under
// one deadline. landIsolated calls this only after write-tree populated a
// throwaway GIT_INDEX_FILE and before commit-tree, recovery publication, or the
// trunk CAS, so a timeout cannot move HEAD or touch the shared index by
// construction.
func verifyWithinDeadline(ctx context.Context, root, wtPath, treeSHA string, timeoutReceipt DisambiguationTimeoutReceipt) (*DisambiguationWitnesses, bool) {
	all := newDisambiguationWitnesses(treeSHA, timeoutReceipt)
	timeout := time.Duration(timeoutReceipt.EffectiveTimeoutMS) * time.Millisecond
	var complete bool
	all.Before, complete = readOneBounded(ctx, "before", root, "HEAD", timeout)
	if !complete {
		return all, false
	}
	all.Worktree, complete = readOneBounded(ctx, "worktree", wtPath, "HEAD", timeout)
	if !complete {
		return all, false
	}
	all.PostApply, complete = readOneBounded(ctx, "post_apply", root, treeSHA, timeout)
	if !complete {
		return all, false
	}
	before, post := all.Before, all.PostApply
	// Freshness is a NON-REGRESSION check, mirroring the coverage terms beside it: a land must
	// never turn a fresh HEAD stale, but it is not required to repair a peer's pre-existing
	// staleness. Requiring absolute post.Fresh over-refused every isolated land whenever an
	// unrelated doc-regen left the tree stale at HEAD (before.Fresh already false), even for a
	// diff that regressed nothing. See #5359.
	freshNonRegress := post.Fresh || !before.Fresh
	// Clarity is also a non-regression gate. A clean HEAD must remain clean, while a HEAD
	// with pre-existing clarity debt may land an unrelated change provided the candidate
	// does not increase that debt. Semantic validity remains an absolute requirement.
	clarityNonRegress := post.CriticalClean || (!before.CriticalClean && post.ClarityDebt <= before.ClarityDebt)
	ok := freshNonRegress && post.SemanticValid && clarityNonRegress && post.Coverage+0.0001 >= before.Coverage && post.CoverageDebt <= before.CoverageDebt && !coverageFamilyRegressed(before.FamilyCoverage, post.FamilyCoverage)
	if !ok && post.SemanticValid && clarityNonRegress && isDefaultDisambiguationReader() && isDefaultDisambiguationAnalyzer() {
		if detail, reconciled := reconcileHelperSplitDisambiguation(ctx, root, treeSHA, before); reconciled {
			all.PostApply.Detail = detail
			ok = true
		}
	}
	if !ok && post.Detail == "" {
		all.PostApply.Detail = fmt.Sprintf("clarity debt %d -> %d; coverage %.2f -> %.2f; coverage debt %d -> %d", before.ClarityDebt, post.ClarityDebt, before.Coverage, post.Coverage, before.CoverageDebt, post.CoverageDebt)
	}
	return all, ok
}

// disambiguationApplicable derives repository-level oracle admission solely
// from the three Git trees land already evaluates. Presence in any tree keeps
// the full invariant active, so adding or removing the analyzer cannot turn a
// violated contract into an inapplicable one. Only a root that carries the
// contract in none of the views skips this repository-specific oracle.
func disambiguationApplicable(ctx context.Context, root, wtPath, treeSHA string) (bool, error) {
	views := []struct {
		repo string
		tree string
	}{
		{repo: root, tree: "HEAD"},
		{repo: wtPath, tree: "HEAD"},
		{repo: root, tree: treeSHA},
	}
	for _, view := range views {
		present, err := hasDisambiguationContract(ctx, view.repo, view.tree)
		if err != nil {
			return false, fmt.Errorf("probe %s tree %s: %w", view.repo, view.tree, err)
		}
		if present {
			return true, nil
		}
	}
	return false, nil
}

// readOneBounded bounds even a non-command subphase such as
// the whole-corpus invariant scan. The worker owns its scratch directory until
// it eventually returns; the land caller may stop waiting immediately at the
// deadline without racing cleanup or touching trunk state.
func readOneBounded(ctx context.Context, witness, repo, tree string, timeout time.Duration) (DisambiguationWitness, bool) {
	type result struct {
		witness DisambiguationWitness
	}
	resultCh := make(chan result, 1)
	subphase := "witness-start"
	var subphaseMu sync.Mutex
	setSubphase := func(next string) {
		subphaseMu.Lock()
		subphase = next
		subphaseMu.Unlock()
	}
	currentSubphase := func() string {
		subphaseMu.Lock()
		defer subphaseMu.Unlock()
		return subphase
	}

	go func() {
		resultCh <- result{witness: readDisambiguation(ctx, repo, tree, setSubphase)}
	}()

	select {
	case got := <-resultCh:
		if err := ctx.Err(); err != nil {
			return timeoutResult(tree, witness, currentSubphase(), timeout, err), false
		}
		return got.witness, true
	case <-ctx.Done():
		return timeoutResult(tree, witness, currentSubphase(), timeout, ctx.Err()), false
	}
}

// validationDeadlineResult types a post-merge validation context deadline as the
// same recoverable DISAMBIGUATION_TIMEOUT class used by the whole-tree oracle
// (#13830). A load-caused expiry names the phase and the sanctioned knob instead
// of an opaque compilation failure; any real verdict keeps its reconciliation
// code and detail unchanged, and trunk is never moved either way.
func validationDeadlineResult(result Result, detail string) Result {
	if !strings.Contains(detail, context.DeadlineExceeded.Error()) {
		return result
	}
	result.Code = DisambiguationTimeoutCode
	result.Reason = "post-merge validation deadline exceeded; analysis incomplete, trunk unchanged"
	result.Detail = detail + "; analysis incomplete; inspect host contention, then rerun the same managed land with --validate-timeout <duration> on a quieter host; the verdict is not recorded as a failure"
	return result
}

func timeoutResult(tree, witness, subphase string, timeout time.Duration, err error) DisambiguationWitness {
	timeoutMS := timeout.Milliseconds()
	detail := fmt.Sprintf("%s: witness=%s subphase=%s timeout_ms=%d", DisambiguationTimeoutCode, witness, subphase, timeoutMS)
	diagnostic := &DisambiguationDiagnostic{
		Code: DisambiguationTimeoutCode, Witness: witness, Subphase: subphase, TimeoutMS: timeoutMS,
	}
	if err != nil {
		detail += ": " + err.Error()
	}
	if errors.Is(err, context.DeadlineExceeded) {
		diagnostic.Recoverable = true
		diagnostic.Recovery = fmt.Sprintf("analysis incomplete; inspect host contention and the stalled subphase, then rerun the same managed land with --disambiguation-timeout-ms <milliseconds> or %s=<milliseconds> (1..%d); all three witnesses remain required", DisambiguationTimeoutEnv, maxDisambiguationTimeout.Milliseconds())
		detail += "; " + diagnostic.Recovery
	}
	return DisambiguationWitness{
		Tree: tree, Detail: detail, Diagnostic: diagnostic,
	}
}

func (w *DisambiguationWitnesses) deadlineExceeded() bool {
	if w == nil {
		return false
	}
	for _, witness := range []DisambiguationWitness{w.Before, w.Worktree, w.PostApply} {
		if d := witness.Diagnostic; d != nil && d.Code == DisambiguationTimeoutCode && d.Recoverable {
			return true
		}
	}
	return false
}

func coverageFamilyRegressed(before, after map[string]float64) bool {
	for family, b := range before {
		if a, ok := after[family]; ok && a+0.0001 < b {
			return true
		}
	}
	return false
}

func readDisambiguationWitness(ctx context.Context, repo, tree string, setSubphase func(string)) DisambiguationWitness {
	w := DisambiguationWitness{Tree: tree}
	setSubphase("git-tree")
	treeID, err := resolveDisambiguationTree(ctx, repo, tree)
	if err != nil {
		w.Detail = err.Error()
		return w
	}

	key := disambiguationCacheKey(treeID)
	w.CacheIdentity = key
	stripe := disambiguationCacheLockStripes[int(key[0])%len(disambiguationCacheLockStripes)]
	setSubphase("cache-lock")
	if err := ctx.Err(); err != nil {
		w.Detail = err.Error()
		return w
	}
	select {
	case stripe <- struct{}{}:
		defer func() { <-stripe }()
	case <-ctx.Done():
		w.Detail = ctx.Err().Error()
		return w
	}
	// Cancellation and availability may become ready together. A canceled
	// waiter must return its token without entering the cache protocol.
	if err := ctx.Err(); err != nil {
		w.Detail = err.Error()
		return w
	}
	cacheRoot, cacheErr := disambiguationCacheRoot(repo)
	if cacheErr != nil {
		w.CacheState, w.CacheReason = "bypass", "git-common-dir-unavailable"
		result, _ := computeDisambiguationWitness(ctx, repo, treeID, w, setSubphase)
		return result
	}
	if err := os.MkdirAll(cacheRoot, 0755); err != nil {
		w.CacheState, w.CacheReason = "bypass", "cache-root-unavailable"
		result, _ := computeDisambiguationWitness(ctx, repo, treeID, w, setSubphase)
		return result
	}

	lock := filepath.Join(cacheRoot, key+".lock")
	setSubphase("cache-lock")
	recoveryReason := ""
	for {
		acquired, err := tryAcquireDisambiguationLock(lock)
		if err != nil {
			w.CacheState, w.CacheReason = "bypass", "cache-lock-unavailable"
			result, _ := computeDisambiguationWitness(ctx, repo, treeID, w, setSubphase)
			return result
		}
		if acquired {
			break
		}
		reclaimed, err := tryReclaimDisambiguationLock(cacheRoot, lock, key)
		if err != nil {
			w.CacheState, w.CacheReason = "bypass", "cache-lock-unavailable"
			result, _ := computeDisambiguationWitness(ctx, repo, treeID, w, setSubphase)
			return result
		}
		if reclaimed {
			recoveryReason = "stale-owner-reclaimed"
			continue
		}
		select {
		case <-ctx.Done():
			w.Detail = ctx.Err().Error()
			return w
		case <-time.After(10 * time.Millisecond):
		}
	}
	defer releaseDisambiguationLock(lock)

	cachePath := filepath.Join(cacheRoot, key+".json")
	setSubphase("cache-read")
	if cached, reason, ok := readCachedDisambiguation(cachePath, key); ok {
		cached.Tree = tree
		cached.CacheIdentity, cached.CacheState, cached.CacheReason = key, "hit", disambiguationCacheReason(reason, recoveryReason)
		return cached
	} else {
		w.CacheState, w.CacheReason = "miss", disambiguationCacheReason(reason, recoveryReason)
	}

	w, complete := computeDisambiguationWitness(ctx, repo, treeID, w, setSubphase)
	if complete {
		setSubphase("cache-write")
		if err := writeCachedDisambiguation(cachePath, key, w); err != nil {
			w.CacheReason = "write-error: " + err.Error()
		}
	}
	return w
}

func materializeDisambiguationArchive(ctx context.Context, repo, tree, dst string, setSubphase func(string)) (string, error) {
	setSubphase("git-archive")
	stream, err := runDisambiguationArchive(ctx, repo, tree)
	if err != nil {
		return "", err
	}
	if stream.Reader == nil || stream.Wait == nil {
		if stream.Reader != nil {
			_ = stream.Reader.Close()
		}
		if stream.Wait != nil {
			_ = stream.Wait()
		}
		return "", errors.New("git archive returned an incomplete stream")
	}

	h := newDisambiguationArchiveHash()
	tee := io.TeeReader(stream.Reader, h)
	setSubphase("extract-archive")
	extractErr := extractTarReaderBounded(ctx, tee, dst)

	var drainErr error
	if extractErr == nil {
		// tar.Reader stops at the end marker; drain padding and trailing bytes
		// through the same hash so the identity covers every byte of the stream.
		setSubphase("git-archive")
		_, drainErr = copyBounded(ctx, io.Discard, tee)
	}
	closeErr := stream.Reader.Close()
	waitErr := stream.Wait()
	if extractErr != nil {
		// Preserve the failing subphase even though joining the producer is
		// mandatory before returning.
		setSubphase("extract-archive")
	}
	// The producer's failure reaches the reader through the pipe and again from
	// Wait; keep one copy so the diagnosis is not repeated.
	if extractErr != nil && errors.Is(extractErr, waitErr) {
		extractErr = nil
	}
	if err := errors.Join(extractErr, drainErr, closeErr, waitErr); err != nil {
		return "", err
	}
	if err := ctx.Err(); err != nil {
		return "", err
	}
	return fmt.Sprintf("%x", h.Sum(nil)), nil
}

type disambiguationCacheEntry struct {
	Schema  string                `json:"schema"`
	Key     string                `json:"key"`
	Witness DisambiguationWitness `json:"witness"`
}

func disambiguationArchiveCacheKey(archive []byte) string {
	h := newDisambiguationArchiveHash()
	h.Write(archive)
	return fmt.Sprintf("%x", h.Sum(nil))
}

func newDisambiguationArchiveHash() hash.Hash {
	h := sha256.New()
	io.WriteString(h, disambiguationCacheSchema)
	h.Write([]byte{0})
	io.WriteString(h, disambiguationAnalyzerConfig)
	h.Write([]byte{0})
	io.WriteString(h, disambiguationAnalyzerVersion)
	h.Write([]byte{0})
	io.WriteString(h, disambiguationAnalyzerSources)
	h.Write([]byte{0})
	return h
}

func disambiguationCacheKey(treeID string) string {
	h := sha256.New()
	io.WriteString(h, disambiguationCacheSchema)
	h.Write([]byte{0})
	io.WriteString(h, disambiguationAnalyzerConfig)
	h.Write([]byte{0})
	io.WriteString(h, disambiguationAnalyzerVersion)
	h.Write([]byte{0})
	io.WriteString(h, disambiguationAnalyzerSources)
	h.Write([]byte{0})
	io.WriteString(h, treeID)
	return fmt.Sprintf("%x", h.Sum(nil))
}

func readCachedDisambiguation(path, key string) (DisambiguationWitness, string, bool) {
	data, err := os.ReadFile(path)
	if errors.Is(err, os.ErrNotExist) {
		return DisambiguationWitness{}, "not-found", false
	}
	if err != nil {
		return DisambiguationWitness{}, "read-error", false
	}
	var entry disambiguationCacheEntry
	if json.Unmarshal(data, &entry) != nil {
		return DisambiguationWitness{}, "corrupt", false
	}
	if entry.Schema != disambiguationCacheSchema || entry.Key != key {
		return DisambiguationWitness{}, "mismatch", false
	}
	return entry.Witness, "content-addressed", true
}

const (
	disambiguationCacheTTL        = 14 * 24 * time.Hour
	disambiguationCacheMaxEntries = 512
)

func writeCachedDisambiguation(path, key string, witness DisambiguationWitness) error {
	witness.Tree, witness.CacheIdentity, witness.CacheState, witness.CacheReason, witness.ScratchCleanup = "", "", "", "", ""
	data, err := json.Marshal(disambiguationCacheEntry{Schema: disambiguationCacheSchema, Key: key, Witness: witness})
	if err != nil {
		return err
	}
	tmp, err := os.CreateTemp(filepath.Dir(path), key+"-*.tmp")
	if err != nil {
		return err
	}
	name := tmp.Name()
	defer os.Remove(name)
	if _, err = tmp.Write(data); err == nil {
		err = tmp.Close()
	} else {
		_ = tmp.Close()
	}
	if err != nil {
		return err
	}
	if err := os.Remove(path); err != nil && !errors.Is(err, os.ErrNotExist) {
		return err
	}
	if err := os.Rename(name, path); err != nil {
		return err
	}
	pruneDisambiguationCache(filepath.Dir(path), filepath.Base(path), time.Now(), disambiguationCacheTTL, disambiguationCacheMaxEntries)
	return nil
}

func pruneDisambiguationCache(dir, keepName string, now time.Time, ttl time.Duration, maxEntries int) int {
	entries, err := os.ReadDir(dir)
	if err != nil {
		return 0
	}
	type cacheFile struct {
		name    string
		path    string
		modTime time.Time
	}
	var survivors []cacheFile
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
		survivors = append(survivors, cacheFile{name: name, path: fullPath, modTime: info.ModTime()})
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

type disambiguationTreeEntry struct {
	Mode     string
	ObjectID string
	Size     int64
	Path     string
}

var disambiguationSkipDir = map[string]bool{
	".git": true, ".cache": true, "node_modules": true, "testdata": true,
	"_registry": true, "__pycache__": true, ".pytest_cache": true,
	".ruff_cache": true, "vendor": true, ".dispatch-runs": true,
	".goal-runs": true,
}

const disambiguationMaxCorpusBytes = 512 * 1024

func defaultDisambiguationAnalyzer(ctx context.Context, root, generated string) ([]byte, error) {
	p, err := scorecard.Generate(ctx, root, "", generated)
	if err != nil {
		return nil, err
	}
	return json.Marshal(p.Summary())
}

func isDefaultDisambiguationAnalyzer() bool {
	if runAnalyzer == nil {
		return false
	}
	return reflect.ValueOf(runAnalyzer).Pointer() == reflect.ValueOf(defaultDisambiguationAnalyzer).Pointer()
}

func computeDisambiguationWitness(ctx context.Context, repo, treeID string, w DisambiguationWitness, setSubphase func(string)) (result DisambiguationWitness, complete bool) {
	if isDefaultDisambiguationAnalyzer() {
		return computeDisambiguationWitnessInMemory(ctx, repo, treeID, w, setSubphase)
	}
	setSubphase("scratch-tree")
	tmp, release, err := createDisambiguationScratch()
	if err != nil {
		w.Detail = err.Error()
		return w, false
	}
	defer func() {
		if err := release(); err != nil {
			result.ScratchCleanup = err.Error()
		}
	}()
	out := filepath.Join(tmp, "tree")
	// Keep the stable subphase name used by timeout diagnostics. The old
	// implementation extracted every tracked blob from a whole-tree archive;
	// this now projects only the scorecard's exact corpus from Git objects.
	setSubphase("extract-archive")
	if err = materializeDisambiguationTree(ctx, repo, treeID, out); err != nil {
		w.Detail = fmt.Sprintf("materialize candidate tree: %v", err)
		return w, false
	}
	setSubphase("concept-invariant")
	inv, err := checkInvariantBounded(ctx, out, setSubphase)
	if err != nil {
		w.Detail = err.Error()
		return w, false
	}
	w.Fresh = inv.Freshness.Fresh
	w.SemanticValid = inv.SemanticValid
	w.CriticalClean = inv.CriticalClean
	w.ClarityDebt = inv.ClarityDebt
	w.Coverage = inv.Coverage
	w.CoverageDebt = inv.CoverageDebt
	w.FamilyCoverage = inv.FamilyCoverage
	w.Detail = inv.Detail
	return w, true
}

// disambiguationWriteWorkers bounds concurrent directory creates and blob
// writes. File creation on a loaded workstation is latency-bound (per-create
// filesystem scanning), so a small pool overlaps those waits; it is a variable
// so the measurement harness can sweep it.
var disambiguationWriteWorkers = min(16, runtime.NumCPU())

func materializeDisambiguationTree(ctx context.Context, repo, treeID, dst string) error {
	listing, err := listDisambiguationTree(ctx, repo, treeID)
	if err != nil {
		return err
	}
	entries, err := parseDisambiguationTree(listing)
	if err != nil {
		return err
	}
	if err := os.MkdirAll(dst, 0755); err != nil {
		return err
	}
	corpus := make([]disambiguationTreeEntry, 0, len(entries))
	targets := make([]string, 0, len(entries))
	dirSet := make(map[string]struct{})
	for _, entry := range entries {
		if !disambiguationCorpusPath(entry.Path, entry.Size) {
			continue
		}
		target, err := disambiguationTarget(dst, entry.Path)
		if err != nil {
			return err
		}
		corpus = append(corpus, entry)
		targets = append(targets, target)
		dirSet[filepath.Dir(target)] = struct{}{}
	}
	dirs := make([]string, 0, len(dirSet))
	for dir := range dirSet {
		dirs = append(dirs, dir)
	}
	if err := forEachBounded(ctx, disambiguationWriteWorkers, len(dirs), func(_ context.Context, i int) error {
		return os.MkdirAll(dirs[i], 0755)
	}); err != nil {
		return err
	}
	return forEachBounded(ctx, disambiguationWriteWorkers, len(corpus), func(ctx context.Context, i int) error {
		entry := corpus[i]
		body, err := readDisambiguationObject(ctx, repo, entry.ObjectID)
		if err != nil {
			return fmt.Errorf("read %s: %w", entry.Path, err)
		}
		if int64(len(body)) != entry.Size {
			return fmt.Errorf("read %s: blob size %d, want %d", entry.Path, len(body), entry.Size)
		}
		mode := os.FileMode(0644)
		if entry.Mode == "100755" {
			mode = 0755
		}
		return os.WriteFile(targets[i], body, mode)
	})
}

// forEachBounded runs fn(i) for i in [0,n) on at most workers goroutines. It
// returns the first error from fn (cancelling the rest) or the context error
// if ctx ends first, and only returns once every goroutine it started has
// exited.
func forEachBounded(ctx context.Context, workers, n int, fn func(ctx context.Context, i int) error) error {
	if n == 0 {
		return ctx.Err()
	}
	workers = max(1, min(workers, n))
	runCtx, cancel := context.WithCancel(ctx)
	defer cancel()

	jobs := make(chan int)
	var (
		wg       sync.WaitGroup
		errOnce  sync.Once
		firstErr error
	)
	fail := func(err error) {
		errOnce.Do(func() {
			firstErr = err
			cancel()
		})
	}
	for range workers {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for i := range jobs {
				if runCtx.Err() != nil {
					continue
				}
				if err := fn(runCtx, i); err != nil {
					fail(err)
				}
			}
		}()
	}
feed:
	for i := range n {
		select {
		case jobs <- i:
		case <-runCtx.Done():
			break feed
		}
	}
	close(jobs)
	wg.Wait()
	if firstErr != nil {
		return firstErr
	}
	return ctx.Err()
}

func parseDisambiguationTree(listing []byte) ([]disambiguationTreeEntry, error) {
	records := bytes.Split(listing, []byte{0})
	entries := make([]disambiguationTreeEntry, 0, len(records))
	for _, record := range records {
		if len(record) == 0 {
			continue
		}
		parts := bytes.SplitN(record, []byte{'\t'}, 2)
		if len(parts) != 2 {
			return nil, fmt.Errorf("malformed git ls-tree record %q", record)
		}
		meta := strings.Fields(string(parts[0]))
		if len(meta) != 4 || meta[1] != "blob" {
			continue
		}
		size, err := strconv.ParseInt(meta[3], 10, 64)
		if err != nil {
			return nil, fmt.Errorf("parse git ls-tree size %q: %w", meta[3], err)
		}
		path := string(parts[1])
		if _, err := disambiguationTarget(".", path); err != nil {
			return nil, err
		}
		entries = append(entries, disambiguationTreeEntry{Mode: meta[0], ObjectID: meta[2], Size: size, Path: path})
	}
	return entries, nil
}

func disambiguationCorpusPath(path string, size int64) bool {
	path = filepath.ToSlash(path)
	required := path == disambiguationAnalyzerContractPath ||
		path == "tools/concept_disambiguation_scorecard.data/_meta.json" ||
		path == filepath.ToSlash(conceptcatalog.GeneratedReadme) ||
		path == filepath.ToSlash(conceptcatalog.GeneratedIndex)
	if required {
		return true
	}
	if size > disambiguationMaxCorpusBytes {
		return false
	}
	parts := strings.Split(path, "/")
	for _, part := range parts {
		if disambiguationSkipDir[part] {
			return false
		}
	}
	if strings.HasPrefix(path, "tools/concept_disambiguation_scorecard.data/") && strings.HasSuffix(path, ".json") {
		return true
	}
	if strings.HasPrefix(path, "docs/") && strings.HasSuffix(path, ".md") {
		return true
	}
	switch path {
	case "CLAIMS.md", "ARCHITECTURE.md", "README.md", "AGENTS.md", "INDEX.md", "GLOSSARY.md":
		return true
	}
	return (strings.HasPrefix(path, "internal/") || strings.HasPrefix(path, "cmd/")) &&
		strings.HasSuffix(path, ".go") && !strings.HasSuffix(path, "_test.go")
}

func disambiguationTarget(root, path string) (string, error) {
	clean := filepath.Clean(filepath.FromSlash(path))
	if filepath.IsAbs(clean) || clean == "." || clean == ".." || strings.HasPrefix(clean, ".."+string(filepath.Separator)) {
		return "", fmt.Errorf("unsafe tree path %q", path)
	}
	return filepath.Join(root, clean), nil
}

// checkInvariantBounded is the context-aware equivalent of
// conceptcatalog.CheckInvariant for the isolated land path. It deliberately
// drives the scorecard once for both the verdict and the generated doc folder:
// the same fold supplies the semantic/coverage verdict and the artifacts used
// for freshness, and the fold observes the pre-CAS deadline between phases.
func checkInvariantBounded(ctx context.Context, root string, setSubphase func(string)) (conceptcatalog.InvariantResult, error) {
	out, err := os.MkdirTemp("", "fak-concept-fresh-*")
	if err != nil {
		return conceptcatalog.InvariantResult{}, err
	}
	defer os.RemoveAll(out)
	generated := filepath.Join(out, "generated")

	setSubphase("scorecard-command")
	payloadBytes, runErr := runAnalyzer(ctx, root, generated)
	if err := ctx.Err(); err != nil {
		return conceptcatalog.InvariantResult{}, err
	}
	if runErr != nil {
		if _, ok := runErr.(*exec.ExitError); !ok {
			return conceptcatalog.InvariantResult{}, runErr
		}
	}

	setSubphase("generated-freshness")
	fresh := conceptcatalog.FreshnessResult{Fresh: true, Regenerate: conceptcatalog.RegenerateCommand}
	for _, artifact := range []struct {
		tracked string
		name    string
	}{
		{tracked: conceptcatalog.GeneratedReadme, name: "README.md"},
		{tracked: conceptcatalog.GeneratedIndex, name: "INDEX.md"},
	} {
		expected, readErr := os.ReadFile(filepath.Join(generated, artifact.name))
		if readErr != nil {
			if runErr != nil {
				return conceptcatalog.InvariantResult{}, fmt.Errorf("analyzer contract missing generated %s after %w: %v", artifact.name, runErr, readErr)
			}
			return conceptcatalog.InvariantResult{}, fmt.Errorf("analyzer contract missing generated %s: %w", artifact.name, readErr)
		}
		actual, readErr := os.ReadFile(filepath.Join(root, filepath.FromSlash(artifact.tracked)))
		if readErr != nil || !bytes.Equal(normalizeDisambiguationNewlines(actual), normalizeDisambiguationNewlines(expected)) {
			fresh.Fresh = false
			fresh.StalePaths = append(fresh.StalePaths, artifact.tracked)
		}
	}
	sort.Strings(fresh.StalePaths)

	inv := conceptcatalog.InvariantResult{
		Freshness: fresh, SemanticValid: true, CriticalClean: true, FamilyCoverage: map[string]float64{},
	}
	setSubphase("catalog-validation")
	cat, loadErr := conceptcatalog.Load(root)
	if loadErr != nil {
		inv.SemanticValid = false
		inv.Detail = loadErr.Error()
	} else if diagnostics := conceptcatalog.Validate(cat); len(diagnostics) > 0 {
		inv.SemanticValid = false
		encoded, _ := json.Marshal(diagnostics)
		inv.Detail = string(encoded)
	}

	setSubphase("scorecard-decode")
	var payload struct {
		OK     bool   `json:"ok"`
		Reason string `json:"reason"`
		Corpus struct {
			CoverageDebt int `json:"coverage_debt"`
			ClarityDebt  int `json:"clarity_defects"`
			Coverage     struct {
				CoveragePct float64 `json:"coverage_pct"`
				PerFamily   []struct {
					Family     string `json:"family"`
					Discovered int    `json:"discovered"`
					Covered    int    `json:"covered"`
				} `json:"per_family"`
			} `json:"coverage"`
		} `json:"corpus"`
	}
	if err := json.Unmarshal(payloadBytes, &payload); err != nil {
		if runErr != nil {
			return inv, fmt.Errorf("decode scorecard after analyzer exit %w: %v", runErr, err)
		}
		return inv, fmt.Errorf("decode scorecard: %w", err)
	}
	inv.ClarityDebt = payload.Corpus.ClarityDebt
	inv.CriticalClean = inv.SemanticValid && inv.ClarityDebt == 0
	inv.Coverage = payload.Corpus.Coverage.CoveragePct
	inv.CoverageDebt = payload.Corpus.CoverageDebt
	for _, family := range payload.Corpus.Coverage.PerFamily {
		if family.Discovered > 0 {
			inv.FamilyCoverage[family.Family] = 100 * float64(family.Covered) / float64(family.Discovered)
		}
	}
	if !payload.OK && inv.Detail == "" {
		inv.Detail = payload.Reason
	}
	return inv, nil
}

func normalizeDisambiguationNewlines(b []byte) []byte {
	return bytes.ReplaceAll(b, []byte("\r\n"), []byte("\n"))
}

func extractTar(archive []byte, dst string) error {
	return extractTarBounded(context.Background(), archive, dst)
}

func extractTarBounded(ctx context.Context, archive []byte, dst string) error {
	return extractTarReaderBounded(ctx, bytes.NewReader(archive), dst)
}

func extractTarReaderBounded(ctx context.Context, archive io.Reader, dst string) error {
	if err := os.MkdirAll(dst, 0755); err != nil {
		return err
	}
	tr := tar.NewReader(archive)
	for {
		if err := ctx.Err(); err != nil {
			return err
		}
		h, e := tr.Next()
		if errors.Is(e, io.EOF) {
			break
		}
		if e != nil {
			return e
		}
		clean := filepath.Clean(filepath.FromSlash(h.Name))
		if filepath.IsAbs(clean) || clean == ".." || strings.HasPrefix(clean, ".."+string(filepath.Separator)) {
			return fmt.Errorf("unsafe archive path %q", h.Name)
		}
		target := filepath.Join(dst, clean)
		if h.FileInfo().IsDir() {
			if e := os.MkdirAll(target, 0755); e != nil {
				return e
			}
			continue
		}
		if h.Typeflag != tar.TypeReg && h.Typeflag != tar.TypeRegA {
			continue
		}
		if e := os.MkdirAll(filepath.Dir(target), 0755); e != nil {
			return e
		}
		f, e := os.OpenFile(target, os.O_CREATE|os.O_TRUNC|os.O_WRONLY, h.FileInfo().Mode())
		if e != nil {
			return e
		}
		_, copyErr := copyBounded(ctx, f, tr)
		closeErr := f.Close()
		if copyErr != nil {
			return copyErr
		}
		if closeErr != nil {
			return closeErr
		}
	}
	return nil
}

func copyBounded(ctx context.Context, dst io.Writer, src io.Reader) (int64, error) {
	buf := make([]byte, 64*1024)
	var total int64
	for {
		if err := ctx.Err(); err != nil {
			return total, err
		}
		n, readErr := src.Read(buf)
		if n > 0 {
			written, writeErr := dst.Write(buf[:n])
			total += int64(written)
			if writeErr != nil {
				return total, writeErr
			}
			if written != n {
				return total, io.ErrShortWrite
			}
		}
		if errors.Is(readErr, io.EOF) {
			return total, nil
		}
		if readErr != nil {
			return total, readErr
		}
	}
}

func (w *DisambiguationWitnesses) compactDetail() string { b, _ := json.Marshal(w); return string(b) }

type disambiguationMemCorpus struct {
	files    map[string][]byte
	allPaths map[string]bool
	allDirs  map[string]bool
}

func computeDisambiguationWitnessInMemory(ctx context.Context, repo, treeID string, w DisambiguationWitness, setSubphase func(string)) (DisambiguationWitness, bool) {
	setSubphase("extract-archive")
	corpus, err := readDisambiguationCorpusInMemory(ctx, repo, treeID)
	if err != nil {
		w.Detail = fmt.Sprintf("materialize candidate tree: %v", err)
		return w, false
	}
	setSubphase("concept-invariant")
	inv, err := checkInvariantInMemory(ctx, corpus, setSubphase)
	if err != nil {
		w.Detail = err.Error()
		return w, false
	}
	w.Fresh = inv.Freshness.Fresh
	w.SemanticValid = inv.SemanticValid
	w.CriticalClean = inv.CriticalClean
	w.ClarityDebt = inv.ClarityDebt
	w.Coverage = inv.Coverage
	w.CoverageDebt = inv.CoverageDebt
	w.FamilyCoverage = inv.FamilyCoverage
	w.Detail = inv.Detail
	return w, true
}

func readDisambiguationCorpusInMemory(ctx context.Context, repo, treeID string) (*disambiguationMemCorpus, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	listing, err := listDisambiguationTree(ctx, repo, treeID)
	if err != nil {
		return nil, err
	}
	entries, err := parseDisambiguationTree(listing)
	if err != nil {
		return nil, err
	}
	out := &disambiguationMemCorpus{
		files:    make(map[string][]byte),
		allPaths: make(map[string]bool, len(entries)),
		allDirs:  make(map[string]bool),
	}
	selected := make([]disambiguationTreeEntry, 0, len(entries))
	for _, entry := range entries {
		p := strings.TrimPrefix(filepath.ToSlash(entry.Path), "./")
		out.allPaths[p] = true
		for dir := filepath.ToSlash(filepath.Dir(p)); dir != "." && dir != "/" && dir != ""; dir = filepath.ToSlash(filepath.Dir(dir)) {
			if out.allDirs[dir] {
				break
			}
			out.allDirs[dir] = true
		}
		if !disambiguationCorpusPath(p, entry.Size) {
			continue
		}
		if _, err := disambiguationTarget("root", p); err != nil {
			return nil, err
		}
		entry.Path = p
		selected = append(selected, entry)
	}
	bodies := make([][]byte, len(selected))
	if err := forEachBounded(ctx, disambiguationWriteWorkers, len(selected), func(ctx context.Context, i int) error {
		entry := selected[i]
		body, err := readDisambiguationObject(ctx, repo, entry.ObjectID)
		if err != nil {
			return fmt.Errorf("read %s: %w", entry.Path, err)
		}
		if int64(len(body)) != entry.Size {
			return fmt.Errorf("read %s: blob size %d, want %d", entry.Path, len(body), entry.Size)
		}
		bodies[i] = body
		return nil
	}); err != nil {
		return nil, err
	}
	for i, entry := range selected {
		out.files[entry.Path] = bodies[i]
	}
	return out, nil
}

func checkInvariantInMemory(ctx context.Context, corpus *disambiguationMemCorpus, setSubphase func(string)) (conceptcatalog.InvariantResult, error) {
	return checkInvariantInMemoryWithCoalesce(ctx, corpus, nil, setSubphase)
}

func checkInvariantInMemoryWithCoalesce(ctx context.Context, corpus *disambiguationMemCorpus, coalesce map[string]string, setSubphase func(string)) (conceptcatalog.InvariantResult, error) {
	if err := ctx.Err(); err != nil {
		return conceptcatalog.InvariantResult{}, err
	}
	setSubphase("scorecard-command")
	data, loadErr := loadDisambiguationDataInMemory(corpus)
	var tree *scorecard.Tree
	if loadErr == "" {
		tree = loadDisambiguationTreeInMemoryWithCoalesce(corpus, coalesce)
	}
	if err := ctx.Err(); err != nil {
		return conceptcatalog.InvariantResult{}, err
	}
	payload := scorecard.BuildPayload("", data, tree, loadErr)
	docFiles, err := payload.DocFolder("")
	if err != nil {
		return conceptcatalog.InvariantResult{}, err
	}
	payloadBytes, err := json.Marshal(payload.Summary())
	if err != nil {
		return conceptcatalog.InvariantResult{}, err
	}

	setSubphase("generated-freshness")
	fresh := conceptcatalog.FreshnessResult{Fresh: true, Regenerate: conceptcatalog.RegenerateCommand}
	for _, artifact := range []struct {
		tracked string
		name    string
	}{
		{tracked: conceptcatalog.GeneratedReadme, name: "README.md"},
		{tracked: conceptcatalog.GeneratedIndex, name: "INDEX.md"},
	} {
		expected, ok := docFiles[artifact.name]
		if !ok {
			return conceptcatalog.InvariantResult{}, fmt.Errorf("analyzer contract missing generated %s", artifact.name)
		}
		actual, ok := corpus.files[artifact.tracked]
		if !ok || !bytes.Equal(normalizeDisambiguationNewlines(actual), normalizeDisambiguationNewlines(expected)) {
			fresh.Fresh = false
			fresh.StalePaths = append(fresh.StalePaths, artifact.tracked)
		}
	}
	sort.Strings(fresh.StalePaths)

	inv := conceptcatalog.InvariantResult{
		Freshness: fresh, SemanticValid: true, CriticalClean: true, FamilyCoverage: map[string]float64{},
	}
	setSubphase("catalog-validation")
	cat, catErr := loadDisambiguationCatalogInMemory(corpus)
	if catErr != nil {
		inv.SemanticValid = false
		inv.Detail = catErr.Error()
	} else if diagnostics := conceptcatalog.Validate(cat); len(diagnostics) > 0 {
		inv.SemanticValid = false
		encoded, _ := json.Marshal(diagnostics)
		inv.Detail = string(encoded)
	}

	setSubphase("scorecard-decode")
	var decoded struct {
		OK     bool   `json:"ok"`
		Reason string `json:"reason"`
		Corpus struct {
			CoverageDebt int `json:"coverage_debt"`
			ClarityDebt  int `json:"clarity_defects"`
			Coverage     struct {
				CoveragePct float64 `json:"coverage_pct"`
				PerFamily   []struct {
					Family     string `json:"family"`
					Discovered int    `json:"discovered"`
					Covered    int    `json:"covered"`
				} `json:"per_family"`
			} `json:"coverage"`
		} `json:"corpus"`
	}
	if err := json.Unmarshal(payloadBytes, &decoded); err != nil {
		return inv, fmt.Errorf("decode scorecard: %w", err)
	}
	inv.ClarityDebt = decoded.Corpus.ClarityDebt
	inv.CriticalClean = inv.SemanticValid && inv.ClarityDebt == 0
	inv.Coverage = decoded.Corpus.Coverage.CoveragePct
	inv.CoverageDebt = decoded.Corpus.CoverageDebt
	for _, family := range decoded.Corpus.Coverage.PerFamily {
		if family.Discovered > 0 {
			inv.FamilyCoverage[family.Family] = 100 * float64(family.Covered) / float64(family.Discovered)
		}
	}
	if !decoded.OK && inv.Detail == "" {
		inv.Detail = decoded.Reason
	}
	return inv, nil
}

func loadDisambiguationDataInMemory(corpus *disambiguationMemCorpus) (*scorecard.Data, string) {
	prefix := conceptcatalog.DataRel + "/"
	if !corpus.allDirs[conceptcatalog.DataRel] {
		return nil, "missing data directory: " + conceptcatalog.DataRel
	}
	metaRaw, ok := corpus.files[prefix+"_meta.json"]
	if !ok {
		return nil, fmt.Sprintf("cannot parse _meta.json: [Errno 2] No such file or directory: '%s_meta.json'", prefix)
	}
	if !utf8.Valid(metaRaw) {
		return nil, "cannot parse _meta.json: 'utf-8' codec can't decode the file"
	}
	metaVal, err := scorecard.DecodeValue(metaRaw)
	if err != nil {
		return nil, fmt.Sprintf("cannot parse _meta.json: %v", err)
	}
	metaDoc, ok := metaVal.(*scorecard.Object)
	if !ok {
		return nil, "_meta.json is not a JSON object"
	}
	metaField, _ := metaDoc.Get("meta")
	if metaField == nil {
		metaField = &scorecard.Object{}
	}
	famField, _ := metaDoc.Get("families")
	if famField == nil {
		famField = []scorecard.Value{}
	}
	out := &scorecard.Data{Meta: metaField, Families: famField, Rows: []*scorecard.Object{}}
	var names []string
	for p := range corpus.files {
		if !strings.HasPrefix(p, prefix) {
			continue
		}
		rest := strings.TrimPrefix(p, prefix)
		if strings.Contains(rest, "/") {
			continue
		}
		if strings.HasSuffix(strings.ToLower(rest), ".json") {
			names = append(names, rest)
		}
	}
	if runtime.GOOS == "windows" {
		sort.SliceStable(names, func(i, j int) bool { return strings.ToLower(names[i]) < strings.ToLower(names[j]) })
	} else {
		sort.Strings(names)
	}
	for _, name := range names {
		if strings.HasPrefix(name, "_") {
			continue
		}
		raw := corpus.files[prefix+name]
		if !utf8.Valid(raw) {
			return nil, fmt.Sprintf("cannot parse %s: 'utf-8' codec can't decode the file", name)
		}
		docVal, err := scorecard.DecodeValue(raw)
		if err != nil {
			return nil, fmt.Sprintf("cannot parse %s: %v", name, err)
		}
		docObj, _ := docVal.(*scorecard.Object)
		if docObj == nil {
			continue
		}
		rowsVal, _ := docObj.Get("rows")
		rowsList, _ := rowsVal.([]scorecard.Value)
		for _, r := range rowsList {
			if o, ok := r.(*scorecard.Object); ok {
				if _, has := o.Get("_source_file"); !has {
					o.Set("_source_file", name)
				}
				out.Rows = append(out.Rows, o)
			}
		}
	}
	return out, ""
}

func loadDisambiguationCatalogInMemory(corpus *disambiguationMemCorpus) (conceptcatalog.Catalog, error) {
	prefix := conceptcatalog.DataRel + "/"
	c := conceptcatalog.Catalog{Dir: conceptcatalog.DataRel}
	metaPath := prefix + "_meta.json"
	metaRaw, ok := corpus.files[metaPath]
	if !ok {
		return c, os.ErrNotExist
	}
	if err := json.Unmarshal(metaRaw, &c.Meta); err != nil {
		return c, fmt.Errorf("%s: %w", metaPath, err)
	}
	var rowPaths []string
	for p := range corpus.files {
		if !strings.HasPrefix(p, prefix) {
			continue
		}
		rest := strings.TrimPrefix(p, prefix)
		if !strings.Contains(rest, "/") && strings.HasPrefix(rest, "rows-") && strings.HasSuffix(rest, ".json") {
			rowPaths = append(rowPaths, p)
		}
	}
	sort.Strings(rowPaths)
	for _, p := range rowPaths {
		var x struct {
			Rows []conceptcatalog.Row `json:"rows"`
		}
		if err := json.Unmarshal(corpus.files[p], &x); err != nil {
			return c, fmt.Errorf("%s: %w", p, err)
		}
		for i := range x.Rows {
			x.Rows[i].Source = p
			x.Rows[i].Index = i
		}
		c.Rows = append(c.Rows, x.Rows...)
	}
	return c, nil
}

func loadDisambiguationTreeInMemory(corpus *disambiguationMemCorpus) *scorecard.Tree {
	return loadDisambiguationTreeInMemoryWithCoalesce(corpus, nil)
}

func loadDisambiguationTreeInMemoryWithCoalesce(corpus *disambiguationMemCorpus, coalesce map[string]string) *scorecard.Tree {
	structural := map[string]bool{}
	for d := range corpus.allDirs {
		if !strings.HasPrefix(d, "internal/") && !strings.HasPrefix(d, "cmd/") {
			continue
		}
		if disambiguationHasSkipPart(d) {
			continue
		}
		structural[disambigNormToken(filepath.Base(d))] = true
	}
	var goPaths []string
	for p := range corpus.files {
		if (!strings.HasPrefix(p, "internal/") && !strings.HasPrefix(p, "cmd/")) || disambiguationHasSkipPart(p) {
			continue
		}
		if strings.HasSuffix(p, ".go") && !strings.HasSuffix(p, "_test.go") {
			goPaths = append(goPaths, p)
		}
	}
	sort.Strings(goPaths)
	symFiles := map[string]int{}
	var blob bytes.Buffer
	first := true
	if len(coalesce) == 0 {
		for _, p := range goPaths {
			raw := corpus.files[p]
			if len(raw) > disambiguationMaxCorpusBytes {
				continue
			}
			seen := map[string]bool{}
			disambigIdentTokens(raw, func(t string) { seen[t] = true })
			for t := range seen {
				symFiles[t]++
			}
			if !first {
				blob.WriteByte(0)
			}
			first = false
			blob.Write(raw)
		}
	} else {
		groupSeen := make(map[string]map[string]bool, len(goPaths))
		for _, p := range goPaths {
			raw := corpus.files[p]
			if len(raw) > disambiguationMaxCorpusBytes {
				continue
			}
			group := p
			if parent, ok := coalesce[p]; ok && parent != "" {
				group = parent
			}
			seen := groupSeen[group]
			if seen == nil {
				seen = map[string]bool{}
				groupSeen[group] = seen
			}
			disambigIdentTokens(raw, func(t string) { seen[t] = true })
			if !first {
				blob.WriteByte(0)
			}
			first = false
			blob.Write(raw)
		}
		for _, seen := range groupSeen {
			for t := range seen {
				symFiles[t]++
			}
		}
	}
	rootDocs := map[string]bool{
		"CLAIMS.md": true, "ARCHITECTURE.md": true, "README.md": true,
		"AGENTS.md": true, "INDEX.md": true, "GLOSSARY.md": true,
	}
	for p, raw := range corpus.files {
		if len(raw) > disambiguationMaxCorpusBytes {
			continue
		}
		isDoc := rootDocs[p] || (strings.HasPrefix(p, "docs/") && !disambiguationHasSkipPart(p) && strings.HasSuffix(strings.ToLower(p), ".md"))
		if !isDoc {
			continue
		}
		disambigHeadingIdents(raw, func(t string) { structural[t] = true })
	}
	docVerbs := map[string]bool{}
	if cr, ok := corpus.files["docs/cli-reference.md"]; ok {
		i := 0
		for i < len(cr) {
			if !(disambigIsAlnum(cr[i]) || cr[i] == '-') {
				i++
				continue
			}
			j := i
			for j < len(cr) && (disambigIsAlnum(cr[j]) || cr[j] == '-') {
				j++
			}
			docVerbs[disambigNormToken(string(cr[i:j]))] = true
			i = j
		}
	}
	goBlob := blob.Bytes()
	return &scorecard.Tree{
		SymFiles:   symFiles,
		Structural: structural,
		InTree: func(tok string) bool {
			if tok == "" {
				return false
			}
			if _, ok := symFiles[tok]; ok {
				return true
			}
			return structural[tok]
		},
		WirePresent: func(key string) bool {
			return key != "" && !strings.Contains(key, "\x00") && bytes.Contains(goBlob, []byte(key))
		},
		Exists: func(p string) bool {
			if p == "" {
				return false
			}
			clean := strings.TrimPrefix(filepath.ToSlash(filepath.Clean(filepath.FromSlash(p))), "./")
			return corpus.allPaths[clean] || corpus.allDirs[clean]
		},
		DocVerbs: docVerbs,
	}
}

func disambiguationHasSkipPart(p string) bool {
	for _, part := range strings.Split(filepath.ToSlash(p), "/") {
		if disambiguationSkipDir[part] {
			return true
		}
	}
	return false
}

func disambigIsAlnum(c byte) bool {
	return c >= 'a' && c <= 'z' || c >= 'A' && c <= 'Z' || c >= '0' && c <= '9'
}

func disambigNormToken(s string) string {
	var b strings.Builder
	for i := 0; i < len(s); i++ {
		c := s[i]
		switch {
		case c >= 'A' && c <= 'Z':
			b.WriteByte(c + 'a' - 'A')
		case c >= 'a' && c <= 'z' || c >= '0' && c <= '9':
			b.WriteByte(c)
		}
	}
	return b.String()
}

func disambigIdentTokens(b []byte, emit func(string)) {
	i := 0
	for i < len(b) {
		c := b[i]
		if !(c >= 'a' && c <= 'z' || c >= 'A' && c <= 'Z') {
			i++
			continue
		}
		j := i + 1
		for j < len(b) && (disambigIsAlnum(b[j]) || b[j] == '_') {
			j++
		}
		out := make([]byte, 0, j-i)
		for k := i; k < j; k++ {
			ch := b[k]
			switch {
			case ch >= 'A' && ch <= 'Z':
				out = append(out, ch+'a'-'A')
			case ch == '_':
			default:
				out = append(out, ch)
			}
		}
		emit(string(out))
		i = j
	}
}

func disambigHeadingIdents(text []byte, emit func(string)) {
	s := strings.ReplaceAll(string(text), "\r\n", "\n")
	for _, line := range strings.Split(s, "\n") {
		k := 0
		for k < len(line) && line[k] == '#' {
			k++
		}
		if k < 1 || k > 4 || k >= len(line) {
			continue
		}
		r, _ := utf8.DecodeRuneInString(line[k:])
		if !unicode.IsSpace(r) {
			continue
		}
		disambigIdentTokens([]byte(line[k:]), emit)
	}
}
