package workerworktree

import (
	"archive/tar"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"reflect"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/anthony-chaudhary/fak/internal/committedtree"
	"github.com/anthony-chaudhary/fak/internal/conceptcatalog"
	"github.com/anthony-chaudhary/fak/internal/gitbroker"
	"github.com/anthony-chaudhary/fak/internal/processstart"
)

func stubDisambiguationReader(fn func(repo, tree string) DisambiguationWitness) boundedReader {
	return func(_ context.Context, repo, tree string, _ func(string)) DisambiguationWitness {
		return fn(repo, tree)
	}
}

func TestDisambiguationApplicabilitySkipsOnlyNeverPresentContract(t *testing.T) {
	// Oracle-only configuration cannot turn an inapplicable root into an
	// invalid one, and cannot act as a bypass when the contract is present.
	t.Setenv(DisambiguationTimeoutEnv, "not-a-timeout")
	oldHas := hasDisambiguationContract
	oldRead := readDisambiguation
	defer func() {
		hasDisambiguationContract = oldHas
		readDisambiguation = oldRead
	}()

	var probes []string
	hasDisambiguationContract = func(_ context.Context, repo, tree string) (bool, error) {
		probes = append(probes, repo+"@"+tree)
		return false, nil
	}
	reads := 0
	readDisambiguation = stubDisambiguationReader(func(repo, tree string) DisambiguationWitness {
		reads++
		return DisambiguationWitness{Tree: tree}
	})

	got, ok := verifyApplicableDisambiguation("/root", "/worker", "post-tree")
	if !ok || got != nil {
		t.Fatalf("never-present contract = (%+v, %v), want (nil, true)", got, ok)
	}
	wantProbes := []string{"/root@HEAD", "/worker@HEAD", "/root@post-tree"}
	if !reflect.DeepEqual(probes, wantProbes) || reads != 0 {
		t.Fatalf("probes=%v reads=%d, want probes=%v and no oracle reads", probes, reads, wantProbes)
	}
}

func TestDisambiguationApplicabilityPreservesFullOracleForAnyContractView(t *testing.T) {
	views := []struct {
		name    string
		present string
		wantOK  bool
	}{
		{name: "before preserves removal detection", present: "/root@HEAD", wantOK: false},
		{name: "worker", present: "/worker@HEAD", wantOK: true},
		{name: "post apply preserves addition detection", present: "/root@post-tree", wantOK: true},
	}
	for _, tc := range views {
		t.Run(tc.name, func(t *testing.T) {
			oldHas := hasDisambiguationContract
			oldRead := readDisambiguation
			defer func() {
				hasDisambiguationContract = oldHas
				readDisambiguation = oldRead
			}()

			hasDisambiguationContract = func(_ context.Context, repo, tree string) (bool, error) {
				return repo+"@"+tree == tc.present, nil
			}
			reads := 0
			readDisambiguation = stubDisambiguationReader(func(repo, tree string) DisambiguationWitness {
				reads++
				semanticValid := tc.wantOK || tree != "post-tree"
				return DisambiguationWitness{
					Tree: tree, Fresh: true, SemanticValid: semanticValid, CriticalClean: true, Coverage: 1,
				}
			})

			got, ok := verifyApplicableDisambiguation("/root", "/worker", "post-tree")
			if ok != tc.wantOK || got == nil || reads != 3 {
				t.Fatalf("contract view %q = (%+v, %v), reads=%d; want complete three-view oracle and ok=%v", tc.present, got, ok, reads, tc.wantOK)
			}
		})
	}
}

type manualDeadlineContext struct {
	done chan struct{}
}

func newManualDeadlineContext() *manualDeadlineContext {
	return &manualDeadlineContext{done: make(chan struct{})}
}

func (c *manualDeadlineContext) Deadline() (time.Time, bool) { return time.Unix(0, 0), true }
func (c *manualDeadlineContext) Done() <-chan struct{}       { return c.done }
func (c *manualDeadlineContext) Err() error {
	select {
	case <-c.done:
		return context.DeadlineExceeded
	default:
		return nil
	}
}
func (c *manualDeadlineContext) Value(any) any { return nil }
func (c *manualDeadlineContext) expire()       { close(c.done) }

func archiveStreamFromBytes(body []byte, waitErr error) disambiguationArchiveStream {
	return disambiguationArchiveStream{
		Reader: io.NopCloser(bytes.NewReader(body)),
		Wait:   func() error { return waitErr },
	}
}

type gatedArchiveReader struct {
	prefix  *bytes.Reader
	suffix  *bytes.Reader
	reached chan struct{}
	release chan struct{}
	once    sync.Once
}

func (r *gatedArchiveReader) Read(p []byte) (int, error) {
	if r.prefix.Len() > 0 {
		return r.prefix.Read(p)
	}
	r.once.Do(func() { close(r.reached) })
	<-r.release
	return r.suffix.Read(p)
}

func (*gatedArchiveReader) Close() error { return nil }

type contextBlockingArchiveReader struct {
	ctx     context.Context
	started chan struct{}
	once    sync.Once
}

func (r *contextBlockingArchiveReader) Read([]byte) (int, error) {
	r.once.Do(func() { close(r.started) })
	<-r.ctx.Done()
	return 0, r.ctx.Err()
}

func (*contextBlockingArchiveReader) Close() error { return nil }

// initDisambiguationFixtureRepo sets a commit identity explicitly because CI
// runners have no global git user.
func initDisambiguationFixtureRepo(t *testing.T, root string) {
	t.Helper()
	mustGit(t, root, "init", "-q", "-b", "main")
	mustGit(t, root, "config", "user.email", "trunk@test")
	mustGit(t, root, "config", "user.name", "trunk")
}

func writeDisambiguationFixture(t *testing.T, root, rel, body string) {
	t.Helper()
	path := filepath.Join(root, filepath.FromSlash(rel))
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		t.Fatalf("mkdir %s: %v", rel, err)
	}
	if err := os.WriteFile(path, []byte(body), 0o644); err != nil {
		t.Fatalf("write %s: %v", rel, err)
	}
}

func TestVerifyAppliedDisambiguationRejectsStaleBaseCollision(t *testing.T) {
	old := readDisambiguation
	defer func() { readDisambiguation = old }()
	calls := 0
	readDisambiguation = stubDisambiguationReader(func(repo, tree string) DisambiguationWitness {
		calls++
		w := DisambiguationWitness{Tree: tree, Fresh: true, SemanticValid: true, CriticalClean: true, Coverage: 100, FamilyCoverage: map[string]float64{"loop": 100}}
		if calls == 3 {
			w.SemanticValid = false
			w.CriticalClean = false
			w.Detail = "duplicate canonical row collision"
		}
		return w
	})
	got, ok := verifyAppliedDisambiguation("trunk", "worker", "candidate")
	if ok || got.PostApply.SemanticValid || got.PostApply.Detail == "" {
		t.Fatalf("collision accepted: %+v", got)
	}
}
func TestVerifyAppliedDisambiguationRejectsConcurrentCorpusGap(t *testing.T) {
	old := readDisambiguation
	defer func() { readDisambiguation = old }()
	calls := 0
	readDisambiguation = stubDisambiguationReader(func(repo, tree string) DisambiguationWitness {
		calls++
		w := DisambiguationWitness{Tree: tree, Fresh: true, SemanticValid: true, CriticalClean: true, Coverage: 100, CoverageDebt: 0, FamilyCoverage: map[string]float64{"loop": 100}}
		if calls == 3 {
			w.Coverage = 99
			w.CoverageDebt = 1
			w.FamilyCoverage["loop"] = 90
			w.Detail = "loop: newtoken unpositioned"
		}
		return w
	})
	got, ok := verifyAppliedDisambiguation("trunk", "worker", "candidate")
	if ok || got.PostApply.CoverageDebt != 1 {
		t.Fatalf("gap accepted: %+v", got)
	}
}
func TestVerifyAppliedDisambiguationRecordsThreeWitnesses(t *testing.T) {
	old := readDisambiguation
	defer func() { readDisambiguation = old }()
	readDisambiguation = stubDisambiguationReader(func(repo, tree string) DisambiguationWitness {
		return DisambiguationWitness{Tree: tree, Fresh: true, SemanticValid: true, CriticalClean: true, Coverage: 100, FamilyCoverage: map[string]float64{"loop": 100}}
	})
	got, ok := verifyAppliedDisambiguation("trunk", "worker", "candidate")
	if !ok || got.Before.Tree != "HEAD" || got.Worktree.Tree != "HEAD" || got.PostApply.Tree != "candidate" {
		t.Fatalf("witnesses=%+v ok=%v", got, ok)
	}
	if got.Timeout.DefaultTimeoutMS != 120_000 || got.Timeout.RequestedTimeoutMS != nil ||
		got.Timeout.EffectiveTimeoutMS != 120_000 || got.Timeout.RecoveryMode != disambiguationRecoveryDefault {
		t.Fatalf("default timeout receipt = %+v", got.Timeout)
	}
}

func TestVerifyAppliedDisambiguationExplicitTimeoutKeepsSameThreeWitnesses(t *testing.T) {
	old := readDisambiguation
	defer func() { readDisambiguation = old }()

	type call struct{ repo, tree string }
	var calls []call
	readDisambiguation = stubDisambiguationReader(func(repo, tree string) DisambiguationWitness {
		calls = append(calls, call{repo: repo, tree: tree})
		return DisambiguationWitness{Tree: tree, Fresh: true, SemanticValid: true, CriticalClean: true, Coverage: 100, FamilyCoverage: map[string]float64{"loop": 100}}
	})
	t.Setenv(DisambiguationTimeoutEnv, "300000")
	got, ok := verifyAppliedDisambiguation("trunk", "worker", "candidate")
	if !ok {
		t.Fatalf("explicit bounded timeout changed oracle verdict: %+v", got)
	}
	wantCalls := []call{{"trunk", "HEAD"}, {"worker", "HEAD"}, {"trunk", "candidate"}}
	if !reflect.DeepEqual(calls, wantCalls) {
		t.Fatalf("witness inputs = %+v, want %+v", calls, wantCalls)
	}
	if got.Timeout.DefaultTimeoutMS != 120_000 || got.Timeout.RequestedTimeoutMS == nil ||
		*got.Timeout.RequestedTimeoutMS != 300_000 || got.Timeout.EffectiveTimeoutMS != 300_000 ||
		got.Timeout.RecoveryMode != disambiguationRecoveryExplicit {
		t.Fatalf("explicit timeout receipt = %+v", got.Timeout)
	}
}

func TestResolveDisambiguationTimeoutBoundsExplicitRecovery(t *testing.T) {
	tests := []struct {
		name      string
		raw       string
		present   bool
		want      time.Duration
		wantMode  string
		wantError bool
	}{
		{name: "unset default", want: 2 * time.Minute, wantMode: disambiguationRecoveryDefault},
		{name: "blank present", raw: "  ", present: true, wantMode: disambiguationRecoveryInvalid, wantError: true},
		{name: "minimum", raw: "1", present: true, want: time.Millisecond, wantMode: disambiguationRecoveryExplicit},
		{name: "maximum", raw: "900000", present: true, want: 15 * time.Minute, wantMode: disambiguationRecoveryExplicit},
		{name: "zero", raw: "0", present: true, wantMode: disambiguationRecoveryInvalid, wantError: true},
		{name: "negative", raw: "-1", present: true, wantMode: disambiguationRecoveryInvalid, wantError: true},
		{name: "above maximum", raw: "900001", present: true, wantMode: disambiguationRecoveryInvalid, wantError: true},
		{name: "not an integer", raw: "later", present: true, wantMode: disambiguationRecoveryInvalid, wantError: true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			receipt, got, err := resolveDisambiguationTimeout(func(string) (string, bool) { return tt.raw, tt.present })
			if (err != nil) != tt.wantError || got != tt.want || receipt.DefaultTimeoutMS != 120_000 || receipt.RecoveryMode != tt.wantMode {
				t.Fatalf("receipt=%+v timeout=%s err=%v, want timeout=%s mode=%s error=%v", receipt, got, err, tt.want, tt.wantMode, tt.wantError)
			}
			if tt.wantError && receipt.EffectiveTimeoutMS != 0 {
				t.Fatalf("invalid request gained an effective timeout: %+v", receipt)
			}
		})
	}
}

// TestVerifyAppliedDisambiguationFreshnessIsNonRegression pins the #5359 fix: freshness gates
// land as a NON-REGRESSION, not an absolute bar. When HEAD is already concept-stale (a peer
// left a generated artifact un-regenerated), a diff that regresses nothing must still land even
// though its post tree is also stale; only turning a fresh HEAD stale is refused. The stub is
// called in order before/worktree/post, so call 1 sets before.Fresh and call 3 sets post.Fresh
// while every other witness field stays clean and identical (no coverage regression), isolating
// freshness as the only variable.
func TestVerifyAppliedDisambiguationFreshnessIsNonRegression(t *testing.T) {
	cases := []struct {
		name        string
		beforeFresh bool
		postFresh   bool
		wantOK      bool
	}{
		{"stale HEAD, still stale post -> admitted", false, false, true},
		{"stale HEAD, fresh post -> admitted", false, true, true},
		{"fresh HEAD, fresh post -> admitted", true, true, true},
		{"fresh HEAD, stale post -> refused (regression)", true, false, false},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			old := readDisambiguation
			defer func() { readDisambiguation = old }()
			calls := 0
			readDisambiguation = stubDisambiguationReader(func(repo, tree string) DisambiguationWitness {
				calls++
				w := DisambiguationWitness{Tree: tree, Fresh: true, SemanticValid: true, CriticalClean: true, Coverage: 100, CoverageDebt: 0, FamilyCoverage: map[string]float64{"loop": 100}}
				if calls == 1 {
					w.Fresh = tc.beforeFresh
				}
				if calls == 3 {
					w.Fresh = tc.postFresh
				}
				return w
			})
			_, ok := verifyAppliedDisambiguation("trunk", "worker", "candidate")
			if ok != tc.wantOK {
				t.Fatalf("freshness non-regression: got ok=%v want %v (before.Fresh=%v post.Fresh=%v)", ok, tc.wantOK, tc.beforeFresh, tc.postFresh)
			}
		})
	}
}

// TestVerifyAppliedDisambiguationClarityIsNonRegression pins #8957: a land may preserve
// or reduce pre-existing clarity debt, but it may neither make a clean HEAD dirty nor add
// debt to an already-dirty HEAD. All other invariant fields stay valid and unchanged so the
// table isolates the clarity decision.
func TestVerifyAppliedDisambiguationClarityIsNonRegression(t *testing.T) {
	cases := []struct {
		name                string
		beforeCriticalClean bool
		beforeClarityDebt   int
		postCriticalClean   bool
		postClarityDebt     int
		wantOK              bool
	}{
		{"clean HEAD stays clean -> admitted", true, 0, true, 0, true},
		{"clean HEAD becomes dirty -> refused", true, 0, false, 1, false},
		{"dirty HEAD gains debt -> refused", false, 2, false, 3, false},
		{"dirty HEAD keeps equal debt -> admitted", false, 2, false, 2, true},
		{"dirty HEAD reduces debt but remains dirty -> admitted", false, 2, false, 1, true},
		{"dirty HEAD becomes clean -> admitted", false, 2, true, 0, true},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			old := readDisambiguation
			defer func() { readDisambiguation = old }()
			calls := 0
			readDisambiguation = stubDisambiguationReader(func(repo, tree string) DisambiguationWitness {
				calls++
				w := DisambiguationWitness{Tree: tree, Fresh: true, SemanticValid: true, CriticalClean: true, Coverage: 100, CoverageDebt: 0, FamilyCoverage: map[string]float64{"loop": 100}}
				if calls == 1 {
					w.CriticalClean = tc.beforeCriticalClean
					w.ClarityDebt = tc.beforeClarityDebt
				}
				if calls == 3 {
					w.CriticalClean = tc.postCriticalClean
					w.ClarityDebt = tc.postClarityDebt
				}
				return w
			})
			got, ok := verifyAppliedDisambiguation("trunk", "worker", "candidate")
			if ok != tc.wantOK {
				t.Fatalf("clarity non-regression: got ok=%v want %v (before clean=%v debt=%d; post clean=%v debt=%d; witness=%+v)", ok, tc.wantOK, tc.beforeCriticalClean, tc.beforeClarityDebt, tc.postCriticalClean, tc.postClarityDebt, got)
			}
		})
	}
}

func TestCheckDisambiguationInvariantContextPreservesFreshnessAndCoverage(t *testing.T) {
	oldScorecard := runAnalyzer
	defer func() { runAnalyzer = oldScorecard }()

	root := t.TempDir()
	writeDisambiguationFixture(t, root, conceptcatalog.GeneratedReadme, "readme\r\n")
	writeDisambiguationFixture(t, root, conceptcatalog.GeneratedIndex, "index\n")
	writeDisambiguationFixture(t, root, "tools/concept_disambiguation_scorecard.data/_meta.json", `{"families":[]}`)

	runAnalyzer = func(ctx context.Context, gotRoot, generated string) ([]byte, error) {
		if gotRoot != root {
			t.Fatalf("scorecard root = %q, want %q", gotRoot, root)
		}
		writeDisambiguationFixture(t, generated, "README.md", "readme\n")
		writeDisambiguationFixture(t, generated, "INDEX.md", "index\n")
		return []byte(`{
			"ok": true,
			"reason": "",
			"corpus": {
				"coverage_debt": 1,
				"clarity_defects": 0,
				"coverage": {
					"coverage_pct": 87.5,
					"per_family": [
						{"family":"loop","discovered":4,"covered":3}
					]
				}
			}
		}`), nil
	}
	var phases []string
	inv, err := checkInvariantBounded(context.Background(), root, func(phase string) {
		phases = append(phases, phase)
	})
	if err != nil {
		t.Fatalf("context-aware invariant: %v", err)
	}
	if !inv.Freshness.Fresh || !inv.SemanticValid || !inv.CriticalClean ||
		inv.ClarityDebt != 0 || inv.Coverage != 87.5 || inv.CoverageDebt != 1 ||
		inv.FamilyCoverage["loop"] != 75 {
		t.Fatalf("invariant fields regressed: %+v", inv)
	}
	wantPhases := []string{"scorecard-command", "generated-freshness", "catalog-validation", "scorecard-decode"}
	if !reflect.DeepEqual(phases, wantPhases) {
		t.Fatalf("subphases = %v, want %v", phases, wantPhases)
	}
}

func TestCheckInvariantBoundedPreservesAnalyzerExitWhenGeneratedReadmeMissing(t *testing.T) {
	oldAnalyzer := runAnalyzer
	defer func() { runAnalyzer = oldAnalyzer }()

	root := t.TempDir()
	exitErr := disambiguationAnalyzerExitError(t)
	runAnalyzer = func(_ context.Context, _ string, generated string) ([]byte, error) {
		writeDisambiguationFixture(t, generated, "INDEX.md", "index\n")
		return validDisambiguationPayload(), exitErr
	}

	_, err := checkInvariantBounded(context.Background(), root, func(string) {})
	if err == nil || !strings.Contains(err.Error(), "analyzer contract missing generated README.md") {
		t.Fatalf("missing README contract error = %v", err)
	}
	var gotExit *exec.ExitError
	if !errors.As(err, &gotExit) {
		t.Fatalf("missing README error does not preserve analyzer exit: %v", err)
	}
}

func TestCheckInvariantBoundedAcceptsAnalyzerExitWithCompleteOutput(t *testing.T) {
	oldAnalyzer := runAnalyzer
	defer func() { runAnalyzer = oldAnalyzer }()

	root := t.TempDir()
	writeDisambiguationFixture(t, root, conceptcatalog.GeneratedReadme, "readme\n")
	writeDisambiguationFixture(t, root, conceptcatalog.GeneratedIndex, "index\n")
	writeDisambiguationFixture(t, root, "tools/concept_disambiguation_scorecard.data/_meta.json", `{"families":[]}`)
	exitErr := disambiguationAnalyzerExitError(t)
	runAnalyzer = func(_ context.Context, _ string, generated string) ([]byte, error) {
		writeDisambiguationFixture(t, generated, "README.md", "readme\n")
		writeDisambiguationFixture(t, generated, "INDEX.md", "index\n")
		return validDisambiguationPayload(), exitErr
	}

	inv, err := checkInvariantBounded(context.Background(), root, func(string) {})
	if err != nil {
		t.Fatalf("complete analyzer output with exit status: %v", err)
	}
	if !inv.Freshness.Fresh || !inv.SemanticValid || !inv.CriticalClean {
		t.Fatalf("complete analyzer output invariant = %+v", inv)
	}
}

func disambiguationAnalyzerExitError(t *testing.T) error {
	t.Helper()
	err := exec.Command("go", "tool", "fak-test-missing-tool").Run()
	var exitErr *exec.ExitError
	if !errors.As(err, &exitErr) {
		t.Fatalf("create analyzer exit error: %T %v", err, err)
	}
	return err
}

func validDisambiguationPayload() []byte {
	return []byte(`{
		"ok": true,
		"reason": "",
		"corpus": {
			"coverage_debt": 0,
			"clarity_defects": 0,
			"coverage": {"coverage_pct": 100, "per_family": []}
		}
	}`)
}

func TestLandIsolatedDisambiguationTimeoutIsTypedCancellableAndPreCAS(t *testing.T) {
	oldResolve := resolveDisambiguationTree
	oldHas := hasDisambiguationContract
	oldList := listDisambiguationTree
	oldReadObject := readDisambiguationObject
	oldScorecard := runAnalyzer
	oldContext := newDeadline
	defer func() {
		resolveDisambiguationTree = oldResolve
		hasDisambiguationContract = oldHas
		listDisambiguationTree = oldList
		readDisambiguationObject = oldReadObject
		runAnalyzer = oldScorecard
		newDeadline = oldContext
	}()
	hasDisambiguationContract = func(context.Context, string, string) (bool, error) { return true, nil }

	manual := newManualDeadlineContext()
	t.Setenv(DisambiguationTimeoutEnv, "37000")
	var requestedDeadline time.Duration
	newDeadline = func(timeout time.Duration) (context.Context, context.CancelFunc) {
		requestedDeadline = timeout
		return manual, func() {}
	}
	resolveDisambiguationTree = func(context.Context, string, string) (string, error) { return "tree-id", nil }
	listDisambiguationTree = func(context.Context, string, string) ([]byte, error) {
		return disambiguationTreeListing(disambiguationTreeEntry{Mode: "100644", ObjectID: "script", Size: 1, Path: "tools/concept_disambiguation_scorecard.py"}), nil
	}
	readDisambiguationObject = func(context.Context, string, string) ([]byte, error) { return []byte("x"), nil }
	scorecardStarted := make(chan struct{})
	scorecardCanceled := make(chan error, 1)
	runAnalyzer = func(ctx context.Context, root, generated string) ([]byte, error) {
		close(scorecardStarted)
		<-ctx.Done()
		scorecardCanceled <- ctx.Err()
		return nil, ctx.Err()
	}

	g := isolatedHappyFake()
	msg := writeMsg(t, "fix(workerland): bound disambiguation (fak workerworktree)")
	type outcome struct {
		result  Result
		handled bool
	}
	outcomeCh := make(chan outcome, 1)
	go func() {
		res, handled := landIsolated(
			"/repo",
			"/worker",
			"diff --git a/tools/concept_disambiguation_scorecard.data/rows-loop-family.json b/tools/concept_disambiguation_scorecard.data/rows-loop-family.json\n@@\n-old\n+new\n",
			msg,
			[]string{"tools/concept_disambiguation_scorecard.data/rows-loop-family.json"},
			g.run,
			g.runEnv,
		)
		outcomeCh <- outcome{result: res, handled: handled}
	}()

	// Load-tolerant start bound: the landIsolated goroutine runs admission,
	// index-construction, and the candidate-scope fence before it reaches the
	// analyzer seam. A 1s window is a wall-clock race under host load and made
	// this witness flaky; wait longer for the deterministic signal to arrive.
	select {
	case <-scorecardStarted:
	case <-time.After(30 * time.Second):
		t.Fatal("scorecard witness command did not start")
	}
	manual.expire()

	var got outcome
	select {
	case got = <-outcomeCh:
	case <-time.After(time.Second):
		t.Fatal("land did not return after the disambiguation deadline")
	}
	select {
	case err := <-scorecardCanceled:
		if err != context.DeadlineExceeded {
			t.Fatalf("scorecard cancellation = %v, want deadline exceeded", err)
		}
	case <-time.After(time.Second):
		t.Fatal("scorecard command seam did not observe cancellation")
	}

	if !got.handled || got.result.OK || got.result.Committed || got.result.Applied {
		t.Fatalf("timeout must be a handled pre-CAS refusal: handled=%v result=%+v", got.handled, got.result)
	}
	if got.result.Disambiguation == nil || got.result.Disambiguation.Before.Diagnostic == nil {
		t.Fatalf("typed timeout diagnostic missing: %+v", got.result.Disambiguation)
	}
	diagnostic := got.result.Disambiguation.Before.Diagnostic
	if diagnostic.Code != DisambiguationTimeoutCode || diagnostic.Witness != "before" || diagnostic.Subphase != "scorecard-command" || diagnostic.TimeoutMS != 37_000 {
		t.Fatalf("timeout diagnostic = %+v", diagnostic)
	}
	if !strings.Contains(got.result.Detail, DisambiguationTimeoutCode) || !strings.Contains(got.result.Detail, `"subphase":"scorecard-command"`) {
		t.Fatalf("compact refusal detail does not carry typed timeout/subphase: %s", got.result.Detail)
	}
	deadline := got.result.Disambiguation.Timeout
	if requestedDeadline != 37*time.Second || deadline.DefaultTimeoutMS != 120_000 ||
		deadline.RequestedTimeoutMS == nil || *deadline.RequestedTimeoutMS != 37_000 ||
		deadline.EffectiveTimeoutMS != 37_000 || deadline.RecoveryMode != disambiguationRecoveryExplicit {
		t.Fatalf("timeout authority was not carried into the receipt: requested=%s receipt=%+v", requestedDeadline, deadline)
	}
	if len(g.envCallsWithPrefix("commit-tree")) != 0 ||
		len(g.callsWithPrefix("update-ref")) != 0 ||
		len(g.callsWithPrefix("checkout")) != 0 ||
		len(g.callsWithPrefix("reset")) != 0 {
		t.Fatalf("timeout crossed the pre-CAS boundary: calls=%v envCalls=%v", g.calls, g.envCalls)
	}
	if g.lastEnv["GIT_INDEX_FILE"] == "" {
		t.Fatalf("pre-timeout index construction must remain isolated: env=%v", g.lastEnv)
	}
}

func TestLandIsolatedInvalidDisambiguationTimeoutRefusesTypedAndPreCAS(t *testing.T) {
	old := readDisambiguation
	oldHas := hasDisambiguationContract
	defer func() {
		readDisambiguation = old
		hasDisambiguationContract = oldHas
	}()
	hasDisambiguationContract = func(context.Context, string, string) (bool, error) { return true, nil }

	for _, raw := range []string{"", "0", "-1", "900001", "malformed-secret-sentinel"} {
		t.Run(raw, func(t *testing.T) {
			t.Setenv(DisambiguationTimeoutEnv, raw)
			reads := 0
			readDisambiguation = stubDisambiguationReader(func(repo, tree string) DisambiguationWitness {
				reads++
				return DisambiguationWitness{Tree: tree}
			})
			g := isolatedHappyFake()
			msg := writeMsg(t, "fix(workerland): reject invalid timeout (fak workerworktree)")
			got, handled := landIsolated(
				"/repo", "/worker",
				"diff --git a/internal/workerworktree/disambiguation.go b/internal/workerworktree/disambiguation.go\n@@\n-old\n+new\n",
				msg, []string{"internal/workerworktree/disambiguation.go"}, g.run, g.runEnv,
			)
			if !handled || got.OK || got.Committed || got.Applied || reads != 0 {
				t.Fatalf("invalid request must refuse before oracle/CAS: handled=%v reads=%d result=%+v", handled, reads, got)
			}
			if got.Disambiguation == nil || got.Disambiguation.Before.Diagnostic == nil {
				t.Fatalf("typed invalid-timeout diagnostic missing: %+v", got.Disambiguation)
			}
			diagnostic := got.Disambiguation.Before.Diagnostic
			if diagnostic.Code != DisambiguationTimeoutCode || diagnostic.Witness != "configuration" || diagnostic.Subphase != "timeout-config" {
				t.Fatalf("invalid-timeout diagnostic = %+v", diagnostic)
			}
			deadline := got.Disambiguation.Timeout
			if deadline.DefaultTimeoutMS != 120_000 || deadline.EffectiveTimeoutMS != 0 ||
				deadline.RecoveryMode != disambiguationRecoveryInvalid {
				t.Fatalf("invalid timeout receipt = %+v", deadline)
			}
			if !strings.Contains(got.Detail, DisambiguationTimeoutCode) || !strings.Contains(got.Detail, DisambiguationTimeoutEnv) {
				t.Fatalf("typed invalid refusal detail = %q", got.Detail)
			}
			if raw == "malformed-secret-sentinel" && strings.Contains(got.Detail, raw) {
				t.Fatalf("malformed environment value leaked into refusal detail: %q", got.Detail)
			}
			if len(g.envCallsWithPrefix("commit-tree")) != 0 || len(g.callsWithPrefix("update-ref")) != 0 ||
				len(g.callsWithPrefix("checkout")) != 0 || len(g.callsWithPrefix("reset")) != 0 {
				t.Fatalf("invalid timeout crossed pre-CAS boundary: calls=%v envCalls=%v", g.calls, g.envCalls)
			}
			if g.lastEnv["GIT_INDEX_FILE"] == "" {
				t.Fatalf("invalid timeout must leave index construction isolated: env=%v", g.lastEnv)
			}
		})
	}
}

func TestDisambiguationWitnessPersistentContentCache(t *testing.T) {
	oldResolve := resolveDisambiguationTree
	oldList := listDisambiguationTree
	oldReadObject := readDisambiguationObject
	oldAnalyzer := runAnalyzer
	oldRoot := disambiguationCacheRoot
	oldConfig := disambiguationAnalyzerConfig
	oldVersion := disambiguationAnalyzerVersion
	oldSources := disambiguationAnalyzerSources
	defer func() {
		resolveDisambiguationTree = oldResolve
		listDisambiguationTree = oldList
		readDisambiguationObject = oldReadObject
		runAnalyzer = oldAnalyzer
		disambiguationCacheRoot = oldRoot
		disambiguationAnalyzerConfig = oldConfig
		disambiguationAnalyzerVersion = oldVersion
		disambiguationAnalyzerSources = oldSources
	}()

	bodies := map[string][]byte{
		"readme": []byte("readme\n"),
		"index":  []byte("index\n"),
		"meta":   []byte(`{"families":[]}`),
	}
	listing := disambiguationTreeListing(
		disambiguationTreeEntry{Mode: "100644", ObjectID: "readme", Size: int64(len(bodies["readme"])), Path: conceptcatalog.GeneratedReadme},
		disambiguationTreeEntry{Mode: "100644", ObjectID: "index", Size: int64(len(bodies["index"])), Path: conceptcatalog.GeneratedIndex},
		disambiguationTreeEntry{Mode: "100644", ObjectID: "meta", Size: int64(len(bodies["meta"])), Path: "tools/concept_disambiguation_scorecard.data/_meta.json"},
	)
	cacheRoot := t.TempDir()
	disambiguationCacheRoot = func(string) (string, error) { return cacheRoot, nil }

	var mu sync.Mutex
	analyzerCalls := 0
	runAnalyzer = func(_ context.Context, _ string, generated string) ([]byte, error) {
		mu.Lock()
		analyzerCalls++
		mu.Unlock()
		writeDisambiguationFixture(t, generated, "README.md", "readme\n")
		writeDisambiguationFixture(t, generated, "INDEX.md", "index\n")
		return []byte(`{"ok":true,"corpus":{"coverage_debt":1,"clarity_defects":0,"coverage":{"coverage_pct":87.5,"per_family":[{"family":"loop","discovered":4,"covered":3}]}}}`), nil
	}
	currentTree := "tree-a"
	resolveDisambiguationTree = func(context.Context, string, string) (string, error) { return currentTree, nil }
	listDisambiguationTree = func(context.Context, string, string) ([]byte, error) { return append([]byte(nil), listing...), nil }
	readDisambiguationObject = func(_ context.Context, _ string, objectID string) ([]byte, error) {
		return append([]byte(nil), bodies[objectID]...), nil
	}
	read := func(repo, tree string) DisambiguationWitness {
		return readDisambiguationWitness(context.Background(), repo, tree, func(string) {})
	}
	semanticJSON := func(w DisambiguationWitness) []byte {
		w.Tree, w.CacheIdentity, w.CacheState, w.CacheReason = "", "", "", ""
		b, err := json.Marshal(w)
		if err != nil {
			t.Fatal(err)
		}
		return b
	}

	oracle := read("/repo-a", "tree-a")
	if oracle.CacheState != "miss" || analyzerCalls != 1 {
		t.Fatalf("oracle state/calls = %q/%d, want miss/1 (%+v)", oracle.CacheState, analyzerCalls, oracle)
	}
	hit := read("/disjoint-exact-path-worker", "same-content")
	if hit.CacheState != "hit" || hit.CacheIdentity != oracle.CacheIdentity || analyzerCalls != 1 {
		t.Fatalf("same tree did not reuse cache: oracle=%+v hit=%+v calls=%d", oracle, hit, analyzerCalls)
	}
	if !bytes.Equal(semanticJSON(hit), semanticJSON(oracle)) {
		t.Fatalf("cached semantic decision differs from oracle:\ncache=%s\noracle=%s", semanticJSON(hit), semanticJSON(oracle))
	}

	currentTree = "tree-b"
	changed := read("/repo-a", "tree-b")
	if changed.CacheState != "miss" || changed.CacheIdentity == oracle.CacheIdentity || analyzerCalls != 2 {
		t.Fatalf("changed relevant content did not miss: %+v calls=%d", changed, analyzerCalls)
	}
	currentTree = "tree-a"
	disambiguationAnalyzerConfig = oldConfig + "+changed"
	config := read("/repo-a", "tree-a")
	if config.CacheState != "miss" || analyzerCalls != 3 {
		t.Fatalf("changed analyzer config did not miss: %+v calls=%d", config, analyzerCalls)
	}
	disambiguationAnalyzerConfig = oldConfig
	disambiguationAnalyzerVersion = oldVersion + "+changed"
	tool := read("/repo-a", "tree-a")
	if tool.CacheState != "miss" || analyzerCalls != 4 {
		t.Fatalf("changed tool version did not miss: %+v calls=%d", tool, analyzerCalls)
	}
	disambiguationAnalyzerVersion = oldVersion
	disambiguationAnalyzerSources = oldSources + "+changed"
	sources := read("/repo-a", "tree-a")
	if sources.CacheState != "miss" || sources.CacheIdentity == oracle.CacheIdentity || analyzerCalls != 5 {
		t.Fatalf("changed analyzer sources did not miss: %+v calls=%d", sources, analyzerCalls)
	}
	disambiguationAnalyzerSources = oldSources

	cachePath := filepath.Join(cacheRoot, oracle.CacheIdentity+".json")
	if err := os.WriteFile(cachePath, []byte("not-json"), 0600); err != nil {
		t.Fatal(err)
	}
	corrupt := read("/repo-a", "tree-a")
	if corrupt.CacheState != "miss" || corrupt.CacheReason != "corrupt" || analyzerCalls != 6 {
		t.Fatalf("corrupt cache was not a miss: %+v calls=%d", corrupt, analyzerCalls)
	}
	if !bytes.Equal(semanticJSON(corrupt), semanticJSON(oracle)) {
		t.Fatalf("corrupt-cache recompute differs from oracle")
	}

	if err := os.Remove(cachePath); err != nil {
		t.Fatal(err)
	}
	mu.Lock()
	analyzerCalls = 0
	mu.Unlock()
	const callers = 12
	results := make(chan DisambiguationWitness, callers)
	start := make(chan struct{})
	var wg sync.WaitGroup
	for i := 0; i < callers; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			<-start
			results <- read("/repo-concurrent", "same-tree")
		}()
	}
	close(start)
	wg.Wait()
	close(results)
	mu.Lock()
	calls := analyzerCalls
	mu.Unlock()
	if calls != 1 {
		t.Fatalf("concurrent callers executed analyzer %d times, want 1", calls)
	}
	misses, hits := 0, 0
	for got := range results {
		if !bytes.Equal(semanticJSON(got), semanticJSON(oracle)) {
			t.Fatalf("concurrent cached result differs from oracle: %+v", got)
		}
		switch got.CacheState {
		case "miss":
			misses++
		case "hit":
			hits++
		}
	}
	if misses != 1 || hits != callers-1 {
		t.Fatalf("concurrent cache states miss/hit = %d/%d, want 1/%d", misses, hits, callers-1)
	}
}

type disambiguationLockOwnerFixture struct {
	PID                  int    `json:"pid"`
	ProcessStartIdentity string `json:"process_start_identity"`
}

func writeDisambiguationLockOwnerFixture(t *testing.T, lock string, owner disambiguationLockOwnerFixture) {
	t.Helper()
	if err := os.Mkdir(lock, 0o700); err != nil {
		t.Fatal(err)
	}
	raw, err := json.Marshal(owner)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(lock, "owner.json"), raw, 0o600); err != nil {
		t.Fatal(err)
	}
}

func withDisambiguationLockFixture(t *testing.T) (cacheRoot, key string) {
	t.Helper()
	oldResolve := resolveDisambiguationTree
	oldRoot := disambiguationCacheRoot
	t.Cleanup(func() {
		resolveDisambiguationTree = oldResolve
		disambiguationCacheRoot = oldRoot
	})
	resolveDisambiguationTree = func(context.Context, string, string) (string, error) { return "tree-lock-owner", nil }
	cacheRoot = t.TempDir()
	disambiguationCacheRoot = func(string) (string, error) { return cacheRoot, nil }
	key = disambiguationCacheKey("tree-lock-owner")
	return cacheRoot, key
}

func seedDisambiguationLockCache(t *testing.T, root, key string) {
	t.Helper()
	w := DisambiguationWitness{Tree: "tree-lock-owner", Fresh: true, SemanticValid: true, CriticalClean: true, Coverage: 1}
	if err := writeCachedDisambiguation(filepath.Join(root, key+".json"), key, w); err != nil {
		t.Fatal(err)
	}
}

func TestDisambiguationCacheLockOwnerRecovery(t *testing.T) {
	// Pins the TRANSIENT candidate path (fresh checkout, removed on close,
	// collected by the owner-aware sweep). The pooled path is pinned by
	// candidate_pool_test.go; the kill switch keeps this test's contract.
	// fak-candidate-pool-transient-pin
	t.Setenv(CandidatePoolEnv, "off")
	started, startOK := processstart.Start(os.Getpid())
	liveIdentity := started.UTC().Format(time.RFC3339Nano)

	for _, tc := range []struct {
		name       string
		prepare    func(*testing.T, string)
		wantReap   bool
		wantReason string
	}{
		{
			name: "dead owner reclaimed",
			prepare: func(t *testing.T, lock string) {
				writeDisambiguationLockOwnerFixture(t, lock, disambiguationLockOwnerFixture{PID: 1 << 30, ProcessStartIdentity: "dead-owner-start"})
			},
			wantReap: true, wantReason: "stale-owner-reclaimed",
		},
		{
			name: "reused pid reclaimed",
			prepare: func(t *testing.T, lock string) {
				if !startOK {
					t.Skip("current process start identity unavailable")
				}
				writeDisambiguationLockOwnerFixture(t, lock, disambiguationLockOwnerFixture{PID: os.Getpid(), ProcessStartIdentity: liveIdentity + "-previous"})
			},
			wantReap: true, wantReason: "stale-owner-reclaimed",
		},
		{
			name: "live owner not stolen",
			prepare: func(t *testing.T, lock string) {
				if !startOK {
					t.Skip("current process start identity unavailable")
				}
				writeDisambiguationLockOwnerFixture(t, lock, disambiguationLockOwnerFixture{PID: os.Getpid(), ProcessStartIdentity: liveIdentity})
			},
		},
		{
			name: "malformed owner fails closed",
			prepare: func(t *testing.T, lock string) {
				if err := os.Mkdir(lock, 0o700); err != nil {
					t.Fatal(err)
				}
				if err := os.WriteFile(filepath.Join(lock, "owner.json"), []byte("{not-json"), 0o600); err != nil {
					t.Fatal(err)
				}
			},
		},
		{
			name: "unreadable owner fails closed",
			prepare: func(t *testing.T, lock string) {
				if err := os.MkdirAll(filepath.Join(lock, "owner.json"), 0o700); err != nil {
					t.Fatal(err)
				}
			},
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			cacheRoot, key := withDisambiguationLockFixture(t)
			seedDisambiguationLockCache(t, cacheRoot, key)
			lock := filepath.Join(cacheRoot, key+".lock")
			tc.prepare(t, lock)

			timeout := 150 * time.Millisecond
			if tc.wantReap {
				timeout = 2 * time.Second
			}
			ctx, cancel := context.WithTimeout(context.Background(), timeout)
			defer cancel()
			got := readDisambiguationWitness(ctx, "/repo", "HEAD", func(string) {})
			if tc.wantReap {
				if ctx.Err() != nil || got.CacheState != "hit" || !strings.Contains(got.CacheReason, tc.wantReason) {
					t.Fatalf("recover result=%+v ctx=%v, want cache hit with %q before deadline", got, ctx.Err(), tc.wantReason)
				}
				return
			}
			if !errors.Is(ctx.Err(), context.DeadlineExceeded) {
				t.Fatalf("unsafe owner metadata was not held fail-closed: result=%+v ctx=%v", got, ctx.Err())
			}
			if _, err := os.Stat(lock); err != nil {
				t.Fatalf("fail-closed owner lock was removed: %v", err)
			}
		})
	}
}

func TestDisambiguationCacheLockConcurrentReclaimSingleflight(t *testing.T) {
	cacheRoot, key := withDisambiguationLockFixture(t)
	lock := filepath.Join(cacheRoot, key+".lock")
	writeDisambiguationLockOwnerFixture(t, lock, disambiguationLockOwnerFixture{PID: 1 << 30, ProcessStartIdentity: "dead-owner-start"})

	oldList := listDisambiguationTree
	oldReadObject := readDisambiguationObject
	oldAnalyzer := runAnalyzer
	t.Cleanup(func() {
		listDisambiguationTree = oldList
		readDisambiguationObject = oldReadObject
		runAnalyzer = oldAnalyzer
	})
	bodies := map[string][]byte{
		"readme": []byte("readme\n"),
		"index":  []byte("index\n"),
		"meta":   []byte(`{"families":[]}`),
	}
	listing := disambiguationTreeListing(
		disambiguationTreeEntry{Mode: "100644", ObjectID: "readme", Size: int64(len(bodies["readme"])), Path: conceptcatalog.GeneratedReadme},
		disambiguationTreeEntry{Mode: "100644", ObjectID: "index", Size: int64(len(bodies["index"])), Path: conceptcatalog.GeneratedIndex},
		disambiguationTreeEntry{Mode: "100644", ObjectID: "meta", Size: int64(len(bodies["meta"])), Path: "tools/concept_disambiguation_scorecard.data/_meta.json"},
	)
	listDisambiguationTree = func(context.Context, string, string) ([]byte, error) { return append([]byte(nil), listing...), nil }
	readDisambiguationObject = func(_ context.Context, _ string, objectID string) ([]byte, error) {
		return append([]byte(nil), bodies[objectID]...), nil
	}
	var mu sync.Mutex
	analyzerCalls := 0
	runAnalyzer = func(_ context.Context, _ string, generated string) ([]byte, error) {
		mu.Lock()
		analyzerCalls++
		mu.Unlock()
		writeDisambiguationFixture(t, generated, "README.md", "readme\n")
		writeDisambiguationFixture(t, generated, "INDEX.md", "index\n")
		return []byte(`{"ok":true,"corpus":{"coverage_debt":0,"clarity_defects":0,"coverage":{"coverage_pct":100}}}`), nil
	}

	const callers = 8
	results := make(chan DisambiguationWitness, callers)
	start := make(chan struct{})
	var wg sync.WaitGroup
	for i := 0; i < callers; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			<-start
			ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
			defer cancel()
			results <- readDisambiguationWitness(ctx, "/repo", "HEAD", func(string) {})
		}()
	}
	close(start)
	wg.Wait()
	close(results)

	mu.Lock()
	calls := analyzerCalls
	mu.Unlock()
	if calls != 1 {
		t.Fatalf("competing stale-lock reclaimers ran analyzer %d times, want exactly 1", calls)
	}
	reclaimedReceipt := false
	for got := range results {
		if strings.Contains(got.CacheReason, "stale-owner-reclaimed") {
			reclaimedReceipt = true
		}
		if got.CacheState != "miss" && got.CacheState != "hit" {
			t.Fatalf("reclaimer cache state = %q, want miss or hit: %+v", got.CacheState, got)
		}
	}
	if !reclaimedReceipt {
		t.Fatal("stale-lock recovery was not observable in any cache receipt")
	}
}

func TestColdDisambiguationMaterializesOnlyScorecardCorpusPromptly(t *testing.T) {
	oldList := listDisambiguationTree
	oldReadObject := readDisambiguationObject
	defer func() {
		listDisambiguationTree = oldList
		readDisambiguationObject = oldReadObject
	}()

	selected := []disambiguationTreeEntry{
		{Mode: "100644", ObjectID: "go", Size: 12, Path: "internal/workerworktree/land.go"},
		{Mode: "100644", ObjectID: "doc", Size: 10, Path: "docs/guide.md"},
		{Mode: "100644", ObjectID: "root", Size: 9, Path: "README.md"},
		{Mode: "100644", ObjectID: "catalog", Size: 2, Path: "tools/concept_disambiguation_scorecard.data/family.json"},
		{Mode: "100644", ObjectID: "meta", Size: disambiguationMaxCorpusBytes + 1, Path: "tools/concept_disambiguation_scorecard.data/_meta.json"},
		{Mode: "100644", ObjectID: "script", Size: 8, Path: "tools/concept_disambiguation_scorecard.py"},
		{Mode: "100644", ObjectID: "fresh-readme", Size: disambiguationMaxCorpusBytes + 1, Path: conceptcatalog.GeneratedReadme},
		{Mode: "100644", ObjectID: "fresh-index", Size: disambiguationMaxCorpusBytes + 2, Path: conceptcatalog.GeneratedIndex},
	}
	excluded := []disambiguationTreeEntry{
		{Mode: "100644", ObjectID: "huge", Size: 1 << 30, Path: "artifacts/whole-tree.bin"},
		{Mode: "100644", ObjectID: "oversize-go", Size: disambiguationMaxCorpusBytes + 1, Path: "internal/workerworktree/huge.go"},
		{Mode: "100644", ObjectID: "oversize-catalog", Size: disambiguationMaxCorpusBytes + 1, Path: "tools/concept_disambiguation_scorecard.data/ordinary.json"},
		{Mode: "100644", ObjectID: "test-go", Size: 4, Path: "internal/workerworktree/land_test.go"},
		{Mode: "100644", ObjectID: "skipped", Size: 4, Path: "docs/testdata/ignored.md"},
	}
	listDisambiguationTree = func(context.Context, string, string) ([]byte, error) {
		return disambiguationTreeListing(append(selected, excluded...)...), nil
	}
	bodies := map[string][]byte{}
	for _, entry := range selected {
		bodies[entry.ObjectID] = bytes.Repeat([]byte("x"), int(entry.Size))
	}
	var readMu sync.Mutex
	var read []string
	readDisambiguationObject = func(_ context.Context, _ string, objectID string) ([]byte, error) {
		readMu.Lock()
		read = append(read, objectID)
		readMu.Unlock()
		body, ok := bodies[objectID]
		if !ok {
			return nil, fmt.Errorf("irrelevant blob %s was read", objectID)
		}
		return body, nil
	}

	start := time.Now()
	out := t.TempDir()
	if err := materializeDisambiguationTree(context.Background(), "/repo", "tree", out); err != nil {
		t.Fatal(err)
	}
	elapsed := time.Since(start)
	if elapsed >= 999*time.Millisecond {
		t.Fatalf("selective cold materialization took %s, want <999ms", elapsed)
	}
	if len(read) != len(selected) {
		t.Fatalf("read objects = %v, want exactly %d scorecard blobs", read, len(selected))
	}
	for _, entry := range selected {
		if _, err := os.Stat(filepath.Join(out, filepath.FromSlash(entry.Path))); err != nil {
			t.Fatalf("selected path %s was not materialized: %v", entry.Path, err)
		}
	}
	for _, entry := range excluded {
		if _, err := os.Stat(filepath.Join(out, filepath.FromSlash(entry.Path))); !errors.Is(err, os.ErrNotExist) {
			t.Fatalf("excluded path %s exists or stat failed unexpectedly: %v", entry.Path, err)
		}
	}
}

func disambiguationTreeListing(entries ...disambiguationTreeEntry) []byte {
	var out bytes.Buffer
	for _, entry := range entries {
		fmt.Fprintf(&out, "%s blob %s %d\t%s%c", entry.Mode, entry.ObjectID, entry.Size, entry.Path, byte(0))
	}
	return out.Bytes()
}

func TestDisambiguationArchiveStreamsExtractionBeforeProducerCompletion(t *testing.T) {
	oldArchive := runDisambiguationArchive
	defer func() { runDisambiguationArchive = oldArchive }()

	fixture := t.TempDir()
	writeDisambiguationFixture(t, fixture, "first.txt", "first body\n")
	writeDisambiguationFixture(t, fixture, "second.txt", "second body\n")
	archive := tarDisambiguationFixture(t, fixture)
	secondHeader := bytes.Index(archive, []byte("second.txt"))
	if secondHeader <= 0 {
		t.Fatal("second tar header not found")
	}
	split := secondHeader - secondHeader%512
	reader := &gatedArchiveReader{
		prefix:  bytes.NewReader(archive[:split]),
		suffix:  bytes.NewReader(archive[split:]),
		reached: make(chan struct{}),
		release: make(chan struct{}),
	}
	waited := false
	runDisambiguationArchive = func(context.Context, string, string) (disambiguationArchiveStream, error) {
		return disambiguationArchiveStream{
			Reader: reader,
			Wait: func() error {
				waited = true
				return nil
			},
		}, nil
	}

	dst := t.TempDir()
	type result struct {
		key string
		err error
	}
	done := make(chan result, 1)
	go func() {
		key, err := materializeDisambiguationArchive(context.Background(), "/repo", "HEAD", dst, func(string) {})
		done <- result{key: key, err: err}
	}()

	select {
	case <-reader.reached:
	case <-time.After(time.Second):
		t.Fatal("archive extractor did not reach the gated second header")
	}
	first, err := os.ReadFile(filepath.Join(dst, "first.txt"))
	if err != nil || string(first) != "first body\n" {
		t.Fatalf("first file was not materialized while producer remained open: body=%q err=%v", first, err)
	}
	close(reader.release)

	select {
	case got := <-done:
		if got.err != nil {
			t.Fatal(got.err)
		}
		if got.key != disambiguationArchiveCacheKey(archive) {
			t.Fatalf("streamed cache key = %q, want %q", got.key, disambiguationArchiveCacheKey(archive))
		}
	case <-time.After(time.Second):
		t.Fatal("archive materialization did not finish after producer release")
	}
	if !waited {
		t.Fatal("archive producer was not joined")
	}
	second, err := os.ReadFile(filepath.Join(dst, "second.txt"))
	if err != nil || string(second) != "second body\n" {
		t.Fatalf("second file differs after streamed extraction: body=%q err=%v", second, err)
	}
}

func TestDisambiguationArchiveCancellationJoinsProducerWithoutPartialWitness(t *testing.T) {
	oldArchive := runDisambiguationArchive
	defer func() { runDisambiguationArchive = oldArchive }()

	ctx, cancel := context.WithCancel(context.Background())
	started := make(chan struct{})
	joined := make(chan struct{})
	runDisambiguationArchive = func(got context.Context, _, _ string) (disambiguationArchiveStream, error) {
		if got != ctx {
			t.Fatalf("archive context was not propagated")
		}
		return disambiguationArchiveStream{
			Reader: &contextBlockingArchiveReader{ctx: got, started: started},
			Wait: func() error {
				close(joined)
				return got.Err()
			},
		}, nil
	}

	type outcome struct {
		key    string
		err    error
		phases []string
	}
	result := make(chan outcome, 1)
	dst := t.TempDir()
	go func() {
		var phases []string
		key, err := materializeDisambiguationArchive(ctx, "/repo", "HEAD", dst, func(phase string) {
			phases = append(phases, phase)
		})
		result <- outcome{key: key, err: err, phases: phases}
	}()
	<-started
	cancel()

	var got outcome
	select {
	case got = <-result:
	case <-time.After(time.Second):
		t.Fatal("canceled archive stream did not return")
	}
	select {
	case <-joined:
	default:
		t.Fatal("archive producer was not joined before return")
	}
	if got.key != "" || !errors.Is(got.err, context.Canceled) {
		t.Fatalf("canceled archive result = key %q err %v, want empty/context canceled", got.key, got.err)
	}
	if len(got.phases) == 0 || got.phases[len(got.phases)-1] != "extract-archive" {
		t.Fatalf("cancellation phases = %v", got.phases)
	}
	entries, err := os.ReadDir(dst)
	if err != nil {
		t.Fatal(err)
	}
	if len(entries) != 0 {
		t.Fatalf("canceled archive left partial materialization: %v", entries)
	}
}

func tarDisambiguationFixture(t *testing.T, root string) []byte {
	t.Helper()
	var buf bytes.Buffer
	tw := tar.NewWriter(&buf)
	err := filepath.Walk(root, func(path string, info os.FileInfo, err error) error {
		if err != nil {
			return err
		}
		if info.IsDir() {
			return nil
		}
		rel, err := filepath.Rel(root, path)
		if err != nil {
			return err
		}
		body, err := os.ReadFile(path)
		if err != nil {
			return err
		}
		h := &tar.Header{Name: filepath.ToSlash(rel), Mode: 0644, Size: int64(len(body))}
		if err := tw.WriteHeader(h); err != nil {
			return err
		}
		_, err = tw.Write(body)
		return err
	})
	if err != nil {
		t.Fatal(err)
	}
	if err := tw.Close(); err != nil {
		t.Fatal(err)
	}
	return buf.Bytes()
}

func TestDisambiguationSnapshotKeepsExportIgnoredPaths(t *testing.T) {
	root := t.TempDir()
	initDisambiguationFixtureRepo(t, root)
	writeDisambiguationFixture(t, root, ".gitattributes", "secret.txt export-ignore\n")
	writeDisambiguationFixture(t, root, "secret.txt", "kept in snapshot\n")
	writeDisambiguationFixture(t, root, "keep.txt", "kept\n")
	mustGit(t, root, "add", "-A")
	mustGit(t, root, "commit", "-q", "-m", "snapshot")

	stream, err := runDisambiguationArchive(context.Background(), root, "HEAD")
	if err != nil {
		t.Fatal(err)
	}
	body, readErr := io.ReadAll(stream.Reader)
	waitErr := stream.Wait()
	if err := errors.Join(readErr, waitErr); err != nil {
		t.Fatal(err)
	}
	names := map[string]bool{}
	tr := tar.NewReader(bytes.NewReader(body))
	for {
		h, err := tr.Next()
		if errors.Is(err, io.EOF) {
			break
		}
		if err != nil {
			t.Fatal(err)
		}
		names[h.Name] = true
	}
	for _, want := range []string{"keep.txt", "secret.txt"} {
		if !names[want] {
			t.Fatalf("snapshot entries %v lack %s; export-ignored paths must stay in the snapshot", names, want)
		}
	}

	dst := t.TempDir()
	if _, err := materializeDisambiguationArchive(context.Background(), root, "HEAD", dst, func(string) {}); err != nil {
		t.Fatal(err)
	}
	got, err := os.ReadFile(filepath.Join(dst, "secret.txt"))
	if err != nil || string(got) != "kept in snapshot\n" {
		t.Fatalf("materialized export-ignored file: body=%q err=%v", got, err)
	}
}

func TestDisambiguationArchiveFailureKeepsGitStderr(t *testing.T) {
	root := t.TempDir()
	initDisambiguationFixtureRepo(t, root)
	writeDisambiguationFixture(t, root, "keep.txt", "kept\n")
	mustGit(t, root, "add", "-A")
	mustGit(t, root, "commit", "-q", "-m", "snapshot")

	dst := t.TempDir()
	_, err := materializeDisambiguationArchive(context.Background(), root, "no-such-tree-object", dst, func(string) {})
	if err == nil {
		t.Fatal("missing tree materialized without an error")
	}
	if !strings.Contains(err.Error(), "git ls-tree") || !strings.Contains(err.Error(), "fatal:") {
		t.Fatalf("archive error dropped git stderr: %v", err)
	}
	if strings.Count(err.Error(), "fatal:") != 1 {
		t.Fatalf("archive error repeats the producer failure: %v", err)
	}
}

func TestDisambiguationArchiveCallerDeadlineIsNotBudgetError(t *testing.T) {
	root := t.TempDir()
	initDisambiguationFixtureRepo(t, root)
	writeDisambiguationFixture(t, root, "keep.txt", "kept\n")
	mustGit(t, root, "add", "-A")
	mustGit(t, root, "commit", "-q", "-m", "snapshot")

	ctx, cancel := context.WithDeadline(context.Background(), time.Now().Add(-time.Second))
	defer cancel()
	dst := t.TempDir()
	_, err := materializeDisambiguationArchive(ctx, root, "HEAD", dst, func(string) {})
	if !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("expired caller deadline error = %v, want context deadline exceeded", err)
	}
	var budget *committedtree.BudgetError
	if errors.As(err, &budget) {
		t.Fatalf("caller deadline reported as package budget: %v", budget)
	}
}

func TestDisambiguationRelevantInspectsAllPathsAndLandIsolated(t *testing.T) {
	t.Run("applicability across path orders and controls", func(t *testing.T) {
		cases := []struct {
			name  string
			paths []string
			want  bool
		}{
			{
				name:  "header-first mixed paths",
				paths: []string{"internal/compute/cuda/qwen35_gdn.cuh", "internal/compute/cuda_compensated_scratch_ownership_test.go"},
				want:  true,
			},
			{
				name:  "go-first mixed paths",
				paths: []string{"internal/compute/cuda_compensated_scratch_ownership_test.go", "internal/compute/cuda/qwen35_gdn.cuh"},
				want:  true,
			},
			{
				name:  "multiple irrelevant entries before relevant path",
				paths: []string{"README.txt", "internal/compute/cuda/qwen35_gdn.cuh", "cmd/fak/helper.c", "docs/diagram.png", "tools/helper.sh", "internal/workerworktree/disambiguation.go"},
				want:  true,
			},
			{
				name:  "direct catalog path after irrelevant entries",
				paths: []string{"internal/compute/cuda/qwen35_gdn.cuh", "tools/concept_disambiguation_scorecard.py"},
				want:  true,
			},
			{
				name:  "direct catalog data path after irrelevant entries",
				paths: []string{"internal/compute/cuda/qwen35_gdn.cuh", "tools/concept_disambiguation_scorecard.data/rows-loop-family.json"},
				want:  true,
			},
			{
				name:  "empty control",
				paths: nil,
				want:  false,
			},
			{
				name:  "all-irrelevant controls",
				paths: []string{"internal/compute/cuda/qwen35_gdn.cuh", "cmd/fak/helper.c", "docs/diagram.png", "tools/helper.sh", "other/file.go"},
				want:  false,
			},
		}
		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				if got := disambiguationRelevant(tc.paths); got != tc.want {
					t.Fatalf("disambiguationRelevant(%v) = %v, want %v", tc.paths, got, tc.want)
				}
			})
		}
	})

	mixedPaths := []string{
		"internal/compute/cuda/qwen35_gdn.cuh",
		"internal/compute/cuda_compensated_scratch_ownership_test.go",
	}
	mixedDiff := "diff --git a/internal/compute/cuda/qwen35_gdn.cuh b/internal/compute/cuda/qwen35_gdn.cuh\n@@\n-old\n+new\n" +
		"diff --git a/internal/compute/cuda_compensated_scratch_ownership_test.go b/internal/compute/cuda_compensated_scratch_ownership_test.go\n@@\n-old\n+new\n"

	t.Run("participating repo invokes three oracle views and refuses freshness regression pre-CAS", func(t *testing.T) {
		oldHas := hasDisambiguationContract
		oldRead := readDisambiguation
		defer func() {
			hasDisambiguationContract = oldHas
			readDisambiguation = oldRead
		}()

		hasDisambiguationContract = func(context.Context, string, string) (bool, error) { return true, nil }
		var views []string
		readDisambiguation = stubDisambiguationReader(func(repo, tree string) DisambiguationWitness {
			views = append(views, repo+"@"+tree)
			fresh := tree != "treeSHA111"
			return DisambiguationWitness{
				Tree:          tree,
				Fresh:         fresh,
				SemanticValid: true,
				CriticalClean: true,
				Coverage:      1,
			}
		})

		g := isolatedHappyFake()
		msg := writeMsg(t, "fix(workerworktree): mixed native and go change (fak workerworktree)")
		res, handled := landIsolated("/repo", "/worker", mixedDiff, msg, mixedPaths, g.run, g.runEnv)
		if !handled || res.OK || res.Committed || res.Applied {
			t.Fatalf("participating freshness regression must refuse pre-CAS: handled=%v res=%+v", handled, res)
		}
		wantViews := []string{"/repo@HEAD", "/worker@HEAD", "/repo@treeSHA111"}
		if !reflect.DeepEqual(views, wantViews) {
			t.Fatalf("oracle views = %v, want %v", views, wantViews)
		}
		if len(g.envCallsWithPrefix("commit-tree")) != 0 || len(g.callsWithPrefix("update-ref")) != 0 {
			t.Fatalf("freshness regression crossed pre-CAS boundary: calls=%v envCalls=%v", g.calls, g.envCalls)
		}
	})

	t.Run("never-participating repo preserves skip behavior", func(t *testing.T) {
		oldHas := hasDisambiguationContract
		oldRead := readDisambiguation
		defer func() {
			hasDisambiguationContract = oldHas
			readDisambiguation = oldRead
		}()

		hasDisambiguationContract = func(context.Context, string, string) (bool, error) { return false, nil }
		reads := 0
		readDisambiguation = stubDisambiguationReader(func(repo, tree string) DisambiguationWitness {
			reads++
			return DisambiguationWitness{Tree: tree}
		})

		g := isolatedHappyFake()
		msg := writeMsg(t, "fix(workerworktree): mixed native and go change (fak workerworktree)")
		res, handled := landIsolated("/repo", "/worker", mixedDiff, msg, mixedPaths, g.run, g.runEnv)
		if !handled || !res.OK || !res.Committed || !res.Applied {
			t.Fatalf("never-participating repo should land cleanly: handled=%v res=%+v", handled, res)
		}
		if reads != 0 || res.Disambiguation != nil {
			t.Fatalf("never-participating repo should not invoke oracle: reads=%d disambiguation=%+v", reads, res.Disambiguation)
		}
	})
}

// fak-test:runtime fast est=1s
func TestDisambiguationInMemoryWitnessCreatesNoDiskScratchAndMatchesDiskOracle(t *testing.T) {
	ws := copyScorecardFixture(t)
	initDisambiguationFixtureRepo(t, ws)
	mustGit(t, ws, "add", "-A")
	mustGit(t, ws, "commit", "-q", "-m", "fixture")
	treeID, err := resolveDisambiguationTree(context.Background(), ws, "HEAD")
	if err != nil {
		t.Fatalf("resolve tree: %v", err)
	}

	execBroker := gitbroker.New()
	oldReadObject := readDisambiguationObject
	readDisambiguationObject = func(ctx context.Context, repo, objectID string) ([]byte, error) {
		info, data, err := execBroker.ObjectBytes(ctx, repo, objectID)
		if err != nil {
			return nil, err
		}
		if info.Type != "blob" {
			return nil, fmt.Errorf("disambiguation object %s is %s, want blob", objectID, info.Type)
		}
		return data, nil
	}
	t.Cleanup(func() {
		readDisambiguationObject = oldReadObject
		_ = execBroker.Close()
	})

	tempWatch := t.TempDir()
	oldScratchBase := disambiguationScratchBase
	disambiguationScratchBase = func() string { return tempWatch }
	t.Cleanup(func() { disambiguationScratchBase = oldScratchBase })
	t.Setenv("TMP", tempWatch)
	t.Setenv("TEMP", tempWatch)
	t.Setenv("TMPDIR", tempWatch)

	var phases []string
	got, complete := computeDisambiguationWitness(context.Background(), ws, treeID, DisambiguationWitness{Tree: "HEAD"}, func(phase string) {
		phases = append(phases, phase)
	})
	if !complete {
		t.Fatalf("in-memory disambiguation witness incomplete: %+v", got)
	}
	entries, err := os.ReadDir(tempWatch)
	if err != nil {
		t.Fatal(err)
	}
	if len(entries) != 0 {
		var names []string
		for _, e := range entries {
			names = append(names, e.Name())
		}
		t.Fatalf("in-memory disambiguation witness created temp entries on disk: %v", names)
	}
	wantPhases := []string{"extract-archive", "concept-invariant", "scorecard-command", "generated-freshness", "catalog-validation", "scorecard-decode"}
	if !reflect.DeepEqual(phases, wantPhases) {
		t.Fatalf("in-memory phases = %v, want %v", phases, wantPhases)
	}

	diskInv, err := checkInvariantBounded(context.Background(), ws, func(string) {})
	if err != nil {
		t.Fatalf("disk oracle failed: %v", err)
	}
	diskDetail := strings.TrimPrefix(filepath.ToSlash(diskInv.Detail), filepath.ToSlash(ws)+"/")
	if got.Fresh != diskInv.Freshness.Fresh ||
		got.SemanticValid != diskInv.SemanticValid ||
		got.CriticalClean != diskInv.CriticalClean ||
		got.ClarityDebt != diskInv.ClarityDebt ||
		got.Coverage != diskInv.Coverage ||
		got.CoverageDebt != diskInv.CoverageDebt ||
		!reflect.DeepEqual(got.FamilyCoverage, diskInv.FamilyCoverage) ||
		got.Detail != diskDetail {
		t.Fatalf("in-memory witness differs from disk oracle:\nin-memory: %+v\ndisk:      %+v (normalized detail=%q)", got, diskInv, diskDetail)
	}

	cancelTemp := t.TempDir()
	disambiguationScratchBase = func() string { return cancelTemp }
	t.Setenv("TMP", cancelTemp)
	t.Setenv("TEMP", cancelTemp)
	t.Setenv("TMPDIR", cancelTemp)
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	_, complete = computeDisambiguationWitness(ctx, ws, treeID, DisambiguationWitness{Tree: "HEAD"}, func(string) {})
	if complete {
		t.Fatal("canceled in-memory disambiguation witness unexpectedly completed")
	}
	if left, err := os.ReadDir(cancelTemp); err != nil || len(left) != 0 {
		t.Fatalf("canceled in-memory witness left temp entries: %v (err=%v)", left, err)
	}
}
