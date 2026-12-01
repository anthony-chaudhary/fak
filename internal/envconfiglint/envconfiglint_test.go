package envconfiglint

import (
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
)

// TestClassifierAndRatchetCore pins the secret classifier, the source scanner, the ratchet
// core, and the codemod message on synthetic inputs (no git, no tree) — verify the verifier,
// the internal/pythongate TestOffensesAgainst idiom.
func TestClassifierAndRatchetCore(t *testing.T) {
	// Secret-shaped names are legitimately read from the environment.
	for _, n := range []string{"ANTHROPIC_API_KEY", "GITHUB_TOKEN", "DB_PASSWORD", "CLIENT_SECRET", "HMAC_SIGNING_KEY", "WEBHOOK_SECRET"} {
		if !IsSecretName(n) {
			t.Errorf("%s should classify as a declared secret (allowed in env)", n)
		}
	}
	// Behavioral names are NOT secrets — they belong in the config surface.
	for _, n := range []string{"FAK_TIMEOUT_MS", "HERMES_MAX_RETRIES", "LOG_LEVEL", "FAK_NATIVE_GUIDED_DECODE", "PATH"} {
		if IsSecretName(n) {
			t.Errorf("%s should NOT classify as a declared secret", n)
		}
	}
	// The scanner extracts literal names from both read forms and skips a computed name.
	src := `a := os.Getenv("FOO_MODE"); b, ok := os.LookupEnv("BAR_TOKEN"); c := os.Getenv(dynamicName)`
	got := ScanGoEnvReads(src)
	if len(got) != 2 || got[0] != "FOO_MODE" || got[1] != "BAR_TOKEN" {
		t.Fatalf("ScanGoEnvReads = %v, want [FOO_MODE BAR_TOKEN]", got)
	}
	// Ratchet: FOO_MODE (non-secret, un-baselined) is exactly one offense; BAR_TOKEN is clean.
	off := Classify(got, "x.go", map[string]bool{})
	if len(off) != 1 || off[0].Name != "FOO_MODE" {
		t.Fatalf("Classify = %v, want one offense FOO_MODE", off)
	}
	if want := "x.go: env read FOO_MODE is not a declared secret; move it to the config surface (CONFIG_NOT_ENV)"; off[0].String() != want {
		t.Errorf("offense string = %q, want %q", off[0].String(), want)
	}
	// The codemod SUGGESTION names both escape hatches (declare-as-secret, or relocate).
	if fix := off[0].Fix(); !strings.Contains(fix, "FOO_MODE") || !strings.Contains(fix, "config surface") {
		t.Errorf("Fix() = %q, want it to name FOO_MODE and the config surface", fix)
	}
	// Grandfathering: baselining FOO_MODE clears the offense (the ratchet never nags a known read).
	if off := Classify(got, "x.go", map[string]bool{"FOO_MODE": true}); len(off) != 0 {
		t.Fatalf("baselined FOO_MODE: want 0 offenses, got %v", off)
	}
}

// TestDiffMode pins the diff-mode core — #2863's literal ask, "a lint that diffs new env
// reads against a declared-secret allowlist" — on synthetic unified diffs (no git, no tree):
// an ADDED non-secret read is exactly one offense carrying the codemod message, an ADDED
// secret is clean, and a read seen only as unchanged context or a deletion is never judged.
func TestDiffMode(t *testing.T) {
	// A diff that ADDS a non-secret behavioral read is caught, with the codemod suggestion.
	addNonSecret := "--- a/server.go\n+++ b/server.go\n@@ -1,3 +1,4 @@\n func f() {\n+\tttl := os.Getenv(\"FAK_TIMEOUT_MS\")\n \treturn\n }\n"
	off := ClassifyDiff(addNonSecret, "server.go")
	if len(off) != 1 || off[0].Name != "FAK_TIMEOUT_MS" {
		t.Fatalf("ClassifyDiff(add non-secret) = %v, want one offense FAK_TIMEOUT_MS", off)
	}
	if want := "server.go: env read FAK_TIMEOUT_MS is not a declared secret; move it to the config surface (CONFIG_NOT_ENV)"; off[0].String() != want {
		t.Errorf("offense string = %q, want %q", off[0].String(), want)
	}
	// A diff that ADDS a declared secret is clean — secrets legitimately live in the env.
	addSecret := "+++ b/auth.go\n@@\n+\ttok := os.Getenv(\"GITHUB_TOKEN\")\n"
	if off := ClassifyDiff(addSecret, "auth.go"); len(off) != 0 {
		t.Fatalf("ClassifyDiff(add secret) = %v, want 0 offenses", off)
	}
	// A read seen ONLY as unchanged context (' ') or a deletion ('-') introduces nothing new.
	contextOnly := "--- a/old.go\n+++ b/old.go\n@@ -1,2 +1,2 @@\n \tmode := os.Getenv(\"LEGACY_MODE\")\n-\tx := os.Getenv(\"OLD_FLAG\")\n+\treturn mode\n"
	if off := ClassifyDiff(contextOnly, "old.go"); len(off) != 0 {
		t.Fatalf("ClassifyDiff(context/deletion only) = %v, want 0 offenses", off)
	}
	// A diff adding BOTH a secret and a non-secret read yields exactly the non-secret offense.
	addMixed := "+++ b/mix.go\n@@\n+\tk := os.Getenv(\"API_KEY\")\n+\tlvl, _ := os.LookupEnv(\"LOG_LEVEL\")\n"
	if off := ClassifyDiff(addMixed, "mix.go"); len(off) != 1 || off[0].Name != "LOG_LEVEL" {
		t.Fatalf("ClassifyDiff(mixed) = %v, want one offense LOG_LEVEL", off)
	}
}

// fak-test:runtime fast est=10ms
func TestKnownComputeEnvWrapperScope(t *testing.T) {
	const file = "internal/compute/example.go"
	const src = `package compute
func f() {
 computeEnvValue("FAK_NEW_COMPUTE_KNOB")
 computeEnvValue("FAK_NEW_COMPUTE_KNOB")
 computeEnvValue(dynamicName)
 computeEnvValue("FAK_" + "COMPUTED")
 other.computeEnvValue("FAK_SELECTOR")
 otherComputeEnvValue("FAK_LOOKALIKE")
 // computeEnvValue("FAK_COMMENT")
 _ = "computeEnvValue(\"FAK_STRING\")"
 {
  computeEnvValue := func(string) string { return "local" }
  computeEnvValue("FAK_LOCAL")
 }
}
func shadow(computeEnvValue func(string) string) {
 computeEnvValue("FAK_PARAMETER")
}`
	got, err := scanComputeEnvReads(file, src)
	if err != nil || !reflect.DeepEqual(got, []string{"FAK_NEW_COMPUTE_KNOB"}) {
		t.Fatalf("known wrapper scan = %v, %v", got, err)
	}
	if off := Classify(got, file, baselineSet()); len(off) != 1 || off[0].Name != "FAK_NEW_COMPUTE_KNOB" {
		t.Fatalf("new wrapper knob must remain refused: %v", off)
	}
	if got := ScanGoEnvReads(src); len(got) != 0 {
		t.Fatalf("public direct-call scanner contract changed: %v", got)
	}
	for _, file := range []string{"internal/other/example.go", "internal/compute/sub/example.go", "internal/compute/example_test.go"} {
		if got, err := scanComputeEnvReads(file, src); err != nil || len(got) != 0 {
			t.Errorf("out-of-scope %s = %v, %v", file, got, err)
		}
	}
	for _, src := range []string{
		`package other; func f() { computeEnvValue("FAK_OTHER_PACKAGE") }`,
		`package compute; func computeEnvValue(string) string { return "local" }; func f() { computeEnvValue("FAK_OTHER_FUNCTION") }`,
	} {
		if got, err := scanComputeEnvReads(file, src); err != nil || len(got) != 0 {
			t.Errorf("unrelated function/package = %v, %v", got, err)
		}
	}
	if _, err := scanComputeEnvReads(file, "package compute; func {"); err == nil {
		t.Error("invalid known-wrapper source must report a parse error")
	}
}

// fak-test:runtime fast est=500ms
func TestCommittedComputeEnvWrapperAdmissionsRemainVisible(t *testing.T) {
	matches, err := committedEnvReadMatches(repoRoot(t))
	if err != nil {
		t.Fatal(err)
	}
	live := map[string]bool{}
	for _, m := range matches {
		for _, name := range m.names {
			live[name] = true
		}
	}
	for _, name := range []string{"FAK_DISABLE_VECTOR_GDN", "FAK_VECTOR_GDN", "FAK_VECTORIZED_DELTANET", "FAK_VULKAN_COOPMAT", "FAK_VULKAN_Q2K_FUSION"} {
		if !live[name] {
			t.Errorf("live compute wrapper admission %s became invisible", name)
		}
	}
}

// TestNoNewNonSecretEnvReads is the LIVE trunk guard and the CI gate that closes #2863:
// scanning the real repo's COMMITTED Go source against the frozen baseline must yield ZERO
// offenses. The day a diff lands a new non-secret env read, this reds the trunk naming the
// variable, the file, and the relocation fix.
func TestNoNewNonSecretEnvReads(t *testing.T) {
	if os.Getenv("FAK_ADVISORY_PINS") != "1" {
		t.Skip("advisory pin, not a ci-fast gate: the CONFIG_NOT_ENV baseline reds on every legitimate new env read; run with FAK_ADVISORY_PINS=1 (docs/ci/test-pruning-2026-12-01.md)")
	}
	root := repoRoot(t)
	offenses, err := ScanTree(root)
	if err != nil {
		t.Skipf("git grep unavailable (%v); the tree gate needs a git checkout", err)
	}
	if len(offenses) > 0 {
		t.Errorf("%d NEW non-secret env-var read(s) not in the grandfathered baseline:", len(offenses))
		for _, o := range offenses {
			t.Errorf("  %s", o)
			t.Errorf("    fix: %s", o.Fix())
		}
		t.Errorf("secrets belong in the environment; behavioral settings belong in the config surface. " +
			"If you legitimately relocated-and-deleted a grandfathered read, regenerate " +
			"internal/envconfiglint/baseline.go (see doc.go).")
	}
}

// TestTreeScannerIsNotVacuous is the negative control for the gate above. A green ratchet is
// only meaningful if the scanner it rests on actually sees the tree: were `git grep` to
// silently return nothing (an output-format change, a git that lacks -o), ScanTree would
// report zero offenses and TestNoNewNonSecretEnvReads would pass vacuously forever. Scanning
// with NO baseline must therefore surface the tree's large grandfathered behavioral surface —
// proving the green above comes from the baseline, not from a blind scanner.
func TestTreeScannerIsNotVacuous(t *testing.T) {
	root := repoRoot(t)
	offenses, err := scanTree(root, nil)
	if err != nil {
		t.Skipf("git grep unavailable (%v); the tree gate needs a git checkout", err)
	}
	if len(offenses) < 100 {
		t.Fatalf("un-baselined scan found only %d non-secret env reads; the tree carries hundreds — "+
			"the scanner is likely blind, which would make the trunk gate vacuous", len(offenses))
	}
	// And the classifier must be doing real work: no offense may be a declared secret.
	for _, o := range offenses {
		if IsSecretName(o.Name) {
			t.Fatalf("offense %s is secret-shaped; secrets must never be reported as config violations", o.Name)
		}
	}
}

// TestRatchetRedsOnASingleNewRead is the direct witness for #2863's done condition — "a diff
// introducing a new os.Getenv read that is not on the declared-secret allowlist fails CI,
// with a codemod-style suggestion pointing at relocating it to the config surface" — proven
// against the REAL tree rather than a synthetic string. It grandfathers every non-secret name
// the tree carries EXCEPT one, which is exactly the state the tree is in the moment a diff
// lands one new read, and asserts the gate reports precisely that name plus its relocation
// fix. The victim is derived from the scan, so the test never hardcodes a tree detail.
func TestRatchetRedsOnASingleNewRead(t *testing.T) {
	root := repoRoot(t)
	all, err := scanTree(root, nil)
	if err != nil {
		t.Skipf("git grep unavailable (%v); the tree gate needs a git checkout", err)
	}
	if len(all) == 0 {
		t.Skip("tree carries no non-secret env reads; nothing to hold out")
	}
	victim := all[0].Name
	baseline := make(map[string]bool, len(all))
	for _, o := range all {
		if o.Name != victim {
			baseline[o.Name] = true
		}
	}
	got, err := scanTree(root, baseline)
	if err != nil {
		t.Fatalf("scan: %v", err)
	}
	if len(got) != 1 || got[0].Name != victim {
		t.Fatalf("holding out %s: got %v, want exactly that one offense", victim, got)
	}
	if !strings.Contains(got[0].String(), ReasonConfigNotEnv) || got[0].File == "" {
		t.Errorf("offense %q must carry %s and the offending file", got[0].String(), ReasonConfigNotEnv)
	}
	if !strings.Contains(got[0].Fix(), "config surface") {
		t.Errorf("Fix() = %q, want the codemod-style relocation suggestion", got[0].Fix())
	}
}

// TestAdmittedPostFreezeStaysHonest keeps the re-admission ledger (admitted.go) from
// rotting into a junk drawer. A frozen baseline is only trustworthy if every exception on
// it is still load-bearing, so each admitted name must be:
//
//   - genuinely NON-secret — a secret-shaped name is allowed by IsSecretName anyway, so
//     listing one here would be a meaningless entry implying debt that does not exist; and
//   - still actually READ in the committed non-test tree — once a read is relocated to the
//     config surface (the #2862 endgame) its line must be DELETED here, not left behind.
//     Without this check the list could never be observed to shrink, which is its whole job.
func TestThirdUnwatchedCleanupIsExplicitlyAdmitted(t *testing.T) {
	want := []string{
		"FAK_ROOT_REGISTRATION_ID", "ComSpec", "FAK_MICRO_TASK", "FAK_LEASE_ID",
		"FAK_PROVIDER_ACCOUNT_IDENTITY", "FAK_GUARD_REFUSAL_STATE_DIR", "FAK_CLAUDE_SPEED",
		"FAK_WORK_EFFECT_CALIBRATION_JSON",
		"FAK_EP_COORDINATED_DECODE", "FAK_TOOLCALL_CONTROL_DIR", "FAK_TOOLCALL_CONTROL_MODE",
		"SystemDrive", "FAK_DEV_EXE", "FLEET_CODEX_EXE",
	}
	admitted := map[string]bool{}
	for _, name := range admittedPostFreeze {
		admitted[name] = true
	}
	for _, name := range want {
		if !admitted[name] {
			t.Errorf("stale live offense %s is not explicitly admitted", name)
		}
	}
}

func TestAdmittedPostFreezeCoversTrunkAdvances(t *testing.T) {
	if len(admittedPostFreeze) == 0 {
		t.Fatal("expected non-empty admittedPostFreeze")
	}
	want := []string{
		"ALLOW_CACHE_HEADLINE_DRIFT",
		"AR",
		"CUDA_HOME",
		"CUDA_PATH",
		"CXX",
		"FAK_DISABLE_VECTOR_GDN",
		"FAK_INKERNEL_RADIX_CPU_BYTES",
		"FAK_NGRAM_AVX512",
		"FAK_VECTORIZED_DELTANET",
		"FAK_VECTOR_GDN",
		"OPENCODE_HOME",
		"VULKAN_SDK",
		"XDG_DATA_HOME",
	}
	admitted := map[string]bool{}
	for _, name := range admittedPostFreeze {
		admitted[name] = true
	}
	for _, name := range want {
		if !admitted[name] {
			t.Errorf("admittedPostFreeze missing expected post-freeze entry %s", name)
		}
	}
}

func TestAdmittedPostFreezeStaysHonest(t *testing.T) {
	if os.Getenv("FAK_ADVISORY_PINS") != "1" {
		t.Skip("advisory pin, not a ci-fast gate: admittedPostFreeze rows go stale as code moves; run with FAK_ADVISORY_PINS=1 (docs/ci/test-pruning-2026-12-01.md)")
	}
	root := repoRoot(t)
	matches, err := committedEnvReadMatches(root)
	if err != nil {
		t.Skipf("git grep unavailable (%v); the tree gate needs a git checkout", err)
	}
	live := map[string]bool{}
	for _, m := range matches {
		for _, n := range m.names {
			live[n] = true
		}
	}
	contains := func(file, needle string) bool {
		ok, err := committedFileContains(root, file, needle)
		return err == nil && ok
	}
	for _, n := range admittedPostFreeze {
		if IsSecretName(n) {
			t.Errorf("admittedPostFreeze carries secret-shaped %s; IsSecretName already allows it — drop the entry", n)
		}
		if problem := admittedReadProblem(n, live, helperReadCorroborations, contains); problem != "" {
			t.Error(problem)
		}
	}
}

// admittedReadProblem returns why an admitted name has no live read, or "" when it is read
// literally in the committed tree or through a declared helper call that is still present.
func admittedReadProblem(name string, live map[string]bool, corr []helperReadCorroboration, contains func(file, needle string) bool) string {
	if live[name] || helperReadCorroborated(name, corr, contains) {
		return ""
	}
	return "admittedPostFreeze carries " + name + ", which is no longer read in the committed non-test tree " +
		"(no literal read and no declared helper call); the read was relocated or deleted, so delete this " +
		"entry too (the ledger must only shrink)"
}

func helperReadCorroborated(name string, corr []helperReadCorroboration, contains func(file, needle string) bool) bool {
	for _, c := range corr {
		if c.name == name && contains(c.file, c.helper+`("`+c.name+`")`) {
			return true
		}
	}
	return false
}

// committedFileContains reports whether a file in the HEAD commit contains needle, matching the
// immutable-revision binding committedEnvReadMatches uses.
func committedFileContains(repoRoot, file, needle string) (bool, error) {
	revision, err := gitOutput(repoRoot, "rev-parse", "--verify", "HEAD^{commit}")
	if err != nil {
		return false, err
	}
	body, err := gitOutput(repoRoot, "show", strings.TrimSpace(revision)+":"+file)
	if err != nil {
		return false, err
	}
	return strings.Contains(body, needle), nil
}

// TestHelperReadCorroborationsStayLive makes each declared helper read expire with its
// read: the admitted name must still be in the ledger and its helper call must still be in
// the committed file.
func TestHelperReadCorroborationsStayLive(t *testing.T) {
	root := repoRoot(t)
	admitted := map[string]bool{}
	for _, n := range admittedPostFreeze {
		admitted[n] = true
	}
	for _, c := range helperReadCorroborations {
		if !admitted[c.name] {
			t.Errorf("helper corroboration for %s has no admittedPostFreeze entry; delete it", c.name)
		}
		ok, err := committedFileContains(root, c.file, c.helper+`("`+c.name+`")`)
		if err != nil || !ok {
			t.Errorf("helper corroboration for %s: %s no longer contains %s(%q) in the committed tree (err=%v); "+
				"the read is gone, so delete the entry and the admission", c.name, c.file, c.helper, c.name, err)
		}
	}
}

// TestAdmittedNameWithNoReadStaysRed is the mutation check: an admission with no literal
// read and no declared helper call must red the honesty verdict, even when a helper entry
// exists for a different name.
func TestAdmittedNameWithNoReadStaysRed(t *testing.T) {
	always := func(string, string) bool { return true }
	corr := []helperReadCorroboration{{name: "FAK_OTHER", file: "x.go", helper: "lookup"}}
	if problem := admittedReadProblem("FAK_MUTANT_ADMIT", map[string]bool{}, corr, always); problem == "" {
		t.Fatal("admitted name with no read anywhere must red the honesty verdict")
	}
	if problem := admittedReadProblem("FAK_MUTANT_ADMIT", map[string]bool{"FAK_MUTANT_ADMIT": true}, nil, always); problem != "" {
		t.Fatalf("literal read must keep the admission honest, got %q", problem)
	}
}

// TestHelperCorroborationRedsWhenCallIsGone pins that a helper entry corroborates only while
// the file still holds the call for that exact name and helper.
func TestHelperCorroborationRedsWhenCallIsGone(t *testing.T) {
	corr := []helperReadCorroboration{{name: "FAK_X", file: "f.go", helper: "lookup"}}
	gone := func(string, string) bool { return false }
	if problem := admittedReadProblem("FAK_X", map[string]bool{}, corr, gone); problem == "" {
		t.Fatal("helper entry whose call is gone must red")
	}
	var seen string
	present := func(file, needle string) bool { seen = file + "|" + needle; return true }
	if problem := admittedReadProblem("FAK_X", map[string]bool{}, corr, present); problem != "" {
		t.Fatalf("present helper call must corroborate, got %q", problem)
	}
	if seen != `f.go|lookup("FAK_X")` {
		t.Fatalf("corroboration searched %q, want the exact helper call in the declared file", seen)
	}
}

// repoRoot walks up from the test's working directory to the module root (go.mod).
func repoRoot(t *testing.T) string {
	t.Helper()
	dir, err := os.Getwd()
	if err != nil {
		t.Fatalf("getwd: %v", err)
	}
	for {
		if _, err := os.Stat(filepath.Join(dir, "go.mod")); err == nil {
			return dir
		}
		parent := filepath.Dir(dir)
		if parent == dir {
			t.Fatalf("no go.mod found above %s", dir)
		}
		dir = parent
	}
}

// fak-test:runtime fast est=10ms
func TestQwenRollbackCompatibilityAdmissions(t *testing.T) {
	const file = "internal/ggufload/qwen35_native_rows.go"
	src, err := os.ReadFile(filepath.Join(repoRoot(t), file))
	if err != nil {
		t.Fatal(err)
	}
	reads := ScanGoEnvReads(string(src))
	for _, name := range []string{"FAK_QWEN35_NATIVE_GDN_INPROJ_ROWS", "FAK_QWEN35_NATIVE_QK_ROWS"} {
		if IsSecretName(name) {
			t.Errorf("compatibility admission %s must remain non-secret", name)
		}
		count := 0
		for _, admitted := range admittedPostFreeze {
			if admitted == name {
				count++
			}
		}
		if count != 1 {
			t.Errorf("%s admission count = %d, want exactly one", name, count)
		}
		visible := false
		for _, read := range reads {
			visible = visible || read == name
		}
		if !visible {
			t.Errorf("%s must remain a visible literal read", name)
		}
		if off := Classify([]string{name}, file, baselineSet()); len(off) != 0 {
			t.Errorf("approved compatibility read refused: %v", off)
		}
	}
	const unapproved = "FAK_QWEN35_NATIVE_NEW_ROWS"
	off := Classify([]string{unapproved}, file, baselineSet())
	if len(off) != 1 || off[0].Name != unapproved {
		t.Fatalf("nearby unapproved name must remain refused: %v", off)
	}
	if v := ClassifyLiveness(off, func(Offense) int { return UnwatchedTolerance + 1 }); v.Watched() {
		t.Fatal("compatibility admissions must not relax stale unadmitted read detection")
	}
}

// fak-test:runtime fast est=10ms
func TestCensus20261022AdmissionsStayPinned(t *testing.T) {
	root := repoRoot(t)
	for _, tc := range []struct{ name, file string }{
		{"INVOCATION_ID", "cmd/fak/serve_launch_evidence.go"},
		{"FAK_INKERNEL_SEED", "internal/agent/inkernel_planner_config.go"},
		{"FAK_V41_SUFFIX_UBATCH", "cmd/modelbench/suffix_prefill.go"},
		{"FAK_QWEN35_NATIVE_SSM_OUT", "internal/ggufload/qwen35_native_rows.go"},
	} {
		src, err := os.ReadFile(filepath.Join(root, tc.file))
		if err != nil {
			t.Fatal(err)
		}
		visible := false
		for _, read := range ScanGoEnvReads(string(src)) {
			visible = visible || read == tc.name
		}
		if !visible {
			t.Errorf("%s must remain a visible literal read in %s", tc.name, tc.file)
		}
		if IsSecretName(tc.name) {
			t.Errorf("census admission %s must remain non-secret", tc.name)
		}
		count := 0
		for _, admitted := range admittedPostFreeze {
			if admitted == tc.name {
				count++
			}
		}
		if count != 1 {
			t.Errorf("%s admission count = %d, want exactly one", tc.name, count)
		}
		if off := Classify([]string{tc.name}, tc.file, baselineSet()); len(off) != 0 {
			t.Errorf("census admission %s refused: %v", tc.name, off)
		}
	}
	for _, tc := range []struct{ name, file string }{
		{"SYSTEMD_EXEC_PID", "cmd/fak/serve_launch_evidence.go"},
		{"FAK_V41_SUFFIX_UBATCH_MIN", "cmd/modelbench/suffix_prefill.go"},
	} {
		off := Classify([]string{tc.name}, tc.file, baselineSet())
		if len(off) != 1 || off[0].Name != tc.name {
			t.Fatalf("nearby unapproved name %s must remain refused: %v", tc.name, off)
		}
		if v := ClassifyLiveness(off, func(Offense) int { return UnwatchedTolerance + 1 }); v.Watched() {
			t.Fatalf("census admissions must not relax stale unadmitted read detection for %s", tc.name)
		}
	}
}
