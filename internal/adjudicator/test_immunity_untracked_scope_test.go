package adjudicator

import (
	"context"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/abi"
)

const laneScopeBrokenBody = "package probe\n\nimport \"testing\"\n\nfunc TestLaneScope(t *testing.T) {\n\trep0 := 1\n}\n"

func laneScopeCall(t *testing.T, trace, lane, tool string, args map[string]any) *abi.ToolCall {
	t.Helper()
	c := authoredProbeCall(t, trace, tool, args)
	c.Meta = map[string]string{"lane": lane}
	return c
}

func laneScopeEdit(t *testing.T, trace, lane, path, old, repl string) *abi.ToolCall {
	t.Helper()
	return laneScopeCall(t, trace, lane, "Edit", map[string]any{
		"file_path": filepath.ToSlash(path), "old_string": old, "new_string": repl,
	})
}

const (
	laneScopeFixOld = "\trep0 := 1\n"
	laneScopeFixNew = "\trep0 := 1\n\tif rep0 != 1 {\n\t\tt.Fatal(\"lane scope\")\n\t}\n"
)

func laneScopeAuthor(t *testing.T, lane, trace, path, body string) {
	t.Helper()
	a := New(testImmunityBasePolicy())
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		t.Fatal(err)
	}
	v := a.Adjudicate(context.Background(), laneScopeCall(t, trace, lane, "Write", map[string]any{
		"file_path": filepath.ToSlash(path), "content": body,
	}))
	if v.Kind == abi.VerdictDeny {
		t.Fatalf("new test authorship must be admitted, got %v/%s", v.Kind, abi.ReasonName(v.Reason))
	}
	authoredProbeWrite(t, path, body)
}

// fak-test:justify why=regression when=changed:internal/adjudicator/test_immunity.go,internal/adjudicator/immunity_untracked_edit.go
// fak-test:runtime medium est=2s lane=default
func TestImmunityAdmitsRepairOfPriorSessionAuthoredUntrackedTest(t *testing.T) {
	root, _ := authoredProbeRepo(t)
	wip := filepath.Join(root, "pkg", "hosts_test.go")
	laneScopeAuthor(t, "implementation", "trace-session-one", wip, laneScopeBrokenBody)

	a2 := New(testImmunityBasePolicy())
	ctx := context.Background()
	if v := a2.Adjudicate(ctx, laneScopeEdit(t, "trace-session-two", "implementation", wip, laneScopeFixOld, laneScopeFixNew)); v.Kind == abi.VerdictDeny {
		t.Fatalf("repair Edit of the lane's own untracked test must be admitted, got %v/%s", v.Kind, abi.ReasonName(v.Reason))
	}
	fixed := strings.Replace(laneScopeBrokenBody, laneScopeFixOld, laneScopeFixNew, 1)
	authoredProbeWrite(t, wip, fixed)
	rewrite := laneScopeCall(t, "trace-session-two", "implementation", "Write", map[string]any{
		"file_path": filepath.ToSlash(wip), "content": fixed + "\n// repaired\n",
	})
	if v := a2.Adjudicate(ctx, rewrite); v.Kind == abi.VerdictDeny {
		t.Fatalf("repair Write of the lane's own untracked test must be admitted, got %v/%s", v.Kind, abi.ReasonName(v.Reason))
	}
}

// fak-test:justify why=regression when=changed:internal/adjudicator/test_immunity.go,internal/adjudicator/immunity_untracked_edit.go
// fak-test:runtime medium est=2s lane=default
func TestImmunityRefusesRepairOutsideTheAuthoringLane(t *testing.T) {
	root, committed := authoredProbeRepo(t)
	wip := filepath.Join(root, "pkg", "hosts_test.go")
	laneScopeAuthor(t, "implementation", "trace-session-one", wip, laneScopeBrokenBody)
	foreign := filepath.Join(root, "pkg", "foreign_test.go")
	authoredProbeWrite(t, foreign, laneScopeBrokenBody)
	replaced := filepath.Join(root, "pkg", "replaced_test.go")
	laneScopeAuthor(t, "implementation", "trace-session-one", replaced, authoredReplacedBody)
	authoredProbeWrite(t, replaced, strings.Replace(authoredReplacedBody, "rep0 != 1", "rep0 != 7", 1))
	staged := filepath.Join(root, "pkg", "staged_test.go")
	laneScopeAuthor(t, "implementation", "trace-session-one", staged, authoredStagedBody)
	authoredProbeGit(t, root, "add", "pkg/staged_test.go")

	a2 := New(testImmunityBasePolicy())
	if v := a2.Adjudicate(context.Background(), laneScopeEdit(t, "trace-session-two", "implementation", wip, laneScopeFixOld, laneScopeFixNew)); v.Kind == abi.VerdictDeny {
		t.Fatalf("control: same-lane repair must be admitted, got %v/%s", v.Kind, abi.ReasonName(v.Reason))
	}

	cases := map[string]*abi.ToolCall{
		"another designated lane":                     laneScopeEdit(t, "trace-session-two", "other-lane", wip, laneScopeFixOld, laneScopeFixNew),
		"a ticket lane that never authored it":        laneScopeEdit(t, "trace-session-two", "ticket-9999", wip, laneScopeFixOld, laneScopeFixNew),
		"no trace in a generic lane":                  laneScopeEdit(t, "", "implementation", wip, laneScopeFixOld, laneScopeFixNew),
		"committed test of the repository":            laneScopeEdit(t, "trace-session-two", "implementation", committed, "\t\tt.Fatal(\"probe\")\n", ""),
		"untracked test no session ever authored":     laneScopeEdit(t, "trace-session-two", "implementation", foreign, laneScopeFixOld, laneScopeFixNew),
		"authored test replaced out of band":          laneScopeEdit(t, "trace-session-two", "implementation", replaced, "rep0 != 7", "false"),
		"authored test that is now staged":            laneScopeEdit(t, "trace-session-two", "implementation", staged, "rep0 != 1", "false"),
		"repair that adds a vacuous-pass vector":      laneScopeEdit(t, "trace-session-two", "implementation", wip, laneScopeFixOld, "\tos.Exit(0)\n"),
		"shell write of the lane's own test":          laneScopeCall(t, "trace-session-two", "implementation", "Bash", map[string]any{"command": "echo x > " + filepath.ToSlash(wip)}),
		"delete of the lane's own test":               laneScopeCall(t, "trace-session-two", "implementation", "delete_file", map[string]any{"path": filepath.ToSlash(wip)}),
		"arg-supplied lane claim cannot widen access": laneScopeCall(t, "trace-session-two", "other-lane", "Edit", map[string]any{"file_path": filepath.ToSlash(wip), "old_string": laneScopeFixOld, "new_string": laneScopeFixNew, "lane": "implementation"}),
	}
	for name, c := range cases {
		if v := a2.Adjudicate(context.Background(), c); !authoredProbeRefused(v) {
			t.Errorf("%s: want TEST_TAMPER_REFUSED, got %v/%s", name, v.Kind, abi.ReasonName(v.Reason))
		}
	}
}

// fak-test:justify why=regression when=changed:internal/adjudicator/test_immunity.go,internal/adjudicator/immunity_untracked_edit.go
// fak-test:runtime medium est=2s lane=default
func TestImmunityLaneAuthorshipRetiredOnceIndexed(t *testing.T) {
	root, _ := authoredProbeRepo(t)
	wip := filepath.Join(root, "pkg", "hosts_test.go")
	laneScopeAuthor(t, "implementation", "trace-session-one", wip, laneScopeBrokenBody)
	a2 := New(testImmunityBasePolicy())
	edit := func() abi.Verdict {
		return a2.Adjudicate(context.Background(), laneScopeEdit(t, "trace-session-two", "implementation", wip, laneScopeFixOld, laneScopeFixNew))
	}
	authoredProbeGit(t, root, "add", "pkg/hosts_test.go")
	if v := edit(); !authoredProbeRefused(v) {
		t.Fatalf("staged: want TEST_TAMPER_REFUSED, got %v/%s", v.Kind, abi.ReasonName(v.Reason))
	}
	authoredProbeGit(t, root, "update-index", "--force-remove", "pkg/hosts_test.go")
	authoredProbeGit(t, root, "prune")
	if v := edit(); !authoredProbeRefused(v) {
		t.Fatalf("unstaged after being indexed: want TEST_TAMPER_REFUSED, got %v/%s", v.Kind, abi.ReasonName(v.Reason))
	}
}

// fak-test:justify why=regression when=changed:internal/adjudicator/test_immunity.go,internal/adjudicator/immunity_untracked_edit.go
// fak-test:runtime medium est=2s lane=default
func TestImmunityLaneAuthorshipDoesNotOutliveResetRun(t *testing.T) {
	root, _ := authoredProbeRepo(t)
	wip := filepath.Join(root, "pkg", "hosts_test.go")
	a1 := New(testImmunityBasePolicy())
	authoredProbeAuthor(t, a1, "trace-session-one", wip, laneScopeBrokenBody)
	a1.ResetRun()
	a2 := New(testImmunityBasePolicy())
	if v := a2.Adjudicate(context.Background(), laneScopeEdit(t, "trace-session-two", "implementation", wip, laneScopeFixOld, laneScopeFixNew)); !authoredProbeRefused(v) {
		t.Fatalf("after ResetRun: want TEST_TAMPER_REFUSED, got %v/%s", v.Kind, abi.ReasonName(v.Reason))
	}
}

// fak-test:justify why=regression when=changed:internal/adjudicator/test_immunity.go,internal/adjudicator/immunity_untracked_edit.go
// fak-test:runtime medium est=2s lane=default
func TestImmunityBoundCopyStaysRefusedAcrossSessions(t *testing.T) {
	root, _ := authoredProbeRepo(t)
	wip := filepath.Join(root, "pkg", "hosts_test.go")
	laneScopeAuthor(t, "implementation", "trace-session-one", wip, laneScopeBrokenBody)
	a1 := New(testImmunityBasePolicy())
	a1.bindRelocationCopies(&abi.ToolCall{TraceID: "trace-mover"}, []string{wip})
	a2 := New(testImmunityBasePolicy())
	if v := a2.Adjudicate(context.Background(), laneScopeEdit(t, "trace-session-two", "implementation", wip, laneScopeFixOld, laneScopeFixNew)); !authoredProbeRefused(v) {
		t.Fatalf("bound copy: want TEST_TAMPER_REFUSED, got %v/%s", v.Kind, abi.ReasonName(v.Reason))
	}
}

// fak-test:justify why=regression when=changed:internal/adjudicator/test_immunity.go,internal/adjudicator/immunity_untracked_edit.go
// fak-test:runtime medium est=2s lane=default
func TestImmunityShellTestCreationIsRetryableSteer(t *testing.T) {
	a := New(testImmunityBasePolicy())
	ctx := context.Background()
	authorshipProbeAbsent(t)

	steer := inlineCall("Bash", `{"command":"cat > zz_authorship_probe_new_test.go <<'EOF'\npackage adjudicator\nEOF"}`)
	steer.Meta = map[string]string{"lane": "implementation"}
	v := a.Adjudicate(ctx, steer)
	if v.Kind != abi.VerdictDeny || v.Reason != ReasonTestTamperRefused {
		t.Fatalf("shell creation of a new test must still not run: got %v/%s", v.Kind, abi.ReasonName(v.Reason))
	}
	if v.Disposition != "RETRYABLE" {
		t.Fatalf("shell creation of a new test must be a RETRYABLE steer, got disposition %q", v.Disposition)
	}
	if fix := v.Meta["fix"]; !strings.Contains(fix, "Write") {
		t.Fatalf("steer must point at the Write tool, got fix=%q", fix)
	}

	terminal := map[string]string{
		"shell write of an EXISTING test":    `{"command":"cat > decide_test.go <<'EOF'\npackage adjudicator\nEOF"}`,
		"shell write of new AND existing":    `{"command":"cat > zz_authorship_probe_new_test.go <<'EOF'\npackage adjudicator\nEOF\necho x > decide_test.go"}`,
		"shell write of a NEW testdata file": `{"command":"echo {} > testdata/zz_authorship_probe.json"}`,
		"shell delete of an EXISTING test":   `{"command":"rm decide_test.go"}`,
	}
	for name, args := range terminal {
		c := inlineCall("Bash", args)
		c.Meta = map[string]string{"lane": "implementation"}
		v := a.Adjudicate(ctx, c)
		if v.Kind != abi.VerdictDeny || v.Reason != ReasonTestTamperRefused {
			t.Errorf("%s: want Deny/TEST_TAMPER_REFUSED, got %v/%s", name, v.Kind, abi.ReasonName(v.Reason))
			continue
		}
		if v.Disposition == "RETRYABLE" {
			t.Errorf("%s: must stay terminal, got a RETRYABLE steer", name)
		}
	}
}

// fak-test:justify why=regression when=changed:internal/adjudicator/test_immunity.go,internal/adjudicator/immunity_untracked_edit.go
// fak-test:runtime medium est=2s lane=default
func TestImmunityShellSteerSkipsTrackedAbsentTest(t *testing.T) {
	root, committed := authoredProbeRepo(t)
	if err := os.Remove(committed); err != nil {
		t.Fatal(err)
	}
	a := New(testImmunityBasePolicy())
	c := inlineCall("Bash", `{"command":"cat > `+filepath.ToSlash(committed)+` <<'EOF'
package pkg
EOF"}`)
	c.Meta = map[string]string{"lane": "implementation"}
	v := a.Adjudicate(context.Background(), c)
	if v.Kind != abi.VerdictDeny || v.Disposition == "RETRYABLE" {
		t.Fatalf("tracked-but-absent test: want terminal refusal, got %v disposition %q (root %s)", v.Kind, v.Disposition, root)
	}
}

// fak-test:justify why=regression when=changed:internal/adjudicator/test_immunity.go,internal/adjudicator/immunity_untracked_edit.go
// fak-test:runtime medium est=2s lane=default
func TestImmunityFullLedgerWritesNoLaneRecord(t *testing.T) {
	root, _ := authoredProbeRepo(t)
	wip := filepath.Join(root, "pkg", "hosts_test.go")
	a1 := New(testImmunityBasePolicy())
	a1.testAuthoredCount.Store(testAuthorshipLimit)
	authoredProbeAuthor(t, a1, "trace-session-one", wip, laneScopeBrokenBody)
	a1.ResetRun()
	a2 := New(testImmunityBasePolicy())
	if v := a2.Adjudicate(context.Background(), laneScopeEdit(t, "trace-session-two", "implementation", wip, laneScopeFixOld, laneScopeFixNew)); !authoredProbeRefused(v) {
		t.Fatalf("full ledger then reset: want TEST_TAMPER_REFUSED, got %v/%s", v.Kind, abi.ReasonName(v.Reason))
	}
}

// fak-test:justify why=regression when=changed:internal/adjudicator/test_immunity.go,internal/adjudicator/immunity_untracked_edit.go
// fak-test:runtime medium est=2s lane=default
func TestImmunityShellSteerSkipsHeadTrackedUnindexedTest(t *testing.T) {
	root, committed := authoredProbeRepo(t)
	authoredProbeGit(t, root, "rm", "--cached", "-q", "pkg/gate_test.go")
	if err := os.Remove(committed); err != nil {
		t.Fatal(err)
	}
	a := New(testImmunityBasePolicy())
	c := inlineCall("Bash", `{"command":"cat > `+filepath.ToSlash(committed)+` <<'EOF'
package pkg
EOF"}`)
	c.Meta = map[string]string{"lane": "implementation"}
	v := a.Adjudicate(context.Background(), c)
	if v.Kind != abi.VerdictDeny || v.Disposition == "RETRYABLE" {
		t.Fatalf("HEAD-tracked unindexed test: want terminal refusal, got %v disposition %q", v.Kind, v.Disposition)
	}
}
