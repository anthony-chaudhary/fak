package adjudicator

import (
	"context"
	"os"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/abi"
)

// relocatedTestTolerantOld is the move-deepseek shape: the same Test func as relocatedTestBody,
// re-emitted with spaces for tabs and a four-space leading indent on every line.
const relocatedTestTolerantOld = "    func TestDeepSeekLimitTablePinned(t *testing.T) {\n" +
	"        want := map[string]int{\"small\": 32, \"large\": 128}\n" +
	"        for name, limit := range want {\n" +
	"            if limit <= 0 {\n" +
	"                t.Fatalf(\"%s: non-positive limit\", name)\n" +
	"            }\n" +
	"        }\n" +
	"    }\n"

// tamperVerdictFor runs one Edit call through the real TEST_TAMPER verdict entry point.
func tamperVerdictFor(t *testing.T, args map[string]any) (abi.Verdict, bool) {
	t.Helper()
	policy := testImmunityBasePolicy()
	a := New(policy)
	return a.testImmunityVerdict(context.Background(), policy, &abi.ToolCall{Tool: "Edit"}, "edit", args)
}

// A tolerant old_string for a relocated test is admitted when an identical copy exists in a sibling
// _test.go file, exactly as the byte-exact move is.
func TestRelocationTolerantIndentAdmittedWhenCopyExists(t *testing.T) {
	dir := t.TempDir()
	writeRelocationFile(t, dir, "deepseek_lookup_test.go", "package x\n\nimport \"testing\"\n\n"+relocatedTestBody)
	original := "package x\n\nimport \"testing\"\n\n" + relocatedTestBody
	target := writeRelocationFile(t, dir, "deepseek_limits_test.go", original)
	args := deleteEditArgs(relocatedTestTolerantOld, "")
	if !relocatedTestDeletion("edit", args, target) {
		t.Fatalf("tolerant-indent move with a surviving copy must be admitted")
	}
	if v, refused := tamperVerdictFor(t, map[string]any{"file_path": target, "old_string": relocatedTestTolerantOld, "new_string": ""}); refused {
		t.Fatalf("tolerant-indent move reached the tamper verdict: %v/%s", v.Kind, abi.ReasonName(v.Reason))
	}
	// The gate is a verdict only: it must leave the file exactly as the engine found it.
	after, err := os.ReadFile(target)
	if err != nil {
		t.Fatalf("read target: %v", err)
	}
	if string(after) != original {
		t.Fatalf("the admission gate must not modify the target file")
	}
}

// The same tolerant shape is refused when no copy survives: it is still tampering.
func TestRelocationTolerantIndentRefusedWithoutCopy(t *testing.T) {
	dir := t.TempDir()
	target := writeRelocationFile(t, dir, "deepseek_limits_test.go", "package x\n\nimport \"testing\"\n\n"+relocatedTestBody)
	writeRelocationFile(t, dir, "other_test.go", "package x\n\nimport \"testing\"\n\nfunc TestUnrelated(t *testing.T) {\n\tt.Log(\"unrelated body that is long enough to count\")\n}\n")
	v, refused := tamperVerdictFor(t, map[string]any{"file_path": target, "old_string": relocatedTestTolerantOld, "new_string": ""})
	if !refused || v.Kind != abi.VerdictDeny || v.Reason != ReasonTestTamperRefused {
		t.Fatalf("tolerant-indent deletion with no copy: want Deny/TEST_TAMPER_REFUSED, got refused=%v %v/%s", refused, v.Kind, abi.ReasonName(v.Reason))
	}
	if got := v.Meta["fix"]; got != testTamperRollbackFix {
		t.Fatalf("a matched but unrelocated deletion keeps the rollback hint, got %q", got)
	}
}

// An old_string that matches nothing in the file gets the accurate read-and-copy hint, never the
// rollback hint, even when a copy of the test exists.
func TestRelocationNoMatchGetsAccurateHint(t *testing.T) {
	dir := t.TempDir()
	writeRelocationFile(t, dir, "deepseek_lookup_test.go", "package x\n\nimport \"testing\"\n\n"+relocatedTestBody)
	target := writeRelocationFile(t, dir, "deepseek_limits_test.go", "package x\n\nimport \"testing\"\n\n"+relocatedTestBody)
	const absent = "    func TestNotInTheFile(t *testing.T) {\n    }\n"
	v, refused := tamperVerdictFor(t, map[string]any{"file_path": target, "old_string": absent, "new_string": ""})
	if !refused || v.Kind != abi.VerdictDeny || v.Reason != ReasonTestTamperRefused {
		t.Fatalf("no-match old_string: want Deny/TEST_TAMPER_REFUSED, got refused=%v %v/%s", refused, v.Kind, abi.ReasonName(v.Reason))
	}
	if got := v.Meta["fix"]; got != testEditNoMatchFix {
		t.Fatalf("no-match old_string: want the read-and-copy hint, got %q", got)
	}
	if strings.Contains(v.Meta["fix"], "roll back") {
		t.Fatalf("no-match hint must not tell the model to roll back: %q", v.Meta["fix"])
	}
}

// An old_string that matches more than one place is refused and gets the extend-the-context hint.
// The exact duplicate and the tolerant duplicate are both covered.
func TestRelocationAmbiguousMatchRefused(t *testing.T) {
	dir := t.TempDir()
	writeRelocationFile(t, dir, "deepseek_lookup_test.go", "package x\n\nimport \"testing\"\n\n"+relocatedTestBody)
	twice := "package x\n\nimport \"testing\"\n\n" + relocatedTestBody + "\n" + relocatedTestBody
	target := writeRelocationFile(t, dir, "deepseek_limits_test.go", twice)
	for name, old := range map[string]string{"exact duplicate": relocatedTestBody, "tolerant duplicate": relocatedTestTolerantOld} {
		if relocatedTestDeletion("edit", deleteEditArgs(old, ""), target) {
			t.Fatalf("%s: an ambiguous match must be refused", name)
		}
		v, refused := tamperVerdictFor(t, map[string]any{"file_path": target, "old_string": old, "new_string": ""})
		if !refused || v.Reason != ReasonTestTamperRefused {
			t.Fatalf("%s: want TEST_TAMPER_REFUSED, got refused=%v %v/%s", name, refused, v.Kind, abi.ReasonName(v.Reason))
		}
		if got := v.Meta["fix"]; got != testEditAmbiguousFix {
			t.Fatalf("%s: want the extend-the-context hint, got %q", name, got)
		}
	}
}

// The no-match and ambiguous hints are accurate: each names what happened and that nothing changed.
func TestRelocationEditHintsAreAccurate(t *testing.T) {
	for _, hint := range []string{testEditNoMatchFix, testEditAmbiguousFix} {
		if !strings.Contains(hint, "nothing changed") && !strings.Contains(hint, "was not applied") {
			t.Fatalf("hint does not say the edit was not applied: %q", hint)
		}
		if strings.Contains(hint, "roll back") {
			t.Fatalf("hint for an edit that never applied must not say roll back: %q", hint)
		}
	}
	if !strings.Contains(testEditNoMatchFix, "copy old_string exactly") {
		t.Fatalf("no-match hint must tell the model to copy the exact text: %q", testEditNoMatchFix)
	}
}

// literalMoveTestA and literalMoveTestB are a relocation pair whose second test holds a raw-string
// literal with an unindented line. The file's base indent is zero, so the Edit engine's re-indent
// of a re-emitted block rewrites that literal line.
const literalMoveTestA = "func TestRelocLiteralA(t *testing.T) {\n\tif got := 1; got != 1 {\n\t\tt.Fatal(\"x\")\n\t}\n}\n"
const literalMoveTestB = "func TestRelocLiteralB(t *testing.T) {\n\ts := `\n  b`\n\tif s == \"\" {\n\t\tt.Fatal(\"empty\")\n\t}\n}\n"

// literalMoveTolerantOld re-emits both tests with a four-space base indent and trimmed literal line,
// so it matches the file only tolerantly. literalMoveModelNew keeps TestB with a two-space prefix
// and its literal line verbatim, so the model's own text looks like a clean move of TestB.
const literalMoveTolerantOld = "    func TestRelocLiteralA(t *testing.T) {\n        if got := 1; got != 1 {\n            t.Fatal(\"x\")\n        }\n    }\n\n" +
	"    func TestRelocLiteralB(t *testing.T) {\n        s := `\n    b`\n        if s == \"\" {\n            t.Fatal(\"empty\")\n        }\n    }\n"
const literalMoveModelNew = "  func TestRelocLiteralB(t *testing.T) {\n        s := `\n  b`\n        if s == \"\" {\n            t.Fatal(\"empty\")\n        }\n  }\n"

// A tolerant move is refused when the Edit engine's re-indent would rewrite a raw-string literal in
// the text that stays. The gate must judge the engine's rewrite, not the model's new_string, so the
// surviving copy of TestA does not make this admissible.
func TestRelocationRefusesEngineRewrittenLiteral(t *testing.T) {
	dir := t.TempDir()
	writeRelocationFile(t, dir, "lit_copy_test.go", "package x\n\nimport \"testing\"\n\n"+literalMoveTestA)
	original := "package x\n\nimport \"testing\"\n\n" + literalMoveTestA + "\n" + literalMoveTestB
	target := writeRelocationFile(t, dir, "lit_target_test.go", original)
	args := map[string]any{"file_path": target, "old_string": literalMoveTolerantOld, "new_string": literalMoveModelNew}
	if relocatedTestDeletion("edit", args, target) {
		t.Fatalf("a tolerant move whose engine rewrite alters a raw-string literal must be refused")
	}
	after, err := os.ReadFile(target)
	if err != nil {
		t.Fatalf("read target: %v", err)
	}
	if string(after) != original {
		t.Fatalf("the admission gate must not modify the target file")
	}
}
