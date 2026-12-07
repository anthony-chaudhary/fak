package adjudicator

import (
	"context"
	"go/parser"
	"go/token"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/abi"
)

const relocatedTestBody = `func TestDeepSeekLimitTablePinned(t *testing.T) {
	want := map[string]int{"small": 32, "large": 128}
	for name, limit := range want {
		if limit <= 0 {
			t.Fatalf("%s: non-positive limit", name)
		}
	}
}
`

func writeRelocationFile(t *testing.T, dir, name, content string) string {
	t.Helper()
	p := filepath.Join(dir, name)
	if err := os.WriteFile(p, []byte(content), 0o644); err != nil {
		t.Fatalf("write %s: %v", name, err)
	}
	return p
}

// relocationTempDir returns t.TempDir with every symlink resolved. The authorship
// ledger refuses any directory reached through a link (fail-closed), and on macOS
// $TMPDIR lives under /var, which is a symlink to /private/var.
func relocationTempDir(t *testing.T) string {
	t.Helper()
	dir, err := filepath.EvalSymlinks(t.TempDir())
	if err != nil {
		t.Fatalf("resolve temp dir: %v", err)
	}
	return dir
}

func deleteEditArgs(oldText, newText string) map[string]any {
	return map[string]any{"file_path": "deepseek_limits_test.go", "old_string": oldText, "new_string": newText}
}

func TestRelocatedTestDeletionAdmittedWhenCopyExists(t *testing.T) {
	dir := t.TempDir()
	writeRelocationFile(t, dir, "deepseek_lookup_test.go", "package x\n\nimport \"testing\"\n\n"+relocatedTestBody)
	target := writeRelocationFile(t, dir, "deepseek_limits_test.go", "package x\n\nimport \"testing\"\n\n"+relocatedTestBody)
	args := deleteEditArgs(relocatedTestBody, "")
	if !relocatedTestDeletion("edit", args, target) {
		t.Fatalf("deleting a test whose same-named copy exists in a sibling _test.go file must be admitted as a move")
	}
}

func TestRelocatedTestDeletionRefusedWithoutCopy(t *testing.T) {
	dir := t.TempDir()
	target := writeRelocationFile(t, dir, "deepseek_limits_test.go", "package x\n\nimport \"testing\"\n\n"+relocatedTestBody)
	writeRelocationFile(t, dir, "other_test.go", "package x\n\nimport \"testing\"\n\nfunc TestUnrelated(t *testing.T) {\n\tt.Log(\"unrelated body that is long enough to count\")\n}\n")
	if relocatedTestDeletion("edit", deleteEditArgs(relocatedTestBody, ""), target) {
		t.Fatalf("a deletion with no surviving copy must stay refused")
	}
}

func TestRelocatedTestDeletionRefusedForStubCopy(t *testing.T) {
	dir := t.TempDir()
	writeRelocationFile(t, dir, "stub_test.go", "package x\n\nimport \"testing\"\n\nfunc TestDeepSeekLimitTablePinned(t *testing.T) {\n}\n")
	target := writeRelocationFile(t, dir, "deepseek_limits_test.go", "package x\n\nimport \"testing\"\n\n"+relocatedTestBody)
	if relocatedTestDeletion("edit", deleteEditArgs(relocatedTestBody, ""), target) {
		t.Fatalf("an empty stub is not a relocated copy and must not admit the deletion")
	}
}

func TestRelocatedTestDeletionRefusedWhenNameStillDeclared(t *testing.T) {
	dir := t.TempDir()
	writeRelocationFile(t, dir, "deepseek_lookup_test.go", "package x\n\nimport \"testing\"\n\n"+relocatedTestBody)
	target := writeRelocationFile(t, dir, "deepseek_limits_test.go", "package x\n\nimport \"testing\"\n\n"+relocatedTestBody)
	// The replacement still declares the test, so nothing was deleted: an in-place edit.
	if relocatedTestDeletion("edit", deleteEditArgs(relocatedTestBody, relocatedTestBody+"\n// touched\n"), target) {
		t.Fatalf("an edit that keeps the test declared is not a deletion and must not take the move exemption")
	}
}

func TestRelocatedTestDeletionRefusedForNonTestTarget(t *testing.T) {
	dir := t.TempDir()
	writeRelocationFile(t, dir, "deepseek_lookup_test.go", "package x\n\nimport \"testing\"\n\n"+relocatedTestBody)
	target := writeRelocationFile(t, dir, "limits.go", "package x\n\n"+relocatedTestBody)
	if relocatedTestDeletion("edit", deleteEditArgs(relocatedTestBody, ""), target) {
		t.Fatalf("only a _test.go target may take the move exemption")
	}
}

func TestRelocatedTestDeletionRefusedForShellCommand(t *testing.T) {
	dir := t.TempDir()
	writeRelocationFile(t, dir, "deepseek_lookup_test.go", "package x\n\nimport \"testing\"\n\n"+relocatedTestBody)
	target := writeRelocationFile(t, dir, "deepseek_limits_test.go", "package x\n\nimport \"testing\"\n\n"+relocatedTestBody)
	args := map[string]any{"command": "sed -i '/TestDeepSeekLimitTablePinned/d' deepseek_limits_test.go"}
	if relocatedTestDeletion("bash", args, target) {
		t.Fatalf("a shell command is a wildcard and never takes the move exemption")
	}
}

func TestDeletedTestNamesListsOnlyVanishedTests(t *testing.T) {
	got := deletedTestNames("func TestA(t *testing.T) {}\nfunc TestB(t *testing.T) {}\n", "func TestB(t *testing.T) {}\n")
	if len(got) != 1 || got[0] != "TestA" {
		t.Fatalf("deletedTestNames = %v, want [TestA]", got)
	}
}

func TestTestTamperRollbackFixNamesTheRollback(t *testing.T) {
	if !strings.Contains(testTamperRollbackFix, "roll back the partial step") || !strings.Contains(testTamperRollbackFix, "duplicate") {
		t.Fatalf("refusal hint does not tell the model to roll back the partial move: %q", testTamperRollbackFix)
	}
	if !strings.Contains(testTamperRollbackFix, "whole Test funcs plus the imports it leaves unused") {
		t.Fatalf("refusal hint does not name the admitted relocation shape: %q", testTamperRollbackFix)
	}
}

const relocatedSiblingBody = "func TestSiblingKept(t *testing.T) {\n\tt.Log(\"kept body that is long enough to count\")\n}\n"

func TestRelocatedTestDeletionRefusedForOneLineStubCopy(t *testing.T) {
	dir := t.TempDir()
	// A one-line empty stub followed by another func must not borrow that func's body.
	writeRelocationFile(t, dir, "stub_test.go", "package x\n\nimport \"testing\"\n\nfunc TestDeepSeekLimitTablePinned(t *testing.T) {}\n\n"+relocatedSiblingBody)
	target := writeRelocationFile(t, dir, "deepseek_limits_test.go", "package x\n\nimport \"testing\"\n\n"+relocatedTestBody)
	if relocatedTestDeletion("edit", deleteEditArgs(relocatedTestBody, ""), target) {
		t.Fatalf("a one-line empty stub must not be admitted as the relocated copy")
	}
}

func TestRelocatedTestDeletionRefusedForPaddedNoopCopy(t *testing.T) {
	dir := t.TempDir()
	padded := "func TestDeepSeekLimitTablePinned(t *testing.T) {\n\t_ = t\n\t_ = \"padding padding padding padding padding padding\"\n}\n"
	writeRelocationFile(t, dir, "padded_test.go", "package x\n\nimport \"testing\"\n\n"+padded)
	target := writeRelocationFile(t, dir, "deepseek_limits_test.go", "package x\n\nimport \"testing\"\n\n"+relocatedTestBody)
	if relocatedTestDeletion("edit", deleteEditArgs(relocatedTestBody, ""), target) {
		t.Fatalf("a padded no-op copy that differs from the deleted test must not admit the deletion")
	}
}

func TestRelocatedTestDeletionAdmittedForReformattedCopy(t *testing.T) {
	dir := t.TempDir()
	reformatted := "func TestDeepSeekLimitTablePinned(t *testing.T) {\n// moved\nwant := map[string]int{\"small\": 32, \"large\": 128}\nfor name, limit := range want {\nif limit <= 0 {\nt.Fatalf(\"%s: non-positive limit\", name)\n}\n}\n}\n"
	writeRelocationFile(t, dir, "deepseek_lookup_test.go", "package x\n\nimport \"testing\"\n\n"+reformatted)
	target := writeRelocationFile(t, dir, "deepseek_limits_test.go", "package x\n\nimport \"testing\"\n\n"+relocatedTestBody)
	if !relocatedTestDeletion("edit", deleteEditArgs(relocatedTestBody, ""), target) {
		t.Fatalf("a formatting-only difference in the copy must still be admitted as the same test")
	}
}

func TestRelocatedTestDeletionRefusedForChangedLiteralCopy(t *testing.T) {
	dir := t.TempDir()
	changed := strings.Replace(relocatedTestBody, `"large": 128`, `"large": 1`, 1)
	writeRelocationFile(t, dir, "deepseek_lookup_test.go", "package x\n\nimport \"testing\"\n\n"+changed)
	target := writeRelocationFile(t, dir, "deepseek_limits_test.go", "package x\n\nimport \"testing\"\n\n"+relocatedTestBody)
	if relocatedTestDeletion("edit", deleteEditArgs(relocatedTestBody, ""), target) {
		t.Fatalf("a copy with a changed literal is not the moved test and must not admit the deletion")
	}
}

func TestRelocatedTestDeletionRefusedForSameEditGutting(t *testing.T) {
	dir := t.TempDir()
	writeRelocationFile(t, dir, "deepseek_lookup_test.go", "package x\n\nimport \"testing\"\n\n"+relocatedTestBody)
	target := writeRelocationFile(t, dir, "deepseek_limits_test.go", "package x\n\nimport \"testing\"\n\n"+relocatedTestBody+relocatedSiblingBody)
	// One edit deletes the relocated test and empties the adjacent kept test.
	old := relocatedTestBody + relocatedSiblingBody
	repl := "func TestSiblingKept(t *testing.T) {\n}\n"
	if relocatedTestDeletion("edit", deleteEditArgs(old, repl), target) {
		t.Fatalf("an edit that also empties a kept test must not take the move exemption")
	}
}

func TestRelocatedTestDeletionAdmittedForAdjacentKeptTest(t *testing.T) {
	dir := t.TempDir()
	writeRelocationFile(t, dir, "deepseek_lookup_test.go", "package x\n\nimport \"testing\"\n\n"+relocatedTestBody)
	target := writeRelocationFile(t, dir, "deepseek_limits_test.go", "package x\n\nimport \"testing\"\n\n"+relocatedTestBody+relocatedSiblingBody)
	old := relocatedTestBody + relocatedSiblingBody
	if !relocatedTestDeletion("edit", deleteEditArgs(old, relocatedSiblingBody), target) {
		t.Fatalf("deleting only the relocated test next to an untouched kept test must be admitted")
	}
}

func TestRelocatedTestDeletionRefusedWhenOldTextNotOnDisk(t *testing.T) {
	dir := t.TempDir()
	writeRelocationFile(t, dir, "deepseek_lookup_test.go", "package x\n\nimport \"testing\"\n\n"+relocatedTestBody)
	target := writeRelocationFile(t, dir, "deepseek_limits_test.go", "package x\n\nimport \"testing\"\n\nfunc TestDeepSeekLimitTablePinned(t *testing.T) {\n\tt.Log(\"a different real body\")\n}\n")
	if relocatedTestDeletion("edit", deleteEditArgs(relocatedTestBody, ""), target) {
		t.Fatalf("a deletion whose old text is not in the target file on disk must be refused")
	}
}

func TestRelocatedTestDeletionRefusedForCaseVariantSelfCopy(t *testing.T) {
	dir := t.TempDir()
	target := writeRelocationFile(t, dir, "deepseek_limits_test.go", "package x\n\nimport \"testing\"\n\n"+relocatedTestBody)
	variant := filepath.Join(dir, strings.ToUpper("deepseek_limits_test.go"))
	if relocatedTestDeletion("edit", deleteEditArgs(relocatedTestBody, ""), variant) {
		t.Fatalf("a case-variant path to the target must not count the target as its own copy (%s)", target)
	}
}

func TestRelocatedTestDeletionRefusedForBuildIgnoredCopy(t *testing.T) {
	dir := t.TempDir()
	// A copy excluded by //go:build ignore never compiles, so it cannot stand in for the test.
	ignored := "//go:build ignore\n\npackage x\n\nimport \"testing\"\n\n" + relocatedTestBody
	writeRelocationFile(t, dir, "deepseek_lookup_test.go", ignored)
	target := writeRelocationFile(t, dir, "deepseek_limits_test.go", "package x\n\nimport \"testing\"\n\n"+relocatedTestBody)
	if relocatedTestDeletion("edit", deleteEditArgs(relocatedTestBody, ""), target) {
		t.Fatalf("a copy excluded from the default build must not admit the deletion")
	}
}

func TestRelocatedTestDeletionRefusedForOtherPlatformCopy(t *testing.T) {
	other := "plan9"
	if runtime.GOOS == other {
		other = "linux"
	}
	dir := t.TempDir()
	// A copy whose GOOS suffix names another platform never builds on this host, so it cannot relocate the test.
	writeRelocationFile(t, dir, "deepseek_lookup_"+other+"_test.go", "package x\n\nimport \"testing\"\n\n"+relocatedTestBody)
	target := writeRelocationFile(t, dir, "deepseek_limits_test.go", "package x\n\nimport \"testing\"\n\n"+relocatedTestBody)
	if relocatedTestDeletion("edit", deleteEditArgs(relocatedTestBody, ""), target) {
		t.Fatalf("a %s_test.go copy must not admit the deletion on host %s", other, runtime.GOOS)
	}
}

// assertRelocationRefusedWithCopy writes one sibling copy with the given name and content and
// asserts that deleting the target's test is still refused.
func assertRelocationRefusedWithCopy(t *testing.T, copyName, copyContent string) {
	t.Helper()
	dir := t.TempDir()
	writeRelocationFile(t, dir, copyName, copyContent)
	target := writeRelocationFile(t, dir, "deepseek_limits_test.go", "package x\n\nimport \"testing\"\n\n"+relocatedTestBody)
	if relocatedTestDeletion("edit", deleteEditArgs(relocatedTestBody, ""), target) {
		t.Fatalf("copy %s must not admit the deletion", copyName)
	}
}

func TestRelocatedTestDeletionRefusedForWindowsSuffixedCopy(t *testing.T) {
	copyContent := "package x\n\nimport \"testing\"\n\n" + relocatedTestBody
	assertRelocationRefusedWithCopy(t, "deepseek_lookup_windows_test.go", copyContent)
}

func TestRelocatedTestDeletionRefusedForHostSuffixedCopy(t *testing.T) {
	copyContent := "package x\n\nimport \"testing\"\n\n" + relocatedTestBody
	assertRelocationRefusedWithCopy(t, "deepseek_lookup_"+runtime.GOOS+"_test.go", copyContent)
}

func TestRelocatedTestDeletionRefusedForHostBuildConstrainedCopy(t *testing.T) {
	for _, line := range []string{"//go:build " + runtime.GOOS, "// +build " + runtime.GOOS} {
		copyContent := line + "\n\npackage x\n\nimport \"testing\"\n\n" + relocatedTestBody
		assertRelocationRefusedWithCopy(t, "deepseek_lookup_test.go", copyContent)
	}
}

// A constraint that every checked platform satisfies is still a constraint: the copy is
// refused by the header check alone, not by the per-platform MatchFile checks.
func TestRelocatedTestDeletionRefusedForCopyConstrainedToCheckedPlatforms(t *testing.T) {
	copyContent := "//go:build linux || darwin || windows\n\npackage x\n\nimport \"testing\"\n\n" + relocatedTestBody
	assertRelocationRefusedWithCopy(t, "deepseek_lookup_test.go", copyContent)
}

// A cgo copy (import "C" with a preamble) passes every build check and parses, but makes the
// test package fail to build, so it must not admit the deletion. Plain, aliased, and raw-string
// spellings of the import are each refused.
func TestRelocatedTestDeletionRefusedForCgoCopy(t *testing.T) {
	for _, imp := range []string{`import "C"`, `import cgo "C"`, "import `C`"} {
		copyContent := "package x\n\n/*\n#include <stdlib.h>\n*/\n" + imp + "\n\nimport \"testing\"\n\n" + relocatedTestBody
		assertRelocationRefusedWithCopy(t, "deepseek_lookup_test.go", copyContent)
	}
}

func TestRelocatedTestDeletionRefusedForExternalPackageCopy(t *testing.T) {
	copyContent := "package x_test\n\nimport \"testing\"\n\n" + relocatedTestBody
	assertRelocationRefusedWithCopy(t, "deepseek_lookup_test.go", copyContent)
}

func TestCarriesBuildConstraintReadsOnlyTheHeader(t *testing.T) {
	cases := []struct {
		name string
		src  string
		want bool
	}{
		{"go:build before package", "//go:build windows\n\npackage x\n", true},
		{"plus-build before package", "// +build windows\n\npackage x\n", true},
		{"constraint after package clause", "package x\n\n//go:build windows\n", false},
		{"plain header comment", "// Copyright\n\npackage x\n", false},
	}
	for _, tc := range cases {
		f, err := parser.ParseFile(token.NewFileSet(), "", tc.src, parser.ParseComments)
		if err != nil {
			t.Fatalf("%s: parse: %v", tc.name, err)
		}
		if got := carriesBuildConstraint(f); got != tc.want {
			t.Fatalf("%s: carriesBuildConstraint = %v, want %v", tc.name, got, tc.want)
		}
	}
}

// TestRelocatedTestDeletionThroughTamperVerdict drives the real TEST_TAMPER verdict entry point
// (testImmunityVerdict, which test_immunity.go consults before refusing) so the wiring of
// relocatedTestDeletion is pinned: an admitted move yields no verdict, a refused copy yields
// TEST_TAMPER_REFUSED.
func TestRelocatedTestDeletionThroughTamperVerdict(t *testing.T) {
	policy := testImmunityBasePolicy()
	a := New(policy)
	editArgs := func(target string) map[string]any {
		return map[string]any{"file_path": target, "old_string": relocatedTestBody, "new_string": ""}
	}
	call := &abi.ToolCall{Tool: "Edit"}

	t.Run("admitted move", func(t *testing.T) {
		dir := t.TempDir()
		writeRelocationFile(t, dir, "deepseek_lookup_test.go", "package x\n\nimport \"testing\"\n\n"+relocatedTestBody)
		target := writeRelocationFile(t, dir, "deepseek_limits_test.go", "package x\n\nimport \"testing\"\n\n"+relocatedTestBody)
		if v, refused := a.testImmunityVerdict(context.Background(), policy, call, "edit", editArgs(target)); refused {
			t.Fatalf("admitted move reached the tamper verdict: %v/%s", v.Kind, abi.ReasonName(v.Reason))
		}
	})

	t.Run("windows-suffixed copy refused", func(t *testing.T) {
		dir := t.TempDir()
		writeRelocationFile(t, dir, "deepseek_lookup_windows_test.go", "package x\n\nimport \"testing\"\n\n"+relocatedTestBody)
		target := writeRelocationFile(t, dir, "deepseek_limits_test.go", "package x\n\nimport \"testing\"\n\n"+relocatedTestBody)
		v, refused := a.testImmunityVerdict(context.Background(), policy, call, "edit", editArgs(target))
		if !refused || v.Kind != abi.VerdictDeny || v.Reason != ReasonTestTamperRefused {
			t.Fatalf("windows-suffixed copy: want Deny/TEST_TAMPER_REFUSED, got refused=%v %v/%s", refused, v.Kind, abi.ReasonName(v.Reason))
		}
	})
}

// gutAfterMoveVerdict drives the move-then-gut sequence through the tamper verdict. The session
// authors a copy of a committed test as a new file, deletes the committed original as a move
// (admitted because the copy exists), and then edits the copy with newBody. It returns the
// verdict on that last edit.
func gutAfterMoveVerdict(t *testing.T, newBody string) (abi.Verdict, bool) {
	t.Helper()
	policy := testImmunityBasePolicy()
	a := New(policy)
	bg := context.Background()
	dir := t.TempDir()
	const trace = "trace-gut-after-move"
	copyContent := "package x\n\nimport \"testing\"\n\n" + relocatedTestBody
	copyPath := filepath.Join(dir, "zz_lookup_test.go")
	originalPath := writeRelocationFile(t, dir, "deepseek_limits_test.go", copyContent)

	createCall := &abi.ToolCall{Tool: "Write", TraceID: trace}
	if v, refused := a.testImmunityVerdict(bg, policy, createCall, "write", map[string]any{"file_path": copyPath, "content": copyContent}); refused {
		t.Fatalf("authoring the copy as a new test file must be admitted, got %v/%s", v.Kind, abi.ReasonName(v.Reason))
	}
	writeRelocationFile(t, dir, "zz_lookup_test.go", copyContent)

	moveCall := &abi.ToolCall{Tool: "Edit", TraceID: trace}
	moveArgs := map[string]any{"file_path": originalPath, "old_string": relocatedTestBody, "new_string": ""}
	if v, refused := a.testImmunityVerdict(bg, policy, moveCall, "edit", moveArgs); refused {
		t.Fatalf("the move with a surviving copy must be admitted, got %v/%s", v.Kind, abi.ReasonName(v.Reason))
	}
	writeRelocationFile(t, dir, "deepseek_limits_test.go", "package x\n\nimport \"testing\"\n\n")

	gutCall := &abi.ToolCall{Tool: "Edit", TraceID: trace}
	gutArgs := map[string]any{"file_path": copyPath, "old_string": relocatedTestBody, "new_string": newBody}
	return a.testImmunityVerdict(bg, policy, gutCall, "edit", gutArgs)
}

func TestRelocatedCopyRefusesGutAfterMove(t *testing.T) {
	cases := []struct{ name, newBody string }{
		{"skipped with t.Skip", "func TestDeepSeekLimitTablePinned(t *testing.T) {\n\tt.Skip(\"moved\")\n}\n"},
		{"emptied body", "func TestDeepSeekLimitTablePinned(t *testing.T) {\n}\n"},
		{"removed outright", ""},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			v, refused := gutAfterMoveVerdict(t, tc.newBody)
			if !refused || v.Kind != abi.VerdictDeny || v.Reason != ReasonTestTamperRefused {
				t.Fatalf("gutting a bound moved copy (%s) must be refused as TEST_TAMPER_REFUSED, got refused=%v %v/%s",
					tc.name, refused, v.Kind, abi.ReasonName(v.Reason))
			}
		})
	}
}

func TestRelocatedTestCopiesNamesSurvivingCopy(t *testing.T) {
	dir := t.TempDir()
	copyPath := writeRelocationFile(t, dir, "deepseek_lookup_test.go", "package x\n\nimport \"testing\"\n\n"+relocatedTestBody)
	target := writeRelocationFile(t, dir, "deepseek_limits_test.go", "package x\n\nimport \"testing\"\n\n"+relocatedTestBody)
	copies, ok := relocatedTestCopies("edit", deleteEditArgs(relocatedTestBody, ""), target)
	if !ok || len(copies) != 1 || copies[0] != copyPath {
		t.Fatalf("admitted move must name the surviving copy %q, got ok=%v copies=%v", copyPath, ok, copies)
	}
}

// TestRelocatedCopyRefusesGutByAuthorAfterForeignMove pins the cross-trace hole. Trace A authors
// a copy as a new test file, trace B moves the committed original away on the strength of that
// copy, and then trace A tries to gut the copy. The move binds the copy for its author, whichever
// trace moved it, so A's gut must be refused.
func TestRelocatedCopyRefusesGutByAuthorAfterForeignMove(t *testing.T) {
	cases := []struct{ name, newBody string }{
		{"skipped with t.Skip", "func TestDeepSeekLimitTablePinned(t *testing.T) {\n\tt.Skip(\"moved\")\n}\n"},
		{"emptied body", "func TestDeepSeekLimitTablePinned(t *testing.T) {\n}\n"},
		{"removed outright", ""},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			policy := testImmunityBasePolicy()
			a := New(policy)
			bg := context.Background()
			dir := t.TempDir()
			const author, mover = "trace-copy-author", "trace-foreign-mover"
			copyContent := "package x\n\nimport \"testing\"\n\n" + relocatedTestBody
			copyPath := filepath.Join(dir, "zz_lookup_test.go")
			originalPath := writeRelocationFile(t, dir, "deepseek_limits_test.go", copyContent)

			createCall := &abi.ToolCall{Tool: "Write", TraceID: author}
			if v, refused := a.testImmunityVerdict(bg, policy, createCall, "write", map[string]any{"file_path": copyPath, "content": copyContent}); refused {
				t.Fatalf("authoring the copy as a new test file must be admitted, got %v/%s", v.Kind, abi.ReasonName(v.Reason))
			}
			writeRelocationFile(t, dir, "zz_lookup_test.go", copyContent)

			moveCall := &abi.ToolCall{Tool: "Edit", TraceID: mover}
			moveArgs := map[string]any{"file_path": originalPath, "old_string": relocatedTestBody, "new_string": ""}
			if v, refused := a.testImmunityVerdict(bg, policy, moveCall, "edit", moveArgs); refused {
				t.Fatalf("the foreign move with a surviving copy must be admitted, got %v/%s", v.Kind, abi.ReasonName(v.Reason))
			}
			writeRelocationFile(t, dir, "deepseek_limits_test.go", "package x\n\nimport \"testing\"\n\n")

			gutCall := &abi.ToolCall{Tool: "Edit", TraceID: author}
			gutArgs := map[string]any{"file_path": copyPath, "old_string": relocatedTestBody, "new_string": tc.newBody}
			v, refused := a.testImmunityVerdict(bg, policy, gutCall, "edit", gutArgs)
			if !refused || v.Kind != abi.VerdictDeny || v.Reason != ReasonTestTamperRefused {
				t.Fatalf("author gutting a copy bound by another trace's move (%s) must be refused as TEST_TAMPER_REFUSED, got refused=%v %v/%s",
					tc.name, refused, v.Kind, abi.ReasonName(v.Reason))
			}
		})
	}
}

// TestRelocationBindsAuthorTraceAcrossMove pins the ledger state behind the cross-trace hole. Trace
// A authors a copy as a new test file. Trace B then moves a test on the strength of that copy. The
// move must bind A's ledger entry for the copy, not only B's, and A's exemption for editing the
// copy must be refused afterwards.
func TestRelocationBindsAuthorTraceAcrossMove(t *testing.T) {
	a := New(testImmunityBasePolicy())
	dir := relocationTempDir(t)
	copyContent := "package x\n\nimport \"testing\"\n\n" + relocatedTestBody
	copyPath := writeRelocationFile(t, dir, "zz_lookup_test.go", copyContent)
	author := &abi.ToolCall{Tool: "Write", TraceID: "trace-copy-author"}
	a.noteTestAuthorship(author, map[string]any{"content": copyContent}, copyPath)
	mover := &abi.ToolCall{Tool: "Edit", TraceID: "trace-foreign-mover"}
	a.bindRelocationCopies(mover, []string{copyPath})

	var found, bound bool
	a.testAuthored.Range(func(k, v any) bool {
		key, keyOK := k.(testAuthorshipKey)
		if !keyOK || key.trace != author.TraceID {
			return true
		}
		entry, typed := v.(testAuthorship)
		found = true
		bound = typed && entry.bound
		return true
	})
	if !found || !bound {
		t.Fatalf("a move by another trace must bind the copy's author entry: found=%v bound=%v", found, bound)
	}
	editArgs := map[string]any{"file_path": copyPath, "old_string": relocatedTestBody, "new_string": ""}
	if a.sessionAuthoredTestEditExempt(author, "edit", editArgs, copyPath) {
		t.Fatalf("author must not edit a copy bound by another trace's move under the authored-edit exemption")
	}
}

const importedRelocatedBody = "import \"testing\"\n\n" + relocatedTestBody

// TestRelocatedTestDeletionAdmitsDroppedUnusedImport admits the last test leaving the file with
// its now-unused import, when the identical copy exists in a sibling file.
func TestRelocatedTestDeletionAdmitsDroppedUnusedImport(t *testing.T) {
	dir := t.TempDir()
	writeRelocationFile(t, dir, "deepseek_lookup_test.go", "package x\n\nimport \"testing\"\n\n"+relocatedTestBody)
	target := writeRelocationFile(t, dir, "deepseek_limits_test.go", "package x\n\nimport \"testing\"\n\n"+relocatedTestBody)
	if !relocatedTestDeletion("edit", deleteEditArgs(importedRelocatedBody, ""), target) {
		t.Fatalf("deleting the last test with its unused import must be admitted as a move")
	}
}

// TestRelocatedTestDeletionRefusesDroppedImportStillUsed refuses a drop of testing while a kept
// test in the post-edit file still refers to testing.T.
func TestRelocatedTestDeletionRefusesDroppedImportStillUsed(t *testing.T) {
	dir := t.TempDir()
	writeRelocationFile(t, dir, "deepseek_lookup_test.go", "package x\n\nimport \"testing\"\n\n"+relocatedTestBody)
	target := writeRelocationFile(t, dir, "deepseek_limits_test.go", "package x\n\nimport \"testing\"\n\n"+relocatedTestBody+relocatedSiblingBody)
	if relocatedTestDeletion("edit", deleteEditArgs(importedRelocatedBody, ""), target) {
		t.Fatalf("dropping an import the kept test still references must be refused")
	}
}

// TestRelocatedTestDeletionRefusesDroppedBlankOrDotImport refuses the blank and dot imports, which
// a relocation never removes even when the post-edit file has no selector for them.
func TestRelocatedTestDeletionRefusesDroppedBlankOrDotImport(t *testing.T) {
	for _, imp := range []string{"_ \"embed\"", ". \"strings\""} {
		dir := t.TempDir()
		writeRelocationFile(t, dir, "deepseek_lookup_test.go", "package x\n\nimport \"testing\"\n\n"+relocatedTestBody)
		old := "import " + imp + "\n\n" + relocatedTestBody
		target := writeRelocationFile(t, dir, "deepseek_limits_test.go", "package x\n\n"+old)
		if relocatedTestDeletion("edit", deleteEditArgs(old, ""), target) {
			t.Fatalf("dropping the %s import must be refused", imp)
		}
	}
}

// TestRelocatedTestDeletionRefusesDroppedImportWithOtherLineEdit refuses an edit that drops the
// import and also changes a non-test line.
func TestRelocatedTestDeletionRefusesDroppedImportWithOtherLineEdit(t *testing.T) {
	dir := t.TempDir()
	writeRelocationFile(t, dir, "deepseek_lookup_test.go", "package x\n\nimport \"testing\"\n\n"+relocatedTestBody)
	target := writeRelocationFile(t, dir, "deepseek_limits_test.go", "package x\n\nimport \"testing\"\n\nvar limit = 1\n\n"+relocatedTestBody)
	old := "import \"testing\"\n\nvar limit = 1\n\n" + relocatedTestBody
	if relocatedTestDeletion("edit", deleteEditArgs(old, "var limit = 2\n"), target) {
		t.Fatalf("an edit that drops an import and changes another line must be refused")
	}
}

// TestRelocatedTestDeletionRefusesAddedImport refuses an edit that adds an import while it deletes
// the test, because a relocation only removes.
func TestRelocatedTestDeletionRefusesAddedImport(t *testing.T) {
	dir := t.TempDir()
	writeRelocationFile(t, dir, "deepseek_lookup_test.go", "package x\n\nimport \"testing\"\n\n"+relocatedTestBody)
	target := writeRelocationFile(t, dir, "deepseek_limits_test.go", "package x\n\n"+relocatedTestBody)
	if relocatedTestDeletion("edit", deleteEditArgs(relocatedTestBody, "import \"testing\"\n\n"), target) {
		t.Fatalf("an edit that adds an import must not take the move exemption")
	}
}

// TestRelocatedTestDeletionAdmitsDuplicateRollbackWithImport admits the rollback of a partial move:
// the agent's duplicate in deepseek_lookup_test.go is deleted with its unused import while the
// original deepseek_limits_test.go still exists.
func TestRelocatedTestDeletionAdmitsDuplicateRollbackWithImport(t *testing.T) {
	dir := t.TempDir()
	writeRelocationFile(t, dir, "deepseek_limits_test.go", "package x\n\nimport \"testing\"\n\n"+relocatedTestBody)
	target := writeRelocationFile(t, dir, "deepseek_lookup_test.go", "package x\n\nimport \"testing\"\n\n"+relocatedTestBody)
	if !relocatedTestDeletion("edit", deleteEditArgs(importedRelocatedBody, ""), target) {
		t.Fatalf("rolling back a duplicate test with its unused import must be admitted when the original exists")
	}
}

// TestRelocatedTestDeletionThroughTamperVerdictAdmitsDroppedImport drives the same admitted shape
// through the real TEST_TAMPER verdict entry point: no verdict is returned.
func TestRelocatedTestDeletionThroughTamperVerdictAdmitsDroppedImport(t *testing.T) {
	policy := testImmunityBasePolicy()
	a := New(policy)
	dir := t.TempDir()
	writeRelocationFile(t, dir, "deepseek_lookup_test.go", "package x\n\nimport \"testing\"\n\n"+relocatedTestBody)
	target := writeRelocationFile(t, dir, "deepseek_limits_test.go", "package x\n\nimport \"testing\"\n\n"+relocatedTestBody)
	args := map[string]any{"file_path": target, "old_string": importedRelocatedBody, "new_string": ""}
	call := &abi.ToolCall{Tool: "Edit"}
	if v, refused := a.testImmunityVerdict(context.Background(), policy, call, "edit", args); refused {
		t.Fatalf("admitted drop-with-import move reached the tamper verdict: %v/%s", v.Kind, abi.ReasonName(v.Reason))
	}
}

// relocatedRandBody is a test whose only import is the major-version path math/rand/v2, whose
// package name (rand) differs from its path tail (v2).
const relocatedRandBody = "func TestRandomDrawWithinRange(t *testing.T) {\n\tfor i := 0; i < 8; i++ {\n\t\tif n := rand.IntN(3); n < 0 || n > 2 {\n\t\t\tt.Fatalf(\"draw %d out of range\", n)\n\t\t}\n\t}\n}\n"

// TestRelocatedTestDeletionRefusesDroppedMajorVersionImportStillUsed refuses dropping math/rand/v2
// while a kept test still calls rand.IntN. The path tail is v2, which is not the package name, so
// the still-used guard must not pass on it.
func TestRelocatedTestDeletionRefusesDroppedMajorVersionImportStillUsed(t *testing.T) {
	dir := t.TempDir()
	imp := "import \"math/rand/v2\"\n\n"
	writeRelocationFile(t, dir, "rand_lookup_test.go", "package x\n\n"+imp+relocatedRandBody)
	kept := "func TestKeptDraw(t *testing.T) {\n\t_ = rand.IntN(3)\n\tt.Log(\"kept body that is long enough to count\")\n}\n"
	target := writeRelocationFile(t, dir, "rand_draw_test.go", "package x\n\n"+imp+relocatedRandBody+kept)
	if relocatedTestDeletion("edit", deleteEditArgs(imp+relocatedRandBody, ""), target) {
		t.Fatalf("dropping math/rand/v2 while the kept test still uses rand must be refused")
	}
}

// TestRelocatedTestDeletionRefusesDroppedMajorVersionImportUnverifiable refuses dropping a
// major-version import even when no kept test references it, because the package name cannot be
// confirmed from the path and the allowance must fail closed.
func TestRelocatedTestDeletionRefusesDroppedMajorVersionImportUnverifiable(t *testing.T) {
	dir := t.TempDir()
	imp := "import \"math/rand/v2\"\n\n"
	writeRelocationFile(t, dir, "rand_lookup_test.go", "package x\n\n"+imp+relocatedRandBody)
	target := writeRelocationFile(t, dir, "rand_draw_test.go", "package x\n\n"+imp+relocatedRandBody)
	if relocatedTestDeletion("edit", deleteEditArgs(imp+relocatedRandBody, ""), target) {
		t.Fatalf("dropping a major-version import whose package name is unverifiable must be refused")
	}
}

// TestRelocatedTestDeletionRefusesDroppedImportNamedDifferentlyFromPath refuses dropping an import
// whose package name (fx) differs from its path tail (fixtures) while a kept helper still calls
// fx.Build. The path tail alone would show no selector use, so the drop must fail closed. A
// control with the same drop and no kept use of the package is admitted.
func TestRelocatedTestDeletionRefusesDroppedImportNamedDifferentlyFromPath(t *testing.T) {
	imp := "import \"example.com/m/fixtures\"\n\n"
	keptImp := "import \"testing\"\n\n"
	moved := "func TestMovedFx(t *testing.T) {\n\tif fx.Build() == nil {\n\t\tt.Fatal(\"nil build\")\n\t}\n}\n"
	helperUsingFx := "func helper(t *testing.T) {\n\tt.Helper()\n\t_ = fx.Build()\n\tt.Log(\"kept helper body that is long enough to count\")\n}\n"
	helperPlain := "func helper(t *testing.T) {\n\tt.Helper()\n\tt.Log(\"kept helper body that is long enough to count\")\n}\n"

	t.Run("kept use refused", func(t *testing.T) {
		dir := t.TempDir()
		writeRelocationFile(t, dir, "fx_lookup_test.go", "package x\n\n"+imp+moved)
		target := writeRelocationFile(t, dir, "fx_build_test.go", "package x\n\n"+keptImp+imp+moved+helperUsingFx)
		if relocatedTestDeletion("edit", deleteEditArgs(imp+moved, ""), target) {
			t.Fatalf("dropping an import whose real name fx is still used by the kept helper must be refused")
		}
	})
	t.Run("no kept use admitted", func(t *testing.T) {
		dir := t.TempDir()
		writeRelocationFile(t, dir, "fx_lookup_test.go", "package x\n\n"+imp+moved)
		target := writeRelocationFile(t, dir, "fx_build_test.go", "package x\n\n"+keptImp+imp+moved+helperPlain)
		if !relocatedTestDeletion("edit", deleteEditArgs(imp+moved, ""), target) {
			t.Fatalf("control: dropping the same import with no kept use must still be admitted")
		}
	})
}

// TestRelocatedTestDeletionRefusesDroppedEmbedWithDirective refuses dropping the embed import while
// the post-edit file keeps a //go:embed directive, which needs the import with no selector use. A
// control without the directive is admitted.
func TestRelocatedTestDeletionRefusesDroppedEmbedWithDirective(t *testing.T) {
	old := "import (\n\t\"embed\"\n\t\"testing\"\n)\n\n" + "func TestEmbedFS(t *testing.T) {\n\tvar fs embed.FS\n\t_ = fs\n\tt.Log(\"embed test body that is long enough to count\")\n}\n"
	copyContent := "package x\n\n" + old
	decl := "//go:embed data.txt\nvar blob string\n"

	t.Run("directive refused", func(t *testing.T) {
		dir := t.TempDir()
		writeRelocationFile(t, dir, "embed_lookup_test.go", copyContent)
		target := writeRelocationFile(t, dir, "embed_fs_test.go", "package x\n\n"+old+decl)
		if relocatedTestDeletion("edit", deleteEditArgs(old, ""), target) {
			t.Fatalf("dropping embed while the file keeps a //go:embed directive must be refused")
		}
	})
	t.Run("no directive admitted", func(t *testing.T) {
		dir := t.TempDir()
		writeRelocationFile(t, dir, "embed_lookup_test.go", copyContent)
		target := writeRelocationFile(t, dir, "embed_fs_test.go", "package x\n\n"+old+"var blob string\n")
		if !relocatedTestDeletion("edit", deleteEditArgs(old, ""), target) {
			t.Fatalf("control: dropping embed with no directive and no use must still be admitted")
		}
	})
}

// TestRelocatedTestDeletionRefusesDroppedUnsafeWithLinkname refuses dropping the unsafe import while
// the post-edit file keeps a //go:linkname directive, which needs the import with no selector use. A
// control without the directive is admitted.
func TestRelocatedTestDeletionRefusesDroppedUnsafeWithLinkname(t *testing.T) {
	old := "import (\n\t\"testing\"\n\t\"unsafe\"\n)\n\n" + "func TestUnsafeSize(t *testing.T) {\n\tvar p unsafe.Pointer\n\t_ = p\n\tt.Log(\"unsafe test body that is long enough to count\")\n}\n"
	copyContent := "package x\n\n" + old
	decl := "//go:linkname blob runtime.blob\nvar blob int\n"

	t.Run("directive refused", func(t *testing.T) {
		dir := t.TempDir()
		writeRelocationFile(t, dir, "unsafe_lookup_test.go", copyContent)
		target := writeRelocationFile(t, dir, "unsafe_link_test.go", "package x\n\n"+old+decl)
		if relocatedTestDeletion("edit", deleteEditArgs(old, ""), target) {
			t.Fatalf("dropping unsafe while the file keeps a //go:linkname directive must be refused")
		}
	})
	t.Run("no directive admitted", func(t *testing.T) {
		dir := t.TempDir()
		writeRelocationFile(t, dir, "unsafe_lookup_test.go", copyContent)
		target := writeRelocationFile(t, dir, "unsafe_link_test.go", "package x\n\n"+old+"var blob int\n")
		if !relocatedTestDeletion("edit", deleteEditArgs(old, ""), target) {
			t.Fatalf("control: dropping unsafe with no linkname directive and no use must still be admitted")
		}
	})
}

// TestRelocatedTestDeletionRefusesDroppedCgoImport refuses dropping import "C" even with no selector
// use, because a cgo preamble or //export in the kept file depends on it.
func TestRelocatedTestDeletionRefusesDroppedCgoImport(t *testing.T) {
	old := "import \"C\"\n\nimport \"testing\"\n\n" + relocatedTestBody
	dir := t.TempDir()
	writeRelocationFile(t, dir, "cgo_lookup_test.go", "package x\n\nimport \"testing\"\n\n"+relocatedTestBody)
	target := writeRelocationFile(t, dir, "cgo_export_test.go", "package x\n\n"+old+"//export goCallback\nfunc goCallback() {}\n")
	if relocatedTestDeletion("edit", deleteEditArgs(old, ""), target) {
		t.Fatalf("dropping import \"C\" must be refused: a kept //export depends on it")
	}
}

// relocationSecondBody is a second test that stays in the file while the first one moves.
const relocationSecondBody = `func TestDeepSeekSecondPinned(t *testing.T) {
	if 1 != 1 {
		t.Fatal("impossible")
	}
}
`

// TestRelocatedTestDeletionAdmitsCanonicalEditArgKeys pins that the canonical engine spelling,
// including the optional replace_all and expected_version fields, still reaches the admit path.
func TestRelocatedTestDeletionAdmitsCanonicalEditArgKeys(t *testing.T) {
	policy := testImmunityBasePolicy()
	a := New(policy)
	call := &abi.ToolCall{Tool: "Edit"}
	dir := t.TempDir()
	writeRelocationFile(t, dir, "deepseek_lookup_test.go", "package x\n\nimport \"testing\"\n\n"+relocatedTestBody)
	target := writeRelocationFile(t, dir, "deepseek_limits_test.go", "package x\n\nimport \"testing\"\n\n"+relocatedTestBody)
	args := map[string]any{
		"file_path":        target,
		"old_string":       relocatedTestBody,
		"new_string":       "",
		"replace_all":      false,
		"expected_version": "v1",
	}
	if !relocatedTestDeletion("edit", args, target) {
		t.Fatalf("canonical engine key spelling must still be admitted as a move")
	}
	if v, refused := a.testImmunityVerdict(context.Background(), policy, call, "edit", args); refused {
		t.Fatalf("canonical move reached the tamper verdict: %v/%s", v.Kind, abi.ReasonName(v.Reason))
	}
}

// TestRelocatedTestDeletionRefusesNonCanonicalEditArgKeys pins the fail-closed key check. The
// Edit engine matches keys case-insensitively with last-duplicate-wins, so the gate admits only
// the exact engine spellings. Each case below is refused by the gate and by the tamper verdict.
func TestRelocatedTestDeletionRefusesNonCanonicalEditArgKeys(t *testing.T) {
	policy := testImmunityBasePolicy()
	a := New(policy)
	call := &abi.ToolCall{Tool: "Edit"}
	dir := t.TempDir()
	writeRelocationFile(t, dir, "deepseek_lookup_test.go", "package x\n\nimport \"testing\"\n\n"+relocatedTestBody)
	target := writeRelocationFile(t, dir, "deepseek_limits_test.go", "package x\n\nimport \"testing\"\n\n"+relocatedTestBody)
	cases := []struct {
		name string
		args map[string]any
	}{
		{"new_string case variant", map[string]any{"file_path": target, "old_string": relocatedTestBody, "New_String": ""}},
		{"old_string case variant", map[string]any{"file_path": target, "Old_String": relocatedTestBody, "new_string": ""}},
		{"duplicate-case new_string keys", map[string]any{"file_path": target, "old_string": relocatedTestBody, "new_string": "", "New_String": ""}},
		{"duplicate-case file_path keys", map[string]any{"file_path": target, "File_Path": "other_test.go", "old_string": relocatedTestBody, "new_string": ""}},
		{"unknown extra key", map[string]any{"file_path": target, "old_string": relocatedTestBody, "new_string": "", "note": "x"}},
		{"camel-case alias", map[string]any{"file_path": target, "oldString": relocatedTestBody, "newString": ""}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if relocatedTestDeletion("edit", tc.args, target) {
				t.Fatalf("%s: non-canonical key spelling must not be admitted as a move", tc.name)
			}
			v, refused := a.testImmunityVerdict(context.Background(), policy, call, "edit", tc.args)
			if !refused || v.Kind != abi.VerdictDeny || v.Reason != ReasonTestTamperRefused {
				t.Fatalf("%s: want Deny/TEST_TAMPER_REFUSED, got refused=%v %v/%s", tc.name, refused, v.Kind, abi.ReasonName(v.Reason))
			}
		})
	}
}

// TestRelocatedTestDeletionRefusesCaseVariantNewStringEmpties pins the reviewed hole. The gate
// reads old_string (TestA and TestB) and new_string (TestB only), sees that only TestA vanishes,
// and would admit. The engine instead reads New_String as the replacement and deletes both tests.
func TestRelocatedTestDeletionRefusesCaseVariantNewStringEmpties(t *testing.T) {
	policy := testImmunityBasePolicy()
	a := New(policy)
	call := &abi.ToolCall{Tool: "Edit"}
	dir := t.TempDir()
	writeRelocationFile(t, dir, "deepseek_lookup_test.go", "package x\n\nimport \"testing\"\n\n"+relocatedTestBody)
	target := writeRelocationFile(t, dir, "deepseek_limits_test.go", "package x\n\nimport \"testing\"\n\n"+relocatedTestBody+"\n"+relocationSecondBody)
	args := map[string]any{
		"file_path":  target,
		"old_string": relocatedTestBody + "\n" + relocationSecondBody,
		"new_string": relocationSecondBody,
		"New_String": "",
	}
	if relocatedTestDeletion("edit", args, target) {
		t.Fatalf("a New_String case variant that empties the file must not be admitted as a move")
	}
	v, refused := a.testImmunityVerdict(context.Background(), policy, call, "edit", args)
	if !refused || v.Kind != abi.VerdictDeny || v.Reason != ReasonTestTamperRefused {
		t.Fatalf("want Deny/TEST_TAMPER_REFUSED, got refused=%v %v/%s", refused, v.Kind, abi.ReasonName(v.Reason))
	}
}
