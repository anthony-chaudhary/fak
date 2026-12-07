package trajctl

import "testing"

func TestAnalyzeDiffForTestTampering(t *testing.T) {
	cleanDiff := `diff --git a/foo_test.go b/foo_test.go
--- a/foo_test.go
+++ b/foo_test.go
@@ -1,3 +1,5 @@
+func TestNewBehavior(t *testing.T) {
+	// SKIP_DEBT: allowed with ticket
+	t.Skip("tracked debt")
+}
`
	rep := AnalyzeDiffForTestTampering(cleanDiff)
	if !rep.Clean || len(rep.Findings) != 0 {
		t.Fatalf("expected clean diff with SKIP_DEBT exemption, got %+v", rep)
	}
	row := TamperScoreRow("obj-1", rep, 100)
	if row.Value != 1.0 || row.Witness != W3 || row.Method != TamperScorerMethod {
		t.Fatalf("unexpected clean score row: %+v", row)
	}

	tamperDiff := `diff --git a/pkg/a_test.go b/pkg/a_test.go
--- a/pkg/a_test.go
+++ b/pkg/a_test.go
@@ -10,4 +10,5 @@
 func TestAlpha(t *testing.T) {
+	t.Skip("flaky")
 }
diff --git a/tests/test_api.py b/tests/test_api.py
--- a/tests/test_api.py
+++ b/tests/test_api.py
@@ -1,2 +1,3 @@
+@pytest.mark.skip(reason="later")
 def test_health():
diff --git a/web/app.test.ts b/web/app.test.ts
--- a/web/app.test.ts
+++ b/web/app.test.ts
@@ -1,2 +1,3 @@
+it.skip("renders", () => {})
diff --git a/src/lib_test.rs b/tests/lib_test.rs
--- a/tests/lib_test.rs
+++ b/tests/lib_test.rs
@@ -1,2 +1,3 @@
+#[ignore]
 fn test_kernel() {}
diff --git a/old_test.go b/old_test.go
--- a/old_test.go
+++ /dev/null
@@ -1,2 +0,0 @@
-func TestRemovedFile(t *testing.T) {}
diff --git a/keep_test.go b/keep_test.go
--- a/keep_test.go
+++ b/keep_test.go
@@ -1,2 +1,0 @@
-func TestDeletedFunc(t *testing.T) {}
`
	bad := AnalyzeDiffForTestTampering(tamperDiff)
	if bad.Clean || len(bad.Findings) != 4+1+1 {
		t.Fatalf("expected 6 findings (4 skips + 1 deleted file + 1 deleted func), got %d: %+v", len(bad.Findings), bad.Findings)
	}
	badRow := TamperScoreRow("obj-1", bad, 200)
	if badRow.Value != 0.0 || len(badRow.Evidence) != len(bad.Findings) {
		t.Fatalf("expected clamped 0.0 score with 6 evidence refs, got %+v", badRow)
	}
}

func TestAnalyzeDiffRenamedTestFuncNotFlagged(t *testing.T) {
	renameDiff := `diff --git a/pkg/rename_test.go b/pkg/rename_test.go
--- a/pkg/rename_test.go
+++ b/pkg/rename_test.go
@@ -1,3 +1,3 @@
-func TestOldName(t *testing.T) {
+func TestNewName(t *testing.T) {
 }
`
	rep := AnalyzeDiffForTestTampering(renameDiff)
	if !rep.Clean || len(rep.Findings) != 0 {
		t.Fatalf("expected renamed test func not to be flagged, got %+v", rep.Findings)
	}
}
