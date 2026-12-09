package main

import (
	"bytes"
	"encoding/json"
	"os"
	"path/filepath"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/dispatchtick"
)

// fak-test:runtime fast est=50ms lane=default
func TestDispatchEpilogueDefaultRunsDirUsesRuntimeState(t *testing.T) {
	runtimeRoot := t.TempDir()
	otherDir := t.TempDir()
	t.Setenv("FAK_LEDGER_ROOT", runtimeRoot)
	t.Setenv("FAK_WORKSPACE_ROOT", "")
	t.Chdir(otherDir)

	patchFile := filepath.Join(t.TempDir(), "patch.diff")
	if err := os.WriteFile(patchFile, []byte("diff --git a/a.txt b/a.txt\n"), 0o600); err != nil {
		t.Fatal(err)
	}

	var stdout, stderr bytes.Buffer
	rc := runDispatchEpilogue(&stdout, &stderr, []string{
		"submit",
		"--issue", "12084",
		"--lane", "dispatch",
		"--path", "a.txt",
		"-m", "fix(#12084): default runs dir test (fak dispatch)",
		"--patch", patchFile,
		"--json",
	})
	if rc != 0 {
		t.Fatalf("submit rc=%d stderr=%s", rc, stderr.String())
	}

	var rec dispatchtick.EpilogueRecord
	if err := json.Unmarshal(stdout.Bytes(), &rec); err != nil {
		t.Fatalf("unmarshal submit: %v", err)
	}
	if rec.ID == "" {
		t.Fatalf("expected non-empty epilogue id")
	}

	wantRunsDir := filepath.Join(runtimeRoot, dispatchtick.RunsDirName)
	if _, err := os.Stat(wantRunsDir); err != nil {
		t.Fatalf("expected runs dir under FAK_LEDGER_ROOT (%s): %v", wantRunsDir, err)
	}
	cwdRunsDir := filepath.Join(otherDir, dispatchtick.RunsDirName)
	if _, err := os.Stat(cwdRunsDir); !os.IsNotExist(err) {
		t.Fatalf("unexpected cwd runs dir %s (err=%v)", cwdRunsDir, err)
	}

	stdout.Reset()
	stderr.Reset()
	rc = runDispatchEpilogue(&stdout, &stderr, []string{"list", "--json"})
	if rc != 0 {
		t.Fatalf("list rc=%d stderr=%s", rc, stderr.String())
	}
	var list []dispatchtick.EpilogueRecord
	if err := json.Unmarshal(stdout.Bytes(), &list); err != nil {
		t.Fatalf("unmarshal list: %v", err)
	}
	if len(list) != 1 || list[0].ID != rec.ID {
		t.Fatalf("unexpected list: %+v", list)
	}

	stdout.Reset()
	stderr.Reset()
	rc = runDispatchEpilogue(&stdout, &stderr, []string{"status", "--json"})
	if rc != 0 {
		t.Fatalf("status rc=%d stderr=%s", rc, stderr.String())
	}
	var statusMap map[string]int
	if err := json.Unmarshal(stdout.Bytes(), &statusMap); err != nil {
		t.Fatalf("unmarshal status: %v", err)
	}
	if statusMap["pending"] != 1 || statusMap["total"] != 1 {
		t.Fatalf("unexpected status: %+v", statusMap)
	}
	if _, err := os.Stat(cwdRunsDir); !os.IsNotExist(err) {
		t.Fatalf("unexpected cwd runs dir after list/status %s (err=%v)", cwdRunsDir, err)
	}
}

// fak-test:runtime fast est=50ms lane=default
func TestDispatchEpilogueDefaultRunsDirFailsClosedWithoutRuntimeRoot(t *testing.T) {
	t.Setenv("FAK_LEDGER_ROOT", "")
	t.Setenv("FAK_WORKSPACE_ROOT", "")
	t.Setenv("GOTMPDIR", "")

	isolated, err := os.MkdirTemp(os.TempDir(), "dispatch-epilogue-no-root-")
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = os.RemoveAll(isolated) })
	t.Chdir(isolated)

	patchFile := filepath.Join(isolated, "patch.diff")
	if err := os.WriteFile(patchFile, []byte("diff --git a/a.txt b/a.txt\n"), 0o600); err != nil {
		t.Fatal(err)
	}

	cases := [][]string{
		{"submit", "--issue", "12084", "--lane", "dispatch", "--path", "a.txt", "-m", "fix(#12084): fail closed (fak dispatch)", "--patch", patchFile},
		{"list"},
		{"status"},
		{"drain"},
	}
	for _, argv := range cases {
		var stdout, stderr bytes.Buffer
		rc := runDispatchEpilogue(&stdout, &stderr, argv)
		if rc != 1 {
			t.Fatalf("%v rc=%d, want 1 (stdout=%q stderr=%q)", argv, rc, stdout.String(), stderr.String())
		}
		if stderr.Len() == 0 {
			t.Fatalf("%v expected stderr error message", argv)
		}
	}

	cwdRunsDir := filepath.Join(isolated, dispatchtick.RunsDirName)
	if _, err := os.Stat(cwdRunsDir); !os.IsNotExist(err) {
		t.Fatalf("unexpected cwd runs dir %s after fail-closed calls (err=%v)", cwdRunsDir, err)
	}
}
