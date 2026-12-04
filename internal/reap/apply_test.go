package reap

import (
	"encoding/json"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
)

func TestPlanAndApplyDeleteDryRun(t *testing.T) {
	root := setupGoRepo(t)
	deadFile := filepath.Join(root, "internal", "dead", "dead.go")
	if err := os.MkdirAll(filepath.Dir(deadFile), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(deadFile, []byte("package dead\n\nfunc Unused() {}\n"), 0o644); err != nil {
		t.Fatal(err)
	}

	plan, err := PlanDelete(DeleteOptions{Root: root}, []string{"internal/dead"})
	if err != nil {
		t.Fatalf("PlanDelete: %v", err)
	}
	if plan.Blocked {
		t.Fatalf("expected non-blocked plan, got %+v", plan)
	}
	if plan.ContentHashes["internal/dead/dead.go"] == "" {
		t.Fatalf("expected sha256 hash for internal/dead/dead.go, got %+v", plan.ContentHashes)
	}
	if !strings.Contains(plan.RollbackCmd, "git checkout --") {
		t.Fatalf("unexpected rollback cmd: %q", plan.RollbackCmd)
	}

	witnessPath := filepath.Join(root, "_witness.json")
	receipt, err := ApplyDelete(DeleteOptions{
		Root:       root,
		DryRun:     true,
		WitnessOut: "_witness.json",
	}, []string{"internal/dead"})
	if err != nil {
		t.Fatalf("ApplyDelete dry-run: %v", err)
	}
	if !receipt.DryRun || receipt.Schema != SchemaWitness {
		t.Fatalf("unexpected dry-run receipt: %+v", receipt)
	}
	if _, err := os.Stat(deadFile); err != nil {
		t.Fatalf("expected dry-run not to delete file: %v", err)
	}
	if _, err := os.Stat(witnessPath); err != nil {
		t.Fatalf("expected witness file written: %v", err)
	}
}

func TestApplyDeleteFailClosedBlockedAndHold(t *testing.T) {
	root := setupGoRepo(t)
	abiFile := filepath.Join(root, "internal", "abi", "types.go")
	pkgFile := filepath.Join(root, "pkg", "sdk", "sdk.go")
	if err := os.MkdirAll(filepath.Dir(abiFile), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(filepath.Dir(pkgFile), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(abiFile, []byte("package abi\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(pkgFile, []byte("package sdk\n"), 0o644); err != nil {
		t.Fatal(err)
	}

	if _, err := ApplyDelete(DeleteOptions{Root: root}, []string{"internal/abi/types.go"}); err == nil {
		t.Fatal("expected BLOCKED error for internal/abi without AllowFrozenABI")
	}
	if _, err := ApplyDelete(DeleteOptions{Root: root, AllowFrozenABI: true}, []string{"internal/abi/types.go"}); err != nil {
		t.Fatalf("expected AllowFrozenABI to permit delete: %v", err)
	}

	if _, err := ApplyDelete(DeleteOptions{Root: root}, []string{"pkg/sdk/sdk.go"}); err == nil {
		t.Fatal("expected HOLD error for pkg/ without ForceReason")
	}
	if _, err := ApplyDelete(DeleteOptions{Root: root, ForceReason: "major bump"}, []string{"pkg/sdk/sdk.go"}); err != nil {
		t.Fatalf("expected ForceReason to permit delete: %v", err)
	}
}

func TestApplyDeleteCleanupArchitestAndPruneDirs(t *testing.T) {
	root := setupGoRepo(t)
	deadFile := filepath.Join(root, "internal", "deadpkg", "dead.go")
	archFile := filepath.Join(root, "internal", "architest", "architest_test.go")
	if err := os.MkdirAll(filepath.Dir(deadFile), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(filepath.Dir(archFile), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(deadFile, []byte("package deadpkg\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	archSrc := "package architest\n\nvar tier = map[string]int{\n\t\"deadpkg\": 1,\n\t\"keeppkg\": 1,\n}\n"
	if err := os.WriteFile(archFile, []byte(archSrc), 0o644); err != nil {
		t.Fatal(err)
	}

	receipt, err := ApplyDelete(DeleteOptions{
		Root:             root,
		CleanupArchitest: true,
		WitnessOut:       ".fak/witness.json",
	}, []string{"internal/deadpkg"})
	if err != nil {
		t.Fatalf("ApplyDelete: %v", err)
	}
	if _, err := os.Stat(filepath.Join(root, "internal", "deadpkg")); !os.IsNotExist(err) {
		t.Fatalf("expected empty internal/deadpkg dir pruned, got err=%v", err)
	}
	archAfter, err := os.ReadFile(archFile)
	if err != nil {
		t.Fatal(err)
	}
	if strings.Contains(string(archAfter), `"deadpkg"`) || !strings.Contains(string(archAfter), `"keeppkg"`) {
		t.Fatalf("unexpected architest_test.go after cleanup:\n%s", string(archAfter))
	}
	if len(receipt.CompanionEdits) == 0 {
		t.Fatal("expected CompanionEdits recorded")
	}

	rawWitness, err := os.ReadFile(filepath.Join(root, ".fak", "witness.json"))
	if err != nil {
		t.Fatal(err)
	}
	var parsed ApplyReceipt
	if err := json.Unmarshal(rawWitness, &parsed); err != nil {
		t.Fatal(err)
	}
	if parsed.Schema != SchemaWitness || len(parsed.RemovedFiles) != 1 {
		t.Fatalf("unexpected witness file: %+v", parsed)
	}
}

func TestApplyDeleteVerifyFailRollsBackFilesAndArchitest(t *testing.T) {
	root := setupGoRepo(t)
	deadFile := filepath.Join(root, "internal", "deadpkg", "dead.go")
	archFile := filepath.Join(root, "internal", "architest", "architest_test.go")
	if err := os.MkdirAll(filepath.Dir(deadFile), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(filepath.Dir(archFile), 0o755); err != nil {
		t.Fatal(err)
	}
	origGo := "package deadpkg\n\nfunc Dead() {}\n"
	origArch := "package architest\n\nvar tier = map[string]int{\n\t\"deadpkg\": 1,\n}\n"
	if err := os.WriteFile(deadFile, []byte(origGo), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(archFile, []byte(origArch), 0o644); err != nil {
		t.Fatal(err)
	}

	failCmd := []string{"sh", "-c", "exit 1"}
	if runtime.GOOS == "windows" {
		failCmd = []string{"cmd", "/c", "exit 1"}
	}

	receipt, err := ApplyDelete(DeleteOptions{
		Root:             root,
		CleanupArchitest: true,
		Verify:           true,
		VerifyCmd:        failCmd,
		RollbackOnFail:   true,
	}, []string{"internal/deadpkg"})
	if err == nil {
		t.Fatal("expected error from failing VerifyCmd")
	}
	if !strings.HasPrefix(receipt.BuildVet, "rolled_back:") {
		t.Fatalf("expected rolled_back BuildVet status, got %q", receipt.BuildVet)
	}

	gotGo, err := os.ReadFile(deadFile)
	if err != nil {
		t.Fatalf("expected dead.go restored: %v", err)
	}
	if string(gotGo) != origGo {
		t.Fatalf("restored dead.go mismatch: got %q, want %q", string(gotGo), origGo)
	}

	gotArch, err := os.ReadFile(archFile)
	if err != nil {
		t.Fatalf("expected architest_test.go restored: %v", err)
	}
	if string(gotArch) != origArch {
		t.Fatalf("restored architest_test.go mismatch: got %q, want %q", string(gotArch), origArch)
	}
}
