package projectassets

import (
	"os"
	"path/filepath"
	"testing"
	"time"
)

func TestGuidanceAdapterSnapshotRestore(t *testing.T) {
	root := guidanceFixture(t)
	now := time.Date(2026, 12, 6, 10, 0, 0, 0, time.UTC)
	clock := func() time.Time {
		now = now.Add(time.Second)
		return now
	}

	res1, err := SyncGuidanceWithOptions(root, GuidanceSyncOptions{Now: clock})
	if err != nil || !res1.Changed || len(res1.Snapshots) != 1 {
		t.Fatalf("first sync = %+v err=%v", res1, err)
	}
	initSnap := res1.Snapshots[0]
	if initSnap.Schema != GuidanceSnapshotSchema || initSnap.SourcePath != "GEMINI.md" || initSnap.Generator != GuidanceGeneratorID || initSnap.Timestamp == "" || !isValidSHA256Hex(initSnap.PriorDigest) {
		t.Fatalf("unexpected first-sync snapshot metadata: %+v", initSnap)
	}

	adapterPath := filepath.Join(root, "GEMINI.md")
	v1Bytes, err := os.ReadFile(adapterPath)
	if err != nil {
		t.Fatal(err)
	}
	if sha256Hex(v1Bytes) != initSnap.PriorDigest {
		t.Fatalf("first snapshot digest mismatch")
	}

	resNoop, err := SyncGuidanceWithOptions(root, GuidanceSyncOptions{Now: clock})
	if err != nil || resNoop.Changed || len(resNoop.Snapshots) != 0 {
		t.Fatalf("resync should be no-op: %+v err=%v", resNoop, err)
	}

	if err := os.WriteFile(filepath.Join(root, "AGENTS.md"), []byte("# canonical v2\nUPDATED\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	res2, err := SyncGuidanceWithOptions(root, GuidanceSyncOptions{Now: clock})
	if err != nil || !res2.Changed || len(res2.Snapshots) != 1 {
		t.Fatalf("second sync after canonical edit = %+v err=%v", res2, err)
	}
	preReplaceSnap := res2.Snapshots[0]
	if preReplaceSnap.PriorDigest != sha256Hex(v1Bytes) || preReplaceSnap.Action != "replace" {
		t.Fatalf("pre-image did not capture v1 bytes: %+v", preReplaceSnap)
	}
	v2Bytes, err := os.ReadFile(adapterPath)
	if err != nil {
		t.Fatal(err)
	}
	if string(v2Bytes) == string(v1Bytes) {
		t.Fatal("adapter did not update after canonical change")
	}

	objPath := filepath.Join(guidanceStoreDir(root), "objects", preReplaceSnap.PriorDigest)
	savedObj, err := os.ReadFile(objPath)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(objPath, []byte("corrupted bytes"), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := RestoreGuidanceWithNow(root, preReplaceSnap.ID, clock); err == nil {
		t.Fatal("expected corrupted backup to be refused")
	}
	if afterCorruptAttempt, _ := os.ReadFile(adapterPath); string(afterCorruptAttempt) != string(v2Bytes) {
		t.Fatal("corrupted backup refusal mutated target file")
	}
	if err := os.WriteFile(objPath, savedObj, 0o644); err != nil {
		t.Fatal(err)
	}

	restored, err := RestoreGuidanceWithNow(root, preReplaceSnap.ID, clock)
	if err != nil {
		t.Fatalf("restore failed: %v", err)
	}
	if restored.PreRestoreSnapshot == nil || restored.PreRestoreSnapshot.PriorDigest != sha256Hex(v2Bytes) || restored.PreRestoreSnapshot.Action != "pre-restore" {
		t.Fatalf("missing pre-restore snapshot of v2: %+v", restored.PreRestoreSnapshot)
	}
	if got, _ := os.ReadFile(adapterPath); string(got) != string(v1Bytes) {
		t.Fatalf("restored bytes mismatch")
	}

	oldAge := time.Date(2020, 1, 1, 0, 0, 0, 0, time.UTC)
	if err := os.Chtimes(filepath.Join(guidanceStoreDir(root), "manifests", initSnap.ID+".json"), oldAge, oldAge); err != nil {
		t.Fatal(err)
	}
	if removed, err := ReapGuidanceSnapshots(root, 10); err != nil || removed != 0 {
		t.Fatalf("age alone must not reap snapshots: removed=%d err=%v", removed, err)
	}
	if removed, err := ReapGuidanceSnapshots(root, 2); err != nil || removed == 0 {
		t.Fatalf("bounded reap failed: removed=%d err=%v", removed, err)
	}
	remaining, err := ListGuidanceSnapshots(root)
	if err != nil || len(remaining) != 2 {
		t.Fatalf("remaining snapshots = %d err=%v", len(remaining), err)
	}
}

func TestGuidanceAdapterRefusesUserOwnedTarget(t *testing.T) {
	root := guidanceFixture(t)
	adapterPath := filepath.Join(root, "GEMINI.md")
	userContent := "# Custom user guidance\nKeep these instructions untouched.\n"
	if err := os.WriteFile(adapterPath, []byte(userContent), 0o644); err != nil {
		t.Fatal(err)
	}

	if _, err := SyncGuidanceWithOptions(root, GuidanceSyncOptions{Adopt: false}); err == nil {
		t.Fatal("expected unmarked/user-owned target to be refused")
	}
	if got, err := os.ReadFile(adapterPath); err != nil || string(got) != userContent {
		t.Fatalf("user-owned target mutated: %q err=%v", string(got), err)
	}
	if snaps, err := ListGuidanceSnapshots(root); err != nil || len(snaps) != 0 {
		t.Fatalf("refused sync must not record snapshots: %+v err=%v", snaps, err)
	}

	if err := os.WriteFile(filepath.Join(root, ManifestPath), []byte(`{"schema":"fak-project-assets/1","guidance":{"canonical":"AGENTS.md","adapters":{"escape":{"path":"../outside.md","title":"Escape","text":["x"]}}}}`), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := SyncGuidanceWithOptions(root, GuidanceSyncOptions{Adopt: false}); err == nil {
		t.Fatal("expected escaping path target to be refused")
	}

	rootAdopt := guidanceFixture(t)
	adoptTarget := filepath.Join(rootAdopt, "GEMINI.md")
	if err := os.WriteFile(adoptTarget, []byte(userContent), 0o644); err != nil {
		t.Fatal(err)
	}
	adopted, err := SyncGuidanceWithOptions(rootAdopt, GuidanceSyncOptions{Adopt: true})
	if err != nil || !adopted.Changed || len(adopted.Snapshots) != 1 {
		t.Fatalf("adopt sync failed: %+v err=%v", adopted, err)
	}
	if adopted.Snapshots[0].Action != "adopt" || adopted.Snapshots[0].PriorDigest != sha256Hex([]byte(userContent)) {
		t.Fatalf("adopt did not preserve recoverable pre-image: %+v", adopted.Snapshots[0])
	}
	if _, err := RestoreGuidance(rootAdopt, adopted.Snapshots[0].ID); err != nil {
		t.Fatalf("restore adopted user content failed: %v", err)
	}
	if got, _ := os.ReadFile(adoptTarget); string(got) != userContent {
		t.Fatalf("restored adopted user bytes = %q, want %q", string(got), userContent)
	}
}
