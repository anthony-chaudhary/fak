package guard

import (
	"errors"
	"slices"
	"testing"
)

func TestDSHarnessObservedFileVersionGuard(t *testing.T) {
	tok := IssueObservedFileToken("a.go", []byte("v1"))
	if err := VerifyObservedFileWrite(tok, "a.go", []byte("v1")); err != nil {
		t.Fatalf("matching token rejected: %v", err)
	}
	if err := VerifyObservedFileWrite(tok, "a.go", []byte("v2")); err == nil {
		t.Fatal("stale token accepted")
	}
	if err := VerifyObservedFileWrite(tok, "b.go", []byte("v1")); err == nil {
		t.Fatal("path-mismatched token accepted")
	}
}

func TestDSHarnessModelVisibleReceiptAndInterruptedPrefix(t *testing.T) {
	r1 := BuildModelVisibleReceipt(1, []ModelVisibleSegment{{Role: "system", Digest: "d1", Seq: 1}, {Role: "user", Digest: "d2", Seq: 2}})
	r2 := BuildModelVisibleReceipt(1, []ModelVisibleSegment{{Role: "system", Digest: "d1", Seq: 1}, {Role: "user", Digest: "d2", Seq: 2}})
	if r1.Hash == "" || r1.Hash != r2.Hash {
		t.Fatalf("non-deterministic receipt hash: %q vs %q", r1.Hash, r2.Hash)
	}
	if ok, s := PersistInterruptedAssistantPrefix("partial answer", errors.New("eof")); !ok || s != "partial answer" {
		t.Fatalf("expected non-empty prefix persisted, got ok=%v s=%q", ok, s)
	}
	if ok, _ := PersistInterruptedAssistantPrefix("   ", errors.New("eof")); ok {
		t.Fatal("whitespace-only prefix should not persist")
	}
}

func TestDSHarnessExtensionAuditSwapAndSessionPin(t *testing.T) {
	if err := AuditMountedExtensions([]MountedExtension{{Name: "a", Enabled: true, Status: ExtRunning}, {Name: "b", Enabled: false, Status: ExtPending}}); err != nil {
		t.Fatalf("valid audit failed: %v", err)
	}
	if err := AuditMountedExtensions([]MountedExtension{{Name: "a", Enabled: true, Status: ExtPending}}); err == nil {
		t.Fatal("pending enabled extension must fail loud")
	}

	store := NewTransactionalGraphStore(ExtensionGraph{Version: 1, Nodes: []string{"core"}})
	err := store.Swap(ExtensionGraph{Version: 2, Nodes: []string{"core", "bad"}}, func(ExtensionGraph) error {
		return errors.New("activation failed")
	})
	if err == nil {
		t.Fatal("expected swap error")
	}
	if cur := store.Current(); cur.Version != 1 || !slices.Equal(cur.Nodes, []string{"core"}) {
		t.Fatalf("graph not rolled back: %+v", cur)
	}

	pin := &SessionGenerationPin{Generation: "g1"}
	if err := pin.Recompose("g2"); err != nil || pin.Generation != "g2" {
		t.Fatalf("blank session recompose failed: %v", err)
	}
	pin.ProducedOutput = true
	if err := pin.Recompose("g3"); err == nil {
		t.Fatal("active session with output switched generations")
	}
}
