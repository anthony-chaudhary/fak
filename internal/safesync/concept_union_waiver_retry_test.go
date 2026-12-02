package safesync

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// Regression (#14090 slice 10): a concept merge refused at the verification waiver restores
// the local branch to the pre-apply head. The apply receipt still records the merge commit
// the refused run created. When the operator acknowledges the debt and reruns the same
// packet against the same receipt directory, the rerun must recreate and publish a merge.
// It must not report the stale merge SHA as EXECUTED while HEAD and the remote disagree.
func TestConceptPublishWaiverRefusalThenAcknowledgedRerunPublishesMerge(t *testing.T) {
	fx := newApplyRepo(t, t.TempDir(), applyRepoOptions{})
	receiptDir := t.TempDir()
	packet := fx.packet(t)
	packet.RequiredWitnesses = []string{"build check", "tests"}

	refuse := func(context.Context, VerificationWaiverRequest) error {
		return errors.New("waiver not acknowledged yet")
	}
	first, err := publishExecutor(fx.dir, receiptDir, &fx.in, refuse).Execute(context.Background(), packet)
	if err == nil || first == nil || first.Reason != string(RefuseVerificationDebt) {
		t.Fatalf("first run: want REFUSED %s, got %+v err=%v", RefuseVerificationDebt, first, err)
	}
	if got := fx.headSHA(t); got != fx.head {
		t.Fatalf("refused waiver must restore local HEAD to %s, got %s", fx.head, got)
	}
	if got := fx.remoteHead(t); got != fx.head {
		t.Fatalf("refused waiver must not move the remote: got %s want %s", got, fx.head)
	}

	acknowledge := func(context.Context, VerificationWaiverRequest) error { return nil }
	second, err := publishExecutor(fx.dir, receiptDir, &fx.in, acknowledge).Execute(context.Background(), packet)
	if err != nil || second == nil || second.Status != ExecuteStatusExecuted || !second.Pushed {
		t.Fatalf("acknowledged rerun: want EXECUTED and pushed, got %+v err=%v", second, err)
	}
	local := fx.headSHA(t)
	if local != second.NewHEAD {
		t.Fatalf("local HEAD %s must equal the reported merge %s", local, second.NewHEAD)
	}
	if got := fx.remoteHead(t); got != second.NewHEAD {
		t.Fatalf("remote %s = %s, want merge %s", fx.branch, got, second.NewHEAD)
	}
	if local == fx.head {
		t.Fatal("rerun must publish a merge, not leave HEAD on the pre-apply head")
	}
	if !strings.Contains(second.Detail, "published to") {
		t.Fatalf("rerun detail must report the publish: %q", second.Detail)
	}
	requireFile(t, fx.dir, "docs/a.txt", "A2")
	requireFile(t, fx.dir, "docs/b.txt", "B2")
}

// Regression (#14090 slice 10): a peer that stages a file inside the waiver callback changes
// the real index after the apply recorded it. The refused run must leave that staged entry in
// the index and must not reset the index or the receipt. The rerun must refuse, not EXECUTE.
func TestConceptPublishWaiverRefusalKeepsPeerStagedEntryAndRerunRefuses(t *testing.T) {
	fx := newApplyRepo(t, t.TempDir(), applyRepoOptions{})
	receiptDir := t.TempDir()
	packet := fx.packet(t)
	packet.RequiredWitnesses = []string{"build check", "tests"}

	peerStages := func(context.Context, VerificationWaiverRequest) error {
		if err := os.WriteFile(filepath.Join(fx.dir, "peer.txt"), []byte("peer\n"), 0o644); err != nil {
			t.Fatalf("write peer file: %v", err)
		}
		git(t, fx.dir, "add", "peer.txt")
		return errors.New("waiver not acknowledged yet")
	}
	first, err := publishExecutor(fx.dir, receiptDir, &fx.in, peerStages).Execute(context.Background(), packet)
	if err == nil || first == nil || first.Reason != string(RefuseVerificationDebt) {
		t.Fatalf("first run: want REFUSED %s, got %+v err=%v", RefuseVerificationDebt, first, err)
	}
	if !strings.Contains(first.Detail, string(RefuseStaleIndex)) {
		t.Fatalf("first run detail must name %s when the index moved: %q", RefuseStaleIndex, first.Detail)
	}
	if got := strings.TrimSpace(gitOutput(t, fx.dir, "ls-files", "--cached", "--", "peer.txt")); got != "peer.txt" {
		t.Fatalf("peer staged entry was dropped from the real index: ls-files gave %q", got)
	}
	if got := fx.remoteHead(t); got != fx.head {
		t.Fatalf("refused waiver must not move the remote: got %s want %s", got, fx.head)
	}

	acknowledge := func(context.Context, VerificationWaiverRequest) error { return nil }
	second, err := publishExecutor(fx.dir, receiptDir, &fx.in, acknowledge).Execute(context.Background(), packet)
	if err == nil || second == nil || second.Status == ExecuteStatusExecuted || second.Pushed {
		t.Fatalf("rerun after STALE_INDEX must refuse, not EXECUTED: got %+v err=%v", second, err)
	}
	if got := fx.remoteHead(t); got != fx.head {
		t.Fatalf("rerun must not publish over a stale index: remote %s want %s", got, fx.head)
	}
}
