package workerworktree

import (
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func TestReapSafeRemoveAllRemovesGitPointerLast(t *testing.T) {
	root := t.TempDir()
	wt := filepath.Join(root, DirName("lane", "gitlast"))
	if err := os.MkdirAll(filepath.Join(wt, "sub"), 0o755); err != nil {
		t.Fatal(err)
	}
	for _, f := range []string{filepath.Join(wt, ".git"), filepath.Join(wt, "top.txt"), filepath.Join(wt, "sub", "a.txt")} {
		if err := os.WriteFile(f, []byte("x"), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	var order []string
	remove := func(p string) error {
		order = append(order, filepath.Base(p))
		return removeAllWithRetry(p)
	}
	if err := removeTreeGitLast(wt, remove); err != nil {
		t.Fatalf("removeTreeGitLast: %v", err)
	}
	if _, err := os.Stat(wt); !os.IsNotExist(err) {
		t.Fatalf("worktree dir still present after removal: %v", err)
	}
	gitAt, rootAt := -1, -1
	for i, name := range order {
		switch name {
		case ".git":
			gitAt = i
		case filepath.Base(wt):
			rootAt = i
		}
	}
	if gitAt < 0 || rootAt < 0 {
		t.Fatalf("expected .git and root removals, got order %v", order)
	}
	if gitAt != rootAt-1 {
		t.Fatalf(".git must be removed immediately before the root dir, order %v", order)
	}
	for i, name := range order {
		if i > gitAt && i != rootAt {
			t.Fatalf("%q removed after .git pointer, order %v", name, order)
		}
	}
}

func TestReapSafeRemoveAllFailureKeepsGitPointer(t *testing.T) {
	root := t.TempDir()
	wt := filepath.Join(root, DirName("lane", "partial"))
	if err := os.MkdirAll(filepath.Join(wt, "sub"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(wt, ".git"), []byte("gitdir: x"), 0o644); err != nil {
		t.Fatal(err)
	}
	failing := func(p string) error {
		if filepath.Base(p) == "sub" {
			return errors.New("sharing violation")
		}
		return removeAllWithRetry(p)
	}
	if err := removeTreeGitLast(wt, failing); err == nil {
		t.Fatal("expected removal failure to be returned")
	}
	if _, err := os.Stat(filepath.Join(wt, ".git")); err != nil {
		t.Fatalf(".git pointer must survive a partial failure so the tree stays registered: %v", err)
	}
}

func TestReapSafeRemoveAllMissingPathIsNoop(t *testing.T) {
	missing := filepath.Join(t.TempDir(), DirName("lane", "missing"))
	if err := safeRemoveAll(missing); err != nil {
		t.Fatalf("missing path should be a no-op, got %v", err)
	}
}

// writeHuskFixture builds a managed worker dir with owner and pool sidecars and
// no .git marker: the interrupted-reap signature. extra files go inside the dir.
func writeHuskFixture(t *testing.T, root, key string, owner OwnerStamp, extra ...string) string {
	t.Helper()
	wt := Path("lane", key, root)
	if err := os.MkdirAll(wt, 0o755); err != nil {
		t.Fatal(err)
	}
	for _, name := range extra {
		if err := os.WriteFile(filepath.Join(wt, name), []byte("work"), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	if err := writeOwnerStamp(wt, owner); err != nil {
		t.Fatal(err)
	}
	if err := writePoolMemberLocked(wt, "lane", poolStateIdle, owner, time.Now()); err != nil {
		t.Fatal(err)
	}
	return wt
}

func noRegistrationGit(string, []string) (int, string) { return 0, "" }

func TestReapInterruptedResidueEmptyHuskWithoutLeaseIsReaped(t *testing.T) {
	root := t.TempDir()
	owner := OwnerStamp{PID: 4242, LeaseID: "", CreatedAt: time.Now().UTC()}
	wt := writeHuskFixture(t, root, "empty-husk", owner)

	res := ReapInterruptedResidue(root, wt, noRegistrationGit,
		func(int) bool { return false }, func(string) bool { return false })
	if !res.OK || !res.Removed {
		t.Fatalf("empty husk with empty lease should be reaped, got %+v", res)
	}
	if _, err := os.Stat(wt); !os.IsNotExist(err) {
		t.Fatalf("husk dir still present: %v", err)
	}
	if _, err := os.Stat(OwnerStampPath(wt)); !os.IsNotExist(err) {
		t.Fatalf("owner sidecar not cleared: %v", err)
	}
	if _, err := os.Stat(poolMemberPath(wt)); !os.IsNotExist(err) {
		t.Fatalf("pool sidecar not cleared: %v", err)
	}
}

func TestReapInterruptedResidueNonEmptyDirWithoutLeaseStaysRefused(t *testing.T) {
	root := t.TempDir()
	owner := OwnerStamp{PID: 4243, LeaseID: "", CreatedAt: time.Now().UTC()}
	wt := writeHuskFixture(t, root, "has-files", owner, "unsaved-work.go")

	res := ReapInterruptedResidue(root, wt, noRegistrationGit,
		func(int) bool { return false }, func(string) bool { return false })
	if res.OK || !res.Preserved {
		t.Fatalf("non-empty dir with empty lease must be refused and preserved, got %+v", res)
	}
	if !strings.Contains(res.Reason, "lease liveness unknown") {
		t.Fatalf("unexpected refusal reason %q", res.Reason)
	}
	if _, err := os.Stat(filepath.Join(wt, "unsaved-work.go")); err != nil {
		t.Fatalf("work file must survive refusal: %v", err)
	}
}

func TestReapInterruptedResidueEmptyHuskLiveOwnerStaysRefused(t *testing.T) {
	root := t.TempDir()
	owner := OwnerStamp{PID: 4244, LeaseID: "", CreatedAt: time.Now().UTC()}
	wt := writeHuskFixture(t, root, "live-owner", owner)

	res := ReapInterruptedResidue(root, wt, noRegistrationGit,
		func(int) bool { return true }, func(string) bool { return false })
	if res.OK {
		t.Fatalf("live owner must keep the husk, got %+v", res)
	}
	if _, err := os.Stat(wt); err != nil {
		t.Fatalf("husk removed despite live owner: %v", err)
	}
}

func TestReapInterruptedResidueLeasedEmptyHuskLiveLeaseStaysRefused(t *testing.T) {
	root := t.TempDir()
	owner := OwnerStamp{PID: 4245, LeaseID: "resolve-lane-live", CreatedAt: time.Now().UTC()}
	wt := writeHuskFixture(t, root, "live-lease", owner)

	res := ReapInterruptedResidue(root, wt, noRegistrationGit,
		func(int) bool { return false }, func(id string) bool { return id == "resolve-lane-live" })
	if res.OK {
		t.Fatalf("live lease must keep the husk, got %+v", res)
	}
}
