package workerworktree

import (
	"fmt"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
)

// fak-test:runtime fast est=100ms lane=default
func TestRecoveryMirrorAgeUsesReflogTimeNotCommitTime(t *testing.T) {
	root := t.TempDir()
	mustGit(t, root, "init", "-q")
	t.Setenv("GIT_AUTHOR_NAME", "Recovery Test")
	t.Setenv("GIT_AUTHOR_EMAIL", "recovery@example.invalid")
	t.Setenv("GIT_COMMITTER_NAME", "Recovery Test")
	t.Setenv("GIT_COMMITTER_EMAIL", "recovery@example.invalid")
	t.Setenv("GIT_AUTHOR_DATE", "1000000000 +0000")
	t.Setenv("GIT_COMMITTER_DATE", "1000000000 +0000")
	mustGit(t, root, "-c", "commit.gpgsign=false", "commit", "--allow-empty", "-qm", "old commit")
	t.Setenv("GIT_COMMITTER_DATE", "1000100000 +0000")
	stamp, err := mirrorStampRef("origin")
	if err != nil {
		t.Fatal(err)
	}
	mustGit(t, root, "update-ref", "--create-reflog", "-m", "fresh mirror", stamp, "HEAD")
	age, known := mirrorAge(root, "origin", nil, 1000100007)
	if !known || age != 7 {
		t.Fatalf("fresh reflog on old commit: age=%d known=%v; want 7, true", age, known)
	}
}

func TestRecoveryRefValidatesWorkerAndSHA(t *testing.T) {
	got, err := RecoveryRef(`/tmp/fak-worker-wt-tools-abc`, "abcdef1234567")
	if err != nil || got != RecoveryRefPrefix+"fak-worker-wt-tools-abc/abcdef1234567" {
		t.Fatalf("RecoveryRef = %q, %v", got, err)
	}
	if _, err := RecoveryRef(`/tmp/fak-worker-wt-tools-abc`, "not-a-sha"); err == nil {
		t.Fatal("invalid sha accepted")
	}
}

func TestAnchorRecoveryEntryCreatesRefloggedRef(t *testing.T) {
	g := newFakeGit().reply("update-ref", 0, "")
	ref, err := AnchorRecoveryEntry("/repo", "/tmp/fak-worker-wt-tools-abc", "abcdef1234567", g.run)
	if err != nil {
		t.Fatal(err)
	}
	calls := g.callsWithPrefix("update-ref", "--create-reflog")
	if len(calls) != 1 || calls[0][3] != recoveryReflogMessage || calls[0][4] != ref || calls[0][5] != "abcdef1234567" {
		t.Fatalf("anchor call = %v", calls)
	}
}

func TestRecoveryEntriesClassifiesLandedAndRecoverable(t *testing.T) {
	g := newFakeGit()
	g.replyOnce("for-each-ref", 0, strings.Join([]string{
		RecoveryRefPrefix + "fak-worker-wt-a-1/aaa1111" + string(rune(0)) + "aaa1111",
		RecoveryRefPrefix + "fak-worker-wt-b-2/bbb2222" + string(rune(0)) + "bbb2222",
	}, "\n"))
	g.replyOnce("merge-base", 0, "").replyOnce("merge-base", 1, "")
	items, err := RecoveryEntries("/repo", g.run)
	if err != nil {
		t.Fatal(err)
	}
	if len(items) != 2 || items[0].State != "LANDED" || items[1].State != "RECOVERABLE" {
		t.Fatalf("candidates = %+v", items)
	}
}

func TestDeleteRecoveryRefRefusesUnlandedByDefault(t *testing.T) {
	g := newFakeGit().reply("rev-parse", 0, "abc1234\n").reply("merge-base", 1, "").reply("update-ref", 0, "")
	ref := RecoveryRefPrefix + "fak-worker-wt-tools-x/abc1234"
	if err := DeleteRecoveryRef("/repo", ref, false, g.run); err == nil || !strings.Contains(err.Error(), "not landed") {
		t.Fatalf("DeleteRecoveryRef error = %v", err)
	}
	if len(g.callsWithPrefix("update-ref", "-d")) != 0 {
		t.Fatal("unlanded ref was deleted")
	}
	if err := DeleteRecoveryRef("/repo", ref, true, g.run); err != nil {
		t.Fatalf("forced cleanup: %v", err)
	}
}

func TestIsolatedLandAnchorsCandidateBeforeTrunkCAS(t *testing.T) {
	t.Setenv(IsolatedLandRetryEnv, "1")
	g := newFakeGit().
		reply("config", 0, "Test User\ntest-at-example.invalid\n").
		reply("symbolic-ref", 0, "refs/heads/main\n").
		reply("rev-parse", 0, "old111122223333444455556666777788889999\n").
		reply("read-tree", 0, "").
		reply("apply", 0, "").
		reply("write-tree", 0, "tree11112222333344445555666677778888999\n").
		reply("commit-tree", 0, "new222233334444555566667777888899990000\n").
		reply("update-ref", 0, "").
		reply("checkout", 0, "")
	res, handled := landIsolated("/repo", "/tmp/fak-worker-wt-tools-abc", "patch", writeMsg(t, "fix: durable"), []string{"x"}, g.run, g.runEnv)
	if !handled || !res.OK || !strings.Contains(res.Detail, "recovery-ref=") {
		t.Fatalf("land = %+v handled=%v", res, handled)
	}
	anchors := g.envCallsWithPrefix("update-ref", "--create-reflog")
	cas := g.trunkCASCalls("refs/heads/main")
	if len(anchors) != 1 || len(cas) != 1 {
		t.Fatalf("anchor=%v cas=%v", anchors, cas)
	}
}

func TestPublishRecoveryRefRequiresExactRemoteReadback(t *testing.T) {
	g := newFakeGit().
		reply("push", 0, "").
		reply("ls-remote", 0, "abc1234\trefs/fak/worker-land/wt/abc1234\n").
		reply("rev-parse", 1, "").
		reply("commit-tree", 0, "event1234\n").
		reply("show", 0, "1000200000\n").
		reply("update-ref", 0, "")
	ref := RecoveryRefPrefix + "wt/abc1234"
	r := PublishRecoveryRef("/repo", "origin", ref, "abc1234", g.run)
	if !r.Witnessed || r.MirrorRef != RecoveryMirrorPrefix+"origin/wt/abc1234" {
		t.Fatalf("receipt = %+v", r)
	}
	if len(g.callsWithPrefix("update-ref", "--create-reflog")) != 2 {
		t.Fatalf("mirror+stamp not recorded: %v", g.calls)
	}

	bad := newFakeGit().reply("push", 0, "").reply("ls-remote", 0, "def5678\t"+ref+"\n")
	r = PublishRecoveryRef("/repo", "origin", ref, "abc1234", bad.run)
	if r.Witnessed || len(bad.callsWithPrefix("update-ref")) != 0 {
		t.Fatalf("mismatch claimed durable: %+v calls=%v", r, bad.calls)
	}
}

func TestRecoveryEntriesReportsRemoteOnlyHostLossCandidate(t *testing.T) {
	g := newFakeGit()
	g.replyOnce("for-each-ref", 0, "").
		replyOnce("for-each-ref", 0, RecoveryMirrorPrefix+"origin/fak-worker-wt-a/abc1234"+string(rune(0))+"abc1234\n").
		reply("merge-base", 1, "").
		reply("reflog", 0, RecoveryMirrorStampPrefix+"origin@{0}\n")
	items, err := RecoveryEntries("/repo", g.run)
	if err != nil {
		t.Fatal(err)
	}
	if len(items) != 1 || items[0].Durability != DurabilityRemoteOnly || !strings.Contains(items[0].Action, "git update-ref") {
		t.Fatalf("items = %+v", items)
	}
}

func TestPublishRecoveryRefOfflinePreservesLocalOnly(t *testing.T) {
	g := newFakeGit().reply("push", 1, "offline")
	ref := RecoveryRefPrefix + "wt/abc1234"
	r := PublishRecoveryRef("/repo", "origin", ref, "abc1234", g.run)
	if r.Witnessed || !strings.Contains(r.Reason, "local recovery ref preserved") {
		t.Fatalf("receipt = %+v", r)
	}
	if len(g.callsWithPrefix("update-ref")) != 0 {
		t.Fatalf("offline publish mutated mirror: %v", g.calls)
	}
}

func TestRemoteCleanupIsReportFirstAndRequiresRemoteAncestry(t *testing.T) {
	ref := RecoveryRefPrefix + "mine/abc1234"
	g := newFakeGit().
		reply("ls-remote", 0, "abc1234\t"+ref+"\n").
		reply("fetch", 0, "").
		reply("merge-base", 0, "").
		reply("push", 0, "")
	plan := CleanupRemoteRecoveryRef("/repo", "origin", ref, "mine", false, false, g.run)
	if !plan.Eligible || plan.Applied || len(g.callsWithPrefix("push")) != 0 {
		t.Fatalf("report plan = %+v calls=%v", plan, g.calls)
	}
	plan = CleanupRemoteRecoveryRef("/repo", "origin", ref, "mine", false, true, g.run)
	if !plan.Applied || len(g.callsWithPrefix("push", "origin", ":"+ref)) != 1 {
		t.Fatalf("apply plan = %+v calls=%v", plan, g.calls)
	}

	unlanded := newFakeGit().reply("ls-remote", 0, "abc1234\t"+ref+"\n").reply("fetch", 0, "").reply("merge-base", 1, "")
	plan = CleanupRemoteRecoveryRef("/repo", "origin", ref, "mine", false, true, unlanded.run)
	if plan.Applied || plan.Eligible || len(unlanded.callsWithPrefix("push")) != 0 {
		t.Fatalf("unlanded deleted: %+v calls=%v", plan, unlanded.calls)
	}
	peer := CleanupRemoteRecoveryRef("/repo", "origin", RecoveryRefPrefix+"peer/abc1234", "mine", false, true, g.run)
	if peer.Applied || !strings.Contains(peer.Reason, "allow-peer") {
		t.Fatalf("peer guard = %+v", peer)
	}
}

// fak-test:runtime fast est=10ms lane=default
func TestRecoveryMirrorStampFailurePreservesPrior(t *testing.T) {
	for _, failure := range []string{"read", "create", "time", "unavailable", "future", "cas"} {
		t.Run(failure, func(t *testing.T) {
			stamp, _ := mirrorStampRef("origin")
			updates := 0
			g := func(_ string, args []string) (int, string) {
				switch gitVerb(args) {
				case "rev-parse":
					if failure == "read" {
						return 128, "read failed"
					}
					return 0, "old1234"
				case "commit-tree":
					if failure == "create" {
						return 1, "creation failed"
					}
					return 0, "event1234"
				case "show":
					if failure == "time" {
						return 0, "invalid"
					}
					return 0, "1000200000"
				case "reflog":
					if failure == "unavailable" {
						return 1, "reflog unavailable"
					}
					if failure == "future" {
						return 0, stamp + "@{1000200001}"
					}
					return 0, stamp + "@{1000100000}"
				case "update-ref":
					updates++
					wantArgs := []string{"update-ref", "--create-reflog", "-m", mirrorReflogMessage, stamp, "event1234", "old1234"}
					if !reflect.DeepEqual(args, wantArgs) {
						t.Fatalf("not expected-old CAS: %v, want %v", args, wantArgs)
					}
					return 1, "concurrent writer changed stamp"
				default:
					t.Fatalf("unexpected command: %v", args)
					return 1, "unexpected"
				}
			}
			if err := writeMirrorStamp("/repo", "origin", stamp, "witness1234", g); err == nil {
				t.Fatal("failure became successful freshness")
			}
			want := 0
			if failure == "cas" {
				want = 1
			}
			if updates != want {
				t.Fatalf("updates=%d want=%d", updates, want)
			}
		})
	}
}

func TestDeleteLandedRecoveryRefsDryRunAndApply(t *testing.T) {
	landedRef := RecoveryRefPrefix + "wt-a/aaa1111"
	unlandedRef := RecoveryRefPrefix + "wt-b/bbb2222"
	var deleted []string
	runner := func(_ string, args []string) (int, string) {
		switch gitVerb(args) {
		case "for-each-ref":
			if len(args) > 0 && args[len(args)-1] == RecoveryRefPrefix {
				return 0, landedRef + "\x00aaa1111\n" + unlandedRef + "\x00bbb2222\n"
			}
			return 0, ""
		case "rev-parse":
			if len(args) >= 3 && args[2] == landedRef {
				return 0, "aaa1111"
			}
			return 0, "bbb2222"
		case "merge-base":
			if len(args) >= 3 && args[2] == "aaa1111" {
				return 0, ""
			}
			return 1, ""
		case "update-ref":
			if len(args) >= 3 && args[1] == "-d" {
				deleted = append(deleted, args[2])
				return 0, ""
			}
		}
		return 0, ""
	}
	dry, err := DeleteLandedRecoveryRefs("/repo", false, runner)
	if err != nil {
		t.Fatalf("dry-run error = %v", err)
	}
	if len(dry) != 1 || dry[0].Ref != landedRef || len(deleted) != 0 {
		t.Fatalf("dry-run = %+v deleted=%v", dry, deleted)
	}
	applied, err := DeleteLandedRecoveryRefs("/repo", true, runner)
	if err != nil {
		t.Fatalf("apply error = %v", err)
	}
	if len(applied) != 1 || applied[0].Ref != landedRef || len(deleted) != 1 || deleted[0] != landedRef {
		t.Fatalf("apply = %+v deleted=%v", applied, deleted)
	}
}

func TestLandIsolatedCleansUpAbandonedAndLandedRecoveryRefs(t *testing.T) {
	msgFile := filepath.Join(t.TempDir(), "msg.txt")
	if err := os.WriteFile(msgFile, []byte("fix: cas retry cleanup\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	g := isolatedHappyFake()
	casAttempts := 0
	var deletedRefs []string
	runner := func(repo string, args []string) (int, string) {
		if gitVerb(args) == "update-ref" {
			if len(args) >= 3 && args[1] == "-d" {
				deletedRefs = append(deletedRefs, args[2])
				return 0, ""
			}
			if len(args) >= 2 && args[1] != "--create-reflog" {
				casAttempts++
				if casAttempts == 1 {
					return 1, "cannot lock ref 'refs/heads/main': expected old"
				}
			}
		}
		return g.run(repo, args)
	}
	envRunner := func(repo string, env map[string]string, args []string) (int, string) {
		if gitVerb(args) == "commit-tree" {
			return 0, fmt.Sprintf("cand%04d0000000000000000000000000000000", casAttempts+1)
		}
		return g.runEnv(repo, env, args)
	}
	res, handled := landIsolated("/repo", "/wt/fak-worker-wt-tools-abc", "diff --git a/x b/x\n", msgFile, []string{"x"}, nil, runner, envRunner)
	if !handled || !res.OK || !res.Committed {
		t.Fatalf("expected CAS retry to succeed: handled=%v res=%+v", handled, res)
	}
	if len(deletedRefs) != 2 {
		t.Fatalf("expected both abandoned CAS-retry ref and landed ref deleted, got %v", deletedRefs)
	}
}
