package workerworktree

import (
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

type preparedFixture struct {
	root, wt, base, msg, rel string
	binding                  ProspectiveVerificationBinding
}

type preparedObservation struct {
	verify, prospective int
	sha, bytes          string
}

func newPreparedFixture(t *testing.T, rel string) preparedFixture {
	t.Helper()
	root := t.TempDir()
	mustGit(t, root, "init", "-q", "-b", "main")
	mustGit(t, root, "config", "user.email", "prepared@test.invalid")
	mustGit(t, root, "config", "user.name", "Prepared Test")
	mustGit(t, root, "config", "commit.gpgsign", "false")
	if err := os.WriteFile(filepath.Join(root, "base.txt"), []byte("base\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	mustGit(t, root, "add", "base.txt")
	mustGit(t, root, "commit", "-q", "-m", "base")
	base := strings.TrimSpace(mustGit(t, root, "rev-parse", "refs/heads/main"))
	prep := Prepare(root, "prepared-land", strings.ReplaceAll(rel, "/", "-"), base, t.TempDir(), nil)
	if !prep.OK {
		t.Fatalf("prepare checkout: %+v", prep)
	}
	target := filepath.Join(prep.Path, filepath.FromSlash(rel))
	if err := os.MkdirAll(filepath.Dir(target), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(target, []byte("candidate bytes\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	msg := filepath.Join(t.TempDir(), "message.txt")
	if err := os.WriteFile(msg, []byte("feat(workerworktree): prepared candidate (fak workerworktree)\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	return preparedFixture{root: root, wt: prep.Path, base: base, msg: msg, rel: rel,
		binding: ProspectiveVerificationBinding{Command: "go test ./...", Tags: []string{"unit", "linux"}}}
}

func prepareCandidate(t *testing.T, f preparedFixture) (PreparedLandReceipt, Result, *preparedObservation) {
	t.Helper()
	obs := &preparedObservation{}
	verify := func(string) (bool, string) { obs.verify++; return true, "verified" }
	prospective := func(dir string, materializationErr error) Result {
		obs.prospective++
		if materializationErr != nil {
			return Result{OK: false, Detail: materializationErr.Error()}
		}
		data, err := os.ReadFile(filepath.Join(dir, filepath.FromSlash(f.rel)))
		if err != nil {
			return Result{OK: false, Detail: err.Error()}
		}
		obs.bytes = string(data)
		obs.sha = strings.TrimSpace(mustGit(t, dir, "rev-parse", "HEAD"))
		return Result{OK: true}
	}
	r, res := PrepareProspectiveLand(f.root, f.wt, f.base, f.msg, []string{f.rel}, f.binding, verify, prospective, nil)
	return r, res, obs
}

func preparedWant(f preparedFixture, r PreparedLandReceipt) PreparedLandExpectation {
	return PreparedLandExpectation{ReceiptID: r.ReceiptID, Paths: []string{f.rel}, Verification: f.binding}
}

func TestPrepareProspectiveLandBindsExactCandidateAndAcceptDoesNotVerify(t *testing.T) {
	f := newPreparedFixture(t, "feature.txt")
	r, prep, obs := prepareCandidate(t, f)
	if !prep.OK || prep.Code != LandResultPrepared || prep.Applied || prep.Committed {
		t.Fatalf("prepare: %+v", prep)
	}
	if got := strings.TrimSpace(mustGit(t, f.root, "rev-parse", "refs/heads/main")); got != f.base {
		t.Fatalf("prepare moved trunk: %s", got)
	}
	if obs.prospective != 1 || obs.sha != r.CandidateSHA || obs.bytes != "candidate bytes\n" {
		t.Fatalf("verifier observation=%+v receipt=%+v", obs, r)
	}
	if r.ParentSHA != f.base || r.TreeSHA == "" || r.PathsDigest == "" || r.VerifyCommandDigest == "" || r.TagsDigest == "" || r.RecoveryRef == "" {
		t.Fatalf("incomplete binding: %+v", r)
	}
	if parent := strings.TrimSpace(mustGit(t, f.root, "rev-parse", r.CandidateSHA+"^")); parent != r.ParentSHA {
		t.Fatalf("candidate parent=%s receipt parent=%s", parent, r.ParentSHA)
	}
	if tree := strings.TrimSpace(mustGit(t, f.root, "rev-parse", r.CandidateSHA+"^{tree}")); tree != r.TreeSHA {
		t.Fatalf("candidate tree=%s receipt tree=%s", tree, r.TreeSHA)
	}
	if got := strings.TrimSpace(mustGit(t, f.root, "rev-parse", r.RecoveryRef)); got != r.CandidateSHA {
		t.Fatalf("recovery=%s candidate=%s", got, r.CandidateSHA)
	}
	v, p := obs.verify, obs.prospective
	got := AcceptPreparedLand(f.root, f.wt, preparedWant(f, r), nil)
	if !got.OK || got.Code != LandResultSuccess || !got.Applied || !got.Committed {
		t.Fatalf("accept: %+v", got)
	}
	if obs.verify != v || obs.prospective != p {
		t.Fatal("accept reran verification")
	}
	head := strings.TrimSpace(mustGit(t, f.root, "rev-parse", "refs/heads/main"))
	if head != r.CandidateSHA {
		t.Fatalf("head=%s candidate=%s", head, r.CandidateSHA)
	}
	if got.CommitSHA != head {
		t.Fatalf("accepted commit SHA=%q, want exact trunk head %q", got.CommitSHA, head)
	}
}

func TestAcceptPreparedLandSandboxLocalizedWorktree(t *testing.T) {
	f := newPreparedFixture(t, "feature.txt")
	r, prep, obs := prepareCandidate(t, f)
	if !prep.OK {
		t.Fatalf("prepare localized candidate: %+v", prep)
	}
	localizePreparedFixture(t, f)

	verifyCalls, prospectiveCalls := obs.verify, obs.prospective
	got := AcceptPreparedLand(f.root, f.wt, preparedWant(f, r), nil)
	if !got.OK || got.Code != LandResultSuccess || !got.Committed {
		t.Fatalf("accept sandbox-localized candidate: %+v", got)
	}
	if obs.verify != verifyCalls || obs.prospective != prospectiveCalls {
		t.Fatal("accept reran verification")
	}
	if head := strings.TrimSpace(mustGit(t, f.root, "rev-parse", "refs/heads/main")); head != r.CandidateSHA {
		t.Fatalf("accepted head=%s candidate=%s", head, r.CandidateSHA)
	}
}

func TestAcceptPreparedLandSandboxLocalizedRejectsForgedOrigin(t *testing.T) {
	f := newPreparedFixture(t, "feature.txt")
	r, prep, _ := prepareCandidate(t, f)
	if !prep.OK {
		t.Fatalf("prepare localized candidate: %+v", prep)
	}
	localizePreparedFixture(t, f)

	forged := filepath.Join(f.root, ".git", "worktrees", "forged")
	if err := os.MkdirAll(forged, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(forged, "gitdir"), []byte(filepath.Join(f.root, "foreign", ".git")+"\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(f.wt, ".gitdir", "original_gitdir"), []byte(forged+"\n"), 0o644); err != nil {
		t.Fatal(err)
	}

	before := strings.TrimSpace(mustGit(t, f.root, "rev-parse", "refs/heads/main"))
	got := AcceptPreparedLand(f.root, f.wt, preparedWant(f, r), nil)
	if got.OK || got.Code != LandResultPreparedReprepare || got.Reason != "prepared worktree belongs to a different repository" {
		t.Fatalf("forged localization accepted: %+v", got)
	}
	if after := strings.TrimSpace(mustGit(t, f.root, "rev-parse", "refs/heads/main")); after != before {
		t.Fatalf("forged localization moved target: before=%s after=%s", before, after)
	}

	rootCommon := filepath.Join(f.root, ".git")
	if err := os.WriteFile(filepath.Join(rootCommon, "gitdir"), []byte(filepath.Join(f.wt, ".git")+"\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(f.wt, ".gitdir", "original_gitdir"), []byte(rootCommon+"\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	got = AcceptPreparedLand(f.root, f.wt, preparedWant(f, r), nil)
	if got.OK || got.Code != LandResultPreparedReprepare || got.Reason != "prepared worktree belongs to a different repository" {
		t.Fatalf("worktrees parent localization accepted: %+v", got)
	}
	if after := strings.TrimSpace(mustGit(t, f.root, "rev-parse", "refs/heads/main")); after != before {
		t.Fatalf("worktrees parent localization moved target: before=%s after=%s", before, after)
	}

	foreign := filepath.Join(t.TempDir(), "foreign.git")
	if err := os.MkdirAll(foreign, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(f.wt, ".gitdir", "original_gitdir"), []byte(foreign+"\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	got = AcceptPreparedLand(f.root, f.wt, preparedWant(f, r), nil)
	if got.OK || got.Code != LandResultPreparedReprepare || got.Reason != "prepared worktree belongs to a different repository" {
		t.Fatalf("foreign localization accepted: %+v", got)
	}
}

func TestAcceptPreparedLandSandboxLocalizedRejectsSymlinkedOrigin(t *testing.T) {
	f := newPreparedFixture(t, "feature.txt")
	r, prep, _ := prepareCandidate(t, f)
	if !prep.OK {
		t.Fatalf("prepare localized candidate: %+v", prep)
	}
	original := localizePreparedFixture(t, f)
	marker := filepath.Join(f.wt, ".gitdir", "original_gitdir")
	if err := os.Remove(marker); err != nil {
		t.Fatal(err)
	}
	markerTarget := filepath.Join(t.TempDir(), "origin-marker")
	if err := os.WriteFile(markerTarget, []byte(original+"\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(markerTarget, marker); err != nil {
		t.Skipf("symlink creation unsupported: %v", err)
	}

	before := strings.TrimSpace(mustGit(t, f.root, "rev-parse", "refs/heads/main"))
	got := AcceptPreparedLand(f.root, f.wt, preparedWant(f, r), nil)
	if got.OK || got.Code != LandResultPreparedReprepare || got.Reason != "prepared worktree belongs to a different repository" {
		t.Fatalf("symlinked localization marker accepted: %+v", got)
	}
	if after := strings.TrimSpace(mustGit(t, f.root, "rev-parse", "refs/heads/main")); after != before {
		t.Fatalf("symlinked localization marker moved target: before=%s after=%s", before, after)
	}
}

func TestPreparedLocalizedWorktreeBridge(t *testing.T) {
	root := t.TempDir()
	rootCommon := filepath.Join(root, ".git")
	admin := filepath.Join(rootCommon, "worktrees", "worker")
	wt := filepath.Join(root, "worker")
	localized := filepath.Join(wt, ".gitdir")
	for _, dir := range []string{admin, localized} {
		if err := os.MkdirAll(dir, 0o755); err != nil {
			t.Fatal(err)
		}
	}
	dotGit := filepath.Join(wt, ".git")
	if err := os.WriteFile(dotGit, []byte("gitdir: .gitdir\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(admin, "gitdir"), []byte(dotGit+"\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	marker := filepath.Join(localized, "original_gitdir")
	if err := os.WriteFile(marker, []byte(admin+"\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if !preparedLocalizedWorktreeMatches(rootCommon, localized, wt) {
		t.Fatal("valid reciprocal localization bridge did not match")
	}

	if err := os.WriteFile(filepath.Join(rootCommon, "gitdir"), []byte(dotGit+"\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(marker, []byte(rootCommon+"\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if preparedLocalizedWorktreeMatches(rootCommon, localized, wt) {
		t.Fatal("worktrees parent matched despite reciprocal pointer")
	}

	foreign := filepath.Join(t.TempDir(), "foreign-admin")
	if err := os.MkdirAll(foreign, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(foreign, "gitdir"), []byte(dotGit+"\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(marker, []byte(foreign+"\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if preparedLocalizedWorktreeMatches(rootCommon, localized, wt) {
		t.Fatal("foreign localization marker matched")
	}
}

func TestAcceptPreparedLandRejectsAlteredBindingsWithoutRefMovement(t *testing.T) {
	tests := []struct {
		name       string
		wantDetail string
		alter      func(*testing.T, preparedFixture, PreparedLandReceipt, *PreparedLandExpectation)
	}{
		{"parent", "", func(t *testing.T, f preparedFixture, r PreparedLandReceipt, _ *PreparedLandExpectation) {
			rewritePrepared(t, f, r, func(v *PreparedLandReceipt) { v.ParentSHA = strings.Repeat("a", 40) })
		}},
		{"tree", "", func(t *testing.T, f preparedFixture, r PreparedLandReceipt, _ *PreparedLandExpectation) {
			rewritePrepared(t, f, r, func(v *PreparedLandReceipt) { v.TreeSHA = strings.Repeat("b", 40) })
		}},
		{"candidate", "", func(t *testing.T, f preparedFixture, r PreparedLandReceipt, _ *PreparedLandExpectation) {
			rewritePrepared(t, f, r, func(v *PreparedLandReceipt) { v.CandidateSHA = strings.Repeat("c", 40) })
		}},
		{"paths", "paths", func(_ *testing.T, _ preparedFixture, _ PreparedLandReceipt, e *PreparedLandExpectation) {
			e.Paths = []string{"other.txt"}
		}},
		{"command", "verification_command", func(_ *testing.T, _ preparedFixture, _ PreparedLandReceipt, e *PreparedLandExpectation) {
			e.Verification.Command = "go test ./other"
		}},
		{"tags", "tags", func(_ *testing.T, _ preparedFixture, _ PreparedLandReceipt, e *PreparedLandExpectation) {
			e.Verification.Tags = []string{"other"}
		}},
		{"combined", "paths,verification_command,tags", func(_ *testing.T, _ preparedFixture, _ PreparedLandReceipt, e *PreparedLandExpectation) {
			e.Paths = []string{"other.txt"}
			e.Verification.Command = "go test ./other"
			e.Verification.Tags = []string{"other"}
		}},
		{"contract", "", func(t *testing.T, f preparedFixture, r PreparedLandReceipt, _ *PreparedLandExpectation) {
			rewritePrepared(t, f, r, func(v *PreparedLandReceipt) { v.GateContract = "other" })
		}},
		{"verdict", "", func(t *testing.T, f preparedFixture, r PreparedLandReceipt, _ *PreparedLandExpectation) {
			rewritePrepared(t, f, r, func(v *PreparedLandReceipt) { v.Verdict = "FAIL" })
		}},
		{"recovery", "", func(t *testing.T, f preparedFixture, r PreparedLandReceipt, _ *PreparedLandExpectation) {
			rewritePrepared(t, f, r, func(v *PreparedLandReceipt) { v.RecoveryRef += "-altered" })
		}},
		{"missing recovery", "", func(t *testing.T, f preparedFixture, r PreparedLandReceipt, _ *PreparedLandExpectation) {
			mustGit(t, f.root, "update-ref", "-d", r.RecoveryRef)
		}},
		{"malformed", "", func(t *testing.T, f preparedFixture, r PreparedLandReceipt, _ *PreparedLandExpectation) {
			path, err := PreparedLandReceiptPath(f.root, r.ReceiptID, nil)
			if err != nil {
				t.Fatal(err)
			}
			if err = os.WriteFile(path, []byte("{malformed"), 0o644); err != nil {
				t.Fatal(err)
			}
		}},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			f := newPreparedFixture(t, "feature.txt")
			r, prep, obs := prepareCandidate(t, f)
			if !prep.OK {
				t.Fatalf("prepare: %+v", prep)
			}
			want := preparedWant(f, r)
			tc.alter(t, f, r, &want)
			before := strings.TrimSpace(mustGit(t, f.root, "rev-parse", "refs/heads/main"))
			v, p := obs.verify, obs.prospective
			got := AcceptPreparedLand(f.root, f.wt, want, nil)
			if got.OK || got.Code != LandResultPreparedMismatch || !got.Preserved {
				t.Fatalf("altered %s accepted: %+v", tc.name, got)
			}
			if tc.wantDetail != "" && got.Detail != tc.wantDetail {
				t.Fatalf("mismatch detail = %q, want %q", got.Detail, tc.wantDetail)
			}
			if got.CommitSHA != "" {
				t.Fatalf("altered %s returned commit SHA %q", tc.name, got.CommitSHA)
			}
			if after := strings.TrimSpace(mustGit(t, f.root, "rev-parse", "refs/heads/main")); after != before {
				t.Fatalf("%s moved ref %s -> %s", tc.name, before, after)
			}
			if obs.verify != v || obs.prospective != p {
				t.Fatalf("%s reran verification", tc.name)
			}
		})
	}
}

func TestAcceptPreparedLandStaleParentRequiresReprepareWithoutRetry(t *testing.T) {
	f := newPreparedFixture(t, "feature.txt")
	r, prep, obs := prepareCandidate(t, f)
	if !prep.OK {
		t.Fatalf("prepare: %+v", prep)
	}
	if err := os.WriteFile(filepath.Join(f.root, "peer.txt"), []byte("peer\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	mustGit(t, f.root, "add", "peer.txt")
	mustGit(t, f.root, "commit", "-q", "-m", "peer")
	peer := strings.TrimSpace(mustGit(t, f.root, "rev-parse", "refs/heads/main"))
	cas := 0
	git := func(root string, args []string) (int, string) {
		if len(args) > 0 && args[0] == "update-ref" {
			cas++
		}
		return defaultGit(root, args)
	}
	v, p := obs.verify, obs.prospective
	got := AcceptPreparedLand(f.root, f.wt, preparedWant(f, r), git)
	if got.OK || got.Code != LandResultPreparedReprepare || !got.Preserved {
		t.Fatalf("stale result: %+v", got)
	}
	if cas != 0 {
		t.Fatalf("stale accept attempted %d CAS operations", cas)
	}
	if after := strings.TrimSpace(mustGit(t, f.root, "rev-parse", "refs/heads/main")); after != peer {
		t.Fatalf("peer ref moved: %s", after)
	}
	if obs.verify != v || obs.prospective != p {
		t.Fatal("stale accept reran verification")
	}
}

func TestAcceptPreparedLandLostCASRequiresReprepareWithoutRetry(t *testing.T) {
	f := newPreparedFixture(t, "feature.txt")
	r, prep, obs := prepareCandidate(t, f)
	if !prep.OK {
		t.Fatalf("prepare: %+v", prep)
	}

	mustGit(t, f.root, "checkout", "-q", "-b", "peer")
	if err := os.WriteFile(filepath.Join(f.root, "peer.txt"), []byte("peer\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	mustGit(t, f.root, "add", "peer.txt")
	mustGit(t, f.root, "commit", "-q", "-m", "peer")
	peer := strings.TrimSpace(mustGit(t, f.root, "rev-parse", "HEAD"))
	mustGit(t, f.root, "checkout", "-q", "main")

	cas := 0
	git := func(root string, args []string) (int, string) {
		if pos, ok := updateRefPositional(args); ok && len(pos) >= 3 && pos[0] == "refs/heads/main" {
			cas++
			if rc, out := defaultGit(root, []string{"update-ref", "refs/heads/main", peer, f.base}); rc != 0 {
				t.Fatalf("advance peer during CAS window: rc=%d out=%s", rc, out)
			}
		}
		return defaultGit(root, args)
	}
	v, p := obs.verify, obs.prospective
	got := AcceptPreparedLand(f.root, f.wt, preparedWant(f, r), git)
	if got.OK || got.Code != LandResultPreparedReprepare || !got.Preserved {
		t.Fatalf("lost CAS result: %+v", got)
	}
	if cas != 1 {
		t.Fatalf("lost CAS attempted %d target updates, want exactly 1", cas)
	}
	if after := strings.TrimSpace(mustGit(t, f.root, "rev-parse", "refs/heads/main")); after != peer {
		t.Fatalf("peer ref moved: got=%s want=%s", after, peer)
	}
	if obs.verify != v || obs.prospective != p {
		t.Fatal("lost CAS rebuilt or reran verification")
	}
}

func TestPrepareProspectiveLandPreservesCoreLockGuard(t *testing.T) {
	f := newPreparedFixture(t, "internal/adjudicator/prepared_land_probe.go")
	before := strings.TrimSpace(mustGit(t, f.root, "rev-parse", "refs/heads/main"))
	r, got, _ := prepareCandidate(t, f)
	if got.OK || r.ReceiptID != "" {
		t.Fatalf("core-lock path prepared: receipt=%+v result=%+v", r, got)
	}
	if after := strings.TrimSpace(mustGit(t, f.root, "rev-parse", "refs/heads/main")); after != before {
		t.Fatalf("core-lock refusal moved ref")
	}
}

func TestAcceptPreparedLandFreshAdmissionPreservesRootState(t *testing.T) {
	tests := []struct {
		name   string
		mutate func(*testing.T, preparedFixture) string
		check  func(*testing.T, preparedFixture)
	}{
		{
			name: "root-owned path dirt",
			mutate: func(t *testing.T, f preparedFixture) string {
				path := filepath.Join(f.root, filepath.FromSlash(f.rel))
				if err := os.WriteFile(path, []byte("root-owned wip\n"), 0o644); err != nil {
					t.Fatal(err)
				}
				return strings.TrimSpace(mustGit(t, f.root, "rev-parse", "refs/heads/main"))
			},
			check: func(t *testing.T, f preparedFixture) {
				got, err := os.ReadFile(filepath.Join(f.root, filepath.FromSlash(f.rel)))
				if err != nil || string(got) != "root-owned wip\n" {
					t.Fatalf("root WIP was not preserved: bytes=%q err=%v", got, err)
				}
			},
		},
		{
			name: "root switched branch",
			mutate: func(t *testing.T, f preparedFixture) string {
				mustGit(t, f.root, "checkout", "-q", "-b", "peer-branch")
				return strings.TrimSpace(mustGit(t, f.root, "rev-parse", "refs/heads/main"))
			},
			check: func(t *testing.T, f preparedFixture) {
				if branch := strings.TrimSpace(mustGit(t, f.root, "branch", "--show-current")); branch != "peer-branch" {
					t.Fatalf("root branch changed: got %q", branch)
				}
			},
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			f := newPreparedFixture(t, "feature.txt")
			r, prep, obs := prepareCandidate(t, f)
			if !prep.OK {
				t.Fatalf("prepare: %+v", prep)
			}
			before := tc.mutate(t, f)
			v, p := obs.verify, obs.prospective
			got := AcceptPreparedLand(f.root, f.wt, preparedWant(f, r), nil)
			if got.OK || !got.Preserved {
				t.Fatalf("fresh admission change accepted: %+v", got)
			}
			if after := strings.TrimSpace(mustGit(t, f.root, "rev-parse", "refs/heads/main")); after != before {
				t.Fatalf("fresh refusal moved main: before=%s after=%s", before, after)
			}
			if obs.verify != v || obs.prospective != p {
				t.Fatal("fresh refusal reran verification")
			}
			tc.check(t, f)
		})
	}
}
func TestPreparedLandRejectsNonContainedPathsBeforeRefMovement(t *testing.T) {
	absolute := filepath.Join(t.TempDir(), "absolute-outside.txt")
	for _, bad := range []string{`..\outside`, "../outside", absolute, `C:foo`, "bad\x00path"} {
		name := strings.ReplaceAll(strings.ReplaceAll(bad, `\`, "_"), "/", "_")
		t.Run("prepare_"+name, func(t *testing.T) {
			f := newPreparedFixture(t, "feature.txt")
			before := strings.TrimSpace(mustGit(t, f.root, "rev-parse", "refs/heads/main"))
			prospective := 0
			r, got := PrepareProspectiveLand(f.root, f.wt, f.base, f.msg, []string{bad}, f.binding,
				func(string) (bool, string) { return true, "verified" },
				func(string, error) Result { prospective++; return Result{OK: true} }, nil)
			if got.OK || r.ReceiptID != "" {
				t.Fatalf("invalid path %q prepared: receipt=%+v result=%+v", bad, r, got)
			}
			if prospective != 0 {
				t.Fatalf("invalid path %q reached prospective verifier", bad)
			}
			if after := strings.TrimSpace(mustGit(t, f.root, "rev-parse", "refs/heads/main")); after != before {
				t.Fatalf("invalid prepare path %q moved ref", bad)
			}
		})
		t.Run("accept_"+name, func(t *testing.T) {
			f := newPreparedFixture(t, "feature.txt")
			r, prep, obs := prepareCandidate(t, f)
			if !prep.OK {
				t.Fatalf("prepare: %+v", prep)
			}
			want := preparedWant(f, r)
			want.Paths = []string{bad}
			before := strings.TrimSpace(mustGit(t, f.root, "rev-parse", "refs/heads/main"))
			v, p := obs.verify, obs.prospective
			got := AcceptPreparedLand(f.root, f.wt, want, nil)
			if got.OK || got.Code != LandResultPreparedMismatch || !got.Preserved {
				t.Fatalf("invalid accept path %q result=%+v", bad, got)
			}
			if after := strings.TrimSpace(mustGit(t, f.root, "rev-parse", "refs/heads/main")); after != before {
				t.Fatalf("invalid accept path %q moved ref", bad)
			}
			if obs.verify != v || obs.prospective != p {
				t.Fatalf("invalid accept path %q reran verification", bad)
			}
		})
	}
}

func TestAcceptPreparedLandSupportsSpacedPathWithDisjointRootWIP(t *testing.T) {
	f := newPreparedFixture(t, "dir/file with spaces.txt")
	r, prep, obs := prepareCandidate(t, f)
	if !prep.OK {
		t.Fatalf("prepare spaced path: %+v", prep)
	}
	disjoint := filepath.Join(f.root, "unrelated-root-wip.txt")
	if err := os.WriteFile(disjoint, []byte("preserve unrelated wip\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	v, p := obs.verify, obs.prospective
	got := AcceptPreparedLand(f.root, f.wt, preparedWant(f, r), nil)
	if !got.OK || !got.Committed {
		t.Fatalf("accept spaced path with disjoint root WIP: %+v", got)
	}
	if obs.verify != v || obs.prospective != p {
		t.Fatal("accept reran verification")
	}
	landed, err := os.ReadFile(filepath.Join(f.root, "dir", "file with spaces.txt"))
	if err != nil || string(landed) != "candidate bytes\n" {
		t.Fatalf("spaced path did not land exactly: bytes=%q err=%v", landed, err)
	}
	wip, err := os.ReadFile(disjoint)
	if err != nil || string(wip) != "preserve unrelated wip\n" {
		t.Fatalf("disjoint root WIP was not preserved: bytes=%q err=%v", wip, err)
	}
}

func TestPrepareProspectiveLandCoreLockRejectsProtectedPathAfterOrdinaryPath(t *testing.T) {
	f := newPreparedFixture(t, "aaa-ordinary.txt")
	protected := "internal/adjudicator/prepared_land_second.go"
	target := filepath.Join(f.wt, filepath.FromSlash(protected))
	if err := os.MkdirAll(filepath.Dir(target), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(target, []byte("package adjudicator\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	before := strings.TrimSpace(mustGit(t, f.root, "rev-parse", "refs/heads/main"))
	r, got := PrepareProspectiveLand(f.root, f.wt, f.base, f.msg,
		[]string{f.rel, protected}, f.binding,
		func(string) (bool, string) { return true, "verified" },
		func(string, error) Result { return Result{OK: true} }, nil)
	if got.OK || r.ReceiptID != "" {
		t.Fatalf("multi-path core-lock candidate prepared: receipt=%+v result=%+v", r, got)
	}
	if after := strings.TrimSpace(mustGit(t, f.root, "rev-parse", "refs/heads/main")); after != before {
		t.Fatalf("multi-path core-lock refusal moved ref: before=%s after=%s", before, after)
	}
}

func rewritePrepared(t *testing.T, f preparedFixture, r PreparedLandReceipt, mutate func(*PreparedLandReceipt)) {
	t.Helper()
	path, err := PreparedLandReceiptPath(f.root, r.ReceiptID, nil)
	if err != nil {
		t.Fatal(err)
	}
	raw, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	var stored PreparedLandReceipt
	if err = json.Unmarshal(raw, &stored); err != nil {
		t.Fatal(err)
	}
	mutate(&stored)
	raw, err = json.Marshal(stored)
	if err != nil {
		t.Fatal(err)
	}
	if err = os.WriteFile(path, append(raw, '\n'), 0o644); err != nil {
		t.Fatal(err)
	}
}

func localizePreparedFixture(t *testing.T, f preparedFixture) string {
	t.Helper()
	dotGit := filepath.Join(f.wt, ".git")
	raw, err := os.ReadFile(dotGit)
	if err != nil {
		t.Fatal(err)
	}
	pointer := strings.TrimSpace(string(raw))
	original, ok := strings.CutPrefix(pointer, "gitdir:")
	if !ok {
		t.Fatalf("unexpected worktree .git pointer %q", pointer)
	}
	original = strings.TrimSpace(original)
	if !filepath.IsAbs(original) {
		original = filepath.Join(f.wt, original)
	}
	original = filepath.Clean(original)

	localized := filepath.Join(f.wt, ".gitdir")
	if err := os.CopyFS(localized, os.DirFS(filepath.Join(f.root, ".git"))); err != nil {
		t.Fatal(err)
	}
	for _, name := range []string{"HEAD", "index"} {
		data, err := os.ReadFile(filepath.Join(original, name))
		if err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(localized, name), data, 0o644); err != nil {
			t.Fatal(err)
		}
	}
	if err := os.WriteFile(filepath.Join(localized, "original_gitdir"), []byte(original+"\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(dotGit, []byte("gitdir: .gitdir\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	return original
}

type preparedSyncRecoveryFixture struct {
	preparedFixture
	receipt     PreparedLandReceipt
	expect      PreparedLandExpectation
	git         GitRunner
	updateRefs  *int
	commitTrees *int
	peerPath    string
	peerBytes   string
}

func newPreparedSyncRecoveryFixture(t *testing.T, rel string) preparedSyncRecoveryFixture {
	t.Helper()
	f := newPreparedFixture(t, rel)
	receipt, prep, _ := prepareCandidate(t, f)
	if !prep.OK || prep.Code != LandResultPrepared {
		t.Fatalf("prepare: %+v", prep)
	}
	peerPath := filepath.Join(f.root, "peer-wip.txt")
	peerBytes := "unrelated peer WIP\n"
	if err := os.WriteFile(peerPath, []byte(peerBytes), 0o644); err != nil {
		t.Fatal(err)
	}
	updateRefs, commitTrees := 0, 0
	git := func(root string, args []string) (int, string) {
		if len(args) > 0 {
			switch args[0] {
			case "update-ref":
				updateRefs++
			case "commit-tree":
				commitTrees++
			}
		}
		return defaultGit(root, args)
	}
	lock := filepath.Join(f.root, ".git", "index.lock")
	if err := os.WriteFile(lock, nil, 0o644); err != nil {
		t.Fatal(err)
	}
	first := AcceptPreparedLand(f.root, f.wt, preparedWant(f, receipt), git, WithLeasedGlobs([]string{f.rel}))
	if err := os.Remove(lock); err != nil {
		t.Fatal(err)
	}
	if !first.OK || !first.Committed || first.Code != LandResultLandedSyncIncomplete ||
		first.SharedSync == nil || first.SharedSync.Status != SharedSyncIncomplete {
		t.Fatalf("first accept must land but fail shared sync: %+v", first)
	}
	if got := strings.TrimSpace(mustGit(t, f.root, "rev-parse", receipt.TargetRef)); got != receipt.CandidateSHA {
		t.Fatalf("target after first accept = %s, want %s", got, receipt.CandidateSHA)
	}
	if updateRefs != 1 || commitTrees != 0 {
		t.Fatalf("first accept mutations: update-ref=%d commit-tree=%d", updateRefs, commitTrees)
	}
	return preparedSyncRecoveryFixture{
		preparedFixture: f,
		receipt:         receipt,
		expect:          preparedWant(f, receipt),
		git:             git,
		updateRefs:      &updateRefs,
		commitTrees:     &commitTrees,
		peerPath:        peerPath,
		peerBytes:       peerBytes,
	}
}

// fak-test:runtime integration est=20s lane=optin
func TestAcceptPreparedLandResumesSharedSyncAfterCAS(t *testing.T) {
	f := newPreparedSyncRecoveryFixture(t, "feature.txt")
	got := AcceptPreparedLand(f.root, f.wt, f.expect, f.git, WithLeasedGlobs([]string{f.rel}))
	if !got.OK || !got.Committed || got.Code != LandResultSuccess ||
		got.SharedSync == nil || got.SharedSync.Status != SharedSyncSynced {
		t.Fatalf("resumed accept: %+v", got)
	}
	if *f.updateRefs != 1 || *f.commitTrees != 0 {
		t.Fatalf("resume repeated commit/ref mutation: update-ref=%d commit-tree=%d", *f.updateRefs, *f.commitTrees)
	}
	if got.CommitSHA != f.receipt.CandidateSHA {
		t.Fatalf("resume commit = %s, want sealed candidate %s", got.CommitSHA, f.receipt.CandidateSHA)
	}
	assertRootMatchesHead(t, f.root, []string{f.rel})
	if peer, err := os.ReadFile(f.peerPath); err != nil || string(peer) != f.peerBytes {
		t.Fatalf("unrelated peer WIP changed: %q err=%v", peer, err)
	}
}

// fak-test:runtime integration est=50s lane=optin
func TestAcceptPreparedLandResumeRejectsForeignSealedState(t *testing.T) {
	t.Run("sealed path edit", func(t *testing.T) {
		f := newPreparedSyncRecoveryFixture(t, "feature.txt")
		const foreign = "foreign sealed-path edit\n"
		if err := os.WriteFile(filepath.Join(f.root, f.rel), []byte(foreign), 0o644); err != nil {
			t.Fatal(err)
		}
		got := AcceptPreparedLand(f.root, f.wt, f.expect, f.git, WithLeasedGlobs([]string{f.rel}))
		if got.OK {
			t.Fatalf("foreign sealed-path edit accepted: %+v", got)
		}
		if *f.updateRefs != 1 || *f.commitTrees != 0 {
			t.Fatalf("ref/commit changed on refusal: update-ref=%d commit-tree=%d", *f.updateRefs, *f.commitTrees)
		}
		bytes, err := os.ReadFile(filepath.Join(f.root, f.rel))
		if err != nil || string(bytes) != foreign {
			t.Fatalf("foreign edit changed: %q err=%v", bytes, err)
		}
	})

	t.Run("assume-unchanged hidden edit", func(t *testing.T) {
		f := newPreparedSyncRecoveryFixture(t, "base.txt")
		mustGit(t, f.root, "update-index", "--assume-unchanged", "--", f.rel)
		const foreign = "foreign bytes hidden by assume-unchanged\n"
		if err := os.WriteFile(filepath.Join(f.root, f.rel), []byte(foreign), 0o644); err != nil {
			t.Fatal(err)
		}
		got := AcceptPreparedLand(f.root, f.wt, f.expect, f.git, WithLeasedGlobs([]string{f.rel}))
		if got.OK {
			t.Fatalf("assume-unchanged foreign edit accepted: %+v", got)
		}
		if *f.updateRefs != 1 || *f.commitTrees != 0 {
			t.Fatalf("ref/commit changed on refusal: update-ref=%d commit-tree=%d", *f.updateRefs, *f.commitTrees)
		}
		bytes, err := os.ReadFile(filepath.Join(f.root, f.rel))
		if err != nil || string(bytes) != foreign {
			t.Fatalf("hidden foreign edit changed: %q err=%v", bytes, err)
		}
	})

	t.Run("target moved", func(t *testing.T) {
		f := newPreparedSyncRecoveryFixture(t, "feature.txt")
		moved := strings.TrimSpace(mustGit(t, f.root, "commit-tree", f.receipt.TreeSHA,
			"-p", f.receipt.CandidateSHA, "-m", "peer target move"))
		mustGit(t, f.root, "update-ref", f.receipt.TargetRef, moved, f.receipt.CandidateSHA)
		got := AcceptPreparedLand(f.root, f.wt, f.expect, f.git, WithLeasedGlobs([]string{f.rel}))
		if got.OK {
			t.Fatalf("moved target accepted: %+v", got)
		}
		if *f.updateRefs != 1 || *f.commitTrees != 0 {
			t.Fatalf("accept mutated moved target: update-ref=%d commit-tree=%d", *f.updateRefs, *f.commitTrees)
		}
		if head := strings.TrimSpace(mustGit(t, f.root, "rev-parse", f.receipt.TargetRef)); head != moved {
			t.Fatalf("moved target changed: %s, want %s", head, moved)
		}
	})
}

// TestAcceptPreparedLandAdmitsRenameCandidateCommit pins that CAS admission
// enumerates the SAME path sides prepare recorded: a candidate commit carrying a
// genuine rename (git mv + edit) records BOTH sides in CandidatePaths, and
// accept must not collapse the pair through git's default rename detection.
// Before the --no-renames fix this refused with prepared-land-mismatch /
// "prepared candidate changed-path set mismatch".
func TestAcceptPreparedLandAdmitsRenameCandidateCommit(t *testing.T) {
	root := t.TempDir()
	mustGit(t, root, "init", "-q", "-b", "main")
	mustGit(t, root, "config", "user.email", "prepared@test.invalid")
	mustGit(t, root, "config", "user.name", "Prepared Test")
	mustGit(t, root, "config", "commit.gpgsign", "false")
	// Enough shared content that the move stays above git's 50% similarity floor
	// and rename detection genuinely fires on the candidate diff.
	const source = "alpha\nbravo\ncharlie\ndelta\necho\nfoxtrot\n"
	if err := os.WriteFile(filepath.Join(root, "feature.txt"), []byte(source), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(root, "other.txt"), []byte("one\ntwo\nthree\nfour\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	mustGit(t, root, "add", "feature.txt", "other.txt")
	mustGit(t, root, "commit", "-q", "-m", "base")
	base := strings.TrimSpace(mustGit(t, root, "rev-parse", "refs/heads/main"))

	prep := Prepare(root, "prepared-land-rename", "prepared-land-rename", base, t.TempDir(), nil)
	if !prep.OK {
		t.Fatalf("prepare checkout: %+v", prep)
	}
	wt := prep.Path

	// Genuine rename plus an independent modification of another tracked file.
	if err := os.MkdirAll(filepath.Join(wt, "moved"), 0o755); err != nil {
		t.Fatal(err)
	}
	mustGit(t, wt, "mv", "feature.txt", filepath.Join("moved", "feature.txt"))
	const renamedBytes = "alpha\nbravo-edited\ncharlie\ndelta\necho\nfoxtrot\n"
	if err := os.WriteFile(filepath.Join(wt, "moved", "feature.txt"), []byte(renamedBytes), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(wt, "other.txt"), []byte("one\ntwo\nthree\nfour\nfive\n"), 0o644); err != nil {
		t.Fatal(err)
	}

	msg := filepath.Join(t.TempDir(), "message.txt")
	if err := os.WriteFile(msg, []byte("feat(workerworktree): prepared rename candidate (fak workerworktree)\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	binding := ProspectiveVerificationBinding{Command: "go test ./...", Tags: []string{"unit"}}
	paths := []string{"feature.txt", "moved/feature.txt", "other.txt"}
	r, res := PrepareProspectiveLand(root, wt, base, msg, paths, binding,
		func(string) (bool, string) { return true, "verified" },
		func(string, error) Result { return Result{OK: true} }, nil)
	if !res.OK || res.Code != LandResultPrepared {
		t.Fatalf("prepare rename candidate: %+v", res)
	}
	recorded := map[string]bool{}
	for _, p := range r.CandidatePaths {
		recorded[p] = true
	}
	if !recorded["feature.txt"] || !recorded["moved/feature.txt"] || !recorded["other.txt"] {
		t.Fatalf("prepare did not record both rename sides: %v", r.CandidatePaths)
	}
	// Fixture guard: without rename detection the name list must be strictly
	// shorter than with it; otherwise this test no longer exercises the bug.
	collapsed := strings.Fields(mustGit(t, root, "diff", "--name-only", r.ParentSHA, r.CandidateSHA))
	expanded := strings.Fields(mustGit(t, root, "diff", "--no-renames", "--name-only", r.ParentSHA, r.CandidateSHA))
	if len(collapsed) >= len(expanded) {
		t.Fatalf("fixture lost its rename: collapsed=%d expanded=%d", len(collapsed), len(expanded))
	}

	got := AcceptPreparedLand(root, wt, PreparedLandExpectation{ReceiptID: r.ReceiptID, Paths: paths, Verification: binding}, nil)
	if !got.OK || got.Code != LandResultSuccess || !got.Committed {
		t.Fatalf("accept rename candidate: %+v", got)
	}
	if head := strings.TrimSpace(mustGit(t, root, "rev-parse", "refs/heads/main")); head != r.CandidateSHA {
		t.Fatalf("head=%s candidate=%s", head, r.CandidateSHA)
	}
	landed, err := os.ReadFile(filepath.Join(root, "moved", "feature.txt"))
	if err != nil || string(landed) != renamedBytes {
		t.Fatalf("renamed file did not land exactly: bytes=%q err=%v", landed, err)
	}
	if _, err := os.Lstat(filepath.Join(root, "feature.txt")); !os.IsNotExist(err) {
		t.Fatalf("rename source still present after landing: %v", err)
	}
}
