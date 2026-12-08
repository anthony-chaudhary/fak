package workerworktree

import (
	"bytes"
	"context"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
	"time"
)

// fakeGit records every (root, args) call and replies from a per-verb queue or a
// default, mirroring the Python FakeGit so the whole prepare→land→reap path is
// exercised without a real repo.
type fakeGit struct {
	calls   [][]string
	replies map[string][](struct {
		rc  int
		out string
	})
	byVerb map[string]struct {
		rc  int
		out string
	}
	def struct {
		rc  int
		out string
	}
	envCalls [][]string        // args of calls made through the env-aware runner
	lastEnv  map[string]string // env overlay of the most recent env-aware call
}

func newFakeGit() *fakeGit {
	return &fakeGit{byVerb: map[string]struct {
		rc  int
		out string
	}{}}
}

func (f *fakeGit) reply(verb string, rc int, out string) *fakeGit {
	f.byVerb[verb] = struct {
		rc  int
		out string
	}{rc, out}
	return f
}

// replyOnce enqueues a single-use reply for verb, consumed before byVerb; chained
// calls sequence responses so a test can model state that CHANGES between calls —
// e.g. HEAD moving after a lost CAS, then holding still for the retry (#3570).
func (f *fakeGit) replyOnce(verb string, rc int, out string) *fakeGit {
	if f.replies == nil {
		f.replies = map[string][](struct {
			rc  int
			out string
		}){}
	}
	f.replies[verb] = append(f.replies[verb], struct {
		rc  int
		out string
	}{rc, out})
	return f
}

// replyLandDiff models the three diff reads a path-scoped land performs: the
// declared-path admission list, the patch itself, then the whole diff name list.
func replyLandDiff(g *fakeGit, declaredNames, patch, allNames string) *fakeGit {
	return g.
		replyOnce("diff", 0, declaredNames).
		replyOnce("diff", 0, patch).
		replyOnce("diff", 0, allNames)
}

func gitVerb(args []string) string {
	for i := 0; i < len(args); i++ {
		if args[i] == "-c" && i+1 < len(args) {
			i++
			continue
		}
		return args[i]
	}
	if len(args) > 0 {
		return args[0]
	}
	return ""
}

func stripGlobalFlags(c []string) []string {
	i := 0
	for i < len(c) {
		if c[i] == "-c" && i+1 < len(c) {
			i += 2
			continue
		}
		break
	}
	return c[i:]
}

func (f *fakeGit) run(root string, args []string) (int, string) {
	f.calls = append(f.calls, append([]string{}, args...))
	verb := gitVerb(args)
	if queue := f.replies[verb]; len(queue) > 0 {
		r := queue[0]
		f.replies[verb] = queue[1:]
		return r.rc, r.out
	}
	if r, ok := f.byVerb[verb]; ok {
		return r.rc, r.out
	}
	return f.def.rc, f.def.out
}

// runEnv is the GitEnvRunner face of the same fake: it records the overlay env and
// the args, and replies from the same per-verb table (single-use queue first, like
// run) so an isolated-land sequence (read-tree/apply/write-tree/commit-tree) is
// stubbed exactly like a plain call — including a retry whose re-apply behaves
// differently from the first apply (#3570).
func (f *fakeGit) runEnv(root string, env map[string]string, args []string) (int, string) {
	f.envCalls = append(f.envCalls, append([]string{}, args...))
	f.lastEnv = env
	verb := gitVerb(args)
	// Recovery anchors are an added side effect of isolated landing. Keep legacy
	// CAS response queues scoped to trunk update-ref calls.
	if len(args) > 1 && verb == "update-ref" && args[1] == "--create-reflog" {
		return 0, ""
	}
	if queue := f.replies[verb]; len(queue) > 0 {
		r := queue[0]
		f.replies[verb] = queue[1:]
		return r.rc, r.out
	}
	if r, ok := f.byVerb[verb]; ok {
		return r.rc, r.out
	}
	return f.def.rc, f.def.out
}

func (f *fakeGit) envCallsWithPrefix(prefix ...string) [][]string {
	saved := f.calls
	f.calls = f.envCalls
	out := f.callsWithPrefix(prefix...)
	f.calls = saved
	return out
}

func (f *fakeGit) callsWithPrefix(prefix ...string) [][]string {
	var out [][]string
	for _, raw := range f.calls {
		c := raw
		if len(prefix) > 0 && prefix[0] != "-c" {
			c = stripGlobalFlags(raw)
		}
		if len(c) < len(prefix) {
			continue
		}
		match := true
		for i, p := range prefix {
			if c[i] != p {
				match = false
				break
			}
		}
		if match {
			out = append(out, raw)
		}
	}
	return out
}

// updateRefPositional strips `update-ref` and leading reflog/no-deref flags so
// test assertions can inspect `<ref> <new> [<old>]` regardless of `-m` attribution.
func updateRefPositional(args []string) ([]string, bool) {
	c := stripGlobalFlags(args)
	if len(c) == 0 || c[0] != "update-ref" {
		return nil, false
	}
	i := 1
	for i < len(c) {
		switch c[i] {
		case "-m":
			i += 2
		case "--create-reflog", "--no-deref":
			i++
		default:
			if strings.HasPrefix(c[i], "-") {
				return nil, false
			}
			return c[i:], true
		}
	}
	return nil, false
}

func (f *fakeGit) trunkCASCalls(target string) [][]string {
	var out [][]string
	for _, raw := range f.calls {
		if pos, ok := updateRefPositional(raw); ok && len(pos) >= 1 && pos[0] == target {
			out = append(out, pos)
		}
	}
	return out
}

func contains(args []string, want string) bool {
	for _, a := range args {
		if a == want {
			return true
		}
	}
	return false
}

// ---- pure planners -------------------------------------------------------- //

func TestDirNameIsOneFlatSafeSegment(t *testing.T) {
	name := DirName("tools", "3168")
	if !strings.HasPrefix(name, "fak-worker-wt-tools-") {
		t.Fatalf("dir name %q missing marker/lane prefix", name)
	}
	if strings.ContainsAny(name, "/\\") {
		t.Fatalf("dir name %q is not a flat segment", name)
	}
}

func TestHostileKeyCannotEscapeRoot(t *testing.T) {
	name := DirName("tools", "../../etc/passwd")
	if strings.Contains(name, "/") || strings.Contains(name, "..") {
		t.Fatalf("hostile key leaked into dir name %q", name)
	}
}

func TestOddLaneIsSanitised(t *testing.T) {
	name := DirName("a/b lane", "k")
	if strings.Contains(name, "/") || strings.Contains(name, " ") {
		t.Fatalf("odd lane not sanitised: %q", name)
	}
}

func TestDistinctKeysDistinctDirs(t *testing.T) {
	if DirName("tools", "1") == DirName("tools", "2") {
		t.Fatal("distinct keys must yield distinct dirs")
	}
}

func TestPathUnderExplicitRoot(t *testing.T) {
	root := filepath.FromSlash("/tmp/wtroot")
	p := Path("gateway", "42", root)
	if filepath.Dir(p) != filepath.Clean(root) {
		t.Fatalf("path %q not under explicit root %q", p, root)
	}
	if !strings.HasPrefix(filepath.Base(p), "fak-worker-wt-gateway-") {
		t.Fatalf("path base %q missing marker", filepath.Base(p))
	}
}

func TestDefaultRootHonoursEnv(t *testing.T) {
	custom := filepath.FromSlash("/custom/wt")
	t.Setenv(WorktreeRootEnv, custom)
	if got := DefaultRoot(); got != custom {
		t.Fatalf("DefaultRoot = %q, want %q", got, custom)
	}
}

func TestDefaultRootOSPreferences(t *testing.T) {
	tempDir := func() string { return filepath.FromSlash("/tmp/os-temp") }
	mkEnv := func(vals map[string]string) func(string) string {
		return func(k string) string { return vals[k] }
	}
	if got, want := defaultRootForOS("linux", mkEnv(map[string]string{
		WorktreeRootEnv:            "/override/fleet",
		"FAK_WORKER_WORKTREE_ROOT": "/override/fak",
		"XDG_CACHE_HOME":           "/nvme/xdg",
		"HOME":                     "/home/dev",
	}), tempDir), "/override/fleet"; got != want {
		t.Fatalf("FLEET_WORKER_WORKTREE_ROOT override = %q, want %q", got, want)
	}
	if got, want := defaultRootForOS("linux", mkEnv(map[string]string{
		"FAK_WORKER_WORKTREE_ROOT": "/override/fak",
		"XDG_CACHE_HOME":           "/nvme/xdg",
		"HOME":                     "/home/dev",
	}), tempDir), "/override/fak"; got != want {
		t.Fatalf("FAK_WORKER_WORKTREE_ROOT override = %q, want %q", got, want)
	}
	if got, want := defaultRootForOS("linux", mkEnv(map[string]string{
		"XDG_CACHE_HOME": "/nvme/xdg",
		"HOME":           "/home/dev",
	}), tempDir), filepath.Join("/nvme/xdg", "fak-wt"); got != want {
		t.Fatalf("XDG_CACHE_HOME = %q, want %q", got, want)
	}
	if got, want := defaultRootForOS("darwin", mkEnv(map[string]string{
		"HOME": "/Users/dev",
	}), tempDir), filepath.Join("/Users/dev", ".cache", "fak-wt"); got != want {
		t.Fatalf("HOME fallback = %q, want %q", got, want)
	}
	if got, want := defaultRootForOS("linux", mkEnv(map[string]string{}), tempDir), filepath.Join(tempDir(), "Fleet", "worker-worktrees"); got != want {
		t.Fatalf("tempDir fallback = %q, want %q", got, want)
	}
	if got, want := defaultRootForOS("windows", mkEnv(map[string]string{
		"LOCALAPPDATA":   `C:\Users\dev\AppData\Local`,
		"XDG_CACHE_HOME": "/nvme/xdg",
	}), tempDir), filepath.Join(`C:\Users\dev\AppData\Local`, "Fleet", "worker-worktrees"); got != want {
		t.Fatalf("windows LOCALAPPDATA = %q, want %q", got, want)
	}
}

func TestWorktreeEnvIsolatesBuildIntoWorktree(t *testing.T) {
	t.Setenv("FAK_SHARED_GOCACHE", "")
	wt := filepath.FromSlash("/tmp/wt/fak-worker-wt-tools-abc")
	env := WorktreeEnv(map[string]string{"PATH": "/usr/bin"}, wt)
	if !strings.HasPrefix(env["GOCACHE"], wt) {
		t.Fatalf("GOCACHE %q not inside worktree", env["GOCACHE"])
	}
	if !strings.HasPrefix(env["GOTMPDIR"], wt) {
		t.Fatalf("GOTMPDIR %q not inside worktree", env["GOTMPDIR"])
	}
	if env["DISPATCH_WORKSPACE"] != wt {
		t.Fatalf("DISPATCH_WORKSPACE = %q, want %q", env["DISPATCH_WORKSPACE"], wt)
	}
	if env[WorktreeDirEnv] != wt {
		t.Fatalf("%s = %q, want %q", WorktreeDirEnv, env[WorktreeDirEnv], wt)
	}
	if env["PATH"] != "/usr/bin" {
		t.Fatal("base env not preserved")
	}
}

func TestWorktreeEnvAppendsTrimpath(t *testing.T) {
	wt := filepath.FromSlash("/tmp/wt/fak-worker-wt-trim-abc")
	for _, tc := range []struct {
		name       string
		ambient    string
		base       map[string]string
		noTrimpath string
		want       string
		wantSet    bool
	}{
		{name: "unset", want: "-trimpath", wantSet: true},
		{name: "ambient-appended", ambient: "-mod=mod", want: "-mod=mod -trimpath", wantSet: true},
		{name: "base-wins-over-ambient", ambient: "-mod=mod", base: map[string]string{"GOFLAGS": "-race"}, want: "-race -trimpath", wantSet: true},
		{name: "explicit-false-kept", base: map[string]string{"GOFLAGS": "-trimpath=false"}, want: "-trimpath=false", wantSet: true},
		{name: "ambient-already-trimmed", ambient: "-trimpath"},
		{name: "opt-out", ambient: "-mod=mod", noTrimpath: "1"},
		{name: "base-opt-out", base: map[string]string{"FAK_NO_TRIMPATH": "1", "GOFLAGS": "-race"}, want: "-race", wantSet: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Setenv("GOFLAGS", tc.ambient)
			t.Setenv("FAK_NO_TRIMPATH", tc.noTrimpath)
			env := WorktreeEnv(tc.base, wt)
			got, set := env["GOFLAGS"]
			if set != tc.wantSet || got != tc.want {
				t.Fatalf("GOFLAGS = %q (set=%v), want %q (set=%v)", got, set, tc.want, tc.wantSet)
			}
		})
	}
}

func TestWorktreeEnvDoesNotMutateBase(t *testing.T) {
	base := map[string]string{"PATH": "/usr/bin"}
	WorktreeEnv(base, filepath.FromSlash("/tmp/wt/fak-worker-wt-x-y"))
	if _, ok := base["GOCACHE"]; ok {
		t.Fatal("base env was mutated")
	}
}

// fak-test:runtime fast est=20ms lane=default
func TestWorktreeSharedGoCacheOptIn(t *testing.T) {
	const key = "FAK_SHARED_GOCACHE"
	root := t.TempDir()
	sharedA, sharedB := filepath.Join(root, "shared-a"), filepath.Join(root, "shared-b")
	ptr := func(s string) *string { return &s }
	for _, tc := range []struct {
		name    string
		ambient *string
		base    *string
		shared  string
	}{
		{name: "unset"},
		{name: "empty", ambient: ptr("")},
		{name: "off", ambient: ptr("off")},
		{name: "relative", ambient: ptr("relative-cache")},
		{name: "absolute", ambient: ptr(sharedA), shared: sharedA},
		{name: "base-absolute-wins", ambient: ptr(sharedA), base: ptr(sharedB), shared: sharedB},
		{name: "base-empty-disables", ambient: ptr(sharedA), base: ptr("")},
		{name: "base-off-disables", ambient: ptr(sharedA), base: ptr("off")},
		{name: "base-relative-isolates", ambient: ptr(sharedA), base: ptr("relative-cache")},
		{name: "base-nul-isolates", ambient: ptr(sharedA), base: ptr(sharedB + "\x00")},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Setenv(key, "")
			if tc.ambient == nil {
				if err := os.Unsetenv(key); err != nil {
					t.Fatal(err)
				}
			} else {
				t.Setenv(key, *tc.ambient)
			}
			base := map[string]string{
				"PATH":     "preserved-path",
				"GOCACHE":  filepath.Join(root, "ambient-cache-is-not-opt-in"),
				"GOTMPDIR": filepath.Join(root, "ambient-temp-must-not-leak"),
			}
			if tc.base != nil {
				base[key] = *tc.base
			}
			before := make(map[string]string, len(base))
			for k, v := range base {
				before[k] = v
			}
			for _, name := range []string{"worker-a", "worker-b"} {
				wt := filepath.Join(root, name)
				env := WorktreeEnv(base, wt)
				wantCache := tc.shared
				if wantCache == "" {
					wantCache = filepath.Join(wt, ".gocache")
				}
				if env["GOCACHE"] != wantCache {
					t.Errorf("%s GOCACHE = %q, want %q", name, env["GOCACHE"], wantCache)
				}
				if env["GOTMPDIR"] != filepath.Join(wt, ".gotmp") {
					t.Errorf("%s GOTMPDIR = %q, want private temp", name, env["GOTMPDIR"])
				}
				if env["PATH"] != before["PATH"] || env["DISPATCH_WORKSPACE"] != wt || env[WorktreeDirEnv] != wt {
					t.Errorf("%s unrelated environment or workspace identity changed: %#v", name, env)
				}
			}
			if len(base) != len(before) {
				t.Fatal("WorktreeEnv mutated the base map size")
			}
			for k, v := range before {
				if base[k] != v {
					t.Errorf("WorktreeEnv mutated base[%q]", k)
				}
			}
		})
	}

	t.Run("selected-directories-and-creation-error", func(t *testing.T) {
		wt := t.TempDir()
		shared := filepath.Join(t.TempDir(), "shared-cache")
		t.Setenv(key, shared)
		for attempt := 0; attempt < 2; attempt++ {
			env, err := EnsureBuildDirs(wt)
			if err != nil {
				t.Fatal(err)
			}
			if env["GOCACHE"] != shared || env["GOTMPDIR"] != filepath.Join(wt, ".gotmp") {
				t.Fatalf("selected directories = %#v, want shared cache and private temp", env)
			}
			for _, path := range []string{shared, filepath.Join(wt, ".gotmp")} {
				info, err := os.Stat(path)
				if err != nil || !info.IsDir() {
					t.Fatalf("directory %q: info=%v err=%v", path, info, err)
				}
				if err := os.Remove(path); err != nil {
					t.Fatal(err)
				}
			}
		}
		if err := os.WriteFile(shared, []byte("not a directory"), 0o600); err != nil {
			t.Fatal(err)
		}
		if _, err := EnsureBuildDirs(wt); err == nil || !strings.Contains(err.Error(), "create GOCACHE directory") || !strings.Contains(err.Error(), shared) {
			t.Fatalf("shared cache creation error = %v, want actionable GOCACHE path failure", err)
		}
	})
}

func TestEnsureBuildDirsRecreatesMissingOwnedDirectories(t *testing.T) {
	t.Setenv("FAK_SHARED_GOCACHE", "")
	wt := t.TempDir()
	env, err := EnsureBuildDirs(wt)
	if err != nil {
		t.Fatalf("EnsureBuildDirs: %v", err)
	}
	for _, name := range []string{"GOCACHE", "GOTMPDIR"} {
		info, statErr := os.Stat(env[name])
		if statErr != nil || !info.IsDir() {
			t.Fatalf("%s directory was not recreated: info=%v err=%v", name, info, statErr)
		}
	}
}

func TestEnsureBuildDirsFailsClosedOnCreationError(t *testing.T) {
	t.Setenv("FAK_SHARED_GOCACHE", "")
	wt := t.TempDir()
	gotmp := filepath.Join(wt, ".gotmp")
	if err := os.WriteFile(gotmp, []byte("not a directory"), 0o644); err != nil {
		t.Fatal(err)
	}
	_, err := EnsureBuildDirs(wt)
	if err == nil {
		t.Fatal("EnsureBuildDirs unexpectedly accepted a non-directory GOTMPDIR")
	}
	if detail := err.Error(); !strings.Contains(detail, "create GOTMPDIR directory") || !strings.Contains(detail, gotmp) {
		t.Fatalf("error %q does not identify the failed variable and path", detail)
	}
}

func TestEnsureBuildDirsDoesNotResurrectMissingWorktree(t *testing.T) {
	wt := filepath.Join(t.TempDir(), "reaped-worker")
	_, err := EnsureBuildDirs(wt)
	if err == nil || !strings.Contains(err.Error(), "stat managed worktree") {
		t.Fatalf("missing worktree error = %v, want actionable stat failure", err)
	}
	if _, statErr := os.Stat(wt); !os.IsNotExist(statErr) {
		t.Fatalf("missing worktree was recreated, stat err=%v", statErr)
	}
}

func TestIsWorkerWorktreeOnlyMarkerDirs(t *testing.T) {
	if !IsWorkerWorktree(filepath.FromSlash("/tmp/Fleet/worker-worktrees/fak-worker-wt-tools-deadbeef")) {
		t.Fatal("marker worktree not recognized")
	}
	if IsWorkerWorktree(filepath.FromSlash("/work/fak")) {
		t.Fatal("trunk mis-flagged as worker worktree")
	}
	if IsWorkerWorktree(filepath.FromSlash("/tmp/fak-selfupdate-build-1")) {
		t.Fatal("a foreign scratch worktree mis-flagged as ours")
	}
}

// ---- Prepare -------------------------------------------------------------- //

func TestPrepareDetachedAddAtTrunkHead(t *testing.T) {
	g := newFakeGit().reply("rev-parse", 0, "feedface\n").reply("worktree", 0, "")
	res := Prepare(t.TempDir(), "tools", "3168", "", t.TempDir(), g.run)
	if !res.OK {
		t.Fatalf("prepare failed: %+v", res)
	}
	if res.BaseSHA != "feedface" {
		t.Fatalf("base sha = %q, want feedface", res.BaseSHA)
	}
	adds := g.callsWithPrefix("worktree", "add")
	if len(adds) != 1 {
		t.Fatalf("want 1 worktree add, got %d: %v", len(adds), g.calls)
	}
	add := adds[0]
	if !contains(add, "--detach") {
		t.Fatalf("add must be --detach: %v", add)
	}
	if add[len(add)-1] != "feedface" {
		t.Fatalf("add must pin at resolved sha, got %v", add)
	}
}

func TestPrepareFailOpenWhenHeadUnresolvable(t *testing.T) {
	g := newFakeGit().reply("rev-parse", 127, "")
	res := Prepare(t.TempDir(), "tools", "1", "", t.TempDir(), g.run)
	if res.OK {
		t.Fatal("prepare must fail when HEAD unresolvable")
	}
	if len(g.callsWithPrefix("worktree", "add")) != 0 {
		t.Fatal("fail-open: no worktree add should have been attempted")
	}
}

func TestPrepareExplicitBaseSHASkipsRevParse(t *testing.T) {
	g := newFakeGit().reply("worktree", 0, "")
	res := Prepare(t.TempDir(), "tools", "1", "cafe", t.TempDir(), g.run)
	if !res.OK || res.BaseSHA != "cafe" {
		t.Fatalf("explicit base sha not honored: %+v", res)
	}
	if len(g.callsWithPrefix("rev-parse")) != 0 {
		t.Fatal("rev-parse should be skipped when base sha given")
	}
}

func TestPrepareAddFailureIsFailOpen(t *testing.T) {
	g := newFakeGit().reply("rev-parse", 0, "abc\n").reply("worktree", 1, "fatal: already exists")
	res := Prepare(t.TempDir(), "tools", "1", "", t.TempDir(), g.run)
	if res.OK {
		t.Fatal("add failure must fail open (ok=false)")
	}
	if !strings.Contains(res.Reason, "fail open") {
		t.Fatalf("reason should name fail-open: %q", res.Reason)
	}
}

// ---- Reap ----------------------------------------------------------------- //

func TestReapReapsOnlyMarkerWorktree(t *testing.T) {
	g := newFakeGit().reply("worktree", 0, "")
	res := Reap("/r", "/wt/fak-worker-wt-tools-abc", g.run)
	if !res.OK {
		t.Fatalf("reap of marker worktree failed: %+v", res)
	}
	removes := g.callsWithPrefix("worktree", "remove")
	if len(removes) != 1 || !contains(removes[0], "--force") {
		t.Fatalf("want one forced remove, got %v", g.calls)
	}
	prunes := 0
	for _, c := range g.calls {
		if len(c) == 2 && c[0] == "worktree" && c[1] == "prune" {
			prunes++
		}
	}
	if prunes != 1 {
		t.Fatalf("want a trailing prune, got %v", g.calls)
	}
}

func TestReapRefusesNonWorkerWorktree(t *testing.T) {
	g := newFakeGit()
	res := Reap("/r", filepath.FromSlash("/work/fak"), g.run)
	if res.OK {
		t.Fatal("reap of non-worker worktree must refuse")
	}
	if len(g.calls) != 0 {
		t.Fatalf("must never touch git for a non-worker path, got %v", g.calls)
	}
}

type reapProofFixture struct {
	repo string
	wt   string
	base string
}

func newReapProofFixture(t *testing.T) reapProofFixture {
	t.Helper()
	if _, err := exec.LookPath("git"); err != nil {
		t.Skip("git not on PATH")
	}
	repo := t.TempDir()
	reapProofGit(t, repo, "init", "-q", "-b", "main")
	reapProofGit(t, repo, "config", "user.email", "reap-proof@test")
	reapProofGit(t, repo, "config", "user.name", "reap proof")
	reapProofGit(t, repo, "config", "commit.gpgsign", "false")
	reapProofGit(t, repo, "config", "core.filemode", "true")
	if err := os.WriteFile(filepath.Join(repo, "target.txt"), []byte("base\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(repo, "peer.txt"), []byte("peer base\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	reapProofGit(t, repo, "add", "target.txt", "peer.txt")
	reapProofGit(t, repo, "commit", "-q", "-m", "base")
	base := strings.TrimSpace(reapProofGit(t, repo, "rev-parse", "HEAD"))
	prepared := Prepare(repo, "workerworktree", "9244", base, t.TempDir(), nil)
	if !prepared.OK {
		t.Fatalf("prepare fixture worktree: %+v", prepared)
	}
	return reapProofFixture{repo: repo, wt: prepared.Path, base: base}
}

func reapProofGit(t *testing.T, dir string, args ...string) string {
	t.Helper()
	cmd := exec.Command("git", args...)
	cmd.Dir = dir
	out, err := cmd.CombinedOutput()
	if err != nil {
		t.Fatalf("git %s: %v\n%s", strings.Join(args, " "), err, out)
	}
	return string(out)
}

func writeReapProofFile(t *testing.T, dir, name, content string) {
	t.Helper()
	if err := os.WriteFile(filepath.Join(dir, name), []byte(content), 0o644); err != nil {
		t.Fatal(err)
	}
}

func commitReapProofTrunk(t *testing.T, f reapProofFixture) string {
	t.Helper()
	reapProofGit(t, f.repo, "add", "-A")
	reapProofGit(t, f.repo, "commit", "-q", "-m", "supersession")
	return strings.TrimSpace(reapProofGit(t, f.repo, "rev-parse", "HEAD"))
}

func assertReapProofRefused(t *testing.T, f reapProofFixture, supersededBy string) {
	t.Helper()
	res := ReapChecked(f.repo, f.wt, supersededBy, nil)
	if res.OK || res.Code != ReapCodeProofRefused || !res.Preserved {
		t.Fatalf("unsafe reap proof must be refused and preserved: %+v", res)
	}
	if _, err := os.Stat(f.wt); err != nil {
		t.Fatalf("refused worktree was not preserved: %v", err)
	}
}

func TestReapCheckedAcceptsOnlyByteEquivalentDirtyPaths(t *testing.T) {
	t.Run("matching dirty paths ignore unrelated trunk changes", func(t *testing.T) {
		f := newReapProofFixture(t)
		writeReapProofFile(t, f.wt, "target.txt", "landed\n")
		writeReapProofFile(t, f.repo, "target.txt", "landed\n")
		writeReapProofFile(t, f.repo, "peer.txt", "peer advanced on trunk\n")
		supersededBy := commitReapProofTrunk(t, f)

		res := ReapChecked(f.repo, f.wt, supersededBy, nil)
		if !res.OK || !res.Removed || res.Code != ReapCodeVerifiedWorktreeReaped {
			t.Fatalf("byte-equivalent dirty paths should reap: %+v", res)
		}
		if res.SupersededBy != supersededBy {
			t.Fatalf("supersession = %q, want %q", res.SupersededBy, supersededBy)
		}
	})

	t.Run("content mismatch", func(t *testing.T) {
		f := newReapProofFixture(t)
		writeReapProofFile(t, f.wt, "target.txt", "worker bytes\n")
		writeReapProofFile(t, f.repo, "target.txt", "landed bytes\n")
		assertReapProofRefused(t, f, commitReapProofTrunk(t, f))
	})

	t.Run("mode mismatch", func(t *testing.T) {
		f := newReapProofFixture(t)
		writeReapProofFile(t, f.wt, "target.txt", "landed\n")
		writeReapProofFile(t, f.repo, "target.txt", "landed\n")
		reapProofGit(t, f.repo, "add", "target.txt")
		reapProofGit(t, f.repo, "update-index", "--chmod=+x", "target.txt")
		reapProofGit(t, f.repo, "commit", "-q", "-m", "supersession")
		supersededBy := strings.TrimSpace(reapProofGit(t, f.repo, "rev-parse", "HEAD"))
		assertReapProofRefused(t, f, supersededBy)
	})

	t.Run("symlink mismatch", func(t *testing.T) {
		f := newReapProofFixture(t)
		writeReapProofFile(t, f.wt, "target.txt", "destination")
		if err := os.Remove(filepath.Join(f.repo, "target.txt")); err != nil {
			t.Fatal(err)
		}
		if err := os.Symlink("destination", filepath.Join(f.repo, "target.txt")); err != nil {
			t.Skipf("symlinks unavailable: %v", err)
		}
		assertReapProofRefused(t, f, commitReapProofTrunk(t, f))
	})

	t.Run("missing tracked file", func(t *testing.T) {
		f := newReapProofFixture(t)
		if err := os.Remove(filepath.Join(f.wt, "target.txt")); err != nil {
			t.Fatal(err)
		}
		writeReapProofFile(t, f.repo, "target.txt", "landed\n")
		assertReapProofRefused(t, f, commitReapProofTrunk(t, f))
	})

	t.Run("equivalent untracked path", func(t *testing.T) {
		f := newReapProofFixture(t)
		writeReapProofFile(t, f.wt, "new.txt", "landed\n")
		writeReapProofFile(t, f.repo, "new.txt", "landed\n")
		res := ReapChecked(f.repo, f.wt, commitReapProofTrunk(t, f), nil)
		if !res.OK || !res.Removed || res.Code != ReapCodeVerifiedWorktreeReaped {
			t.Fatalf("equivalent new source should reap: %+v", res)
		}
	})

	for _, tc := range []string{"missing", "different", "executable mismatch", "symlink", "extra", "ignored", "mixed tracked", "literal name"} {
		t.Run("untracked "+tc, func(t *testing.T) {
			f := newReapProofFixture(t)
			name := "new.txt"
			if tc == "literal name" {
				if runtime.GOOS == "windows" {
					t.Skip("Windows filenames cannot contain colon pathspec magic")
				}
				name = ":(exclude)peer.txt"
			}
			writeReapProofFile(t, f.wt, name, "landed\n")
			writeReapProofFile(t, f.repo, name, "landed\n")
			if tc == "missing" {
				_ = os.Remove(filepath.Join(f.repo, name))
				writeReapProofFile(t, f.repo, "peer.txt", "advance\n")
			}
			if tc == "different" {
				writeReapProofFile(t, f.wt, name, "unique work\n")
			}

			if tc == "symlink" {
				if err := os.Remove(filepath.Join(f.wt, name)); err != nil {
					t.Fatal(err)
				}
				if err := os.Symlink("target.txt", filepath.Join(f.wt, name)); err != nil {
					t.Skipf("symlink unavailable: %v", err)
				}
			}
			if tc == "extra" {
				writeReapProofFile(t, f.wt, "unique.txt", "do not lose\n")
			}
			if tc == "ignored" {
				writeReapProofFile(t, f.wt, ".gitignore", "private-artifact\n")
				writeReapProofFile(t, f.repo, ".gitignore", "private-artifact\n")
				writeReapProofFile(t, f.wt, "private-artifact", "do not lose\n")
			}
			if tc == "mixed tracked" {
				writeReapProofFile(t, f.wt, "target.txt", "landed\n")
				writeReapProofFile(t, f.repo, "target.txt", "landed\n")
			}
			var commit string
			if tc == "executable mismatch" {
				reapProofGit(t, f.repo, "add", "-A")
				reapProofGit(t, f.repo, "update-index", "--chmod=+x", "--", name)
				reapProofGit(t, f.repo, "commit", "-q", "-m", "supersession executable mode")
				commit = strings.TrimSpace(reapProofGit(t, f.repo, "rev-parse", "HEAD"))
			} else {
				commit = commitReapProofTrunk(t, f)
			}
			if tc == "mixed tracked" || tc == "literal name" {
				res := ReapChecked(f.repo, f.wt, commit, nil)
				if !res.OK || !res.Removed {
					t.Fatalf("fully proven state refused: %+v", res)
				}
			} else {
				assertReapProofRefused(t, f, commit)
			}
		})
	}
	for _, mutation := range []string{"new path", "deleted path", "changed bytes", "symlink ancestor"} {
		t.Run("during proof "+mutation, func(t *testing.T) {
			f := newReapProofFixture(t)
			if err := os.Mkdir(filepath.Join(f.wt, "nested"), 0o755); err != nil {
				t.Fatal(err)
			}
			if err := os.Mkdir(filepath.Join(f.repo, "nested"), 0o755); err != nil {
				t.Fatal(err)
			}
			writeReapProofFile(t, f.wt, "nested/new.txt", "landed\n")
			writeReapProofFile(t, f.repo, "nested/new.txt", "landed\n")
			commit := commitReapProofTrunk(t, f)
			changed := false
			runner := func(dir string, args []string) (int, string) {
				cmd := exec.Command("git", args...)
				cmd.Dir = dir
				out, err := cmd.CombinedOutput()
				if err != nil {
					if e, ok := err.(*exec.ExitError); ok {
						return e.ExitCode(), string(out)
					}
					return 1, string(out)
				}
				if !changed && len(args) > 0 && args[0] == "hash-object" {
					changed = true
					switch mutation {
					case "new path":
						writeReapProofFile(t, f.wt, "late.txt", "unique\n")
					case "deleted path":
						if err := os.Remove(filepath.Join(f.wt, "nested/new.txt")); err != nil {
							t.Fatal(err)
						}
					case "changed bytes":
						writeReapProofFile(t, f.wt, "nested/new.txt", "unique\n")
					case "symlink ancestor":
						if err := os.Rename(filepath.Join(f.wt, "nested"), filepath.Join(f.wt, "moved")); err != nil {
							t.Fatal(err)
						}
						if err := os.Symlink("moved", filepath.Join(f.wt, "nested")); err != nil {
							t.Skipf("symlink unavailable: %v", err)
						}
					}
				}
				return 0, string(out)
			}
			res := ReapChecked(f.repo, f.wt, commit, runner)
			if !changed || res.OK || !res.Preserved || res.Code != ReapCodeProofRefused {
				t.Fatalf("changed proof must preserve: mutated=%v result=%+v", changed, res)
			}
			if _, err := os.Stat(f.wt); err != nil {
				t.Fatal(err)
			}
		})
	}

	t.Run("missing commit", func(t *testing.T) {
		f := newReapProofFixture(t)
		writeReapProofFile(t, f.wt, "target.txt", "landed\n")
		assertReapProofRefused(t, f, "0000000000000000000000000000000000000000")
	})

	t.Run("commit outside trunk ancestry", func(t *testing.T) {
		f := newReapProofFixture(t)
		writeReapProofFile(t, f.wt, "target.txt", "side bytes\n")
		writeReapProofFile(t, f.repo, "target.txt", "side bytes\n")
		reapProofGit(t, f.repo, "add", "target.txt")
		tree := strings.TrimSpace(reapProofGit(t, f.repo, "write-tree"))
		side := strings.TrimSpace(reapProofGit(t, f.repo, "commit-tree", tree, "-p", f.base, "-m", "side"))
		reapProofGit(t, f.repo, "reset", "--hard", "-q", f.base)
		assertReapProofRefused(t, f, side)
	})
}

// ---- Land ----------------------------------------------------------------- //

func TestExpandLandPathsZeroDeltaSkipsTrackedIntentToAdd(t *testing.T) {
	wt := t.TempDir()
	tracked := filepath.Join(wt, "cmd", "fak", "main.go")
	if err := os.MkdirAll(filepath.Dir(tracked), 0o755); err != nil {
		t.Fatal(err)
	}
	const fenced = "//go:build wip_runtime\n\npackage main\n"
	if err := os.WriteFile(tracked, []byte(fenced), 0o644); err != nil {
		t.Fatal(err)
	}

	var calls [][]string
	git := func(_ string, args []string) (int, string) {
		calls = append(calls, append([]string(nil), args...))
		switch gitVerb(args) {
		case "ls-files":
			if contains(args, "--cached") {
				var tracked strings.Builder
				for i := 0; i < 2_000; i++ {
					tracked.WriteString("cmd/fak/tracked-")
					tracked.WriteString(string(rune('a' + i%26)))
					tracked.WriteString(".go\n")
				}
				return 0, tracked.String()
			}
			return 0, ""
		case "diff":
			return 0, ""
		default:
			return 0, ""
		}
	}

	res := Land("/trunk", wt, "base", "", []string{"cmd/fak/**"}, nil, git)
	if !res.OK || res.Code != LandResultNoOp || res.Applied || res.Committed {
		t.Fatalf("zero-delta declared tree should reach typed no-op: %+v", res)
	}
	got, err := os.ReadFile(tracked)
	if err != nil {
		t.Fatal(err)
	}
	if string(got) != fenced {
		t.Fatalf("clean declared tree was mutated before no-op: got %q, want %q", got, fenced)
	}
	for _, call := range calls {
		if contains(call, "--cached") {
			t.Fatalf("tracked files must not be intent-to-add candidates: %v", call)
		}
		if gitVerb(call) == "add" {
			t.Fatalf("clean tracked tree must not invoke git add -N: %v", call)
		}
	}
}

func TestExpandLandPathsRecursiveGlobAdmission(t *testing.T) {
	t.Run("tracked descendant", func(t *testing.T) {
		g := newFakeGit().
			reply("ls-files", 0, "").
			reply("diff", 0, "cmd/fak/main.go\n")
		got, err := expandLandPaths("/wt", "base", []string{"cmd/fak/**"}, g.run)
		if err != nil {
			t.Fatalf("tracked descendant should match recursive tree: %v", err)
		}
		if len(got) != 1 || got[0] != "cmd/fak/main.go" {
			t.Fatalf("expanded paths = %v, want tracked descendant", got)
		}
		if adds := g.callsWithPrefix("add"); len(adds) != 0 {
			t.Fatalf("tracked descendant must not be intent-to-add: %v", adds)
		}
	})

	t.Run("untracked descendant", func(t *testing.T) {
		g := newFakeGit().
			reply("ls-files", 0, "cmd/fak/new.go\x00"). // ls-files -z is NUL-terminated
			reply("add", 0, "").
			reply("diff", 0, "cmd/fak/new.go\n")
		got, err := expandLandPaths("/wt", "base", []string{"cmd/fak/**"}, g.run)
		if err != nil {
			t.Fatalf("untracked descendant should match recursive tree: %v", err)
		}
		if len(got) != 1 || got[0] != "cmd/fak/new.go" {
			t.Fatalf("expanded paths = %v, want untracked descendant", got)
		}
		adds := g.callsWithPrefix("add", "-N", "--")
		if len(adds) != 1 || !contains(adds[0], "cmd/fak/new.go") {
			t.Fatalf("untracked descendant should be the sole intent-to-add candidate: %v", adds)
		}
	})

	t.Run("out of lane", func(t *testing.T) {
		g := newFakeGit().
			reply("ls-files", 0, "").
			reply("diff", 0, "internal/workerworktree/land.go\n")
		if _, err := expandLandPaths("/wt", "base", []string{"cmd/fak/**"}, g.run); err == nil {
			t.Fatal("nonzero change outside the declared tree must retain partial-land refusal")
		}
	})
}

func TestLandLandsDiffOntoTrunkByPathSignedOff(t *testing.T) {
	// Exercises the shared-index baseline apply+commit mechanics; force both #3619
	// safety gates off (default-ON since #3619) so this fake need not stub them.
	t.Setenv(IsolatedLandEnv, "0")
	t.Setenv(LandReadbackEnv, "0")
	g := replyLandDiff(newFakeGit(), "x\n", "diff --git a/x b/x\n@@\n-old\n+new\n", "x\n").
		reply("apply", 0, "").
		reply("commit", 0, "[main abc] msg")
	res := Land("/trunk", "/wt/fak-worker-wt-tools-abc", "feedface", "/tmp/msg.txt", []string{"x"}, nil, g.run)
	if !res.OK || !res.Committed {
		t.Fatalf("land failed: %+v", res)
	}
	commits := g.callsWithPrefix("commit")
	if len(commits) != 1 {
		t.Fatalf("want one commit, got %v", g.calls)
	}
	c := commits[0]
	if !contains(c, "-s") || !contains(c, "--") || !contains(c, "x") {
		t.Fatalf("commit must be signed-off and path-scoped: %v", c)
	}
}

func TestLandEmptyDiffIsOKButNotCommitted(t *testing.T) {
	g := newFakeGit().reply("diff", 0, "   \n")
	res := Land("/trunk", "/wt/fak-worker-wt-tools-abc", "cafe", "/tmp/msg.txt", nil, nil, g.run)
	if !res.OK || res.Committed {
		t.Fatalf("empty diff should be ok-but-not-committed: %+v", res)
	}
	if len(g.callsWithPrefix("apply")) != 0 || len(g.callsWithPrefix("commit")) != 0 {
		t.Fatalf("no apply/commit on empty diff, got %v", g.calls)
	}
}

func TestLandApplyFailureDoesNotCommit(t *testing.T) {
	t.Setenv(IsolatedLandEnv, "0")
	g := newFakeGit().
		reply("diff", 0, "diff --git a/x b/x\n@@\n-o\n+n\n").
		reply("apply", 1, "error: patch does not apply")
	res := Land("/trunk", "/wt/fak-worker-wt-tools-abc", "cafe", "/tmp/msg.txt", nil, nil, g.run)
	if res.OK || res.Committed {
		t.Fatalf("apply failure must not commit: %+v", res)
	}
	if len(g.callsWithPrefix("commit")) != 0 {
		t.Fatalf("no commit after failed apply, got %v", g.calls)
	}
}

func TestLandBaseSHAIsTheDiffRefNotHead(t *testing.T) {
	t.Setenv(IsolatedLandEnv, "0")
	g := replyLandDiff(newFakeGit(), "x\n", "diff --git a/x b/x\n@@\n-old\n+new\n", "x\n").
		reply("apply", 0, "").
		reply("commit", 0, "[main abc] msg")
	res := Land("/trunk", "/wt/fak-worker-wt-tools-abc", "feedface", "/tmp/msg.txt", []string{"x"}, nil, g.run)
	if !res.Committed {
		t.Fatalf("land should commit: %+v", res)
	}
	diffs := g.callsWithPrefix("diff")
	var contentDiffs [][]string
	for _, call := range diffs {
		if !contains(call, "--name-only") {
			contentDiffs = append(contentDiffs, call)
		}
	}
	if len(contentDiffs) != 1 {
		t.Fatalf("want one content diff call, got %v", g.calls)
	}
	if !contains(contentDiffs[0], "feedface") || contains(contentDiffs[0], "HEAD") {
		t.Fatalf("diff base must be the pinned sha, not HEAD: %v", contentDiffs[0])
	}
}

func TestLandVerifyFailureRefusesToLand(t *testing.T) {
	g := newFakeGit().
		reply("diff", 0, "diff --git a/x b/x\n@@\n-o\n+n\n").
		reply("apply", 0, "").
		reply("commit", 0, "[main abc] msg")
	var seen string
	verify := func(wt string) (bool, string) {
		seen = wt
		return false, "go build ./... : x.go:1: broke"
	}
	res := Land("/trunk", "/wt/fak-worker-wt-tools-abc", "cafe", "/tmp/msg.txt", nil, verify, g.run)
	if res.OK || res.Committed {
		t.Fatalf("failed verify must refuse the land: %+v", res)
	}
	if len(g.callsWithPrefix("apply")) != 0 || len(g.callsWithPrefix("commit")) != 0 {
		t.Fatalf("failed witness runs before apply/commit — nothing lands: %v", g.calls)
	}
	if seen == "" {
		t.Fatal("verify hook should receive the worktree path")
	}
}

func TestLandDiffErrorFailsOpen(t *testing.T) {
	g := newFakeGit().reply("diff", 127, "")
	res := Land("/trunk", "/wt/fak-worker-wt-tools-abc", "cafe", "/tmp/msg.txt", nil, nil, g.run)
	if res.OK {
		t.Fatalf("a diff git error must fail open (ok=false): %+v", res)
	}
	if len(g.callsWithPrefix("apply")) != 0 {
		t.Fatal("no apply after a diff error")
	}
}

// TestLandDerivesMsgFromWorktreeTipWhenNoFile proves the witness-sweep call site
// (which has no pre-written message file) borrows the worker's own commit subject.
func TestLandDerivesMsgFromWorktreeTipWhenNoFile(t *testing.T) {
	t.Setenv(IsolatedLandEnv, "0")
	g := replyLandDiff(newFakeGit(), "x\n", "diff --git a/x b/x\n@@\n-o\n+n\n", "x\n").
		reply("log", 0, "fix(x): resolve thing (#3168) (fak x)\n").
		reply("apply", 0, "").
		reply("commit", 0, "[main abc] msg")
	res := Land("/trunk", "/wt/fak-worker-wt-tools-abc", "cafe", "", []string{"x"}, nil, g.run)
	if !res.Committed {
		t.Fatalf("land with derived message should commit: %+v", res)
	}
	if len(g.callsWithPrefix("log")) == 0 {
		t.Fatalf("empty msg-file should trigger a worktree tip `git log`: %v", g.calls)
	}
	commits := g.callsWithPrefix("commit")
	if len(commits) != 1 || !contains(commits[0], "-F") {
		t.Fatalf("commit must still use -F <derived msg file>: %v", commits)
	}
}

// ---- Land: opt-in post-commit readback (#3547 shared-index race) ---------- //

func TestLandReadbackVerifyPassesWhenTrunkCarriesPaths(t *testing.T) {
	t.Setenv(IsolatedLandEnv, "0")
	t.Setenv(LandReadbackEnv, "1")
	g := replyLandDiff(newFakeGit(), "x\n", "diff --git a/x b/x\n@@\n-old\n+new\n", "x\n").
		reply("apply", 0, "").
		reply("commit", 0, "[main abc] msg").
		reply("rev-parse", 0, "abc123def4567\n").
		reply("diff-tree", 0, "x\n")
	res := Land("/trunk", "/wt/fak-worker-wt-tools-abc", "feedface", "/tmp/msg.txt", []string{"x"}, nil, g.run)
	if !res.OK || !res.Committed {
		t.Fatalf("readback should pass when trunk HEAD carries the intended path: %+v", res)
	}
}

func TestLandReadbackVerifyRefusesWhenPathSweptByRace(t *testing.T) {
	t.Setenv(IsolatedLandEnv, "0")
	t.Setenv(LandReadbackEnv, "1")
	// commit succeeded, but trunk HEAD carries a DIFFERENT file — our `x` was swept
	// into a concurrent commit on the shared index (the #3547 failure).
	g := replyLandDiff(newFakeGit(), "x\n", "diff --git a/x b/x\n@@\n-old\n+new\n", "x\n").
		reply("apply", 0, "").
		reply("commit", 0, "[main abc] msg").
		reply("rev-parse", 0, "deadbeef12345\n").
		reply("diff-tree", 0, "some/other/file.go\n")
	res := Land("/trunk", "/wt/fak-worker-wt-tools-abc", "feedface", "/tmp/msg.txt", []string{"x"}, nil, g.run)
	if res.OK {
		t.Fatalf("readback must refuse a false-success when the intended path is missing: %+v", res)
	}
	if !strings.Contains(res.Reason, "LAND_READBACK_MISMATCH") || !strings.Contains(res.Reason, "3547") {
		t.Fatalf("refusal must name LAND_READBACK_MISMATCH and cite #3547: %q", res.Reason)
	}
}

func TestLandReadbackForcedOffLeavesBaselineUnchanged(t *testing.T) {
	t.Setenv(IsolatedLandEnv, "0")
	t.Setenv(LandReadbackEnv, "0") // explicit off — baseline path
	// A diff-tree that WOULD fail the check must never be consulted when off.
	g := replyLandDiff(newFakeGit(), "x\n", "diff --git a/x b/x\n@@\n-old\n+new\n", "x\n").
		reply("apply", 0, "").
		reply("commit", 0, "[main abc] msg").
		reply("diff-tree", 0, "totally/unrelated.go\n")
	res := Land("/trunk", "/wt/fak-worker-wt-tools-abc", "feedface", "/tmp/msg.txt", []string{"x"}, nil, g.run)
	if !res.OK || !res.Committed {
		t.Fatalf("baseline (readback off) must land regardless of trunk contents: %+v", res)
	}
	if len(g.callsWithPrefix("diff-tree")) != 0 {
		t.Fatalf("readback OFF must not consult diff-tree: %v", g.calls)
	}
}

func TestLandReadbackFailsOpenOnGitError(t *testing.T) {
	t.Setenv(IsolatedLandEnv, "0")
	t.Setenv(LandReadbackEnv, "1")
	// HEAD unreadable — the readback cannot run, so it must NOT manufacture a
	// refusal; the commit's own verdict stands (fail-open, the module invariant).
	g := replyLandDiff(newFakeGit(), "x\n", "diff --git a/x b/x\n@@\n-old\n+new\n", "x\n").
		reply("apply", 0, "").
		reply("commit", 0, "[main abc] msg").
		reply("rev-parse", 127, "")
	res := Land("/trunk", "/wt/fak-worker-wt-tools-abc", "feedface", "/tmp/msg.txt", []string{"x"}, nil, g.run)
	if !res.OK || !res.Committed {
		t.Fatalf("readback must FAIL OPEN on a git error, never refuse: %+v", res)
	}
}

// ---- Land layer 2: isolated-index (#3547) --------------------------------- //

// writeMsg materializes a real commit-message file; the isolated path reads it for
// real (composeSignedMsg), unlike the baseline which lets the fake stub `commit -F`.
func writeMsg(t *testing.T, subject string) string {
	t.Helper()
	p := filepath.Join(t.TempDir(), "msg.txt")
	if err := os.WriteFile(p, []byte(subject+"\n"), 0o644); err != nil {
		t.Fatalf("write msg: %v", err)
	}
	return p
}

// fakeGit stubbing every step of the isolated-land happy path.
func isolatedHappyFake() *fakeGit {
	return newFakeGit().
		reply("symbolic-ref", 0, "refs/heads/main\n").
		reply("rev-parse", 0, "oldhead000\n").
		reply("config", 0, "fak test\n").
		reply("read-tree", 0, "").
		reply("apply", 0, "").
		reply("write-tree", 0, "treeSHA111\n").
		reply("commit-tree", 0, "newc2223334445556667778889990001112223334\n").
		reply("update-ref", 0, "").
		reply("checkout", 0, "")
}

func TestLandIsolatedHappyPathUsesTempIndexAndCASRefUpdate(t *testing.T) {
	g := isolatedHappyFake()
	msg := writeMsg(t, "feat(x): do the thing (fak x)")
	res, handled := landIsolated("/trunk", "/wt", "diff --git a/x b/x\n@@\n-o\n+n\n", msg, []string{"x"}, g.run, g.runEnv)
	if !handled || !res.OK || !res.Committed || !res.Applied {
		t.Fatalf("isolated land should succeed and be handled: handled=%v res=%+v", handled, res)
	}
	if !strings.Contains(res.Reason, "isolated-index") || !strings.Contains(res.Reason, "#3547") {
		t.Fatalf("reason should name the isolated fix: %q", res.Reason)
	}
	// Staging went to a THROWAWAY index, not the shared one.
	if v := g.lastEnv["GIT_INDEX_FILE"]; v == "" {
		t.Fatalf("isolated path must set GIT_INDEX_FILE, env=%v", g.lastEnv)
	}
	// Index seeded from the captured HEAD; the diff staged with --cached (never the worktree).
	if rt := g.envCallsWithPrefix("read-tree", "oldhead000"); len(rt) != 1 {
		t.Fatalf("want one read-tree of captured HEAD, env=%v", g.envCalls)
	}
	if ap := g.envCallsWithPrefix("apply", "--cached"); len(ap) != 1 {
		t.Fatalf("diff must stage with --cached into the temp index, env=%v", g.envCalls)
	}
	// Commit parents the EXACT captured HEAD (stale-base guard).
	ct := g.envCallsWithPrefix("commit-tree")
	if len(ct) != 1 || !contains(ct[0], "-p") || !contains(ct[0], "oldhead000") {
		t.Fatalf("commit-tree must parent captured HEAD: %v", g.envCalls)
	}
	// Branch advanced by a compare-and-swap: new AND old value both pinned.
	ur := g.trunkCASCalls("refs/heads/main")
	if len(ur) != 1 || len(ur[0]) != 3 || !strings.HasPrefix(ur[0][1], "newc222") || ur[0][2] != "oldhead000" {
		t.Fatalf("update-ref must CAS new-over-old-HEAD: %v", g.calls)
	}
	// Shared working tree synced for the landed paths so trunk builders see the change.
	co := g.callsWithPrefix("checkout")
	if len(co) != 1 || !contains(co[0], "x") || !contains(co[0], "--") {
		t.Fatalf("want a path-scoped working-tree sync checkout: %v", g.calls)
	}
	// Detail records the CAS attempts used even on a first-try win (#3570).
	if !strings.Contains(res.Detail, "cas-attempts=1") {
		t.Fatalf("Detail must record attempts used, got %q", res.Detail)
	}
}

func TestLandIsolatedSyncsIntermediatePeerCommits(t *testing.T) {
	// Two ordered diff reads share the per-verb queue: first the pre-CAS
	// candidate-scope fence (declared scope {"x"}), then the post-CAS whole-tree
	// sync that carries the peer path. The fence read is `-z` (NUL-separated), so
	// its reply is a NUL-terminated in-scope name; keeping it inside scope lets the
	// land proceed while the sync read still observes peer.txt.
	g := isolatedHappyFake().
		replyOnce("diff", 0, "x\x00").
		replyOnce("diff", 0, "x\npeer.txt\n").
		reply("status", 0, "")
	msg := writeMsg(t, "feat(x): do the thing (fak x)")
	res, handled := landIsolated("/trunk", "/wt", "diff --git a/x b/x\n@@\n-o\n+n\n", msg, []string{"x"}, "oldhead000", g.run, g.runEnv)
	if !handled || !res.OK || !res.Committed || !res.Applied {
		t.Fatalf("isolated land should succeed: handled=%v res=%+v", handled, res)
	}
	co := g.callsWithPrefix("checkout")
	if len(co) != 1 {
		t.Fatalf("want exactly 1 checkout call, got %d: %v", len(co), co)
	}
	if !contains(co[0], "x") || !contains(co[0], "peer.txt") {
		t.Fatalf("checkout must include both worker path and peer path: %v", co[0])
	}
}

func TestLandIsolatedSkipsConflictedRemotePaths(t *testing.T) {
	// Same ordered reads as the peer-sync case: the pre-CAS fence must see only the
	// in-scope NUL-terminated name, then the post-CAS sync read reports the peer
	// path that the dirty status excludes from the checkout.
	g := isolatedHappyFake().
		replyOnce("diff", 0, "x\x00").
		replyOnce("diff", 0, "x\npeer.txt\n").
		reply("status", 0, " M peer.txt\n")
	msg := writeMsg(t, "feat(x): do the thing (fak x)")
	res, handled := landIsolated("/trunk", "/wt", "diff --git a/x b/x\n@@\n-o\n+n\n", msg, []string{"x"}, "oldhead000", g.run, g.runEnv)
	if !handled || !res.OK || !res.Committed || !res.Applied {
		t.Fatalf("isolated land should succeed: handled=%v res=%+v", handled, res)
	}
	co := g.callsWithPrefix("checkout")
	if len(co) != 1 {
		t.Fatalf("want exactly 1 checkout call, got %d: %v", len(co), co)
	}
	if !contains(co[0], "x") {
		t.Fatalf("checkout must include worker path: %v", co[0])
	}
	if contains(co[0], "peer.txt") {
		t.Fatalf("checkout must NOT include conflicted peer path: %v", co[0])
	}
}

func TestLandSyncsIntermediatePeerCommitsLiveRepo(t *testing.T) {
	if _, err := exec.LookPath("git"); err != nil {
		t.Skip("git not on PATH")
	}
	root := t.TempDir()
	mustGit(t, root, "init", "-q", "-b", "main")
	mustGit(t, root, "config", "user.email", "tester@test")
	mustGit(t, root, "config", "user.name", "tester")
	mustGit(t, root, "config", "commit.gpgsign", "false")

	initFile := filepath.Join(root, "init.txt")
	if err := os.WriteFile(initFile, []byte("init\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	mustGit(t, root, "add", "init.txt")
	mustGit(t, root, "commit", "-q", "-m", "init")
	baseSHA := strings.TrimSpace(mustGit(t, root, "rev-parse", "HEAD"))

	wtRoot := t.TempDir()
	prep := Prepare(root, "lane", "key", baseSHA, wtRoot, nil)
	if !prep.OK {
		t.Fatalf("prepare failed: %+v", prep)
	}
	wtPath := prep.Path

	workerFile := filepath.Join(wtPath, "worker.txt")
	if err := os.WriteFile(workerFile, []byte("worker content\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	mustGit(t, wtPath, "add", "worker.txt")
	mustGit(t, wtPath, "commit", "-q", "-m", "feat: worker file (#12574) (fak workerworktree)")

	peerFile := filepath.Join(root, "peer.txt")
	if err := os.WriteFile(peerFile, []byte("peer content\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	mustGit(t, root, "add", "peer.txt")
	mustGit(t, root, "commit", "-q", "-m", "feat: peer file (#12574) (fak peer)")

	// In the primary trunk working tree, remove peer.txt so it is missing from working tree
	_ = os.Remove(peerFile)
	mustGit(t, root, "checkout", "HEAD", "--", "init.txt")

	if _, err := os.Stat(peerFile); !os.IsNotExist(err) {
		t.Fatalf("precondition: peer.txt should be missing from root before land")
	}

	res := Land(root, wtPath, baseSHA, "", []string{"worker.txt"}, nil, nil)
	if !res.OK || !res.Committed {
		t.Fatalf("land failed: %+v", res)
	}

	rootWorkerFile := filepath.Join(root, "worker.txt")
	if data, err := os.ReadFile(rootWorkerFile); err != nil || string(data) != "worker content\n" {
		t.Fatalf("worker.txt missing or wrong content in root: %v (data=%q)", err, string(data))
	}

	if data, err := os.ReadFile(peerFile); err != nil || string(data) != "peer content\n" {
		t.Fatalf("peer.txt must be synced to trunk root: %v (data=%q)", err, string(data))
	}
}

func TestLandSyncsIntermediatePeerCommitsSkipsConflictedLiveRepo(t *testing.T) {
	if _, err := exec.LookPath("git"); err != nil {
		t.Skip("git not on PATH")
	}
	root := t.TempDir()
	mustGit(t, root, "init", "-q", "-b", "main")
	mustGit(t, root, "config", "user.email", "tester@test")
	mustGit(t, root, "config", "user.name", "tester")
	mustGit(t, root, "config", "commit.gpgsign", "false")

	initFile := filepath.Join(root, "init.txt")
	if err := os.WriteFile(initFile, []byte("init\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	mustGit(t, root, "add", "init.txt")
	mustGit(t, root, "commit", "-q", "-m", "init")
	baseSHA := strings.TrimSpace(mustGit(t, root, "rev-parse", "HEAD"))

	wtRoot := t.TempDir()
	prep := Prepare(root, "lane", "key", baseSHA, wtRoot, nil)
	if !prep.OK {
		t.Fatalf("prepare failed: %+v", prep)
	}
	wtPath := prep.Path

	workerFile := filepath.Join(wtPath, "worker.txt")
	if err := os.WriteFile(workerFile, []byte("worker content\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	mustGit(t, wtPath, "add", "worker.txt")
	mustGit(t, wtPath, "commit", "-q", "-m", "feat: worker file (#12574) (fak workerworktree)")

	peerFile := filepath.Join(root, "peer.txt")
	if err := os.WriteFile(peerFile, []byte("peer content\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	mustGit(t, root, "add", "peer.txt")
	mustGit(t, root, "commit", "-q", "-m", "feat: peer file (#12574) (fak peer)")

	// In the primary trunk working tree, leave local uncommitted edits to peer.txt
	if err := os.WriteFile(peerFile, []byte("local uncommitted edits\n"), 0o644); err != nil {
		t.Fatal(err)
	}

	res := Land(root, wtPath, baseSHA, "", []string{"worker.txt"}, nil, nil)
	if !res.OK || !res.Committed {
		t.Fatalf("land failed: %+v", res)
	}

	rootWorkerFile := filepath.Join(root, "worker.txt")
	if data, err := os.ReadFile(rootWorkerFile); err != nil || string(data) != "worker content\n" {
		t.Fatalf("worker.txt missing or wrong content in root: %v (data=%q)", err, string(data))
	}

	// Conflicted peer.txt must NOT be overwritten
	if data, err := os.ReadFile(peerFile); err != nil || string(data) != "local uncommitted edits\n" {
		t.Fatalf("peer.txt local dirty changes must be preserved: %v (data=%q)", err, string(data))
	}
}

func TestLandIsolatedCandidateVerificationRefusalRequiresReconciliation(t *testing.T) {
	// This test pins the transient verify path: it asserts exactly ONE
	// `worktree add --detach` (the transient candidate) and that verify runs on a
	// `fak-cand-validate-` dir. The kept-checkout pool (db9303d3733) adds a pooled
	// checkout plus side-effect `rev-parse --git-common-dir` calls that the
	// fakeGit's verb-keyed replies conflate with `rev-parse HEAD`, so run under
	// the kill switch — exactly as the pool commit did for the other
	// transient-pinning tests.
	t.Setenv(CandidatePoolEnv, "off")
	g := newFakeGit().
		reply("symbolic-ref", 0, "refs/heads/main\n").
		reply("rev-parse", 0, "oldhead000\n").
		reply("config", 0, "fak test\n").
		reply("read-tree", 0, "").
		reply("apply", 0, "").
		reply("write-tree", 0, "treeSHA111\n").
		reply("commit-tree", 0, "newc2223334445556667778889990001112223334\n").
		reply("worktree", 0, "")
	msg := writeMsg(t, "feat(x): do the thing (fak x)")

	verifyCalled := false
	var verifiedPath string
	failingVerify := func(candPath string) (bool, string) {
		verifyCalled = true
		verifiedPath = candPath
		return false, "syntax error in merged code"
	}

	res, handled := landIsolated("/trunk", "/wt", "diff --git a/x b/x\n@@\n-o\n+n\n", msg, []string{"x"}, failingVerify, g.run, g.runEnv)
	if !handled {
		t.Fatalf("expected handled=true, got %v", handled)
	}
	if res.OK {
		t.Fatalf("expected res.OK=false, got %+v", res)
	}
	if res.Code != LandResultReconciliationRequired || !res.Preserved {
		t.Fatalf("verification refusal must require reconciliation and preserve the worker: %+v", res)
	}
	if !verifyCalled || verifiedPath == "/wt" || !strings.Contains(verifiedPath, "fak-cand-validate-") {
		t.Fatalf("expected verify to be called on isolated candidate dir, called=%v path=%q", verifyCalled, verifiedPath)
	}
	expectedReason := "post-merge compilation verification failed, refusing CAS update: syntax error in merged code"
	if res.Reason != expectedReason {
		t.Fatalf("expected reason %q, got %q", expectedReason, res.Reason)
	}
	if res.RecoveryRef == "" {
		t.Fatalf("verification refusal must retain the anchored recovery ref: %+v", res)
	}

	// CAS update must be refused and update-ref must never be called.
	ur := g.trunkCASCalls("refs/heads/main")
	if len(ur) != 0 {
		t.Fatalf("expected update-ref never to be called, got: %v", ur)
	}

	// Confirm worktree add --detach was called with newCommit (#11978).
	wtAdd := g.callsWithPrefix("worktree", "add", "--detach")
	if len(wtAdd) != 1 || len(stripGlobalFlags(wtAdd[0])) < 5 || !strings.HasPrefix(stripGlobalFlags(wtAdd[0])[4], "newc222") {
		t.Fatalf("expected worktree add --detach <candDir> <newCommit>, got %v", wtAdd)
	}
}

func TestLandIsolatedPostMergeVerificationSuccessProceedsWithCAS(t *testing.T) {
	g := newFakeGit().
		reply("symbolic-ref", 0, "refs/heads/main\n").
		reply("rev-parse", 0, "oldhead000\n").
		reply("config", 0, "fak test\n").
		reply("read-tree", 0, "").
		reply("apply", 0, "").
		reply("write-tree", 0, "treeSHA111\n").
		reply("commit-tree", 0, "newc2223334445556667778889990001112223334\n").
		reply("worktree", 0, "").
		reply("update-ref", 0, "").
		reply("checkout", 0, "") // checkout <newCommit> -- paths
	msg := writeMsg(t, "feat(x): do the thing (fak x)")

	verifyCalled := false
	var verifiedPath string
	passingVerify := func(candPath string) (bool, string) {
		verifyCalled = true
		verifiedPath = candPath
		return true, ""
	}

	res, handled := landIsolated("/trunk", "/wt", "diff --git a/x b/x\n@@\n-o\n+n\n", msg, []string{"x"}, passingVerify, g.run, g.runEnv)
	if !handled || !res.OK {
		t.Fatalf("expected handled=true res.OK=true, got handled=%v res=%+v", handled, res)
	}
	if !verifyCalled || verifiedPath == "/wt" || !strings.Contains(verifiedPath, "fak-cand-validate-") {
		t.Fatalf("expected verify to be called on isolated candidate dir, called=%v path=%q", verifyCalled, verifiedPath)
	}
	ur := g.trunkCASCalls("refs/heads/main")
	if len(ur) != 1 {
		t.Fatalf("expected update-ref to be called once, got: %v", ur)
	}
}

func TestLandIsolatedDisambiguationRefusalRequiresReconciliation(t *testing.T) {
	g := isolatedHappyFake()
	oldRead := readDisambiguation
	oldHas := hasDisambiguationContract
	defer func() {
		readDisambiguation = oldRead
		hasDisambiguationContract = oldHas
	}()
	hasDisambiguationContract = func(context.Context, string, string) (bool, error) { return true, nil }
	reads := 0
	readDisambiguation = stubDisambiguationReader(func(repo, tree string) DisambiguationWitness {
		reads++
		w := DisambiguationWitness{Tree: tree, Fresh: true, SemanticValid: true, CriticalClean: true, Coverage: 100, FamilyCoverage: map[string]float64{"loop": 100}}
		if reads == 3 {
			w.SemanticValid = false
			w.CriticalClean = false
			w.Detail = "post-apply duplicate grounding"
		}
		return w
	})
	res, handled := landIsolated("/repo", "/worker", "diff --git a/tools/concept_disambiguation_scorecard.data/rows-loop-family.json b/tools/concept_disambiguation_scorecard.data/rows-loop-family.json\n@@\n-old\n+new\n", writeMsg(t, "feat: x"), []string{"tools/concept_disambiguation_scorecard.data/rows-loop-family.json"}, g.run, g.runEnv)
	if !handled || res.OK || res.Committed {
		t.Fatalf("post-apply rejection must be handled before a durable commit: handled=%v result=%+v", handled, res)
	}
	if res.Code != LandResultReconciliationRequired || !res.Preserved {
		t.Fatalf("disambiguation refusal must require reconciliation and preserve the worker: %+v", res)
	}
	if res.Path != "/worker" {
		t.Fatalf("disambiguation refusal path = %q, want retained worker path", res.Path)
	}
	if res.Disambiguation.PostApply.Detail == "" || res.Disambiguation.PostApply.SemanticValid {
		t.Fatalf("machine-readable refusal witness missing: %+v", res.Disambiguation)
	}
	if res.Disambiguation.Before.Tree == "" || res.Disambiguation.Worktree.Tree == "" || res.Disambiguation.PostApply.Tree == "" {
		t.Fatalf("all three refusal witnesses must be retained: %+v", res.Disambiguation)
	}
	countVerb := func(verb string) int {
		n := 0
		for _, call := range g.calls {
			if len(call) > 0 && call[0] == verb {
				n++
			}
		}
		return n
	}
	if countVerb("commit-tree") != 0 || countVerb("update-ref") != 0 || countVerb("reset") != 0 || countVerb("checkout") != 0 {
		t.Fatalf("refusal changed trunk/index/worker state: calls=%v", g.calls)
	}
}

func TestLandIsolatedRecoveryRemoteCandidateRefusalRequiresReconciliation(t *testing.T) {
	const (
		root   = "/trunk"
		worker = "/wt"
		diff   = "diff --git a/x b/x\n@@\n-o\n+n\n"
	)
	type outcome struct {
		res     Result
		handled bool
		git     *fakeGit
	}
	tests := []struct {
		name       string
		run        func(*testing.T) outcome
		wantReason string
		wantDetail string
		check      func(*testing.T, Result)
	}{
		{
			name: "recovery anchor publication",
			run: func(t *testing.T) outcome {
				g := isolatedHappyFake()
				anchorFail := func(repo string, env map[string]string, args []string) (int, string) {
					if len(args) > 1 && gitVerb(args) == "update-ref" && args[1] == "--create-reflog" {
						g.envCalls = append(g.envCalls, append([]string{}, args...))
						return 1, "anchor denied"
					}
					return g.runEnv(repo, env, args)
				}
				res, handled := landIsolated(root, worker, diff, writeMsg(t, "fix: anchor"), []string{"x"}, nil, g.run, GitEnvRunner(anchorFail))
				return outcome{res: res, handled: handled, git: g}
			},
			wantReason: "isolated land recovery anchor failed — trunk unchanged",
			wantDetail: "anchor denied",
			check: func(t *testing.T, res Result) {
				if res.RecoveryRef == "" {
					t.Fatalf("anchor refusal must retain the attempted recovery ref: %+v", res)
				}
			},
		},
		{
			name: "required remote recovery witness",
			run: func(t *testing.T) outcome {
				g := isolatedHappyFake().reply("push", 1, "remote offline")
				cfg := newLandConfig([]LandOption{WithRecoveryRemote("origin", true)})
				res, handled := landIsolated(root, worker, diff, writeMsg(t, "fix: remote"), []string{"x"}, nil, g.run, g.runEnv, cfg)
				return outcome{res: res, handled: handled, git: g}
			},
			wantReason: "required remote recovery witness failed — trunk unchanged",
			wantDetail: "remote push failed",
			check: func(t *testing.T, res Result) {
				if res.RecoveryRef == "" || res.RemoteRecovery == nil || res.RemoteRecovery.Witnessed {
					t.Fatalf("remote refusal must retain local and remote recovery evidence: %+v", res)
				}
			},
		},
		{
			name: "candidate checkout",
			run: func(t *testing.T) outcome {
				g := isolatedHappyFake().reply("worktree", 1, "checkout denied")
				res, handled := landIsolated(root, worker, diff, writeMsg(t, "fix: checkout"), []string{"x"}, VerifyHook(func(string) (bool, string) {
					return true, ""
				}), g.run, g.runEnv)
				return outcome{res: res, handled: handled, git: g}
			},
			wantReason: "post-merge compilation verification failed, refusing CAS update: git candidate checkout failed: checkout denied",
			wantDetail: "git candidate checkout failed",
			check: func(t *testing.T, res Result) {
				if res.RecoveryRef == "" {
					t.Fatalf("candidate checkout refusal must retain the recovery ref: %+v", res)
				}
			},
		},
		{
			name: "candidate verification",
			run: func(t *testing.T) outcome {
				g := isolatedHappyFake().reply("worktree", 0, "")
				res, handled := landIsolated(root, worker, diff, writeMsg(t, "fix: verify"), []string{"x"}, VerifyHook(func(string) (bool, string) {
					return false, "candidate build failed"
				}), g.run, g.runEnv)
				return outcome{res: res, handled: handled, git: g}
			},
			wantReason: "post-merge compilation verification failed, refusing CAS update: candidate build failed",
			wantDetail: "candidate build failed",
			check: func(t *testing.T, res Result) {
				if res.RecoveryRef == "" {
					t.Fatalf("candidate verification refusal must retain the recovery ref: %+v", res)
				}
			},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got := tt.run(t)
			if !got.handled || got.res.OK || got.res.Applied || got.res.Committed {
				t.Fatalf("pre-CAS refusal must be terminal without a land: handled=%v result=%+v", got.handled, got.res)
			}
			if got.res.Code != LandResultReconciliationRequired || !got.res.Preserved {
				t.Fatalf("pre-CAS refusal must require reconciliation and preserve the worker: %+v", got.res)
			}
			if got.res.Reason != tt.wantReason || !strings.Contains(got.res.Detail, tt.wantDetail) {
				t.Fatalf("branch evidence changed: reason=%q detail=%q", got.res.Reason, got.res.Detail)
			}
			if got.res.Path != worker {
				t.Fatalf("refusal path = %q, want preserved worker %q", got.res.Path, worker)
			}
			if calls := got.git.trunkCASCalls("refs/heads/main"); len(calls) != 0 {
				t.Fatalf("pre-CAS refusal moved trunk: %v", calls)
			}
			tt.check(t, got.res)
		})
	}
}

func TestLandIsolatedApplyConflictRequiresReconciliation(t *testing.T) {
	g := isolatedHappyFake().reply("apply", 1, "error: patch does not apply")
	res, handled := landIsolated("/trunk", "/wt", "diff --git a/x b/x\n@@\n-o\n+n\n", writeMsg(t, "s"), []string{"x"}, g.run, g.runEnv)
	if handled || res.OK || res.Code != "reconciliation-required" || !res.Preserved {
		t.Fatalf("an apply conflict must be a terminal preserved reconciliation result, handled=%v result=%+v", handled, res)
	}
	if len(g.envCallsWithPrefix("commit-tree")) != 0 || len(g.callsWithPrefix("update-ref")) != 0 {
		t.Fatalf("conflict must not build/move a commit: env=%v calls=%v", g.envCalls, g.calls)
	}
}

// stubCASSleep silences the lost-CAS retry backoff for the duration of a test so
// retry tests assert sequencing, not wall-clock jitter.
func stubCASSleep(t *testing.T) {
	t.Helper()
	saved := casRetrySleep
	casRetrySleep = func(int) {}
	t.Cleanup(func() { casRetrySleep = saved })
}

func TestLandIsolatedLostCASRetriesReseedFromNewHEADAndLands(t *testing.T) {
	stubCASSleep(t)
	// A peer lands in the CAS gap: the first update-ref loses; HEAD then reads as
	// the peer's new tip and holds still, so the SECOND attempt must re-seed from
	// that new base and win — not fall back into the racy shared-index path (#3570).
	g := isolatedHappyFake().
		replyOnce("rev-parse", 0, "oldhead000\n").
		replyOnce("rev-parse", 0, "newhead111\n").
		replyOnce("update-ref", 1, "fatal: update_ref failed: ref moved").
		replyOnce("update-ref", 0, "")
	res, handled := landIsolated("/trunk", "/wt", "diff --git a/x b/x\n@@\n-o\n+n\n", writeMsg(t, "s"), []string{"x"}, g.run, g.runEnv)
	if !handled || !res.OK || !res.Committed || !res.Applied {
		t.Fatalf("retry after a lost CAS must land, not fall back: handled=%v res=%+v", handled, res)
	}
	// The retry re-seeded the throwaway index from the peer's NEW head…
	if len(g.envCallsWithPrefix("read-tree", "oldhead000")) != 1 || len(g.envCallsWithPrefix("read-tree", "newhead111")) != 1 {
		t.Fatalf("retry must re-seed the index from the re-resolved HEAD: %v", g.envCalls)
	}
	// …re-staged the SAME captured diff into it…
	if len(g.envCallsWithPrefix("apply", "--cached")) != 2 {
		t.Fatalf("each attempt must re-apply the captured diff --cached: %v", g.envCalls)
	}
	// …and re-built the commit as a child of that new head.
	ct := g.envCallsWithPrefix("commit-tree")
	if len(ct) != 2 || !contains(ct[1], "newhead111") {
		t.Fatalf("retry commit-tree must parent the new HEAD: %v", g.envCalls)
	}
	// The second CAS pinned the NEW head as old-value — still compare-and-swap, never force.
	ur := g.trunkCASCalls("refs/heads/main")
	if len(ur) != 2 || len(ur[1]) != 3 || ur[1][2] != "newhead111" {
		t.Fatalf("retry must CAS against the re-resolved HEAD: %v", g.calls)
	}
	// Detail records attempts used so the land record shows the contention.
	if !strings.Contains(res.Detail, "cas-attempts=2") {
		t.Fatalf("Detail must record the attempts used, got %q", res.Detail)
	}
	// Exactly one working-tree sync, for the winning commit only.
	if co := g.callsWithPrefix("checkout"); len(co) != 1 {
		t.Fatalf("want exactly one post-win worktree sync: %v", g.calls)
	}
}

func TestLandIsolatedRetryReapplyConflictRequiresReconciliation(t *testing.T) {
	stubCASSleep(t)
	// Attempt 1 stages clean but loses the CAS; the re-apply onto the peer's new
	// HEAD conflicts on the same hunk — a genuine overlap preserved for explicit
	// reconciliation, exactly as a first-try conflict is.
	g := isolatedHappyFake().
		replyOnce("apply", 0, "").
		replyOnce("apply", 1, "error: patch does not apply").
		replyOnce("update-ref", 1, "fatal: update_ref failed: ref moved")
	res, handled := landIsolated("/trunk", "/wt", "diff --git a/x b/x\n@@\n-o\n+n\n", writeMsg(t, "s"), []string{"x"}, g.run, g.runEnv)
	if handled || res.OK || res.Code != "reconciliation-required" || !res.Preserved {
		t.Fatalf("a conflicting re-apply must be a terminal preserved reconciliation result, handled=%v result=%+v", handled, res)
	}
	if len(g.envCallsWithPrefix("commit-tree")) != 1 || len(g.trunkCASCalls("refs/heads/main")) != 1 {
		t.Fatalf("the conflicted retry must not build/CAS a second commit: env=%v calls=%v", g.envCalls, g.calls)
	}
	if len(g.callsWithPrefix("checkout")) != 0 {
		t.Fatalf("no land happened — the shared working tree must stay untouched: %v", g.calls)
	}
}

func TestLandIsolatedLostCASRetryCapHonoredThenRequiresReconciliation(t *testing.T) {
	stubCASSleep(t)
	t.Setenv(IsolatedLandRetryEnv, "3")
	// A CAS that NEVER wins (HEAD keeps moving under us): the loop must be bounded
	// by the cap, then refuse — and never sync the shared working tree.
	g := isolatedHappyFake().reply("update-ref", 1, "fatal: update_ref failed: ref moved")
	res, handled := landIsolated("/trunk", "/wt", "diff --git a/x b/x\n@@\n-o\n+n\n", writeMsg(t, "s"), []string{"x"}, g.run, g.runEnv)
	if handled || res.OK || res.Code != "reconciliation-required" || !res.Preserved {
		t.Fatalf("exhausted CAS attempts must be a terminal preserved reconciliation result, handled=%v result=%+v", handled, res)
	}
	if n := len(g.callsWithPrefix("update-ref")); n != 3 {
		t.Fatalf("retry cap of 3 must yield exactly 3 CAS attempts, got %d: %v", n, g.calls)
	}
	if n := len(g.envCallsWithPrefix("read-tree")); n != 3 {
		t.Fatalf("each attempt must re-seed the throwaway index, want 3 seeds got %d: %v", n, g.envCalls)
	}
	if len(g.callsWithPrefix("checkout")) != 0 {
		t.Fatalf("a lost CAS must not touch the shared working tree: %v", g.calls)
	}
}

func TestIsolatedLandRetryCapDefaultsAndParses(t *testing.T) {
	// t.Setenv registers restoration of any ambient value; then truly unset so the
	// check reads the genuine absent-env default (same pattern as the #3619 pin).
	t.Setenv(IsolatedLandRetryEnv, "")
	os.Unsetenv(IsolatedLandRetryEnv)
	if got := isolatedLandRetryCap(); got != 5 {
		t.Fatalf("absent env must default to 5 attempts, got %d", got)
	}
	for _, bad := range []string{"banana", "0", "-2"} {
		t.Setenv(IsolatedLandRetryEnv, bad)
		if got := isolatedLandRetryCap(); got != 5 {
			t.Fatalf("invalid %q must fall back to the default cap, got %d", bad, got)
		}
	}
	t.Setenv(IsolatedLandRetryEnv, "1")
	if got := isolatedLandRetryCap(); got != 1 {
		t.Fatalf("cap 1 must mean a single attempt (retries off), got %d", got)
	}
}

func TestLandIsolatedDetachedHeadRefusesImmediately(t *testing.T) {
	g := isolatedHappyFake().reply("symbolic-ref", 1, "") // detached HEAD
	res, handled := landIsolated("/trunk", "/wt", "diff --git a/x b/x\n@@\n-o\n+n\n", writeMsg(t, "s"), []string{"x"}, g.run, g.runEnv)
	if handled || res.OK || res.Code != "reconciliation-required" || !res.Preserved {
		t.Fatalf("detached HEAD must be a terminal preserved reconciliation result, handled=%v result=%+v", handled, res)
	}
	if len(g.envCalls) != 0 {
		t.Fatalf("must bail before any throwaway-index work: env=%v", g.envCalls)
	}
}

func TestLandIsolatedMissingIdentityRefuses(t *testing.T) {
	g := isolatedHappyFake().reply("config", 0, "") // no user.name/email → can't honor -s
	res, handled := landIsolated("/trunk", "/wt", "diff --git a/x b/x\n@@\n-o\n+n\n", writeMsg(t, "s"), []string{"x"}, g.run, g.runEnv)
	if handled || res.OK || res.Code != "reconciliation-required" || !res.Preserved {
		t.Fatalf("unresolved signoff identity must be a terminal preserved reconciliation result, handled=%v result=%+v", handled, res)
	}
	if len(g.envCalls) != 0 {
		t.Fatalf("must bail before touching the throwaway index: env=%v", g.envCalls)
	}
}

func TestLandDefaultIsolatedConflictPreservesSecondRootState(t *testing.T) {
	t.Setenv(IsolatedLandEnv, "")
	os.Unsetenv(IsolatedLandEnv)
	f := newReapProofFixture(t)

	writeReapProofFile(t, f.wt, "target.txt", "worker\n")
	writeReapProofFile(t, f.repo, "target.txt", "peer\n")
	commitReapProofTrunk(t, f)

	trunkHead := strings.TrimSpace(reapProofGit(t, f.repo, "rev-parse", "HEAD"))
	trunkIndex := reapProofGit(t, f.repo, "diff", "--cached", "--binary")
	trunkWorktree := reapProofGit(t, f.repo, "diff", "--binary")
	workerHead := strings.TrimSpace(reapProofGit(t, f.wt, "rev-parse", "HEAD"))
	workerIndex := reapProofGit(t, f.wt, "diff", "--cached", "--binary")
	workerWorktree := reapProofGit(t, f.wt, "diff", "--binary")

	res := Land(f.repo, f.wt, f.base, writeMsg(t, "fix(workerworktree): preserve conflict (fak workerworktree)"), []string{"target.txt"}, nil, nil)
	if res.OK || res.Code != "reconciliation-required" || !res.Preserved || res.Applied || res.Committed {
		t.Fatalf("conflict must be a terminal preserved reconciliation result: %+v", res)
	}
	if got := strings.TrimSpace(reapProofGit(t, f.repo, "rev-parse", "HEAD")); got != trunkHead {
		t.Fatalf("trunk HEAD changed: got %s want %s", got, trunkHead)
	}
	if got := reapProofGit(t, f.repo, "diff", "--cached", "--binary"); got != trunkIndex {
		t.Fatalf("trunk index changed:\n%s", got)
	}
	if got := reapProofGit(t, f.repo, "diff", "--binary"); got != trunkWorktree {
		t.Fatalf("trunk worktree changed:\n%s", got)
	}
	if got := strings.TrimSpace(reapProofGit(t, f.wt, "rev-parse", "HEAD")); got != workerHead {
		t.Fatalf("worker HEAD changed: got %s want %s", got, workerHead)
	}
	if got := reapProofGit(t, f.wt, "diff", "--cached", "--binary"); got != workerIndex {
		t.Fatalf("worker index changed:\n%s", got)
	}
	if got := reapProofGit(t, f.wt, "diff", "--binary"); got != workerWorktree {
		t.Fatalf("worker worktree changed:\n%s", got)
	}
}

func TestLandIsolatedForcedOffLeavesBaselineUnchanged(t *testing.T) {
	// The env is the operator escape hatch back to the shared-index baseline now
	// that #3619 flipped both gates default-ON; force both off here.
	t.Setenv(IsolatedLandEnv, "0")
	t.Setenv(LandReadbackEnv, "0")
	g := replyLandDiff(newFakeGit(), "x\n", "diff --git a/x b/x\n@@\n-old\n+new\n", "x\n").
		reply("apply", 0, "").
		reply("commit", 0, "[main abc] msg")
	// Record the isolated path's env-runner calls so entering it is observable.
	saved := isolatedGitEnv
	isolatedGitEnv = g.runEnv
	defer func() { isolatedGitEnv = saved }()
	res := Land("/trunk", "/wt/fak-worker-wt-tools-abc", "feedface", "/tmp/msg.txt", []string{"x"}, nil, g.run)
	if !res.OK || !res.Committed {
		t.Fatalf("baseline land must still work with the gate off: %+v", res)
	}
	// symbolic-ref is NOT an isolated-only marker: the shared stale-base ancestor
	// check resolves the trunk ref through it on both paths (#1649), so exactly one
	// is expected; the isolated path's first step resolves its CAS branch with a
	// second. Its later steps are isolated-only: a temp-index read-tree/commit-tree
	// and the CAS update-ref.
	if len(g.callsWithPrefix("symbolic-ref")) != 1 ||
		len(g.envCallsWithPrefix("read-tree")) != 0 || len(g.envCallsWithPrefix("commit-tree")) != 0 ||
		len(g.callsWithPrefix("update-ref")) != 0 {
		t.Fatalf("gate OFF must never enter the isolated path: calls=%v envCalls=%v", g.calls, g.envCalls)
	}
	if len(g.callsWithPrefix("commit")) != 1 {
		t.Fatalf("baseline path-scoped commit expected: %v", g.calls)
	}
}

func TestLandIsolatedGateOnRoutesLandThroughIsolatedPath(t *testing.T) {
	t.Setenv(IsolatedLandEnv, "1")
	g := replyLandDiff(isolatedHappyFake(), "x\n", "diff --git a/x b/x\n@@\n-o\n+n\n", "x\n")
	// Inject the fake env-runner into the package seam Land's isolated path uses.
	saved := isolatedGitEnv
	isolatedGitEnv = g.runEnv
	defer func() { isolatedGitEnv = saved }()

	res := Land("/trunk", "/wt/fak-worker-wt-tools-abc", "base", writeMsg(t, "feat(x): thing (fak x)"), []string{"x"}, nil, g.run)
	if !res.OK || !strings.Contains(res.Reason, "isolated-index") {
		t.Fatalf("gate ON must land via the isolated path: %+v", res)
	}
	// The baseline shared-index commit must NOT have run.
	if len(g.callsWithPrefix("commit")) != 0 || len(g.callsWithPrefix("apply")) != 0 {
		t.Fatalf("isolated success must skip the baseline apply+commit: %v", g.calls)
	}
}

func TestLandDefaultIsolatedWholeTreeRefusesSharedIndex(t *testing.T) {
	t.Setenv(IsolatedLandEnv, "")
	os.Unsetenv(IsolatedLandEnv)
	g := newFakeGit().
		replyOnce("diff", 0, "diff --git a/x b/x\n@@\n-old\n+new\n").
		replyOnce("diff", 0, "x\n").
		reply("merge-base", 0, "").
		reply("apply", 0, "").
		reply("commit", 0, "committed")
	res := Land("/trunk", "/wt/fak-worker-wt-tools-abc", "base", writeMsg(t, "feat(x): thing (fak x)"), nil, nil, g.run)
	if res.OK || res.Code != "reconciliation-required" || !res.Preserved {
		t.Fatalf("default isolated whole-tree land must refuse without shared-index fallback: %+v", res)
	}
	if len(g.callsWithPrefix("apply")) != 0 || len(g.callsWithPrefix("commit")) != 0 {
		t.Fatalf("default isolated land must not enter the shared-index path: %v", g.calls)
	}
}

// ---- Count ---------------------------------------------------------------- //

func TestCountOnlyCountsOurWorktrees(t *testing.T) {
	porc := "worktree /work/fak\nHEAD abc\nbranch refs/heads/main\n\n" +
		"worktree /tmp/Fleet/worker-worktrees/fak-worker-wt-tools-deadbeef\nHEAD def\ndetached\n\n" +
		"worktree /tmp/fak-selfupdate-build-1\nHEAD 123\ndetached\n"
	g := newFakeGit().reply("worktree", 0, porc)
	n, paths := Count("/r", g.run)
	if n != 1 {
		t.Fatalf("count = %d, want 1 (only our marker worktree)", n)
	}
	if len(paths) != 1 || !strings.HasSuffix(paths[0], "fak-worker-wt-tools-deadbeef") {
		t.Fatalf("count paths wrong: %v", paths)
	}
}

func TestLandReportsDroppedOutOfLanePaths(t *testing.T) {
	t.Setenv(IsolatedLandEnv, "0")
	t.Setenv(LandReadbackEnv, "0")
	g := newFakeGit()
	g = replyLandDiff(g, "internal/tools/a.go\n", "patch", "internal/tools/a.go\ndocs/escaped.md\n")
	g.reply("log", 0, "feat(tools): witness lane (fak tools)")
	g.reply("apply", 0, "")
	g.reply("commit", 0, "committed")
	res := Land("/trunk", "/wt/fak-worker-wt-tools-abc", "feedface", "", []string{"internal/tools"}, nil, g.run)
	if !res.OK || !res.Committed {
		t.Fatalf("Land() = %+v", res)
	}
	if res.DroppedOutOfLane != 1 {
		t.Fatalf("DroppedOutOfLane = %d, want 1", res.DroppedOutOfLane)
	}
}

// ---- base-intent binding + candidate path-scope fence (#839) --------------- //

// TestLandSecondBaseIntentMismatchRefusesBeforeCandidate is the base-intent gate
// regression: a worktree carrying a durable prepared-base intent (B1) must refuse a
// caller-supplied base (B2) that disagrees, BEFORE any candidate/commit is built, so
// the trunk ref cannot move. Real git, so the refusal shape is observed on real refs.
func TestLandSecondBaseIntentMismatchRefusesBeforeCandidate(t *testing.T) {
	if _, err := exec.LookPath("git"); err != nil {
		t.Skip("git not on PATH")
	}
	root := t.TempDir()
	mustGit(t, root, "init", "-q", "-b", "main")
	mustGit(t, root, "config", "user.email", "tester@test")
	mustGit(t, root, "config", "user.name", "tester")
	mustGit(t, root, "config", "commit.gpgsign", "false")

	if err := os.WriteFile(filepath.Join(root, "owned.txt"), []byte("base\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	mustGit(t, root, "add", "owned.txt")
	mustGit(t, root, "commit", "-q", "-m", "base")
	intentBase := strings.TrimSpace(mustGit(t, root, "rev-parse", "HEAD"))

	// Advance trunk: a second commit whose SHA is an ancestor of (and equal to) trunk
	// HEAD, but a DIFFERENT base than the prepared intent.
	if err := os.WriteFile(filepath.Join(root, "peer.txt"), []byte("peer\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	mustGit(t, root, "add", "peer.txt")
	mustGit(t, root, "commit", "-q", "-m", "peer")
	callerBase := strings.TrimSpace(mustGit(t, root, "rev-parse", "HEAD"))
	if callerBase == intentBase {
		t.Fatal("fixture: caller base must differ from intent base")
	}

	wtRoot := t.TempDir()
	prep := Prepare(root, "lane", "mismatch", intentBase, wtRoot, nil)
	if !prep.OK {
		t.Fatalf("prepare failed: %+v", prep)
	}
	t.Cleanup(func() { _ = Reap(root, prep.Path, nil) })
	if err := SaveIntent(prep.Path, intentBase, "feat(x): bound (#839) (fak x)", []string{"owned.txt"}); err != nil {
		t.Fatalf("SaveIntent: %v", err)
	}
	// A real worker delta so the land reaches the base-intent gate (non-empty diff).
	if err := os.WriteFile(filepath.Join(prep.Path, "owned.txt"), []byte("worker change\n"), 0o644); err != nil {
		t.Fatal(err)
	}

	beforeHead := strings.TrimSpace(mustGit(t, root, "rev-parse", "HEAD"))
	res := Land(root, prep.Path, callerBase, "", []string{"owned.txt"}, nil, nil)
	if res.Code != LandResultBaseIntentMismatch || res.OK || res.Committed || res.Applied || !res.Preserved {
		t.Fatalf("base-intent mismatch must refuse-preserve: %+v", res)
	}
	if res.BaseSHA != callerBase {
		t.Fatalf("BaseSHA = %q, want supplied caller base %q", res.BaseSHA, callerBase)
	}
	afterHead := strings.TrimSpace(mustGit(t, root, "rev-parse", "HEAD"))
	if afterHead != beforeHead {
		t.Fatalf("trunk ref moved on a base-intent refusal: %s -> %s", beforeHead, afterHead)
	}
}

// TestLandCandidateScopeEscapeRefusesBeforeCAS forces the pre-CAS candidate fence
// to observe a changed name outside the declared scope. It must refuse with
// path-scope-escape, preserve the worker, count the escape, and leave the trunk ref
// untouched: neither commit-tree nor update-ref may run.
func TestLandCandidateScopeEscapeRefusesBeforeCAS(t *testing.T) {
	// The `-z` fence read reports a NUL-separated name outside the declared {"x"}.
	g := isolatedHappyFake().
		replyOnce("diff", 0, "x\x00unrelated.md\x00")
	msg := writeMsg(t, "feat(x): do the thing (fak x)")
	res, handled := landIsolated("/trunk", "/wt", "diff --git a/x b/x\n@@\n-o\n+n\n", msg, []string{"x"}, "oldhead000", g.run, g.runEnv)
	if !handled {
		t.Fatalf("expected the isolated path to handle the land, got handled=%v", handled)
	}
	if res.Code != LandResultScopeEscape || res.OK || res.Committed || res.Applied || !res.Preserved {
		t.Fatalf("candidate scope escape must refuse-preserve: %+v", res)
	}
	if res.DroppedOutOfLane != 1 {
		t.Fatalf("DroppedOutOfLane = %d, want 1", res.DroppedOutOfLane)
	}
	if !strings.Contains(res.Reason, "1") {
		t.Fatalf("Reason must name the escaped count: %q", res.Reason)
	}
	if strings.Contains(res.Reason, "unrelated.md") {
		t.Fatalf("Reason must NOT leak the escaped path text: %q", res.Reason)
	}
	if n := len(g.envCallsWithPrefix("commit-tree")); n != 0 {
		t.Fatalf("commit-tree ran before the fence refusal: %d calls, %v", n, g.envCalls)
	}
	if n := len(g.callsWithPrefix("commit-tree")) + len(g.envCallsWithPrefix("commit-tree")); n != 0 {
		t.Fatalf("commit-tree ran before the fence refusal: %d calls", n)
	}
	if n := len(g.callsWithPrefix("update-ref")) + len(g.envCallsWithPrefix("update-ref")); n != 0 {
		t.Fatalf("update-ref (trunk CAS) ran before the fence refusal: %d calls", n)
	}
}

// TestLandSecondLandIncidentShapeRefusesUnrelatedDeletion is the incident-shaped
// regression: a reused worktree has a durable base intent B1, the caller supplies a
// DIFFERENT earlier base B2, the land declares three paths, and the worktree also
// carries an unrelated out-of-lane DELETION. The base-intent gate must refuse before
// any candidate is constructed, so the unrelated deletion can never enter a commit
// and no trunk ref moves.
func TestLandSecondLandIncidentShapeRefusesUnrelatedDeletion(t *testing.T) {
	if _, err := exec.LookPath("git"); err != nil {
		t.Skip("git not on PATH")
	}
	root := t.TempDir()
	mustGit(t, root, "init", "-q", "-b", "main")
	mustGit(t, root, "config", "user.email", "tester@test")
	mustGit(t, root, "config", "user.name", "tester")
	mustGit(t, root, "config", "commit.gpgsign", "false")

	declared := []string{"a.txt", "b.txt", "c.txt"}
	for _, f := range append(append([]string{}, declared...), "unrelated.txt") {
		if err := os.WriteFile(filepath.Join(root, f), []byte(f+" base\n"), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	mustGit(t, root, "add", ".")
	mustGit(t, root, "commit", "-q", "-m", "base")
	intentBase := strings.TrimSpace(mustGit(t, root, "rev-parse", "HEAD"))

	// The earlier caller base is a distinct ancestor: advance trunk by one commit.
	if err := os.WriteFile(filepath.Join(root, "advance.txt"), []byte("advance\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	mustGit(t, root, "add", "advance.txt")
	mustGit(t, root, "commit", "-q", "-m", "advance")
	callerBase := strings.TrimSpace(mustGit(t, root, "rev-parse", "HEAD"))

	wtRoot := t.TempDir()
	prep := Prepare(root, "lane", "incident", intentBase, wtRoot, nil)
	if !prep.OK {
		t.Fatalf("prepare failed: %+v", prep)
	}
	t.Cleanup(func() { _ = Reap(root, prep.Path, nil) })
	if err := SaveIntent(prep.Path, intentBase, "feat(app): incident (#839) (fak app)", declared); err != nil {
		t.Fatalf("SaveIntent: %v", err)
	}
	// Three declared in-scope edits plus one unrelated out-of-lane DELETION.
	for _, f := range declared {
		if err := os.WriteFile(filepath.Join(prep.Path, f), []byte(f+" worker\n"), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	if err := os.Remove(filepath.Join(prep.Path, "unrelated.txt")); err != nil {
		t.Fatal(err)
	}

	beforeHead := strings.TrimSpace(mustGit(t, root, "rev-parse", "HEAD"))
	beforeCount := strings.TrimSpace(mustGit(t, root, "rev-list", "--count", "HEAD"))
	res := Land(root, prep.Path, callerBase, "", declared, nil, nil)
	if res.Code != LandResultBaseIntentMismatch || res.OK || res.Committed || res.Applied || !res.Preserved {
		t.Fatalf("incident-shape land must refuse-preserve: %+v", res)
	}
	afterHead := strings.TrimSpace(mustGit(t, root, "rev-parse", "HEAD"))
	if afterHead != beforeHead {
		t.Fatalf("trunk ref moved on the incident-shape refusal: %s -> %s", beforeHead, afterHead)
	}
	if afterCount := strings.TrimSpace(mustGit(t, root, "rev-list", "--count", "HEAD")); afterCount != beforeCount {
		t.Fatalf("a candidate commit entered trunk: count %s -> %s", beforeCount, afterCount)
	}
	// The unrelated deletion never reached trunk: it is still present at HEAD.
	// mustGit fails the test if `cat-file -e` cannot resolve HEAD:unrelated.txt.
	mustGit(t, root, "cat-file", "-e", "HEAD:unrelated.txt")
	// The worker's out-of-lane deletion is preserved in the worktree, not applied.
	if _, err := os.Stat(filepath.Join(prep.Path, "unrelated.txt")); !os.IsNotExist(err) {
		t.Fatalf("worker worktree mutation was not preserved: %v", err)
	}
}

// TestLandShortBasePrefixMatchesPreparedIntent is the adversarial F2 regression:
// the caller base is compared to the durable prepared intent SEMANTICALLY, by
// resolving both to a full commit sha, not textually. A caller passing the first 8
// hex of the full intent base (or a tag/branch naming the same commit) must be
// ACCEPTED — the land must proceed — while a genuinely DIFFERENT commit is still
// refused with base-intent-mismatch. Real git, so rev-parse resolution is real.
func TestLandShortBasePrefixMatchesPreparedIntent(t *testing.T) {
	if _, err := exec.LookPath("git"); err != nil {
		t.Skip("git not on PATH")
	}
	root := t.TempDir()
	mustGit(t, root, "init", "-q", "-b", "main")
	mustGit(t, root, "config", "user.email", "tester@test")
	mustGit(t, root, "config", "user.name", "tester")
	mustGit(t, root, "config", "commit.gpgsign", "false")

	if err := os.WriteFile(filepath.Join(root, "owned.txt"), []byte("base\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	mustGit(t, root, "add", "owned.txt")
	mustGit(t, root, "commit", "-q", "-m", "base")
	intentBase := strings.TrimSpace(mustGit(t, root, "rev-parse", "HEAD"))
	if len(intentBase) != 40 { //boundarylint:ignore CHANGE_DETECTOR_TEST git SHA-1 object id hex width
		t.Fatalf("fixture: expected a full 40-hex intent base, got %q", intentBase)
	}

	// A genuinely different commit to prove the differential: the sibling commit
	// below is an ANCESTOR of trunk, so its refusal can only come from the
	// base-intent gate, never from the stale-base ancestor check.
	if err := os.WriteFile(filepath.Join(root, "owned.txt"), []byte("second\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	mustGit(t, root, "add", "owned.txt")
	mustGit(t, root, "commit", "-q", "-m", "second")
	diffBase := strings.TrimSpace(mustGit(t, root, "rev-parse", "HEAD"))
	if diffBase == intentBase {
		t.Fatal("fixture: differential base must differ from intent base")
	}

	prepareWT := func(t *testing.T) string {
		t.Helper()
		wtRoot := t.TempDir()
		prep := Prepare(root, "lane", "shortbase", intentBase, wtRoot, nil)
		if !prep.OK {
			t.Fatalf("prepare failed: %+v", prep)
		}
		t.Cleanup(func() { _ = Reap(root, prep.Path, nil) })
		if err := SaveIntent(prep.Path, intentBase, "feat(x): prefix (#839) (fak x)", []string{"owned.txt"}); err != nil {
			t.Fatalf("SaveIntent: %v", err)
		}
		if err := os.WriteFile(filepath.Join(prep.Path, "owned.txt"), []byte("worker change\n"), 0o644); err != nil {
			t.Fatal(err)
		}
		return prep.Path
	}

	// F2 positive: a SHORT PREFIX of the true intent base names the same commit and
	// must NOT be refused for base-intent mismatch.
	shortWT := prepareWT(t)
	res := Land(root, shortWT, intentBase[:8], "", []string{"owned.txt"}, nil, nil)
	if res.Code == LandResultBaseIntentMismatch {
		t.Fatalf("short prefix %q of intent base %q was refused as base-intent mismatch: %+v",
			intentBase[:8], intentBase, res)
	}

	// F2 negative: a DIFFERENT commit (an ancestor, so not stale) is still refused.
	mismatchWT := prepareWT(t)
	res = Land(root, mismatchWT, diffBase, "", []string{"owned.txt"}, nil, nil)
	if res.Code != LandResultBaseIntentMismatch || res.OK || res.Committed || res.Applied || !res.Preserved {
		t.Fatalf("a different caller base must refuse-preserve base-intent mismatch: %+v", res)
	}
	if res.BaseSHA != diffBase {
		t.Fatalf("BaseSHA = %q, want supplied caller base %q", res.BaseSHA, diffBase)
	}
}

// TestLandScopeFenceRenameEscape is the adversarial F1 regression: the pre-CAS
// candidate scope fence must see BOTH sides of a rename, so a rename whose SOURCE
// is out of the declared scope cannot smuggle an out-of-scope deletion past it.
// With rename detection on, `--name-only` reports only the destination and hides
// the source deletion; the fence now runs with --no-renames.
func TestLandScopeFenceRenameEscape(t *testing.T) {
	// The fence's observable counting contract: a delta carrying the rename SOURCE
	// and DESTINATION counts the source (outside {"data.txt"}) as an escape.
	if got := CountPathsOutsideTrees([]string{"secret/data.txt", "data.txt"}, []string{"data.txt"}); got != 1 {
		t.Fatalf("CountPathsOutsideTrees rename delta = %d, want 1", got)
	}

	if _, err := exec.LookPath("git"); err != nil {
		t.Skip("git not on PATH")
	}
	root := t.TempDir()
	mustGit(t, root, "init", "-q", "-b", "main")
	mustGit(t, root, "config", "user.email", "tester@test")
	mustGit(t, root, "config", "user.name", "tester")
	mustGit(t, root, "config", "commit.gpgsign", "false")

	if err := os.MkdirAll(filepath.Join(root, "secret"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(root, "secret", "data.txt"), []byte("secret\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	mustGit(t, root, "add", "secret/data.txt")
	mustGit(t, root, "commit", "-q", "-m", "base")
	oldHEAD := strings.TrimSpace(mustGit(t, root, "rev-parse", "HEAD"))

	// Real rename: secret/data.txt -> data.txt. `git mv` stages it, so the tree the
	// fence inspects genuinely contains the source deletion AND the destination add.
	mustGit(t, root, "mv", "secret/data.txt", "data.txt")
	mustGit(t, root, "commit", "-q", "-m", "rename")
	treeSHA := strings.TrimSpace(mustGit(t, root, "rev-parse", "HEAD^{tree}"))

	realGit := func(r string, args []string) (int, string) {
		return rawGit(t, r, args...)
	}
	// The fence must resolve the rename into two names (--no-renames) and count the
	// out-of-scope SOURCE as one escape. With rename detection on it would report
	// only `data.txt` and return 0 — the exact smuggle this behavior closes.
	escaped, ok := countCandidateScopeEscapes(nil, realGit, root, nil, oldHEAD, treeSHA, []string{"data.txt"})
	if !ok {
		t.Fatalf("countCandidateScopeEscapes could not read the candidate scope")
	}
	if escaped != 1 {
		t.Fatalf("fence escaped = %d, want 1 (rename source secret/data.txt must count)", escaped)
	}

	// End-to-end: the same two names through the fence's diff read must refuse the
	// isolated land with path-scope-escape and preserve the worker before any CAS.
	g := isolatedHappyFake().
		replyOnce("diff", 0, "secret/data.txt\x00data.txt\x00")
	msg := writeMsg(t, "feat(x): rename (fak x)")
	res, handled := landIsolated("/trunk", "/wt",
		"diff --git a/secret/data.txt b/data.txt\nsimilarity index 100%\nrename from secret/data.txt\nrename to data.txt\n",
		msg, []string{"data.txt"}, "oldhead000", g.run, g.runEnv)
	if !handled {
		t.Fatalf("expected the isolated path to handle the land, got handled=%v", handled)
	}
	if res.Code != LandResultScopeEscape || res.OK || res.Committed || res.Applied || !res.Preserved {
		t.Fatalf("rename scope escape must refuse-preserve: %+v", res)
	}
	if res.DroppedOutOfLane != 1 {
		t.Fatalf("DroppedOutOfLane = %d, want 1", res.DroppedOutOfLane)
	}
	if n := len(g.envCallsWithPrefix("commit-tree")) + len(g.callsWithPrefix("commit-tree")); n != 0 {
		t.Fatalf("commit-tree ran before the fence refusal: %d calls", n)
	}
	if n := len(g.envCallsWithPrefix("update-ref")) + len(g.callsWithPrefix("update-ref")); n != 0 {
		t.Fatalf("update-ref (trunk CAS) ran before the fence refusal: %d calls", n)
	}
}

func TestPrepareOwnedBoundedCreatesVerifiedCleanWorktree(t *testing.T) {
	fixture := newReapProofFixture(t)
	wtRoot := t.TempDir()
	res := PrepareOwnedBounded(fixture.repo, "test", "ready", fixture.base, wtRoot, OwnerStamp{PID: os.Getpid(), LeaseID: "lease-ready"}, 10*time.Second)
	if !res.OK || res.Code != "" || res.BaseSHA != fixture.base {
		t.Fatalf("prepare result = %+v", res)
	}
	if got := strings.TrimSpace(reapProofGit(t, res.Path, "rev-parse", "HEAD")); got != fixture.base {
		t.Fatalf("HEAD = %q, want %q", got, fixture.base)
	}
	if got := strings.TrimSpace(reapProofGit(t, res.Path, "status", "--porcelain")); got != "" {
		t.Fatalf("prepared worktree is dirty: %q", got)
	}
	stamp, err := readOwnerStamp(res.Path)
	if err != nil || stamp.LeaseID != "lease-ready" {
		t.Fatalf("owner stamp = %+v, %v", stamp, err)
	}
}

func TestPrepareOwnedBoundedTimeoutEmitsNoOwnerReceipt(t *testing.T) {
	root := t.TempDir()
	wtRoot := t.TempDir()
	base := strings.Repeat("a", 40)
	cancelled := false
	calls := 0
	var cleanupCalls []string
	git := func(root string, rawArgs []string) (int, string) {
		calls++
		args := stripGlobalFlags(rawArgs)
		if len(args) > 1 && args[0] == "rev-parse" {
			return 0, base + "\n"
		}
		if len(args) > 1 && args[0] == "worktree" && args[1] == "add" {
			cancelled = true
			return ReapTimeoutExitCode, context.Canceled.Error()
		}
		if len(args) > 1 && args[0] == "worktree" && (args[1] == "remove" || args[1] == "prune") {
			cleanupCalls = append(cleanupCalls, strings.Join(rawArgs, " "))
		}
		return 0, ""
	}
	res := prepareOwnedWithBackend(root, "test", "timeout", base, wtRoot, git, defaultIsolationBackend, OwnerStamp{PID: 42, LeaseID: "lease"}, true)
	if res.OK || res.Code != "PREPARE_TIMEOUT" || !strings.Contains(res.Reason, "no ready receipt") {
		t.Fatalf("timeout result = %+v", res)
	}
	if calls == 0 || !cancelled {
		t.Fatal("git runner was not called")
	}
	if _, err := os.Stat(OwnerStampPath(res.Path)); !os.IsNotExist(err) {
		t.Fatalf("owner receipt exists after timeout: %v", err)
	}
	wantCleanup := []string{"worktree remove --force " + res.Path, "worktree prune"}
	if strings.Join(cleanupCalls, "\n") != strings.Join(wantCleanup, "\n") {
		t.Fatalf("cleanup calls = %q, want %q", cleanupCalls, wantCleanup)
	}
}

func TestPreparePreservesDirtyReusedWorktree(t *testing.T) {
	t.Run("preserves_dirty_reused_checkout", func(t *testing.T) {
		fixture := newReapProofFixture(t)
		wtRoot := t.TempDir()
		lane := "reused-lane"
		key := "dirty-worker"
		owner := OwnerStamp{PID: os.Getpid(), LeaseID: "lease-dirty-worker"}

		// First prepare: creates clean worktree
		res1 := PrepareOwned(fixture.repo, lane, key, fixture.base, wtRoot, defaultGit, owner)
		if !res1.OK || res1.Reused {
			t.Fatalf("first prepare = %+v", res1)
		}

		// Add tracked modifications
		trackedFile := filepath.Join(res1.Path, "target.txt")
		if err := os.WriteFile(trackedFile, []byte("dirty tracked content\n"), 0o644); err != nil {
			t.Fatal(err)
		}

		// Add untracked file
		untrackedFile := filepath.Join(res1.Path, "new-untracked.txt")
		if err := os.WriteFile(untrackedFile, []byte("untracked content\n"), 0o644); err != nil {
			t.Fatal(err)
		}

		// Second prepare on same key with verifyReady=true (PrepareOwnedBounded verifies readiness)
		res2 := prepareOwnedWithBackend(fixture.repo, lane, key, fixture.base, wtRoot, defaultGit, defaultIsolationBackend, owner, true)
		if res2.OK {
			t.Fatalf("expected readiness refusal for dirty reused worktree, got %+v", res2)
		}
		if res2.Code != "PREPARE_NOT_READY" {
			t.Fatalf("expected Code PREPARE_NOT_READY, got %q", res2.Code)
		}
		if !res2.Reused {
			t.Fatalf("expected Reused=true for same-key prepare, got %+v", res2)
		}

		// Verify existing worktree files remain intact
		trackedData, err := os.ReadFile(trackedFile)
		if err != nil || string(trackedData) != "dirty tracked content\n" {
			t.Fatalf("expected tracked file to be preserved, got %q, err %v", string(trackedData), err)
		}
		untrackedData, err := os.ReadFile(untrackedFile)
		if err != nil || string(untrackedData) != "untracked content\n" {
			t.Fatalf("expected untracked file to be preserved, got %q, err %v", string(untrackedData), err)
		}

		// Verify git administrative registration remains intact (not pruned/removed)
		wtList := reapProofGit(t, fixture.repo, "worktree", "list", "--porcelain")
		found := false
		for _, p := range parseWorktreePaths(wtList) {
			if samePath(p, res1.Path) {
				found = true
				break
			}
		}
		if !found {
			t.Fatalf("expected worktree %s to remain registered in git worktree list", res1.Path)
		}
	})

	t.Run("cleans_up_new_unready_worktree", func(t *testing.T) {
		fixture := newReapProofFixture(t)
		wtRoot := t.TempDir()
		lane := "new-lane"
		key := "unready-new-worker"
		owner := OwnerStamp{PID: os.Getpid(), LeaseID: "lease-new-worker"}
		expectedPath := Path(lane, key, wtRoot)

		// Wrap git so that status --porcelain reports dirty during readiness verification of a newly created worktree
		wrappedGit := func(dir string, args []string) (int, string) {
			joined := strings.Join(args, " ")
			if joined == "status --porcelain" && samePath(dir, expectedPath) {
				return 0, " M dirty.go\n"
			}
			return defaultGit(dir, args)
		}

		res := prepareOwnedWithBackend(fixture.repo, lane, key, fixture.base, wtRoot, wrappedGit, defaultIsolationBackend, owner, true)
		if res.OK || res.Code != "PREPARE_NOT_READY" || res.Reused {
			t.Fatalf("expected PREPARE_NOT_READY for unready new worktree, got %+v", res)
		}

		// Verify that cleanup occurred for newly created partial worktree (!res.Reused)
		if _, err := os.Stat(expectedPath); !os.IsNotExist(err) {
			t.Fatalf("expected new worktree at %s to be cleaned up, stat err: %v", expectedPath, err)
		}
		wtList := reapProofGit(t, fixture.repo, "worktree", "list", "--porcelain")
		for _, p := range parseWorktreePaths(wtList) {
			if samePath(p, expectedPath) {
				t.Fatalf("expected worktree %s to be removed from git administrative registration", expectedPath)
			}
		}
	})

	t.Run("preserves_reused_checkout_on_timeout", func(t *testing.T) {
		fixture := newReapProofFixture(t)
		wtRoot := t.TempDir()
		lane := "reused-timeout-lane"
		key := "timeout-worker"
		owner := OwnerStamp{PID: os.Getpid(), LeaseID: "lease-timeout-worker"}

		// First prepare: creates clean worktree
		res1 := PrepareOwnedBounded(fixture.repo, lane, key, fixture.base, wtRoot, owner, 10*time.Second)
		if !res1.OK || res1.Reused {
			t.Fatalf("first prepare = %+v", res1)
		}

		keepFile := filepath.Join(res1.Path, "preserve-me.txt")
		if err := os.WriteFile(keepFile, []byte("timeout preserved content\n"), 0o644); err != nil {
			t.Fatal(err)
		}

		// Wrap git: allow worktree list so MaterializeOwned detects reuse, but return ReapTimeoutExitCode on status --porcelain
		wrappedGit := func(dir string, args []string) (int, string) {
			joined := strings.Join(args, " ")
			if joined == "status --porcelain" && samePath(dir, res1.Path) {
				return ReapTimeoutExitCode, "timeout"
			}
			return defaultGit(dir, args)
		}

		res2 := prepareOwnedWithBackend(fixture.repo, lane, key, fixture.base, wtRoot, wrappedGit, defaultIsolationBackend, owner, true)
		if res2.OK {
			t.Fatalf("expected timeout refusal, got %+v", res2)
		}
		if res2.Code != "PREPARE_TIMEOUT" {
			t.Fatalf("expected Code PREPARE_TIMEOUT, got %q", res2.Code)
		}
		if !res2.Reused {
			t.Fatalf("expected Reused=true for same-key prepare, got %+v", res2)
		}

		// Verify existing worktree files remain intact
		keepData, err := os.ReadFile(keepFile)
		if err != nil || string(keepData) != "timeout preserved content\n" {
			t.Fatalf("expected file to be preserved on timeout, got %q, err %v", string(keepData), err)
		}

		// Verify git administrative registration remains intact
		wtList := reapProofGit(t, fixture.repo, "worktree", "list", "--porcelain")
		found := false
		for _, p := range parseWorktreePaths(wtList) {
			if samePath(p, res1.Path) {
				found = true
				break
			}
		}
		if !found {
			t.Fatalf("expected worktree %s to remain registered in git worktree list", res1.Path)
		}
	})
}

func TestVerifyPreparedWorktreeRejectsDirtyAndLockedCheckout(t *testing.T) {
	base := strings.Repeat("b", 40)
	wt := filepath.Join(t.TempDir(), "fak-worker-wt-verify")
	if err := os.MkdirAll(filepath.Join(wt, ".gitdir"), 0o755); err != nil {
		t.Fatal(err)
	}
	git := func(root string, args []string) (int, string) {
		joined := strings.Join(args, " ")
		switch joined {
		case "rev-parse HEAD":
			return 0, base + "\n"
		case "status --porcelain":
			return 0, " M partial.go\n"
		case "rev-parse --git-dir":
			return 0, filepath.Join(wt, ".gitdir")
		}
		return 1, "unexpected"
	}
	res := verifyPreparedWorktree(Result{OK: true, Path: wt, BaseSHA: base}, git)
	if res.OK || res.Code != "PREPARE_NOT_READY" || !strings.Contains(res.Reason, "not clean") {
		t.Fatalf("dirty result = %+v", res)
	}

	wrongHead := strings.Repeat("c", 40)
	git = func(root string, args []string) (int, string) {
		if strings.Join(args, " ") == "rev-parse HEAD" {
			return 0, wrongHead + "\n"
		}
		return 1, "unexpected"
	}
	res = verifyPreparedWorktree(Result{OK: true, Path: wt, BaseSHA: base}, git)
	if res.OK || res.Code != "PREPARE_NOT_READY" || !strings.Contains(res.Reason, "does not match") {
		t.Fatalf("wrong-head result = %+v", res)
	}

	git = func(root string, args []string) (int, string) {
		switch strings.Join(args, " ") {
		case "rev-parse HEAD":
			return 0, base + "\n"
		case "status --porcelain":
			return 0, ""
		case "rev-parse --git-dir":
			return 0, filepath.Join(wt, ".gitdir")
		}
		return 1, "unexpected"
	}
	lock := filepath.Join(wt, ".gitdir", "index.lock")
	if err := os.WriteFile(lock, nil, 0o600); err != nil {
		t.Fatal(err)
	}
	res = verifyPreparedWorktree(Result{OK: true, Path: wt, BaseSHA: base}, git)
	if res.OK || !strings.Contains(res.Reason, "index lock") {
		t.Fatalf("lock result = %+v", res)
	}
}

func TestBoundedGitRunnerCancelsBlockedCommand(t *testing.T) {
	ctx, cancel := context.WithTimeout(context.Background(), time.Nanosecond)
	defer cancel()
	time.Sleep(time.Millisecond)
	rc, out := BoundedGitRunner(ctx)(t.TempDir(), []string{"status"})
	if rc != ReapTimeoutExitCode || !strings.Contains(out, "deadline") {
		t.Fatalf("bounded runner = (%d, %q)", rc, out)
	}
}

func TestPrepare_WindowsIndexResetSelfRecoveringAndAtomic(t *testing.T) {
	t.Run("recovers from index reset failure", func(t *testing.T) {
		root := t.TempDir()
		wtRoot := t.TempDir()
		base := "0123456789abcdef0123456789abcdef01234567"
		lane := "tools"
		key := "recovery-test"
		expectedWT := Path(lane, key, wtRoot)

		var cleanupCalls []string
		var decoupledAttempted bool
		var checkoutCalled bool
		var resetCalled bool

		git := func(dir string, args []string) (int, string) {
			joined := strings.Join(args, " ")

			// 1. First worktree add simulates index reset failure on Windows
			if strings.Contains(joined, "worktree add") && !strings.Contains(joined, "--no-checkout") {
				// Simulate partial directory creation by git before failure
				_ = os.MkdirAll(expectedWT, 0o755)
				return 1, "fatal: Could not reset index file to revision 'HEAD'"
			}

			// 2. Immediate cleanup via ForceReap
			if strings.Contains(joined, "worktree remove") || strings.Contains(joined, "worktree prune") {
				cleanupCalls = append(cleanupCalls, joined)
				return 0, ""
			}

			// 3. Windows-safe decoupled retry
			if strings.Contains(joined, "worktree add") && strings.Contains(joined, "--no-checkout") {
				decoupledAttempted = true
				if !strings.Contains(joined, "-c core.longpaths=true") {
					t.Errorf("decoupled retry missing -c core.longpaths=true: %s", joined)
				}
				// Simulate git creating directory on --no-checkout
				_ = os.MkdirAll(expectedWT, 0o755)
				return 0, ""
			}

			// 4. Decoupled checkout and reset
			if strings.Contains(joined, "checkout --force") {
				checkoutCalled = true
				if dir != expectedWT {
					t.Errorf("checkout working directory = %q, want %q", dir, expectedWT)
				}
				if !strings.Contains(joined, "-c core.longpaths=true") {
					t.Errorf("checkout missing -c core.longpaths=true: %s", joined)
				}
				return 0, ""
			}

			if strings.Contains(joined, "reset --hard") {
				resetCalled = true
				if dir != expectedWT {
					t.Errorf("reset working directory = %q, want %q", dir, expectedWT)
				}
				if !strings.Contains(joined, "-c core.longpaths=true") {
					t.Errorf("reset missing -c core.longpaths=true: %s", joined)
				}
				return 0, ""
			}

			return 0, ""
		}

		res := PrepareWithBackend(root, lane, key, base, wtRoot, git, gitWorktree{})
		if !res.OK {
			t.Fatalf("expected Prepare to succeed via decoupled retry, got: %+v", res)
		}
		if len(cleanupCalls) == 0 {
			t.Errorf("expected cleanup (ForceReap) to occur after initial failure")
		}
		if !decoupledAttempted {
			t.Errorf("expected decoupled retry with --no-checkout")
		}
		if !checkoutCalled {
			t.Errorf("expected decoupled checkout --force")
		}
		if !resetCalled {
			t.Errorf("expected decoupled reset --hard")
		}
		if res.Path != expectedWT {
			t.Errorf("res.Path = %q, want %q", res.Path, expectedWT)
		}
	})

	t.Run("atomic cleanup when both fail", func(t *testing.T) {
		root := t.TempDir()
		wtRoot := t.TempDir()
		base := "0123456789abcdef0123456789abcdef01234567"
		lane := "tools"
		key := "fail-test"
		expectedWT := Path(lane, key, wtRoot)

		var forceReapCalls []string

		git := func(dir string, args []string) (int, string) {
			joined := strings.Join(args, " ")

			if strings.Contains(joined, "worktree add") {
				_ = os.MkdirAll(expectedWT, 0o755)
				if !strings.Contains(joined, "--no-checkout") {
					return 1, "fatal: Could not reset index file to revision 'HEAD'"
				}
				// Retry also fails
				return 1, "fatal: retry also failed"
			}

			if strings.Contains(joined, "worktree remove") || strings.Contains(joined, "worktree prune") {
				forceReapCalls = append(forceReapCalls, joined)
				return 0, ""
			}

			return 0, ""
		}

		res := PrepareWithBackend(root, lane, key, base, wtRoot, git, gitWorktree{})
		if res.OK {
			t.Fatalf("expected Prepare to fail when both attempts fail, got: %+v", res)
		}
		if len(forceReapCalls) == 0 {
			t.Errorf("expected ForceReap to be called")
		}
		if _, err := os.Stat(expectedWT); !os.IsNotExist(err) {
			t.Errorf("worktree directory %s still exists; atomic cleanup failed", expectedWT)
		}
	})
}

func TestWorkerLandTypedTerminalResults(t *testing.T) {
	t.Run("no-op", func(t *testing.T) {
		g := newFakeGit().reply("diff", 0, "   \n")
		res := Land("/trunk", "/wt/fak-worker-wt-test-1", "base123", "/tmp/msg.txt", nil, nil, g.run)
		if !res.OK || res.Code != LandResultNoOp {
			t.Fatalf("want code %q and OK=true, got %+v", LandResultNoOp, res)
		}
	})

	t.Run("conflict", func(t *testing.T) {
		t.Setenv(IsolatedLandEnv, "0")
		t.Setenv(LandReadbackEnv, "0")
		g := newFakeGit().
			reply("diff", 0, "diff --git a/x b/x\n@@\n-old\n+new\n").
			reply("merge-base", 0, "").
			reply("apply", 1, "error: patch does not apply")
		res := Land("/trunk", "/wt/fak-worker-wt-test-1", "base123", "/tmp/msg.txt", nil, nil, g.run)
		if res.OK || res.Code != LandResultConflict {
			t.Fatalf("want code %q and OK=false, got %+v", LandResultConflict, res)
		}
	})

	t.Run("stale-base", func(t *testing.T) {
		g := newFakeGit().
			reply("diff", 0, "diff --git a/x b/x\n@@\n-old\n+new\n").
			reply("merge-base", 1, "")
		res := Land("/trunk", "/wt/fak-worker-wt-test-1", "stalebase123", "/tmp/msg.txt", nil, nil, g.run)
		if res.OK || res.Code != LandResultStaleBase {
			t.Fatalf("want code %q and OK=false, got %+v", LandResultStaleBase, res)
		}
	})

	t.Run("main-based land passes ancestor check while root HEAD is off-trunk", func(t *testing.T) {
		t.Setenv(IsolatedLandEnv, "0")
		t.Setenv(LandReadbackEnv, "0")
		// The shared-root HEAD does NOT contain the base, but the trunk ref main
		// does. The stale-base gate must test main, not HEAD, so this land must
		// proceed (never refuse as stale-base). Since #1649 the default ref is the
		// root's symbolic-ref HEAD; a main-based land names main explicitly.
		g := replyLandDiff(newFakeGit(), "x\n", "diff --git a/x b/x\n@@\n-old\n+new\n", "x\n").
			reply("rev-parse", 0, "deadbeefdeadbeefdeadbeefdeadbeefdeadbeef\n").
			reply("merge-base", 0, "").
			reply("apply", 0, "").
			reply("commit", 0, "[main abc] msg")
		res := Land("/trunk", "/wt/fak-worker-wt-test-1", "base123", "/tmp/msg.txt", []string{"x"}, nil, g.run, WithLandBranch("main"))
		if res.Code == LandResultStaleBase {
			t.Fatalf("main-based land was refused as stale-base while HEAD was off-trunk: %+v", res)
		}
		if !res.OK || !res.Committed {
			t.Fatalf("want land to proceed, got %+v", res)
		}
		if got := g.callsWithPrefix("merge-base"); len(got) != 1 {
			t.Fatalf("want 1 merge-base call, got %d: %v", len(got), got)
		} else if joined := strings.Join(got[0], " "); strings.Contains(joined, " HEAD") {
			t.Fatalf("ancestor check tested HEAD, not the trunk ref: %q", joined)
		}
	})

	t.Run("stale-base still fires against the trunk ref", func(t *testing.T) {
		// main resolves, but the base is not its ancestor: the refusal must fire
		// exactly as before, naming the trunk ref.
		g := newFakeGit().
			reply("diff", 0, "diff --git a/x b/x\n@@\n-old\n+new\n").
			reply("rev-parse", 0, "deadbeefdeadbeefdeadbeefdeadbeefdeadbeef\n").
			reply("merge-base", 1, "")
		res := Land("/trunk", "/wt/fak-worker-wt-test-1", "stalebase123", "/tmp/msg.txt", nil, nil, g.run, WithLandBranch("main"))
		if res.OK || res.Code != LandResultStaleBase {
			t.Fatalf("want code %q and OK=false, got %+v", LandResultStaleBase, res)
		}
		if !strings.Contains(res.Reason, "trunk main") {
			t.Fatalf("refusal must name the trunk ref, got %q", res.Reason)
		}
	})

	t.Run("success", func(t *testing.T) {
		t.Setenv(IsolatedLandEnv, "0")
		t.Setenv(LandReadbackEnv, "0")
		g := replyLandDiff(newFakeGit(), "x\n", "diff --git a/x b/x\n@@\n-old\n+new\n", "x\n").
			reply("merge-base", 0, "").
			reply("apply", 0, "").
			reply("commit", 0, "[main abc] msg")
		res := Land("/trunk", "/wt/fak-worker-wt-test-1", "base123", "/tmp/msg.txt", []string{"x"}, nil, g.run)
		if !res.OK || !res.Committed || res.Code != LandResultSuccess {
			t.Fatalf("want code %q and OK=true, got %+v", LandResultSuccess, res)
		}
	})
}

func TestLandDoesNotInheritUnrelatedCommitSubject(t *testing.T) {
	t.Setenv(IsolatedLandEnv, "0")
	t.Setenv(LandReadbackEnv, "0")
	// When HEAD == baseSHA (worker made no commit), Land must NOT run git log -1
	// to borrow base commit message from shared trunk.
	g := replyLandDiff(newFakeGit(), "x\n", "diff --git a/x b/x\n@@\n-old\n+new\n", "x\n").
		reply("merge-base", 0, "").
		reply("rev-parse", 0, "base123\n").
		reply("apply", 0, "").
		reply("commit", 0, "[main abc] msg")
	res := Land("/trunk", "/wt/fak-worker-wt-test-1", "base123", "", []string{"x"}, nil, g.run)
	if !res.OK || !res.Committed {
		t.Fatalf("land failed: %+v", res)
	}
	if len(g.callsWithPrefix("log")) != 0 {
		t.Fatalf("must not call git log when HEAD == baseSHA (would inherit unrelated commit subject); calls=%v", g.calls)
	}
}

func TestMaterializeOwned_IndexLockContentionRetried(t *testing.T) {
	root := t.TempDir()
	wtRoot := t.TempDir()
	base := "0123456789abcdef0123456789abcdef01234567"
	lane := "tools"
	key := "retry-test"

	var addCalls int
	var decoupledAttempted bool

	git := func(dir string, args []string) (int, string) {
		joined := strings.Join(args, " ")
		if strings.Contains(joined, "worktree add") && !strings.Contains(joined, "--no-checkout") {
			addCalls++
			if addCalls == 1 {
				return 1, "fatal: Unable to create '.git/index.lock': File exists."
			}
			return 0, ""
		}
		if strings.Contains(joined, "--no-checkout") {
			decoupledAttempted = true
			return 0, ""
		}
		return 0, ""
	}

	res := gitWorktree{}.MaterializeOwned(root, lane, key, base, wtRoot, git, defaultOwnerStamp(lane))
	if !res.OK {
		t.Fatalf("expected MaterializeOwned to succeed on retry, got: %+v", res)
	}
	if addCalls != 2 {
		t.Fatalf("expected 2 worktree add attempts, got %d", addCalls)
	}
	if decoupledAttempted {
		t.Fatalf("did not expect decoupled --no-checkout fallback when retry succeeds")
	}
}

func TestVerifyPreparedWorktree_IndexLockTransientPoll(t *testing.T) {
	wt := t.TempDir()
	base := "0123456789abcdef0123456789abcdef01234567"
	gitDir := filepath.Join(wt, ".gitdir")
	if err := os.MkdirAll(gitDir, 0o755); err != nil {
		t.Fatal(err)
	}

	git := func(root string, args []string) (int, string) {
		switch strings.Join(args, " ") {
		case "rev-parse HEAD":
			return 0, base + "\n"
		case "status --porcelain":
			return 0, ""
		case "rev-parse --git-dir":
			return 0, gitDir
		case "ls-files -t":
			return 0, "H x.go\n"
		case "ls-tree -r --name-only HEAD":
			return 0, "x.go\n"
		}
		return 1, "unexpected"
	}

	lock := filepath.Join(gitDir, "index.lock")
	if err := os.WriteFile(lock, nil, 0o600); err != nil {
		t.Fatal(err)
	}

	// Release the lock after 60ms to simulate transient Windows file handle release
	go func() {
		time.Sleep(60 * time.Millisecond)
		_ = os.Remove(lock)
	}()

	res := verifyPreparedWorktree(Result{OK: true, Path: wt, BaseSHA: base}, git)
	if !res.OK {
		t.Fatalf("expected verifyPreparedWorktree to succeed after lock released, got %+v", res)
	}
}

func TestSweepDeadWorktrees_PreservesActiveWorkerWithStaleHeartbeat(t *testing.T) {
	if _, err := exec.LookPath("git"); err != nil {
		t.Skip("git not on PATH")
	}
	root := t.TempDir()
	mustGit(t, root, "init", "-q", "-b", "main")
	mustGit(t, root, "config", "user.email", "active@test")
	mustGit(t, root, "config", "user.name", "active")
	mustGit(t, root, "config", "commit.gpgsign", "false")

	seedFile := filepath.Join(root, "init.txt")
	if err := os.WriteFile(seedFile, []byte("init\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	mustGit(t, root, "add", "init.txt")
	mustGit(t, root, "commit", "-q", "-m", "init")

	wtRoot := t.TempDir()
	prep := Prepare(root, "activelane", "activekey", "", wtRoot, nil)
	if !prep.OK {
		t.Fatalf("prepare failed: %+v", prep)
	}
	wtPath := prep.Path

	// Set lease with an active living PID (os.Getpid()) and heartbeat older than DefaultHeartbeatStaleThreshold
	oldTS := time.Now().Add(-2 * time.Hour)
	activeLease := WorkerLease{
		PID:         os.Getpid(),
		SessionID:   "active-worker-session",
		CreatedAt:   oldTS,
		HeartbeatTS: oldTS,
	}
	if err := WriteWorkerLease(wtPath, activeLease); err != nil {
		t.Fatalf("WriteWorkerLease failed: %v", err)
	}
	_ = writeOwnerStamp(wtPath, OwnerStamp{
		Schema:    ownerStampSchema,
		PID:       os.Getpid(),
		LeaseID:   "active-worker-session",
		CreatedAt: oldTS,
	})

	// Run dead worktree sweep; the active worker must NOT be reaped
	report := SweepDeadWorktrees(root, wtRoot, nil)
	if report.Pruned != 0 {
		t.Fatalf("expected 0 worktrees pruned for active worker, got %d (paths: %v)", report.Pruned, report.Paths)
	}
	if _, err := os.Stat(wtPath); os.IsNotExist(err) {
		t.Fatalf("active worktree %q was reaped even though process is alive", wtPath)
	}

	// Also verify git worktree list still tracks wtPath
	_, listOut := rawGit(t, root, "worktree", "list")
	if !strings.Contains(filepath.ToSlash(listOut), filepath.ToSlash(wtPath)) {
		t.Fatalf("active worktree %q missing from git worktree list:\n%s", wtPath, listOut)
	}
}

func TestSweepDeadWorktrees_PreservesDirtyWorktree(t *testing.T) {
	if _, err := exec.LookPath("git"); err != nil {
		t.Skip("git not on PATH")
	}
	root := t.TempDir()
	mustGit(t, root, "init", "-q", "-b", "main")
	mustGit(t, root, "config", "user.email", "dirty@test")
	mustGit(t, root, "config", "user.name", "dirty")
	mustGit(t, root, "config", "commit.gpgsign", "false")

	seedFile := filepath.Join(root, "init.txt")
	if err := os.WriteFile(seedFile, []byte("init\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	mustGit(t, root, "add", "init.txt")
	mustGit(t, root, "commit", "-q", "-m", "init")

	wtRoot := t.TempDir()
	prep := Prepare(root, "dirtylane", "dirtykey", "", wtRoot, nil)
	if !prep.OK {
		t.Fatalf("prepare failed: %+v", prep)
	}
	wtPath := prep.Path

	// Set lease with a dead PID (99999999) and stale timestamp so it would be eligible for reaping if clean
	staleTime := time.Now().Add(-2 * time.Hour)
	deadLease := WorkerLease{
		PID:         99999999,
		SessionID:   "dead-session",
		CreatedAt:   staleTime,
		HeartbeatTS: staleTime,
	}
	if err := WriteWorkerLease(wtPath, deadLease); err != nil {
		t.Fatalf("WriteWorkerLease failed: %v", err)
	}
	_ = writeOwnerStamp(wtPath, OwnerStamp{
		Schema:    ownerStampSchema,
		PID:       99999999,
		LeaseID:   "dead-session",
		CreatedAt: staleTime,
	})

	// Make the worktree dirty with an uncommitted file
	uncommittedFile := filepath.Join(wtPath, "wip.txt")
	uncommittedContent := []byte("valuable worker diff to preserve\n")
	if err := os.WriteFile(uncommittedFile, uncommittedContent, 0o644); err != nil {
		t.Fatal(err)
	}

	// Run sweep; the dirty worktree must be preserved to protect uncommitted worker diffs
	report := SweepDeadWorktrees(root, wtRoot, nil)
	if report.Pruned != 0 {
		t.Fatalf("expected 0 worktrees pruned for dirty worktree, got %d (paths: %v)", report.Pruned, report.Paths)
	}
	if _, err := os.Stat(wtPath); os.IsNotExist(err) {
		t.Fatalf("dirty worktree %q was deleted, should be preserved", wtPath)
	}
	gotContent, err := os.ReadFile(uncommittedFile)
	if err != nil {
		t.Fatalf("uncommitted file %q was lost: %v", uncommittedFile, err)
	}
	if string(gotContent) != string(uncommittedContent) {
		t.Fatalf("uncommitted file content corrupted: got %q, want %q", string(gotContent), string(uncommittedContent))
	}

	// When uncommitted changes are removed, verify that the clean dead worktree is subsequently pruned
	if err := os.Remove(uncommittedFile); err != nil {
		t.Fatal(err)
	}
	cleanReport := SweepDeadWorktrees(root, wtRoot, nil)
	if cleanReport.Pruned != 1 {
		t.Fatalf("expected 1 worktree pruned after becoming clean, got %d", cleanReport.Pruned)
	}
	if _, err := os.Stat(wtPath); !os.IsNotExist(err) {
		t.Fatalf("clean dead worktree %q still exists on disk after sweep", wtPath)
	}
}

func TestSweepDeadWorktrees_PreservesForeignPlatformRegistration(t *testing.T) {
	root := t.TempDir()
	wtRoot := t.TempDir()

	wtName := "fak-worker-wt-testforeign"
	wtAdminDir := filepath.Join(root, ".git", "worktrees", wtName)
	if err := os.MkdirAll(wtAdminDir, 0o755); err != nil {
		t.Fatal(err)
	}

	// Choose a foreign OS path based on the current platform
	foreignPath := "/mnt/c/work/fak/_scratch/fak-worker-wt-foreign/gitdir"
	if runtime.GOOS != "windows" {
		foreignPath = `C:\work\fak\_scratch\fak-worker-wt-foreign\gitdir`
	}

	gitdirFile := filepath.Join(wtAdminDir, "gitdir")
	if err := os.WriteFile(gitdirFile, []byte(foreignPath+"\n"), 0o644); err != nil {
		t.Fatal(err)
	}

	// Run sweep; the foreign-platform worktree registration must NOT be reaped
	report := SweepDeadWorktrees(root, wtRoot, nil)
	if report.Pruned != 0 {
		t.Fatalf("expected 0 worktrees pruned for foreign platform registration, got %d (paths: %v)", report.Pruned, report.Paths)
	}
	if _, err := os.Stat(wtAdminDir); os.IsNotExist(err) {
		t.Fatalf("foreign worktree admin dir %q was deleted, should be preserved", wtAdminDir)
	}
}

func TestSweepDeadWorktrees_ReapsLocalDeadRegistration(t *testing.T) {
	root := t.TempDir()
	wtRoot := t.TempDir()

	wtName := "fak-worker-wt-testlocaldead"
	wtAdminDir := filepath.Join(root, ".git", "worktrees", wtName)
	if err := os.MkdirAll(wtAdminDir, 0o755); err != nil {
		t.Fatal(err)
	}

	// Choose a local OS path that does not exist
	localDeadPath := filepath.Join(root, "_scratch", "nonexistent", "gitdir")
	gitdirFile := filepath.Join(wtAdminDir, "gitdir")
	if err := os.WriteFile(gitdirFile, []byte(localDeadPath+"\n"), 0o644); err != nil {
		t.Fatal(err)
	}

	report := SweepDeadWorktrees(root, wtRoot, nil)
	if report.Pruned != 1 {
		t.Fatalf("expected 1 worktree pruned for dead local registration, got %d", report.Pruned)
	}
	if _, err := os.Stat(wtAdminDir); !os.IsNotExist(err) {
		t.Fatalf("dead local worktree admin dir %q was not reaped", wtAdminDir)
	}
}

// TestSweepDeadWorktreesMixedCrossOSRegistration proves that a sweep which
// reaps an eligible local dead registration never issues a repository-wide
// `git worktree prune` while a live foreign-platform registration is present, so
// the foreign registration's shared admin directory survives byte-for-byte.
func TestSweepDeadWorktreesMixedCrossOSRegistration(t *testing.T) {
	root := t.TempDir()
	wtRoot := t.TempDir()

	// A live foreign-platform (WSL-style) registration whose checkout cannot be
	// stat-ed from this OS namespace.
	foreignName := "fak-worker-wt-mixed-foreign"
	foreignAdmin := filepath.Join(root, ".git", "worktrees", foreignName)
	if err := os.MkdirAll(foreignAdmin, 0o755); err != nil {
		t.Fatal(err)
	}
	foreignGitdir := "/tmp/fak-sandbox-workers-01a0/fak-worker-wt-mixed-foreign/.git"
	if runtime.GOOS != "windows" {
		foreignGitdir = `C:\work\fak\_scratch\fak-worker-wt-mixed-foreign\gitdir`
	}
	if err := os.WriteFile(filepath.Join(foreignAdmin, "gitdir"), []byte(foreignGitdir+"\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	foreignPayload := []byte("foreign admin payload that must survive byte-for-byte\n")
	if err := os.WriteFile(filepath.Join(foreignAdmin, "HEAD"), foreignPayload, 0o644); err != nil {
		t.Fatal(err)
	}

	// An eligible dead local registration that the sweep must reap.
	deadName := "fak-worker-wt-mixed-dead"
	deadAdmin := filepath.Join(root, ".git", "worktrees", deadName)
	if err := os.MkdirAll(deadAdmin, 0o755); err != nil {
		t.Fatal(err)
	}
	deadGitdir := filepath.Join(root, "_scratch", "nonexistent-mixed", "gitdir")
	if err := os.WriteFile(filepath.Join(deadAdmin, "gitdir"), []byte(deadGitdir+"\n"), 0o644); err != nil {
		t.Fatal(err)
	}

	var calls [][]string
	record := func(_ string, args []string) (int, string) {
		calls = append(calls, append([]string{}, args...))
		return 0, ""
	}
	report := SweepDeadWorktrees(root, wtRoot, record)

	if report.Pruned != 1 {
		t.Fatalf("expected exactly 1 local dead registration reaped, got %d (paths: %v)", report.Pruned, report.Paths)
	}
	if !report.PruneSkippedForeign {
		t.Fatal("expected PruneSkippedForeign while a foreign registration was present")
	}
	for _, c := range calls {
		if len(c) >= 2 && c[0] == "worktree" && c[1] == "prune" {
			t.Fatalf("sweep issued a broad worktree prune while a foreign registration was present: %v", calls)
		}
	}
	if _, err := os.Stat(deadAdmin); !os.IsNotExist(err) {
		t.Fatalf("dead local admin dir %q was not reaped", deadAdmin)
	}
	gotPayload, err := os.ReadFile(filepath.Join(foreignAdmin, "HEAD"))
	if err != nil {
		t.Fatalf("foreign admin HEAD missing after sweep: %v", err)
	}
	if !bytes.Equal(gotPayload, foreignPayload) {
		t.Fatalf("foreign admin payload changed: got %q want %q", gotPayload, foreignPayload)
	}
	if content, err := os.ReadFile(filepath.Join(foreignAdmin, "gitdir")); err != nil {
		t.Fatalf("foreign admin gitdir missing after sweep: %v", err)
	} else if strings.TrimSpace(string(content)) != foreignGitdir {
		t.Fatalf("foreign admin gitdir content changed: got %q want %q", strings.TrimSpace(string(content)), foreignGitdir)
	}
}

// TestBroadPruneSkippedForNonWorkerForeignRegistration pins the 2026-10-22
// lane loss: the wiped registrations were fak-flow lanes, not worker worktrees,
// so a foreign-OS registration under any name must block every broad prune.
func TestBroadPruneSkippedForNonWorkerForeignRegistration(t *testing.T) {
	root := t.TempDir()
	laneName := "ticket-flow-lane"
	if IsWorkerWorktree(laneName) {
		t.Fatalf("%q must not be a worker worktree name", laneName)
	}
	laneAdmin := filepath.Join(root, ".git", "worktrees", laneName)
	laneGitdir := "/mnt/c/work/fak/.worktrees/ticket-flow-lane/.git"
	if runtime.GOOS != "windows" {
		laneGitdir = "C:/work/fak/.worktrees/ticket-flow-lane/.git"
	}
	lanePayload := []byte("flow lane admin payload that must survive byte-for-byte\n")
	for name, data := range map[string][]byte{"gitdir": []byte(laneGitdir + "\n"), "HEAD": lanePayload} {
		if err := os.MkdirAll(laneAdmin, 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(laneAdmin, name), data, 0o644); err != nil {
			t.Fatal(err)
		}
	}
	if !hasForeignPlatformRegistration(commonGitDirFor(root)) {
		t.Fatal("a non-worker foreign-OS registration must block a broad prune")
	}

	deadAdmin := filepath.Join(root, ".git", "worktrees", "fak-worker-wt-nonworker-dead")
	if err := os.MkdirAll(deadAdmin, 0o755); err != nil {
		t.Fatal(err)
	}
	deadGitdir := filepath.Join(root, "_scratch", "nonexistent-nonworker", ".git")
	if err := os.WriteFile(filepath.Join(deadAdmin, "gitdir"), []byte(deadGitdir+"\n"), 0o644); err != nil {
		t.Fatal(err)
	}

	var calls [][]string
	record := func(_ string, args []string) (int, string) {
		calls = append(calls, append([]string{}, args...))
		return 0, ""
	}
	report := SweepDeadWorktrees(root, t.TempDir(), record)
	cleanupPartialPrepare(root, filepath.Join(root, "_scratch", "fak-worker-wt-partial"), record)

	if report.Pruned != 1 || !report.PruneSkippedForeign {
		t.Fatalf("sweep Pruned=%d PruneSkippedForeign=%v, want 1 and true (paths %v)", report.Pruned, report.PruneSkippedForeign, report.Paths)
	}
	for _, c := range calls {
		if len(c) >= 2 && c[0] == "worktree" && c[1] == "prune" {
			t.Fatalf("broad worktree prune issued beside a non-worker foreign registration: %v", calls)
		}
	}
	if _, err := os.Stat(deadAdmin); !os.IsNotExist(err) {
		t.Fatalf("dead local worker admin dir %q was not reaped", deadAdmin)
	}
	if got, err := os.ReadFile(filepath.Join(laneAdmin, "HEAD")); err != nil || !bytes.Equal(got, lanePayload) {
		t.Fatalf("flow lane admin HEAD changed: %q err=%v", got, err)
	}
	if got, err := os.ReadFile(filepath.Join(laneAdmin, "gitdir")); err != nil || string(got) != laneGitdir+"\n" {
		t.Fatalf("flow lane admin gitdir changed: %q err=%v", got, err)
	}
}

func TestIsWindowsAbsolutePath(t *testing.T) {
	cases := []struct {
		path string
		want bool
	}{
		{`C:\work\fak\_scratch\fak-worker-wt-test\gitdir`, true},
		{`c:\work\fak\_scratch\fak-worker-wt-test\gitdir`, true},
		{`D:/work/fak/_scratch/fak-worker-wt-test/gitdir`, true},
		{`\\server\share\worktree`, true},
		{`/mnt/c/work/fak/_scratch/fak-worker-wt-test/gitdir`, false},
		{`/home/USER/repo`, false},
		{`relative/path`, false},
		{``, false},
	}
	for _, tc := range cases {
		if got := isWindowsAbsolutePath(tc.path); got != tc.want {
			t.Errorf("isWindowsAbsolutePath(%q) = %v, want %v", tc.path, got, tc.want)
		}
	}
}

func TestPrepareWindowsOrphanTargetPreservesCommonGitState(t *testing.T) {
	if runtime.GOOS != "windows" {
		t.Skip("skipping Windows orphan target test on non-windows platform")
	}
	if _, err := exec.LookPath("git"); err != nil {
		t.Skip("git not on PATH")
	}

	repo := t.TempDir()
	reapProofGit(t, repo, "init", "-q", "-b", "main")
	reapProofGit(t, repo, "config", "user.email", "orphan-test@test")
	reapProofGit(t, repo, "config", "user.name", "orphan test")
	reapProofGit(t, repo, "config", "commit.gpgsign", "false")
	reapProofGit(t, repo, "config", "core.filemode", "false")

	// Commit initial file so HEAD is valid
	if err := os.WriteFile(filepath.Join(repo, "README.md"), []byte("# repo\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	reapProofGit(t, repo, "add", "README.md")
	reapProofGit(t, repo, "commit", "-q", "-m", "initial commit")
	base := strings.TrimSpace(reapProofGit(t, repo, "rev-parse", "HEAD"))

	wtRoot := t.TempDir()
	lane := "amdgpu-strix-controller-authority"
	key := "issue-12295"
	targetPath := Path(lane, key, wtRoot)

	// Construct pre-existing unregistered orphan target shape
	if err := os.MkdirAll(targetPath, 0o755); err != nil {
		t.Fatal(err)
	}
	sentinelFile := filepath.Join(targetPath, "orphan-sentinel.txt")
	sentinelContent := []byte("orphan target sentinel content: do not delete or overwrite\n")
	if err := os.WriteFile(sentinelFile, sentinelContent, 0o644); err != nil {
		t.Fatal(err)
	}

	// Confirm target is NOT listed in git worktree list
	wtList := reapProofGit(t, repo, "worktree", "list", "--porcelain")
	for _, p := range parseWorktreePaths(wtList) {
		if samePath(p, targetPath) {
			t.Fatalf("target %q must be unregistered in git worktree list, but found", targetPath)
		}
	}

	// Snapshot common .git/config bytes
	configPath := filepath.Join(repo, ".git", "config")
	configBefore, err := os.ReadFile(configPath)
	if err != nil {
		t.Fatalf("reading common .git/config: %v", err)
	}

	// Snapshot lock paths
	indexLockPath := filepath.Join(repo, ".git", "index.lock")
	if _, err := os.Stat(indexLockPath); err == nil {
		t.Fatalf("expected no index.lock before prepare")
	}

	// Track all executed git commands to verify zero mutating subcommands
	var mutatingCommands []string
	recordingGit := func(dir string, args []string) (int, string) {
		cmdStr := strings.Join(args, " ")
		for _, mut := range []string{"worktree add", "worktree remove", "worktree prune", "checkout", "reset"} {
			if strings.Contains(cmdStr, mut) {
				mutatingCommands = append(mutatingCommands, cmdStr)
			}
		}
		return defaultGit(dir, args)
	}

	// Call the real prepare path
	res := Prepare(repo, lane, key, base, wtRoot, recordingGit)

	// 1. Assert typed refusal
	if res.OK {
		t.Fatalf("expected prepare to refuse unregistered orphan target, got OK: %+v", res)
	}
	if res.Code != PrepareCodeOrphanTargetRefused {
		t.Fatalf("expected refusal code %q, got %q", PrepareCodeOrphanTargetRefused, res.Code)
	}
	if !res.Preserved {
		t.Fatalf("expected Preserved=true on orphan target refusal, got false")
	}
	if res.RecoveryAction != RecoveryActionOrphanTarget {
		t.Fatalf("expected RecoveryAction %q, got %q", RecoveryActionOrphanTarget, res.RecoveryAction)
	}

	// 2. Assert intact target sentinel
	readSentinel, err := os.ReadFile(sentinelFile)
	if err != nil {
		t.Fatalf("sentinel file missing after prepare: %v", err)
	}
	if !bytes.Equal(readSentinel, sentinelContent) {
		t.Fatalf("sentinel content was modified: got %q, want %q", string(readSentinel), string(sentinelContent))
	}

	// 3. Assert byte-identical common .git/config
	configAfter, err := os.ReadFile(configPath)
	if err != nil {
		t.Fatalf("reading common .git/config after prepare: %v", err)
	}
	if !bytes.Equal(configBefore, configAfter) {
		t.Fatalf("common .git/config mutated!\nBefore:\n%s\nAfter:\n%s", string(configBefore), string(configAfter))
	}

	// 4. Assert identical lock inventory (no orphaned index.lock)
	if _, err := os.Stat(indexLockPath); err == nil {
		t.Fatalf("stranded index.lock found after prepare refusal at %s", indexLockPath)
	}

	// 5. Assert zero mutating worktree/index subcommands
	if len(mutatingCommands) > 0 {
		t.Fatalf("mutating git commands were executed: %v", mutatingCommands)
	}

	// Also verify that PrepareOwnedBounded exhibits the identical safe containment
	mutatingCommands = nil
	owner := OwnerStamp{PID: os.Getpid(), LeaseID: "lease-orphan-test"}
	resBounded := PrepareOwnedBounded(repo, lane, key, base, wtRoot, owner, 30*time.Second)
	if resBounded.OK {
		t.Fatalf("expected PrepareOwnedBounded to refuse, got OK")
	}
	if resBounded.Code != PrepareCodeOrphanTargetRefused {
		t.Fatalf("expected PrepareOwnedBounded code %q, got %q", PrepareCodeOrphanTargetRefused, resBounded.Code)
	}
	if !resBounded.Preserved {
		t.Fatalf("expected PrepareOwnedBounded Preserved=true, got false")
	}
	configAfterBounded, err := os.ReadFile(configPath)
	if err != nil || !bytes.Equal(configBefore, configAfterBounded) {
		t.Fatalf("common .git/config mutated after PrepareOwnedBounded")
	}
	readSentinelBounded, err := os.ReadFile(sentinelFile)
	if err != nil || !bytes.Equal(readSentinelBounded, sentinelContent) {
		t.Fatalf("sentinel corrupted after PrepareOwnedBounded")
	}
}

// A root with no .git is not a repository: the exclude stamp must not create
// one (a fixture root "/r" once left a stray C:/r/.git on a Windows host).
// fak-test:runtime fast est=5ms lane=default
func TestEnsureGitExcludeNeverCreatesGitDir(t *testing.T) {
	root := t.TempDir()
	ensureGitExclude(root, WorkerLeaseFileName)
	if _, err := os.Stat(filepath.Join(root, ".git")); !os.IsNotExist(err) {
		t.Fatalf("stat .git = %v, want not exist", err)
	}
	if err := os.Mkdir(filepath.Join(root, ".git"), 0o755); err != nil {
		t.Fatal(err)
	}
	ensureGitExclude(root, WorkerLeaseFileName)
	if got, err := os.ReadFile(filepath.Join(root, ".git", "info", "exclude")); err != nil || !strings.Contains(string(got), WorkerLeaseFileName) {
		t.Fatalf("exclude = %q, %v; want it to name %s", got, err, WorkerLeaseFileName)
	}
}
