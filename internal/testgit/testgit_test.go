package testgit

import (
	"bytes"
	"go/ast"
	"go/parser"
	"go/token"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"testing"
)

func gitIn(t *testing.T, dir string, args ...string) string {
	t.Helper()
	cmd := exec.Command("git", args...)
	cmd.Dir = dir
	out, err := cmd.CombinedOutput()
	if err != nil {
		t.Fatalf("git %v in %s: %v\n%s", args, dir, err, out)
	}
	return strings.TrimSpace(string(out))
}

func unsetEnvForTest(t *testing.T, key string) {
	t.Helper()
	t.Setenv(key, "")
	if err := os.Unsetenv(key); err != nil {
		t.Fatalf("unset %s: %v", key, err)
	}
}

// TestIsolateGitContainsFixtureIdentityWrites is the isolation witness: with a
// hook-style GIT_DIR aimed at a decoy "real" checkout, a fixture helper's
// `git config user.name fak-test` must land in its own cmd.Dir repo, and a
// `--global` write must land in the isolated copy, never the seed.
func TestIsolateGitContainsFixtureIdentityWrites(t *testing.T) {
	decoy, fixture := t.TempDir(), t.TempDir()
	gitIn(t, decoy, "init", "-q")
	gitIn(t, fixture, "init", "-q")
	seed := filepath.Join(t.TempDir(), "seed.gitconfig")
	const seedText = "[core]\n\tlongpaths = true\n"
	if err := os.WriteFile(seed, []byte(seedText), 0o600); err != nil {
		t.Fatal(err)
	}
	// t.Setenv restores each variable IsolateGit rewrites.
	t.Setenv("GIT_CONFIG_GLOBAL", seed)
	t.Setenv("GIT_CONFIG_NOSYSTEM", "")
	t.Setenv("GIT_DIR", filepath.Join(decoy, ".git"))
	t.Setenv("GIT_INDEX_FILE", filepath.Join(decoy, ".git", "index"))

	cleanup, err := IsolateGit()
	if err != nil {
		t.Fatalf("IsolateGit: %v", err)
	}
	t.Cleanup(cleanup)

	gitIn(t, fixture, "config", "user.name", "fak-test")
	gitIn(t, fixture, "config", "--global", "user.email", "test@fak.local")

	if got, ok := CheckoutIdentity(decoy); !ok || got != "" {
		t.Errorf("decoy checkout identity = %q (probed %v); want empty: GIT_DIR leaked a fixture write", got, ok)
	}
	if got, _ := CheckoutIdentity(fixture); !strings.Contains(got, "user.name fak-test") {
		t.Errorf("fixture identity = %q; want the fixture repo to hold user.name fak-test", got)
	}
	if data, _ := os.ReadFile(seed); string(data) != seedText {
		t.Errorf("seed global config was written: %q", data)
	}
	if got := gitIn(t, fixture, "config", "--global", "core.longpaths"); got != "true" {
		t.Errorf("isolated global config core.longpaths = %q; want the seed's settings carried over", got)
	}
}

func TestCheckoutIdentityOmitsGlobalScope(t *testing.T) {
	repo := t.TempDir()
	gitIn(t, repo, "init", "-q")
	seed := filepath.Join(t.TempDir(), "seed.gitconfig")
	if err := os.WriteFile(seed, []byte("[user]\n\tname = Global Person\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	t.Setenv("GIT_CONFIG_GLOBAL", seed)
	if got, ok := CheckoutIdentity(repo); !ok || got != "" {
		t.Fatalf("identity with only a global user = %q (probed %v); want empty", got, ok)
	}
	gitIn(t, repo, "config", "user.email", "test@fak.local")
	if got, _ := CheckoutIdentity(repo); got != "local\tuser.email test@fak.local\n" {
		t.Fatalf("identity = %q; want the local user.email line", got)
	}
}

func TestNoDirectGitConfigGlobalEnvRead(t *testing.T) {
	synthetic := []byte(`package testgit
import "os"
func legacy() string { return os.Getenv("GIT_CONFIG_GLOBAL") }
`)
	if got := directGlobalConfigEnvReads("synthetic.go", synthetic); len(got) != 1 {
		t.Fatalf("detector on synthetic GIT_CONFIG_GLOBAL read = %v; want 1 match", got)
	}
	entries, err := os.ReadDir(".")
	if err != nil {
		t.Fatal(err)
	}
	var offenses []string
	for _, d := range entries {
		name := d.Name()
		if d.IsDir() || !strings.HasSuffix(name, ".go") || strings.HasSuffix(name, "_test.go") {
			continue
		}
		src, err := os.ReadFile(name)
		if err != nil {
			t.Fatal(err)
		}
		offenses = append(offenses, directGlobalConfigEnvReads(name, src)...)
	}
	if len(offenses) > 0 {
		t.Fatalf("non-test source reads global git config env directly instead of asking Git:\n  %s", strings.Join(offenses, "\n  "))
	}
}

func directGlobalConfigEnvReads(filename string, src []byte) []string {
	forbidden := map[string]bool{
		"GIT_CONFIG_GLOBAL": true,
		"HOME":              true,
		"XDG_CONFIG_HOME":   true,
	}
	fset := token.NewFileSet()
	f, err := parser.ParseFile(fset, filename, src, 0)
	if err != nil {
		return []string{filename + ": parse error: " + err.Error()}
	}
	var hits []string
	ast.Inspect(f, func(n ast.Node) bool {
		call, ok := n.(*ast.CallExpr)
		if !ok || len(call.Args) != 1 {
			return true
		}
		sel, ok := call.Fun.(*ast.SelectorExpr)
		if !ok || (sel.Sel.Name != "Getenv" && sel.Sel.Name != "LookupEnv") {
			return true
		}
		pkgIdent, ok := sel.X.(*ast.Ident)
		if !ok || pkgIdent.Name != "os" {
			return true
		}
		lit, ok := call.Args[0].(*ast.BasicLit)
		if !ok || lit.Kind != token.STRING {
			return true
		}
		envName, err := strconv.Unquote(lit.Value)
		if err == nil && forbidden[envName] {
			hits = append(hits, fset.Position(call.Pos()).String()+": "+envName)
		}
		return true
	})
	return hits
}

func TestIsolateGitSnapshotsCustomGlobalIncludesAndRepeatedValues(t *testing.T) {
	t.Run("custom_global_with_includes_includeIf_and_repeated_values", func(t *testing.T) {
		seedRoot := t.TempDir()
		subDir := filepath.Join(seedRoot, "sub")
		if err := os.MkdirAll(subDir, 0o755); err != nil {
			t.Fatal(err)
		}
		matchedRepo := filepath.Join(seedRoot, "matched")
		if err := os.MkdirAll(matchedRepo, 0o755); err != nil {
			t.Fatal(err)
		}
		unmatchedRepo := t.TempDir()
		gitIn(t, matchedRepo, "init", "-q")
		gitIn(t, matchedRepo, "symbolic-ref", "HEAD", "refs/heads/feature-13610")
		gitIn(t, unmatchedRepo, "init", "-q")

		incFile := filepath.Join(subDir, "included.gitconfig")
		const incText = "[user]\n\tname = Included Author\n[safe]\n\tdirectory = /repo/three\n"
		if err := os.WriteFile(incFile, []byte(incText), 0o600); err != nil {
			t.Fatal(err)
		}
		condFile := filepath.Join(subDir, "conditional.gitconfig")
		const condText = "[user]\n\temail = conditional@fak.local\n"
		if err := os.WriteFile(condFile, []byte(condText), 0o600); err != nil {
			t.Fatal(err)
		}
		branchFile := filepath.Join(subDir, "branch.gitconfig")
		const branchText = "[testgit]\n\tbranchtag = active-branch\n"
		if err := os.WriteFile(branchFile, []byte(branchText), 0o600); err != nil {
			t.Fatal(err)
		}
		seedFile := filepath.Join(seedRoot, "custom.gitconfig")
		const seedText = "[core]\n" +
			"\tpreloadindex\n" +
			"[testgit]\n" +
			"\tempty =\n" +
			"\tspecial = \"  lead # ; \\\\ \\\" \\t\\nline2  \"\n" +
			"[safe]\n" +
			"\tdirectory = /repo/one\n" +
			"\tdirectory = /repo/two\n" +
			"[include]\n" +
			"\tpath = sub/included.gitconfig\n" +
			"[includeIf \"gitdir:./matched/\"]\n" +
			"\tpath = sub/conditional.gitconfig\n" +
			"[includeIf \"onbranch:feature-13610\"]\n" +
			"\tpath = sub/branch.gitconfig\n"
		if err := os.WriteFile(seedFile, []byte(seedText), 0o600); err != nil {
			t.Fatal(err)
		}

		t.Setenv("GIT_CONFIG_GLOBAL", seedFile)
		t.Setenv("GIT_CONFIG_NOSYSTEM", "")

		cleanup, err := IsolateGit()
		if err != nil {
			t.Fatalf("IsolateGit: %v", err)
		}
		t.Cleanup(cleanup)

		gotSafe := gitIn(t, unmatchedRepo, "config", "--global", "--includes", "--get-all", "safe.directory")
		wantSafe := "/repo/one\n/repo/two\n/repo/three"
		if strings.ReplaceAll(gotSafe, "\r\n", "\n") != wantSafe {
			t.Fatalf("safe.directory values = %q; want %q", gotSafe, wantSafe)
		}
		if got := gitIn(t, unmatchedRepo, "config", "user.name"); got != "Included Author" {
			t.Fatalf("included user.name = %q; want %q", got, "Included Author")
		}
		if got := gitIn(t, unmatchedRepo, "config", "--global", "--type=bool", "core.preloadindex"); got != "true" {
			t.Fatalf("implicit bool core.preloadindex = %q; want true", got)
		}
		if got := gitIn(t, unmatchedRepo, "config", "--global", "--get", "testgit.empty"); got != "" {
			t.Fatalf("empty value testgit.empty = %q; want empty", got)
		}
		cmd := exec.Command("git", "config", "--global", "--null", "--get", "testgit.special")
		cmd.Dir = unmatchedRepo
		rawSpecial, err := cmd.Output()
		if err != nil {
			t.Fatalf("read testgit.special: %v", err)
		}
		const wantSpecial = "  lead # ; \\ \" \t\nline2  \x00"
		if string(rawSpecial) != wantSpecial {
			t.Fatalf("special value = %q; want %q", string(rawSpecial), wantSpecial)
		}
		if got := gitIn(t, matchedRepo, "config", "user.email"); got != "conditional@fak.local" {
			t.Fatalf("matched repo user.email = %q; want conditional@fak.local", got)
		}
		if got := gitIn(t, matchedRepo, "config", "testgit.branchtag"); got != "active-branch" {
			t.Fatalf("matched repo testgit.branchtag = %q; want active-branch", got)
		}
		if got := gitIn(t, unmatchedRepo, "config", "--default", "none", "--get", "user.email"); got != "none" {
			t.Fatalf("unmatched repo user.email = %q; want none", got)
		}
		if got := gitIn(t, unmatchedRepo, "config", "--default", "none", "--get", "testgit.branchtag"); got != "none" {
			t.Fatalf("unmatched repo testgit.branchtag = %q; want none", got)
		}

		// Writes to --global land in the isolated snapshot and leave every caller file untouched.
		gitIn(t, unmatchedRepo, "config", "--global", "user.name", "Isolated Writer")
		gitIn(t, unmatchedRepo, "config", "--global", "--add", "safe.directory", "/repo/four")
		gitIn(t, unmatchedRepo, "config", "--global", "--unset", "core.preloadindex")

		for path, want := range map[string]string{
			seedFile:   seedText,
			incFile:    incText,
			condFile:   condText,
			branchFile: branchText,
		} {
			got, err := os.ReadFile(path)
			if err != nil {
				t.Fatalf("read caller file %s: %v", path, err)
			}
			if string(got) != want {
				t.Errorf("caller file %s was modified:\ngot:  %q\nwant: %q", path, got, want)
			}
		}

		// Post-snapshot edits to caller-included files cannot leak into isolated reads.
		if err := os.WriteFile(condFile, []byte("[user]\n\temail = mutated-caller@fak.local\n"), 0o600); err != nil {
			t.Fatal(err)
		}
		if got := gitIn(t, matchedRepo, "config", "user.email"); got != "conditional@fak.local" {
			t.Fatalf("matched repo user.email after caller file mutation = %q; want snapshot value conditional@fak.local", got)
		}
	})

	t.Run("xdg_and_home_sources_with_tilde_include", func(t *testing.T) {
		homeDir := t.TempDir()
		xdgDir := filepath.Join(t.TempDir(), "xdg")
		xdgGitDir := filepath.Join(xdgDir, "git")
		if err := os.MkdirAll(xdgGitDir, 0o755); err != nil {
			t.Fatal(err)
		}
		repo := t.TempDir()
		gitIn(t, repo, "init", "-q")

		xdgConfig := filepath.Join(xdgGitDir, "config")
		const xdgText = "[testgit]\n\tmulti = from-xdg\n\txdgonly = yes\n"
		if err := os.WriteFile(xdgConfig, []byte(xdgText), 0o600); err != nil {
			t.Fatal(err)
		}
		tildeInc := filepath.Join(homeDir, "tilde-extra.gitconfig")
		const tildeText = "[testgit]\n\ttilde = expanded\n"
		if err := os.WriteFile(tildeInc, []byte(tildeText), 0o600); err != nil {
			t.Fatal(err)
		}
		homeConfig := filepath.Join(homeDir, ".gitconfig")
		const homeText = "[testgit]\n\tmulti = from-home\n[include]\n\tpath = ~/tilde-extra.gitconfig\n"
		if err := os.WriteFile(homeConfig, []byte(homeText), 0o600); err != nil {
			t.Fatal(err)
		}

		unsetEnvForTest(t, "GIT_CONFIG_GLOBAL")
		t.Setenv("HOME", homeDir)
		t.Setenv("XDG_CONFIG_HOME", xdgDir)
		t.Setenv("GIT_CONFIG_NOSYSTEM", "")

		cleanup, err := IsolateGit()
		if err != nil {
			t.Fatalf("IsolateGit: %v", err)
		}
		t.Cleanup(cleanup)

		gotMulti := strings.ReplaceAll(gitIn(t, repo, "config", "--global", "--get-all", "testgit.multi"), "\r\n", "\n")
		if gotMulti != "from-xdg\nfrom-home" {
			t.Fatalf("merged XDG+HOME testgit.multi = %q; want from-xdg\\nfrom-home", gotMulti)
		}
		if got := gitIn(t, repo, "config", "--global", "testgit.xdgonly"); got != "yes" {
			t.Fatalf("testgit.xdgonly = %q; want yes", got)
		}
		if got := gitIn(t, repo, "config", "testgit.tilde"); got != "expanded" {
			t.Fatalf("testgit.tilde = %q; want expanded", got)
		}
		if got := gitIn(t, repo, "config", "--global", "--includes", "testgit.tilde"); got != "expanded" {
			t.Fatalf("--global --includes testgit.tilde = %q; want expanded", got)
		}

		gitIn(t, repo, "config", "--global", "testgit.xdgonly", "overridden")
		for path, want := range map[string]string{
			xdgConfig:  xdgText,
			homeConfig: homeText,
			tildeInc:   tildeText,
		} {
			got, err := os.ReadFile(path)
			if err != nil {
				t.Fatalf("read caller file %s: %v", path, err)
			}
			if string(got) != want {
				t.Errorf("caller file %s was modified: %q", path, got)
			}
		}
	})
}

func TestIsolateGitMissingGlobalConfig(t *testing.T) {
	t.Run("missing_custom_global_file", func(t *testing.T) {
		missing := filepath.Join(t.TempDir(), "absent.gitconfig")
		repo := t.TempDir()
		gitIn(t, repo, "init", "-q")

		t.Setenv("GIT_CONFIG_GLOBAL", missing)
		t.Setenv("GIT_CONFIG_NOSYSTEM", "")

		cleanup, err := IsolateGit()
		if err != nil {
			t.Fatalf("IsolateGit with missing GIT_CONFIG_GLOBAL: %v", err)
		}
		t.Cleanup(cleanup)

		if got := gitIn(t, repo, "config", "--global", "--list"); got != "" {
			t.Fatalf("isolated global --list = %q; want empty", got)
		}
		gitIn(t, repo, "config", "--global", "user.name", "fak-test")
		if _, err := os.Stat(missing); !os.IsNotExist(err) {
			t.Fatalf("caller's missing global config path was created or stat err = %v", err)
		}
	})

	t.Run("missing_home_and_xdg_configs", func(t *testing.T) {
		homeDir := t.TempDir()
		xdgDir := filepath.Join(t.TempDir(), "xdg")
		repo := t.TempDir()
		gitIn(t, repo, "init", "-q")

		unsetEnvForTest(t, "GIT_CONFIG_GLOBAL")
		t.Setenv("HOME", homeDir)
		t.Setenv("XDG_CONFIG_HOME", xdgDir)
		t.Setenv("GIT_CONFIG_NOSYSTEM", "")

		cleanup, err := IsolateGit()
		if err != nil {
			t.Fatalf("IsolateGit with absent HOME/XDG configs: %v", err)
		}
		t.Cleanup(cleanup)

		gitIn(t, repo, "config", "--global", "user.email", "test@fak.local")
		if entries, _ := os.ReadDir(homeDir); len(entries) != 0 {
			t.Fatalf("HOME dir received unexpected files: %v", entries)
		}
	})

	t.Run("missing_included_file", func(t *testing.T) {
		seed := filepath.Join(t.TempDir(), "seed.gitconfig")
		const seedText = "[core]\n\tlongpaths = true\n[include]\n\tpath = does-not-exist.gitconfig\n"
		if err := os.WriteFile(seed, []byte(seedText), 0o600); err != nil {
			t.Fatal(err)
		}
		repo := t.TempDir()
		gitIn(t, repo, "init", "-q")

		t.Setenv("GIT_CONFIG_GLOBAL", seed)
		cleanup, err := IsolateGit()
		if err != nil {
			t.Fatalf("IsolateGit with missing include target: %v", err)
		}
		t.Cleanup(cleanup)

		if got := gitIn(t, repo, "config", "--global", "core.longpaths"); got != "true" {
			t.Fatalf("core.longpaths = %q; want true", got)
		}
	})
}

func TestIsolateGitOmitsSecretValuesFromLogsAndErrors(t *testing.T) {
	const secret = "gh13610-secret-credential-sentinel-value"

	captureStreams := func(t *testing.T, fn func()) (stdout, stderr string) {
		t.Helper()
		origOut, origErr := os.Stdout, os.Stderr
		rOut, wOut, err := os.Pipe()
		if err != nil {
			t.Fatal(err)
		}
		rErr, wErr, err := os.Pipe()
		if err != nil {
			t.Fatal(err)
		}
		os.Stdout, os.Stderr = wOut, wErr
		defer func() {
			os.Stdout, os.Stderr = origOut, origErr
		}()
		var outBuf, errBuf bytes.Buffer
		doneOut := make(chan struct{})
		doneErr := make(chan struct{})
		go func() { _, _ = io.Copy(&outBuf, rOut); close(doneOut) }()
		go func() { _, _ = io.Copy(&errBuf, rErr); close(doneErr) }()

		fn()

		_ = wOut.Close()
		_ = wErr.Close()
		<-doneOut
		<-doneErr
		_ = rOut.Close()
		_ = rErr.Close()
		return outBuf.String(), errBuf.String()
	}

	t.Run("valid_secret_bearing_config", func(t *testing.T) {
		seed := filepath.Join(t.TempDir(), "secret.gitconfig")
		text := "[http]\n\textraHeader = Authorization: Bearer " + secret + "\n"
		if err := os.WriteFile(seed, []byte(text), 0o600); err != nil {
			t.Fatal(err)
		}
		t.Setenv("GIT_CONFIG_GLOBAL", seed)

		var cleanup func()
		var isolateErr error
		outStr, errStr := captureStreams(t, func() {
			cleanup, isolateErr = IsolateGit()
		})
		if isolateErr != nil {
			t.Fatalf("IsolateGit: %v", isolateErr)
		}
		t.Cleanup(cleanup)

		if strings.Contains(outStr, secret) || strings.Contains(errStr, secret) {
			t.Fatalf("secret leaked to process streams (stdoutLen=%d, stderrLen=%d)", len(outStr), len(errStr))
		}
		if runtime.GOOS != "windows" {
			info, err := os.Stat(os.Getenv("GIT_CONFIG_GLOBAL"))
			if err != nil {
				t.Fatal(err)
			}
			if mode := info.Mode().Perm(); mode != 0o600 {
				t.Fatalf("snapshot permissions = %o; want 0600", mode)
			}
		}
	})

	t.Run("malformed_secret_bearing_config", func(t *testing.T) {
		seed := filepath.Join(t.TempDir(), "malformed.gitconfig")
		text := "[http]\n\textraHeader = Authorization: Bearer " + secret + "\n[broken \"" + secret + "\n"
		if err := os.WriteFile(seed, []byte(text), 0o600); err != nil {
			t.Fatal(err)
		}
		t.Setenv("GIT_CONFIG_GLOBAL", seed)

		var isolateErr error
		outStr, errStr := captureStreams(t, func() {
			_, isolateErr = IsolateGit()
		})
		if isolateErr == nil {
			t.Fatal("IsolateGit succeeded on malformed gitconfig; want error")
		}
		if strings.Contains(isolateErr.Error(), secret) {
			t.Fatalf("IsolateGit error exposed secret value")
		}
		if strings.Contains(outStr, secret) || strings.Contains(errStr, secret) {
			t.Fatalf("secret leaked to process streams during error (stdoutLen=%d, stderrLen=%d)", len(outStr), len(errStr))
		}
	})
}
