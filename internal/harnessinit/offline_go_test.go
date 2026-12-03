package harnessinit

import (
	"context"
	"encoding/json"
	"go/ast"
	"go/parser"
	"go/token"
	"io"
	"os"
	"path/filepath"
	"reflect"
	"runtime"
	"slices"
	"strings"
	"testing"
)

func TestMain(m *testing.M) {
	if handled, code := maybeRunFakeGoBinary(); handled {
		os.Exit(code)
	}
	os.Exit(m.Run())
}

// fak-test:justify why=regression when=changed:internal/harnessinit/**
// fak-test:runtime fast est=1ms lane=default
func TestOfflineGoEnvBlocksPrivateModuleProxyBypass(t *testing.T) {
	t.Parallel()
	environ := []string{
		"GOPRIVATE=example.invalid/private",
		"GONOPROXY=example.invalid/private",
		"GONOSUMDB=example.invalid/private",
	}
	before := slices.Clone(environ)
	got := offlineGoEnv(environ)
	var noProxy []string
	for _, kv := range got {
		key, _, _ := strings.Cut(kv, "=")
		if strings.EqualFold(key, "GONOPROXY") {
			noProxy = append(noProxy, kv)
		}
	}
	if !slices.Equal(noProxy, []string{"GONOPROXY=none"}) {
		t.Fatalf("private modules must not bypass GOPROXY=off: GONOPROXY entries = %q", noProxy)
	}
	for _, preserved := range []string{environ[0], environ[2]} {
		if !slices.Contains(got, preserved) {
			t.Fatalf("offlineGoEnv lost caller setting %q", preserved)
		}
	}
	if !slices.Equal(environ, before) {
		t.Fatal("offlineGoEnv changed the caller environment")
	}
}

func TestOfflineGoEnvPinsLocalToolchainAndDropsGOROOT(t *testing.T) {
	got := offlineGoEnv([]string{
		"PATH=/usr/local/go/bin", "GOROOT=/sdk/go1.26.6", "GOTOOLCHAIN=auto", "GOPROXY=https://proxy.golang.org,direct",
		"GOSUMDB=sum.golang.org", "GOWORK=/w/go.work", "GOTOOLCHAIN_INTERNAL_SWITCH_COUNT=1", "GOFLAGS=-mod=mod", "HOME=/h",
	})
	want := []string{"PATH=/usr/local/go/bin", "GOFLAGS=-mod=mod", "HOME=/h", "GOPROXY=off", "GONOPROXY=none", "GOSUMDB=off", "GOWORK=off", "GOTOOLCHAIN=local"}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("offlineGoEnv=%q\nwant %q", got, want)
	}
}

func TestRequiredGoVersionTakesHighestDirective(t *testing.T) {
	product := []byte("// generated\nmodule example.test/p\n\ngo 1.26\n\nrequire github.com/anthony-chaudhary/fak v0.0.0\n")
	repo := []byte("module github.com/anthony-chaudhary/fak\n\ngo 1.26.0 // minimum\n\ntoolchain go1.26.6\n")
	if got := requiredGoVersion(product, repo); got != "1.26.0" {
		t.Fatalf("requiredGoVersion=%q, want 1.26.0", got)
	}
	if got := goModDirective(repo, "toolchain"); got != "go1.26.6" {
		t.Fatalf("toolchain directive=%q", got)
	}
	if got := requiredGoVersion([]byte("module x\n")); got != "" {
		t.Fatalf("missing directive=%q", got)
	}
}

func TestCompareGoVersionsMatchesToolchainOrdering(t *testing.T) {
	ordered := []string{"1.23.1", "1.26", "1.26beta1", "1.26rc1", "1.26rc2", "go1.26.0", "go1.26.6 X:nocoverageredesign", "devel go1.26.6-abc", "1.27"}
	for i := range ordered {
		for j := range ordered {
			got := compareGoVersions(ordered[i], ordered[j])
			want := 0
			if i < j {
				want = -1
			} else if i > j {
				want = 1
			}
			if got != want {
				t.Fatalf("compare(%q,%q)=%d want %d", ordered[i], ordered[j], got, want)
			}
		}
	}
	for _, bad := range []string{"", "go", "1", "1.x", "1.26.x", "1.26gamma1"} {
		if compareGoVersions(bad, "1.0") >= 0 {
			t.Fatalf("unparseable %q must sort below any real version", bad)
		}
	}
	// The failing host: PATH go1.23.1 cannot satisfy the generated product, cached go1.26.6 can.
	if compareGoVersions("go1.23.1", "1.26.0") >= 0 || compareGoVersions("go1.26.6", "1.26.0") < 0 || compareGoVersions("go1.26.0", "1.26") < 0 {
		t.Fatal("satisfaction ordering broken")
	}
}

func TestOfflineGoCandidatesOrder(t *testing.T) {
	cached := []cachedToolchain{
		{version: "go1.24.0", bin: "/mod/golang.org/toolchain@v0.0.1-go1.24.0.darwin-arm64/bin/go"},
		{version: "go1.26.8", bin: "/mod/golang.org/toolchain@v0.0.1-go1.26.8.darwin-arm64/bin/go"},
		{version: "go1.26.0", bin: "/mod/golang.org/toolchain@v0.0.1-go1.26.0.darwin-arm64/bin/go"},
		{version: "go1.26.6", bin: "/mod/golang.org/toolchain@v0.0.1-go1.26.6.darwin-arm64/bin/go"},
	}
	got := offlineGoCandidates("", "/usr/local/go/bin/go", "go1.26.6", "go1.26.0", cached)
	want := []string{
		"/usr/local/go/bin/go",
		"/mod/golang.org/toolchain@v0.0.1-go1.26.6.darwin-arm64/bin/go",
		"/mod/golang.org/toolchain@v0.0.1-go1.26.0.darwin-arm64/bin/go",
		"/mod/golang.org/toolchain@v0.0.1-go1.26.8.darwin-arm64/bin/go",
		"/mod/golang.org/toolchain@v0.0.1-go1.24.0.darwin-arm64/bin/go",
	}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("candidates=%q\nwant %q", got, want)
	}
	// A GOROOT exported by a `go run` parent comes first and duplicates collapse.
	got = offlineGoCandidates(cached[3].bin, cached[3].bin, "go1.26.6", "", cached)
	if got[0] != cached[3].bin || slices.Index(got[1:], cached[3].bin) >= 0 || len(got) != len(cached) {
		t.Fatalf("goroot-first dedupe=%q", got)
	}
	if got := offlineGoCandidates("", "", "", "", nil); len(got) != 0 {
		t.Fatalf("empty host candidates=%q", got)
	}
}

type fakeGoSpec struct {
	GOROOT     string `json:"goroot"`
	GOMODCACHE string `json:"gomodcache"`
	GOVERSION  string `json:"goversion"`
	EnvLogPath string `json:"env_log_path,omitempty"`
}

type fakeGoInvocation struct {
	Args      []string `json:"args"`
	HasGOROOT bool     `json:"has_goroot"`
	GOROOT    string   `json:"goroot,omitempty"`
}

func maybeRunFakeGoBinary() (bool, int) {
	if len(os.Args) == 0 {
		return false, 0
	}
	raw, err := os.ReadFile(os.Args[0] + ".fakego.json")
	if err != nil {
		exe, exeErr := os.Executable()
		if exeErr != nil {
			return false, 0
		}
		raw, err = os.ReadFile(exe + ".fakego.json")
		if err != nil {
			return false, 0
		}
	}
	var spec fakeGoSpec
	if err := json.Unmarshal(raw, &spec); err != nil {
		_, _ = os.Stderr.WriteString("invalid fake go spec: " + err.Error() + "\n")
		return true, 2
	}
	requiredOffline := map[string]string{
		"GOPROXY":     "off",
		"GONOPROXY":   "none",
		"GOSUMDB":     "off",
		"GOWORK":      "off",
		"GOTOOLCHAIN": "local",
	}
	for key, want := range requiredOffline {
		if got := os.Getenv(key); got != want {
			_, _ = os.Stderr.WriteString("missing offline guard " + key + "=" + got + "\n")
			return true, 2
		}
	}
	_, hasGOROOT := os.LookupEnv("GOROOT")
	if spec.EnvLogPath != "" {
		entry, _ := json.Marshal(fakeGoInvocation{
			Args:      os.Args[1:],
			HasGOROOT: hasGOROOT,
			GOROOT:    os.Getenv("GOROOT"),
		})
		f, err := os.OpenFile(spec.EnvLogPath, os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o600)
		if err == nil {
			_, _ = f.Write(append(entry, '\n'))
			_ = f.Close()
		}
	}
	args := os.Args[1:]
	if len(args) < 2 || args[0] != "env" {
		_, _ = os.Stderr.WriteString("fake go only supports env queries\n")
		return true, 2
	}
	goroot := spec.GOROOT
	if v := os.Getenv("GOROOT"); v != "" {
		goroot = v
	}
	gomodcache := spec.GOMODCACHE
	if v := os.Getenv("GOMODCACHE"); v != "" {
		gomodcache = v
	}
	values := map[string]string{
		"GOROOT":     goroot,
		"GOMODCACHE": gomodcache,
		"GOVERSION":  spec.GOVERSION,
	}
	if args[1] == "-json" {
		out := map[string]string{}
		for _, key := range args[2:] {
			out[key] = values[key]
		}
		enc, _ := json.Marshal(out)
		_, _ = os.Stdout.Write(append(enc, '\n'))
		return true, 0
	}
	if len(args) == 2 {
		_, _ = os.Stdout.WriteString(values[args[1]] + "\n")
		return true, 0
	}
	return true, 2
}

func installFakeGo(t *testing.T, bin string, spec fakeGoSpec) string {
	t.Helper()
	if err := os.MkdirAll(filepath.Dir(bin), 0o755); err != nil {
		t.Fatal(err)
	}
	self, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	src, err := os.Open(self)
	if err != nil {
		t.Fatal(err)
	}
	defer src.Close()
	dst, err := os.OpenFile(bin, os.O_CREATE|os.O_WRONLY|os.O_TRUNC, 0o755)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := io.Copy(dst, src); err != nil {
		_ = dst.Close()
		t.Fatal(err)
	}
	if err := dst.Close(); err != nil {
		t.Fatal(err)
	}
	raw, err := json.Marshal(spec)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(bin+".fakego.json", raw, 0o600); err != nil {
		t.Fatal(err)
	}
	return bin
}

func stubRuntimeGOROOT(t *testing.T, root string) {
	t.Helper()
	prev := runtimeGOROOT
	runtimeGOROOT = func() string { return root }
	t.Cleanup(func() { runtimeGOROOT = prev })
}

func readFakeGoInvocations(t *testing.T, path string) []fakeGoInvocation {
	t.Helper()
	raw, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	var out []fakeGoInvocation
	for _, line := range strings.Split(strings.TrimSpace(string(raw)), "\n") {
		if strings.TrimSpace(line) == "" {
			continue
		}
		var inv fakeGoInvocation
		if err := json.Unmarshal([]byte(line), &inv); err != nil {
			t.Fatal(err)
		}
		out = append(out, inv)
	}
	return out
}

func unsetEnvForTest(t *testing.T, key string) {
	t.Helper()
	prev, had := os.LookupEnv(key)
	if err := os.Unsetenv(key); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if had {
			_ = os.Setenv(key, prev)
		} else {
			_ = os.Unsetenv(key)
		}
	})
}

func writeOfflineModFixture(t *testing.T) (productDir, repoRoot string) {
	t.Helper()
	base := t.TempDir()
	productDir = filepath.Join(base, "product")
	repoRoot = filepath.Join(base, "repo")
	if err := os.MkdirAll(productDir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(repoRoot, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(productDir, "go.mod"), []byte("module example.test/p\n\ngo 1.26\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(repoRoot, "go.mod"), []byte("module github.com/anthony-chaudhary/fak\n\ngo 1.26.0\n\ntoolchain go1.26.6\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	return productDir, repoRoot
}

// fak-test:justify why=regression when=changed:internal/harnessinit/**
// fak-test:runtime medium est=2s lane=default
func TestResolveOfflineGoSurvivesWithoutSuitablePathGo(t *testing.T) {
	ctx := context.Background()

	t.Run("goroot_candidate_from_toolchain_when_path_go_is_too_old", func(t *testing.T) {
		productDir, repoRoot := writeOfflineModFixture(t)
		work := t.TempDir()
		emptyMod := filepath.Join(work, "empty-mod")
		sdk126 := filepath.Join(work, "sdk-1.26.6")
		wantBin := installFakeGo(t, goExecutable(sdk126), fakeGoSpec{
			GOROOT:     sdk126,
			GOMODCACHE: emptyMod,
			GOVERSION:  "go1.26.6",
		})
		oldPath := filepath.Join(work, "old-path")
		installFakeGo(t, goExecutable(oldPath), fakeGoSpec{
			GOROOT:     sdk126,
			GOMODCACHE: emptyMod,
			GOVERSION:  "go1.23.1",
		})
		stubRuntimeGOROOT(t, "")
		unsetEnvForTest(t, "GOROOT")
		unsetEnvForTest(t, "GOMODCACHE")
		t.Setenv("PATH", filepath.Join(oldPath, "bin"))

		got, err := resolveOfflineGo(ctx, productDir, repoRoot)
		if err != nil {
			t.Fatalf("resolveOfflineGo failed: %v", err)
		}
		if got != wantBin {
			t.Fatalf("resolveOfflineGo=%q, want GOROOT candidate %q", got, wantBin)
		}
	})

	t.Run("goroot_candidate_retained_when_path_has_no_go", func(t *testing.T) {
		productDir, repoRoot := writeOfflineModFixture(t)
		work := t.TempDir()
		emptyMod := filepath.Join(work, "empty-mod")
		sdk126 := filepath.Join(work, "sdk-1.26.6")
		wantBin := installFakeGo(t, goExecutable(sdk126), fakeGoSpec{
			GOROOT:     sdk126,
			GOMODCACHE: emptyMod,
			GOVERSION:  "go1.26.6",
		})
		stubRuntimeGOROOT(t, sdk126)
		unsetEnvForTest(t, "GOROOT")
		unsetEnvForTest(t, "GOMODCACHE")
		t.Setenv("PATH", t.TempDir())

		got, err := resolveOfflineGo(ctx, productDir, repoRoot)
		if err != nil {
			t.Fatalf("resolveOfflineGo without PATH go failed: %v", err)
		}
		if got != wantBin {
			t.Fatalf("resolveOfflineGo=%q, want %q", got, wantBin)
		}
	})

	t.Run("host_runtime_goroot_prioritized_when_path_has_no_go", func(t *testing.T) {
		if strings.TrimSpace(runtime.GOROOT()) == "" || !fileExists(goExecutable(runtime.GOROOT())) {
			t.Fatal("expected host test binary to have a local runtime GOROOT")
		}
		productDir, repoRoot := writeOfflineModFixture(t)
		unsetEnvForTest(t, "GOROOT")
		unsetEnvForTest(t, "GOMODCACHE")
		t.Setenv("PATH", t.TempDir())

		got, err := resolveOfflineGo(ctx, productDir, repoRoot)
		if err != nil {
			t.Fatalf("resolveOfflineGo without PATH go failed: %v", err)
		}
		if got != goExecutable(runtime.GOROOT()) {
			t.Fatalf("resolveOfflineGo=%q, want %q", got, goExecutable(runtime.GOROOT()))
		}
	})

	t.Run("modcache_toolchain_from_selected_go_when_ambient_unset", func(t *testing.T) {
		productDir, repoRoot := writeOfflineModFixture(t)
		work := t.TempDir()
		modcache := filepath.Join(work, "modcache")
		cachedRoot := filepath.Join(modcache, "golang.org", goToolchainModulePrefix+"go1.26.6."+runtime.GOOS+"-"+runtime.GOARCH)
		wantBin := installFakeGo(t, goExecutable(cachedRoot), fakeGoSpec{
			GOROOT:     cachedRoot,
			GOMODCACHE: modcache,
			GOVERSION:  "go1.26.6",
		})
		sdk123 := filepath.Join(work, "sdk-1.23.1")
		installFakeGo(t, goExecutable(sdk123), fakeGoSpec{
			GOROOT:     sdk123,
			GOMODCACHE: modcache,
			GOVERSION:  "go1.23.1",
		})
		stubRuntimeGOROOT(t, "")
		unsetEnvForTest(t, "GOROOT")
		unsetEnvForTest(t, "GOMODCACHE")
		t.Setenv("PATH", filepath.Join(sdk123, "bin"))

		got, err := resolveOfflineGo(ctx, productDir, repoRoot)
		if err != nil {
			t.Fatalf("resolveOfflineGo with cached toolchain failed: %v", err)
		}
		if got != wantBin {
			t.Fatalf("resolveOfflineGo=%q, want cached toolchain %q", got, wantBin)
		}
	})
}

// fak-test:justify why=regression when=changed:internal/harnessinit/**
// fak-test:runtime fast est=300ms lane=default
func TestOfflineGoFactsQueriedBeforeScrubAndPassedExplicitly(t *testing.T) {
	ctx := context.Background()
	productDir, repoRoot := writeOfflineModFixture(t)
	work := t.TempDir()
	logPath := filepath.Join(work, "invocations.jsonl")
	modcache := filepath.Join(work, "modcache")

	sdk126 := filepath.Join(work, "sdk-1.26.6")
	wantBin := installFakeGo(t, goExecutable(sdk126), fakeGoSpec{
		GOROOT:     sdk126,
		GOMODCACHE: modcache,
		GOVERSION:  "go1.26.6",
		EnvLogPath: logPath,
	})
	sdk123 := filepath.Join(work, "sdk-1.23.1")
	pathBin := installFakeGo(t, goExecutable(sdk123), fakeGoSpec{
		GOROOT:     sdk123,
		GOMODCACHE: modcache,
		GOVERSION:  "go1.23.1",
		EnvLogPath: logPath,
	})

	stubRuntimeGOROOT(t, "")
	t.Setenv("GOROOT", sdk126)
	t.Setenv("GOMODCACHE", modcache)
	t.Setenv("PATH", filepath.Join(sdk123, "bin"))

	facts := discoverOfflineGoFacts(ctx, filepath.Dir(productDir), os.Environ())
	if facts.GOROOT != sdk126 || facts.GOMODCACHE != modcache || facts.PathGo != pathBin {
		t.Fatalf("discovered facts=%+v, want GOROOT=%q GOMODCACHE=%q PathGo=%q", facts, sdk126, modcache, pathBin)
	}

	// Poison ambient env before calling resolveOfflineGoWithFacts to prove resolution
	// consumes the explicit facts struct rather than re-reading os.Getenv.
	t.Setenv("GOROOT", filepath.Join(work, "poison-goroot"))
	t.Setenv("GOMODCACHE", filepath.Join(work, "poison-modcache"))

	got, err := resolveOfflineGoWithFacts(ctx, productDir, repoRoot, facts)
	if err != nil {
		t.Fatalf("resolveOfflineGoWithFacts failed: %v", err)
	}
	if got != wantBin {
		t.Fatalf("resolveOfflineGoWithFacts=%q, want %q", got, wantBin)
	}

	invocations := readFakeGoInvocations(t, logPath)
	if len(invocations) != 2 {
		t.Fatalf("invocations=%+v, want 2 (pre-scrub discovery + post-scrub GOVERSION)", invocations)
	}
	if !slices.Equal(invocations[0].Args, []string{"env", "-json", "GOROOT", "GOMODCACHE"}) || !invocations[0].HasGOROOT || invocations[0].GOROOT != sdk126 {
		t.Fatalf("discovery call did not run before GOROOT scrub: %+v", invocations[0])
	}
	if !slices.Equal(invocations[1].Args, []string{"env", "GOVERSION"}) || invocations[1].HasGOROOT {
		t.Fatalf("candidate GOVERSION probe did not scrub GOROOT: %+v", invocations[1])
	}
}

// fak-test:justify why=regression when=changed:internal/harnessinit/**
// fak-test:runtime fast est=5ms lane=default
func TestOfflineGoSourceHasNoAmbientEnvReads(t *testing.T) {
	t.Parallel()
	fset := token.NewFileSet()
	file, err := parser.ParseFile(fset, "offline_go.go", nil, 0)
	if err != nil {
		t.Fatal(err)
	}
	ast.Inspect(file, func(n ast.Node) bool {
		call, ok := n.(*ast.CallExpr)
		if !ok {
			return true
		}
		sel, ok := call.Fun.(*ast.SelectorExpr)
		if !ok {
			return true
		}
		pkg, ok := sel.X.(*ast.Ident)
		if ok && pkg.Name == "os" && (sel.Sel.Name == "Getenv" || sel.Sel.Name == "LookupEnv") {
			pos := fset.Position(call.Pos())
			t.Errorf("offline_go.go:%d calls os.%s; derive Go facts through bounded `go env` instead", pos.Line, sel.Sel.Name)
		}
		return true
	})
}
