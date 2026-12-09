package computebuild

import (
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
)

// fak-test:justify why=regression when=changed:internal/computebuild/**
// fak-test:runtime fast est=10ms
func TestSynthesizeCUDACgoEnvColabDriverDiscovery(t *testing.T) {
	if colabCUDADriverDir != "/usr/lib64-nvidia" {
		t.Fatalf("colabCUDADriverDir=%q want /usr/lib64-nvidia", colabCUDADriverDir)
	}
	if wslCUDADriverDir != "/usr/lib/wsl/lib" {
		t.Fatalf("wslCUDADriverDir=%q want /usr/lib/wsl/lib", wslCUDADriverDir)
	}

	root := t.TempDir()
	absentWSL := filepath.Join(root, "absent-wsl")
	colabDir := filepath.Join(root, "lib64-nvidia")
	toolkitDir := filepath.Join(root, "cuda", "lib64")
	stubDir := filepath.Join(toolkitDir, "stubs")
	existingDir := filepath.Join(root, "existing")
	for _, dir := range []string{colabDir, toolkitDir, stubDir, existingDir} {
		if err := os.MkdirAll(dir, 0o755); err != nil {
			t.Fatal(err)
		}
	}

	oldWSL, oldColab := wslCUDADriverDir, colabCUDADriverDir
	wslCUDADriverDir = absentWSL
	colabCUDADriverDir = colabDir
	t.Cleanup(func() {
		wslCUDADriverDir = oldWSL
		colabCUDADriverDir = oldColab
	})

	tc := &Toolchain{CUDALib: []string{toolkitDir, stubDir}}
	baseEnv := []string{
		"LD_LIBRARY_PATH=" + existingDir,
		"LIBRARY_PATH=/opt/existing",
	}

	emptyEnv := SynthesizeCUDACgoEnv(baseEnv, tc, root, false, nil)
	if strings.Contains(emptyEnv["LD_LIBRARY_PATH"], colabDir) {
		t.Fatalf("absent libcuda leaked into LD_LIBRARY_PATH: %q", emptyEnv["LD_LIBRARY_PATH"])
	}
	if strings.Contains(emptyEnv["CGO_LDFLAGS"], colabDir) || strings.Contains(emptyEnv["CGO_LDFLAGS"], "--disable-new-dtags") {
		t.Fatalf("absent libcuda leaked into CGO_LDFLAGS: %q", emptyEnv["CGO_LDFLAGS"])
	}
	if _, ok := emptyEnv["LIBRARY_PATH"]; ok {
		t.Fatalf("absent libcuda set LIBRARY_PATH: %q", emptyEnv["LIBRARY_PATH"])
	}

	if err := os.WriteFile(filepath.Join(colabDir, "libcuda.so.1"), []byte("driver"), 0o600); err != nil {
		t.Fatal(err)
	}
	callerRpaths := []string{"/opt/custom-rpath"}
	callerCopy := append([]string(nil), callerRpaths...)

	got := SynthesizeCUDACgoEnv(baseEnv, tc, root, false, callerRpaths)
	if !reflect.DeepEqual(callerRpaths, callerCopy) {
		t.Fatalf("caller rpaths mutated: got %v want %v", callerRpaths, callerCopy)
	}

	ldPath := got["LD_LIBRARY_PATH"]
	colabIdx := strings.Index(ldPath, colabDir)
	toolkitIdx := strings.Index(ldPath, toolkitDir)
	existingIdx := strings.Index(ldPath, existingDir)
	if colabIdx < 0 || toolkitIdx < 0 || existingIdx < 0 || colabIdx >= toolkitIdx || toolkitIdx >= existingIdx {
		t.Fatalf("LD_LIBRARY_PATH order mismatch: %q", ldPath)
	}
	if strings.Contains(ldPath, stubDir) {
		t.Fatalf("LD_LIBRARY_PATH included stub dir: %q", ldPath)
	}

	ldflags := got["CGO_LDFLAGS"]
	dtagsFlag := "-Wl,--disable-new-dtags"
	colabRpath := "-Wl,-rpath," + QuoteArg(colabDir)
	toolkitRpath := "-Wl,-rpath," + QuoteArg(toolkitDir)
	dtagsIdx := strings.Index(ldflags, dtagsFlag)
	colabRpathIdx := strings.Index(ldflags, colabRpath)
	toolkitRpathIdx := strings.Index(ldflags, toolkitRpath)
	if dtagsIdx < 0 || colabRpathIdx < 0 || toolkitRpathIdx < 0 {
		t.Fatalf("CGO_LDFLAGS missing expected rpath flags: %q", ldflags)
	}
	if dtagsIdx >= colabRpathIdx || colabRpathIdx >= toolkitRpathIdx {
		t.Fatalf("CGO_LDFLAGS rpath flag ordering wrong: %q", ldflags)
	}
	if strings.Contains(ldflags, "-Wl,-rpath,"+QuoteArg(stubDir)) {
		t.Fatalf("CGO_LDFLAGS included stub rpath: %q", ldflags)
	}
	if _, ok := got["LIBRARY_PATH"]; ok {
		t.Fatalf("soname-only libcuda.so.1 unexpectedly set LIBRARY_PATH: %q", got["LIBRARY_PATH"])
	}

	if err := os.WriteFile(filepath.Join(colabDir, "libcuda.so"), []byte("linker"), 0o600); err != nil {
		t.Fatal(err)
	}
	withLink := SynthesizeCUDACgoEnv(baseEnv, tc, root, false, nil)
	if !strings.Contains(withLink["CGO_LDFLAGS"], QuoteFlag("-L", colabDir)) {
		t.Fatalf("CGO_LDFLAGS missing -L for colab link dir: %q", withLink["CGO_LDFLAGS"])
	}
	wantLibPath := colabDir + string(os.PathListSeparator) + "/opt/existing"
	if withLink["LIBRARY_PATH"] != wantLibPath {
		t.Fatalf("LIBRARY_PATH=%q want %q", withLink["LIBRARY_PATH"], wantLibPath)
	}

	win := SynthesizeCUDACgoEnv(baseEnv, &Toolchain{IsWindows: true, CUDALib: []string{toolkitDir}}, root, false, nil)
	if _, ok := win["LD_LIBRARY_PATH"]; ok {
		t.Fatalf("Windows env set LD_LIBRARY_PATH: %q", win["LD_LIBRARY_PATH"])
	}
	if _, ok := win["LIBRARY_PATH"]; ok {
		t.Fatalf("Windows env set LIBRARY_PATH: %q", win["LIBRARY_PATH"])
	}
	if strings.Contains(win["CGO_LDFLAGS"], colabDir) || strings.Contains(win["CGO_LDFLAGS"], dtagsFlag) {
		t.Fatalf("Windows CGO_LDFLAGS leaked Linux driver flags: %q", win["CGO_LDFLAGS"])
	}
}

// fak-test:justify why=regression when=changed:internal/computebuild/**
// fak-test:runtime fast est=10ms
func TestSynthesizeCUDACgoEnvWSLDriverRpath(t *testing.T) {
	root := t.TempDir()
	wslDir := filepath.Join(root, "wsl-lib")
	absentColab := filepath.Join(root, "absent-colab")
	if err := os.MkdirAll(wslDir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(wslDir, "libcuda.so.1"), []byte("driver"), 0o600); err != nil {
		t.Fatal(err)
	}

	oldWSL, oldColab := wslCUDADriverDir, colabCUDADriverDir
	wslCUDADriverDir = wslDir
	colabCUDADriverDir = absentColab
	t.Cleanup(func() {
		wslCUDADriverDir = oldWSL
		colabCUDADriverDir = oldColab
	})

	got := SynthesizeCUDACgoEnv(nil, &Toolchain{}, root, false, nil)
	if !strings.Contains(got["LD_LIBRARY_PATH"], wslDir) {
		t.Fatalf("LD_LIBRARY_PATH missing WSL driver dir: %q", got["LD_LIBRARY_PATH"])
	}
	if !strings.Contains(got["CGO_LDFLAGS"], "-Wl,--disable-new-dtags") || !strings.Contains(got["CGO_LDFLAGS"], "-Wl,-rpath,"+QuoteArg(wslDir)) {
		t.Fatalf("CGO_LDFLAGS missing WSL rpath/dtags: %q", got["CGO_LDFLAGS"])
	}
}
