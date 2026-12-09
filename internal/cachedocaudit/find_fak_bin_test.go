package cachedocaudit

import (
	"errors"
	"os"
	"path/filepath"
	"testing"
)

func stubFakResolution(t *testing.T, exe string, exeErr error, lookPath func(string) (string, error)) {
	t.Helper()
	oldExe, oldLook := cachedocauditExecutable, cachedocauditLookPath
	cachedocauditExecutable = func() (string, error) { return exe, exeErr }
	cachedocauditLookPath = lookPath
	t.Cleanup(func() {
		cachedocauditExecutable = oldExe
		cachedocauditLookPath = oldLook
	})
}

func TestFindFakBinExecutableFirst(t *testing.T) {
	stubFakResolution(t, "/opt/fak/fak", nil, func(string) (string, error) {
		t.Fatal("LookPath must not be called when executable is fak")
		return "", errors.New("unreachable")
	})
	if got := findFakBin(""); got != "/opt/fak/fak" {
		t.Fatalf("got %q, want /opt/fak/fak", got)
	}
}

func TestFindFakBinExecutableExeSuffix(t *testing.T) {
	stubFakResolution(t, "/opt/fak/FAK.EXE", nil, func(string) (string, error) {
		t.Fatal("LookPath must not be called when executable is fak")
		return "", errors.New("unreachable")
	})
	if got := findFakBin(""); got != "/opt/fak/FAK.EXE" {
		t.Fatalf("got %q, want /opt/fak/FAK.EXE", got)
	}
}

func TestFindFakBinNonFakExecutableFallsBackToLookPath(t *testing.T) {
	stubFakResolution(t, "/usr/bin/go", nil, func(name string) (string, error) {
		if name == "fak" {
			return "/usr/bin/fak", nil
		}
		return "", errors.New("not found")
	})
	if got := findFakBin(""); got != "/usr/bin/fak" {
		t.Fatalf("got %q, want /usr/bin/fak", got)
	}
}

func TestFindFakBinLookPathExeFallback(t *testing.T) {
	stubFakResolution(t, "/usr/bin/go", nil, func(name string) (string, error) {
		if name == "fak.exe" {
			return "/usr/bin/fak.exe", nil
		}
		return "", errors.New("not found")
	})
	if got := findFakBin(""); got != "/usr/bin/fak.exe" {
		t.Fatalf("got %q, want /usr/bin/fak.exe", got)
	}
}

func TestFindFakBinRootFallback(t *testing.T) {
	root := t.TempDir()
	local := filepath.Join(root, "fak")
	if err := os.WriteFile(local, []byte("x"), 0755); err != nil {
		t.Fatal(err)
	}
	stubFakResolution(t, "/usr/bin/go", nil, func(string) (string, error) {
		return "", errors.New("not found")
	})
	if got := findFakBin(root); got != local {
		t.Fatalf("got %q, want %q", got, local)
	}
}

func TestFindFakBinRootExeFallback(t *testing.T) {
	root := t.TempDir()
	local := filepath.Join(root, "fak.exe")
	if err := os.WriteFile(local, []byte("x"), 0755); err != nil {
		t.Fatal(err)
	}
	stubFakResolution(t, "/usr/bin/go", nil, func(string) (string, error) {
		return "", errors.New("not found")
	})
	if got := findFakBin(root); got != local {
		t.Fatalf("got %q, want %q", got, local)
	}
}

func TestFindFakBinEmpty(t *testing.T) {
	stubFakResolution(t, "/usr/bin/go", nil, func(string) (string, error) {
		return "", errors.New("not found")
	})
	if got := findFakBin(""); got != "" {
		t.Fatalf("got %q, want empty", got)
	}
}

func TestFindFakBinExecutableErrorFallsBack(t *testing.T) {
	stubFakResolution(t, "", errors.New("no executable"), func(name string) (string, error) {
		if name == "fak" {
			return "/usr/bin/fak", nil
		}
		return "", errors.New("not found")
	})
	if got := findFakBin(""); got != "/usr/bin/fak" {
		t.Fatalf("got %q, want /usr/bin/fak", got)
	}
}

func TestRunLiveExplicitFakBinOverridesFindFakBin(t *testing.T) {
	oldExe, oldLook := cachedocauditExecutable, cachedocauditLookPath
	cachedocauditExecutable = func() (string, error) {
		t.Fatal("Executable must not be called when explicit fakBin is set")
		return "", errors.New("unreachable")
	}
	cachedocauditLookPath = func(string) (string, error) {
		t.Fatal("LookPath must not be called when explicit fakBin is set")
		return "", errors.New("unreachable")
	}
	t.Cleanup(func() {
		cachedocauditExecutable = oldExe
		cachedocauditLookPath = oldLook
	})
	m := &Manifest{ManifestPath: "m.json", Doc: "doc"}
	_, notes := RunLive("", m, "/explicit/bin")
	if len(notes) != 0 {
		t.Fatalf("got notes %v, want none", notes)
	}
}

func TestRunLiveSkipsWhenNoFakFound(t *testing.T) {
	stubFakResolution(t, "/usr/bin/go", nil, func(string) (string, error) {
		return "", errors.New("not found")
	})
	m := &Manifest{ManifestPath: "m.json", Doc: "doc"}
	_, notes := RunLive("", m, "")
	if len(notes) != 1 {
		t.Fatalf("got notes %v, want one skip note", notes)
	}
}
