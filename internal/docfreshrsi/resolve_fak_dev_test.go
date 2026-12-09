package docfreshrsi

import (
	"errors"
	"os"
	"path/filepath"
	"testing"
)

func setFakDevVars(t *testing.T, exe func() (string, error), lookPath func(string) (string, error), stat func(string) (os.FileInfo, error)) {
	t.Helper()
	oldExe, oldLook, oldStat := docfreshrsiExecutable, docfreshrsiLookPath, docfreshrsiStat
	docfreshrsiExecutable, docfreshrsiLookPath, docfreshrsiStat = exe, lookPath, stat
	t.Cleanup(func() {
		docfreshrsiExecutable, docfreshrsiLookPath, docfreshrsiStat = oldExe, oldLook, oldStat
	})
}

func TestResolveFakDevBinRunningFakDev(t *testing.T) {
	setFakDevVars(t,
		func() (string, error) { return "/opt/fak/fak-dev", nil },
		func(string) (string, error) {
			t.Fatal("LookPath should not be called when running fak-dev")
			return "/stale/path/fak-dev", nil
		},
		func(string) (os.FileInfo, error) { return nil, errors.New("not found") })
	got, err := resolveFakDevBin()
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if got != "/opt/fak/fak-dev" {
		t.Fatalf("got %q", got)
	}
}

func TestResolveFakDevBinRunningFakDevExe(t *testing.T) {
	setFakDevVars(t,
		func() (string, error) { return "/opt/fak/FAK-DEV.EXE", nil },
		func(string) (string, error) { return "", errors.New("not found") },
		func(string) (os.FileInfo, error) { return nil, errors.New("not found") })
	got, err := resolveFakDevBin()
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if got != "/opt/fak/FAK-DEV.EXE" {
		t.Fatalf("got %q", got)
	}
}

func TestResolveFakDevBinSiblingFakDev(t *testing.T) {
	dir := t.TempDir()
	local := filepath.Join(dir, "fak-dev")
	if err := os.WriteFile(local, []byte("x"), 0o755); err != nil {
		t.Fatal(err)
	}
	setFakDevVars(t,
		func() (string, error) { return filepath.Join(dir, "other"), nil },
		func(string) (string, error) {
			t.Fatal("LookPath should not be called when sibling fak-dev exists")
			return "/stale/path/fak-dev", nil
		},
		os.Stat)
	got, err := resolveFakDevBin()
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if got != local {
		t.Fatalf("got %q", got)
	}
}

func TestResolveFakDevBinSiblingFakDevExe(t *testing.T) {
	dir := t.TempDir()
	local := filepath.Join(dir, "fak-dev.exe")
	if err := os.WriteFile(local, []byte("x"), 0o755); err != nil {
		t.Fatal(err)
	}
	setFakDevVars(t,
		func() (string, error) { return filepath.Join(dir, "other"), nil },
		func(string) (string, error) {
			t.Fatal("LookPath should not be called when sibling fak-dev exists")
			return "/stale/path/fak-dev", nil
		},
		os.Stat)
	got, err := resolveFakDevBin()
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if got != local {
		t.Fatalf("got %q", got)
	}
}

func TestResolveFakDevBinSiblingDirectoryIgnored(t *testing.T) {
	dir := t.TempDir()
	if err := os.Mkdir(filepath.Join(dir, "fak-dev"), 0o755); err != nil {
		t.Fatal(err)
	}
	local := filepath.Join(dir, "fak-dev.exe")
	if err := os.WriteFile(local, []byte("x"), 0o755); err != nil {
		t.Fatal(err)
	}
	setFakDevVars(t,
		func() (string, error) { return filepath.Join(dir, "other"), nil },
		func(string) (string, error) {
			t.Fatal("LookPath should not be called when sibling fak-dev exists")
			return "/stale/path/fak-dev", nil
		},
		os.Stat)
	got, err := resolveFakDevBin()
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if got != local {
		t.Fatalf("got %q", got)
	}
}

func TestResolveFakDevBinLookPathFallback(t *testing.T) {
	setFakDevVars(t,
		func() (string, error) { return filepath.Join(t.TempDir(), "other"), nil },
		func(name string) (string, error) {
			if name == "fak-dev" {
				return "/usr/bin/fak-dev", nil
			}
			return "", errors.New("not found")
		},
		func(string) (os.FileInfo, error) { return nil, errors.New("not found") })
	got, err := resolveFakDevBin()
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if got != "/usr/bin/fak-dev" {
		t.Fatalf("got %q", got)
	}
}

func TestResolveFakDevBinLookPathFallbackExe(t *testing.T) {
	setFakDevVars(t,
		func() (string, error) { return filepath.Join(t.TempDir(), "other"), nil },
		func(name string) (string, error) {
			if name == "fak-dev.exe" {
				return "/usr/bin/fak-dev.exe", nil
			}
			return "", errors.New("not found")
		},
		func(string) (os.FileInfo, error) { return nil, errors.New("not found") })
	got, err := resolveFakDevBin()
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if got != "/usr/bin/fak-dev.exe" {
		t.Fatalf("got %q", got)
	}
}

func TestResolveFakDevBinExecutableErrorFallback(t *testing.T) {
	setFakDevVars(t,
		func() (string, error) { return "", errors.New("exec error") },
		func(name string) (string, error) {
			if name == "fak-dev" {
				return "/usr/bin/fak-dev", nil
			}
			return "", errors.New("not found")
		},
		func(string) (os.FileInfo, error) { return nil, errors.New("not found") })
	got, err := resolveFakDevBin()
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if got != "/usr/bin/fak-dev" {
		t.Fatalf("got %q", got)
	}
}

func TestResolveFakDevBinNotFound(t *testing.T) {
	setFakDevVars(t,
		func() (string, error) { return "", errors.New("exec error") },
		func(string) (string, error) { return "", errors.New("not found") },
		func(string) (os.FileInfo, error) { return nil, errors.New("not found") })
	if _, err := resolveFakDevBin(); err == nil {
		t.Fatal("expected error")
	}
}
