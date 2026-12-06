package main

import (
	"bytes"
	"os"
	"path/filepath"
	"testing"
	"time"
)

func TestCodexMCPUninstallRetainsSiblingServerArtifacts(t *testing.T) {
	origProbe := codexMCPInitializeProbe
	codexMCPInitializeProbe = func(string, []string, time.Duration) (bool, string) { return true, "ok" }
	defer func() { codexMCPInitializeProbe = origProbe }()

	tmp := t.TempDir()
	cfg := filepath.Join(tmp, "config.toml")
	polA := filepath.Join(tmp, "policy-a.json")
	polB := filepath.Join(tmp, "policy-b.json")
	if err := os.WriteFile(polA, []byte(`{"default":"allow"}`), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(polB, []byte(`{"default":"deny"}`), 0o600); err != nil {
		t.Fatal(err)
	}

	var out, errBuf bytes.Buffer
	if code := runCodexMCPInstall(&out, &errBuf, []string{"--config", cfg, "--server", "fak", "--policy", polA, "--skip-verify"}); code != 0 {
		t.Fatalf("install fak: code=%d stderr=%s", code, errBuf.String())
	}
	out.Reset()
	errBuf.Reset()
	if code := runCodexMCPInstall(&out, &errBuf, []string{"--config", cfg, "--server", "fak-other", "--policy", polB, "--skip-verify"}); code != 0 {
		t.Fatalf("install fak-other: code=%d stderr=%s", code, errBuf.String())
	}

	otherMan, err := readCodexMCPManifestForServer(cfg, "fak-other")
	if err != nil {
		t.Fatalf("read fak-other manifest: %v", err)
	}

	out.Reset()
	errBuf.Reset()
	if code := runCodexMCPUninstall(&out, &errBuf, []string{"--config", cfg, "--server", "fak"}); code != 0 {
		t.Fatalf("uninstall fak: code=%d stderr=%s", code, errBuf.String())
	}

	if _, err := os.Stat(otherMan.InstalledCommand); err != nil {
		t.Fatalf("sibling binary removed on uninstall: %v", err)
	}
	if _, err := os.Stat(otherMan.PolicyPath); err != nil {
		t.Fatalf("sibling policy removed on uninstall: %v", err)
	}
	rep := classifyCodexMCPStatus(cfg, "fak-other", time.Second, false)
	if !rep.OK || !rep.Managed {
		t.Fatalf("sibling status degraded after uninstall: %+v", rep)
	}

	out.Reset()
	errBuf.Reset()
	if code := runCodexMCPUninstall(&out, &errBuf, []string{"--config", cfg, "--server", "fak-other"}); code != 0 {
		t.Fatalf("uninstall fak-other: code=%d stderr=%s", code, errBuf.String())
	}
	if _, err := os.Stat(otherMan.InstalledCommand); !os.IsNotExist(err) {
		t.Fatalf("binary should be removed after last server uninstall: %v", err)
	}
}
