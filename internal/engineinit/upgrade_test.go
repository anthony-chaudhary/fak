package engineinit

import (
	"bytes"
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/pkg/enginekit"
)

func TestUpgradePreservesUserFilesAndPinnedComponents(t *testing.T) {
	dir := t.TempDir()
	revA := "v0.43.0"
	revB := "v0.44.0"

	if _, err := Init(Options{
		Dir:        dir,
		Module:     "example.com/custom-engine",
		FAKVersion: revA,
		Preset:     "agentic-tool-native",
	}); err != nil {
		t.Fatalf("Init: %v", err)
	}

	specPath := filepath.Join(dir, "engine", "spec.go")
	hooksPath := filepath.Join(dir, "engine", "hooks.go")
	specBefore, err := os.ReadFile(specPath)
	if err != nil {
		t.Fatalf("read spec.go: %v", err)
	}
	hooksBefore, err := os.ReadFile(hooksPath)
	if err != nil {
		t.Fatalf("read hooks.go: %v", err)
	}
	customSpec := append(specBefore, []byte("\nconst CustomSpecMarker = \"user-owned\"\n")...)
	customHooks := append(hooksBefore, []byte("\nconst CustomHooksMarker = \"user-owned\"\n")...)
	if err := os.WriteFile(specPath, customSpec, 0o644); err != nil {
		t.Fatalf("write custom spec.go: %v", err)
	}
	if err := os.WriteFile(hooksPath, customHooks, 0o644); err != nil {
		t.Fatalf("write custom hooks.go: %v", err)
	}

	comps, err := ListComponents(dir)
	if err != nil {
		t.Fatalf("ListComponents: %v", err)
	}
	var kvmmuID string
	for _, c := range comps {
		if c.Plane == enginekit.PlaneKVMMU {
			kvmmuID = c.ID
			break
		}
	}
	if kvmmuID == "" {
		t.Fatalf("expected a kvmmu component in preset, got %+v", comps)
	}

	if _, err := PinComponent(dir, kvmmuID, enginekit.PinSemver, revA); err != nil {
		t.Fatalf("PinComponent: %v", err)
	}

	dryRes, err := Upgrade(context.Background(), UpgradeOptions{
		Dir:       dir,
		ToVersion: revB,
		DryRun:    true,
	})
	if err != nil {
		t.Fatalf("Upgrade DryRun: %v", err)
	}
	if !dryRes.DryRun {
		t.Fatalf("expected DryRun=true, got false")
	}
	if !slices.Contains(dryRes.PinnedHeld, kvmmuID) {
		t.Fatalf("expected %s in DryRun PinnedHeld, got %v", kvmmuID, dryRes.PinnedHeld)
	}
	goModAfterDry, err := os.ReadFile(filepath.Join(dir, "go.mod"))
	if err != nil {
		t.Fatalf("read go.mod after dry-run: %v", err)
	}
	if !strings.Contains(string(goModAfterDry), revA) || strings.Contains(string(goModAfterDry), revB) {
		t.Fatalf("dry-run modified go.mod: %s", goModAfterDry)
	}
	lockAfterDry, err := readLockfile(dir)
	if err != nil {
		t.Fatalf("readLockfile after dry-run: %v", err)
	}
	if lockAfterDry.FAKVersion != revA {
		t.Fatalf("dry-run modified engine.lock.json FAKVersion: got %s want %s", lockAfterDry.FAKVersion, revA)
	}

	res, err := Upgrade(context.Background(), UpgradeOptions{
		Dir:       dir,
		ToVersion: revB,
	})
	if err != nil {
		t.Fatalf("Upgrade: %v", err)
	}
	if res.FromVersion != revA || res.ToVersion != revB {
		t.Fatalf("unexpected version transition: %+v", res)
	}
	if res.SpecDigest == "" {
		t.Fatalf("expected non-empty SpecDigest")
	}
	if !slices.Contains(res.PinnedHeld, kvmmuID) {
		t.Fatalf("expected %s in PinnedHeld, got %v", kvmmuID, res.PinnedHeld)
	}

	specAfter, err := os.ReadFile(specPath)
	if err != nil {
		t.Fatalf("read spec.go after upgrade: %v", err)
	}
	hooksAfter, err := os.ReadFile(hooksPath)
	if err != nil {
		t.Fatalf("read hooks.go after upgrade: %v", err)
	}
	if !bytes.Equal(specAfter, customSpec) {
		t.Fatalf("engine/spec.go was not preserved byte-for-byte")
	}
	if !bytes.Equal(hooksAfter, customHooks) {
		t.Fatalf("engine/hooks.go was not preserved byte-for-byte")
	}

	goModAfter, err := os.ReadFile(filepath.Join(dir, "go.mod"))
	if err != nil {
		t.Fatalf("read go.mod after upgrade: %v", err)
	}
	if !strings.Contains(string(goModAfter), revB) {
		t.Fatalf("expected go.mod to contain %s, got:\n%s", revB, goModAfter)
	}

	runtimeAfter, err := os.ReadFile(filepath.Join(dir, "generated", "runtime.go"))
	if err != nil {
		t.Fatalf("read generated/runtime.go after upgrade: %v", err)
	}
	if !strings.Contains(string(runtimeAfter), revB) {
		t.Fatalf("expected generated/runtime.go to reference %s", revB)
	}

	lockAfter, err := readLockfile(dir)
	if err != nil {
		t.Fatalf("readLockfile after upgrade: %v", err)
	}
	if lockAfter.FAKVersion != revB {
		t.Fatalf("expected lock FAKVersion=%s, got %s", revB, lockAfter.FAKVersion)
	}
	var sawPinned, sawUnpinned bool
	for _, c := range lockAfter.Components {
		if c.ID == kvmmuID {
			sawPinned = true
			if c.ResolvedVersion != revA {
				t.Fatalf("expected pinned %s to stay at %s, got %s", kvmmuID, revA, c.ResolvedVersion)
			}
			continue
		}
		sawUnpinned = true
		if c.ResolvedVersion != revB {
			t.Fatalf("expected unpinned component %s to advance to %s, got %s", c.ID, revB, c.ResolvedVersion)
		}
	}
	if !sawPinned || !sawUnpinned {
		t.Fatalf("expected both pinned and unpinned components, got %+v", lockAfter.Components)
	}
}

func TestUpgradeRollbackOnVerifyFailure(t *testing.T) {
	dir := t.TempDir()
	revA := "v0.43.0"
	revB := "v0.44.0"

	if _, err := Init(Options{
		Dir:        dir,
		Module:     "example.com/rollback-engine",
		FAKVersion: revA,
	}); err != nil {
		t.Fatalf("Init: %v", err)
	}

	goModBefore, err := os.ReadFile(filepath.Join(dir, "go.mod"))
	if err != nil {
		t.Fatalf("read go.mod: %v", err)
	}
	lockBefore, err := os.ReadFile(filepath.Join(dir, "engine.lock.json"))
	if err != nil {
		t.Fatalf("read engine.lock.json: %v", err)
	}
	runtimeBefore, err := os.ReadFile(filepath.Join(dir, "generated", "runtime.go"))
	if err != nil {
		t.Fatalf("read generated/runtime.go: %v", err)
	}

	res, err := Upgrade(context.Background(), UpgradeOptions{
		Dir:       dir,
		ToVersion: revB,
		VerifyCmd: "exit 1",
	})
	if err == nil {
		t.Fatalf("expected error from failing verify command, got nil")
	}
	if !res.RolledBack {
		t.Fatalf("expected RolledBack=true on verify failure, got false")
	}

	goModAfter, err := os.ReadFile(filepath.Join(dir, "go.mod"))
	if err != nil {
		t.Fatalf("read go.mod after rollback: %v", err)
	}
	lockAfter, err := os.ReadFile(filepath.Join(dir, "engine.lock.json"))
	if err != nil {
		t.Fatalf("read engine.lock.json after rollback: %v", err)
	}
	runtimeAfter, err := os.ReadFile(filepath.Join(dir, "generated", "runtime.go"))
	if err != nil {
		t.Fatalf("read generated/runtime.go after rollback: %v", err)
	}

	if !bytes.Equal(goModAfter, goModBefore) {
		t.Fatalf("go.mod was not rolled back")
	}
	if !bytes.Equal(lockAfter, lockBefore) {
		t.Fatalf("engine.lock.json was not rolled back")
	}
	if !bytes.Equal(runtimeAfter, runtimeBefore) {
		t.Fatalf("generated/runtime.go was not rolled back")
	}

	var stdout, stderr bytes.Buffer
	code := RunUpgrade(&stdout, &stderr, []string{"--dir", dir, "--to", revB, "--json"})
	if code != 0 {
		t.Fatalf("RunUpgrade failed (code=%d): %s", code, stderr.String())
	}
	var cliRes UpgradeResult
	if err := json.Unmarshal(stdout.Bytes(), &cliRes); err != nil {
		t.Fatalf("decode RunUpgrade JSON: %v", err)
	}
	if cliRes.ToVersion != revB {
		t.Fatalf("expected CLI ToVersion=%s, got %s", revB, cliRes.ToVersion)
	}

	stdout.Reset()
	stderr.Reset()
	code = RunUpgrade(&stdout, &stderr, []string{"--dir", dir, "--rollback", "--json"})
	if code != 0 {
		t.Fatalf("RunUpgrade --rollback failed (code=%d): %s", code, stderr.String())
	}
	var rbRes UpgradeResult
	if err := json.Unmarshal(stdout.Bytes(), &rbRes); err != nil {
		t.Fatalf("decode RunUpgrade rollback JSON: %v", err)
	}
	if !rbRes.RolledBack || rbRes.ToVersion != revA {
		t.Fatalf("expected RolledBack=true and ToVersion=%s, got %+v", revA, rbRes)
	}
}
