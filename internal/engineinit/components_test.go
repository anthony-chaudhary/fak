package engineinit

import (
	"bytes"
	"encoding/json"
	"path/filepath"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/pkg/enginekit"
)

func TestComponentsListPinUnpinAndUpgrade(t *testing.T) {
	dir := filepath.Join(t.TempDir(), "pinned-engine")
	res, err := Init(Options{
		Dir:        dir,
		Module:     "example.test/pinned-engine",
		FAKVersion: "v0.43.0",
		Preset:     "agentic-tool-native",
	})
	if err != nil {
		t.Fatalf("Init: %v", err)
	}

	comps, err := ListComponents(dir)
	if err != nil {
		t.Fatalf("ListComponents: %v", err)
	}
	if len(comps) == 0 {
		t.Fatalf("expected non-empty components in agentic-tool-native lockfile")
	}

	targetID := comps[0].ID
	var otherID string
	for _, c := range comps[1:] {
		if c.ID != targetID {
			otherID = c.ID
			break
		}
	}
	if otherID == "" {
		t.Fatalf("expected at least 2 components, got %d", len(comps))
	}

	pinnedLock, err := PinComponent(dir, targetID, enginekit.PinSemver, "v0.42.1")
	if err != nil {
		t.Fatalf("PinComponent: %v", err)
	}
	if pinnedLock.SpecDigest == res.SpecDigest {
		t.Fatalf("expected SpecDigest to change after PinComponent")
	}

	if _, err := Init(Options{
		Dir:        dir,
		Module:     "example.test/pinned-engine",
		FAKVersion: "v0.45.0",
		Preset:     "agentic-tool-native",
	}); err != nil {
		t.Fatalf("upgrade Init: %v", err)
	}

	afterUpgrade, err := ListComponents(dir)
	if err != nil {
		t.Fatalf("ListComponents after upgrade: %v", err)
	}
	byID := make(map[string]enginekit.ComponentLock, len(afterUpgrade))
	for _, c := range afterUpgrade {
		byID[c.ID] = c
	}
	if byID[targetID].ResolvedVersion != "v0.42.1" || byID[targetID].PinMode != enginekit.PinSemver { //boundarylint:ignore CHANGE_DETECTOR_TEST fixture version is written into the lock and read back, not a release pin
		t.Fatalf("pinned component %q drifted on upgrade: %+v", targetID, byID[targetID])
	}
	if byID[otherID].ResolvedVersion != "v0.45.0" || byID[otherID].PinMode != enginekit.PinFollowRoot { //boundarylint:ignore CHANGE_DETECTOR_TEST fixture version is written into the lock and read back, not a release pin
		t.Fatalf("unpinned component %q did not advance on upgrade: %+v", otherID, byID[otherID])
	}

	unpinnedLock, err := UnpinComponent(dir, targetID)
	if err != nil {
		t.Fatalf("UnpinComponent: %v", err)
	}
	if unpinnedLock.SpecDigest == pinnedLock.SpecDigest {
		t.Fatalf("expected SpecDigest to change after UnpinComponent")
	}
	if unpinnedLock.Components[0].ResolvedVersion != "v0.45.0" { //boundarylint:ignore CHANGE_DETECTOR_TEST fixture version is written into the lock and read back, not a release pin
		t.Fatalf("expected unpinned component to resolve to v0.45.0, got %+v", unpinnedLock.Components[0])
	}
}

func TestRunComponentsCLI(t *testing.T) {
	dir := filepath.Join(t.TempDir(), "cli-engine")
	if _, err := Init(Options{
		Dir:        dir,
		Module:     "example.test/cli-engine",
		FAKVersion: "v0.43.0",
		Preset:     "agentic-tool-native",
	}); err != nil {
		t.Fatalf("Init: %v", err)
	}

	var stdout, stderr bytes.Buffer
	if code := RunComponents(&stdout, &stderr, []string{"list", "--dir", dir, "--json"}); code != 0 {
		t.Fatalf("list exit=%d stderr=%s", code, stderr.String())
	}
	var comps []enginekit.ComponentLock
	if err := json.Unmarshal(stdout.Bytes(), &comps); err != nil {
		t.Fatalf("unmarshal list output: %v", err)
	}
	if len(comps) == 0 {
		t.Fatalf("expected components in list output")
	}

	stdout.Reset()
	stderr.Reset()
	if code := RunComponents(&stdout, &stderr, []string{"pin", "--dir", dir, "--id", comps[0].ID, "--mode", "local", "--value", "../custom-comp"}); code != 0 {
		t.Fatalf("pin exit=%d stderr=%s", code, stderr.String())
	}
	if !strings.Contains(stdout.String(), "pinned "+comps[0].ID) {
		t.Fatalf("unexpected pin output: %q", stdout.String())
	}

	stdout.Reset()
	stderr.Reset()
	if code := RunComponents(&stdout, &stderr, []string{"unpin", "--dir", dir, "--id", comps[0].ID}); code != 0 {
		t.Fatalf("unpin exit=%d stderr=%s", code, stderr.String())
	}
	if !strings.Contains(stdout.String(), "unpinned "+comps[0].ID) {
		t.Fatalf("unexpected unpin output: %q", stdout.String())
	}
}
