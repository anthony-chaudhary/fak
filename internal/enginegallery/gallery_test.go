package enginegallery

import (
	"encoding/json"
	"os"
	"path/filepath"
	"slices"
	"testing"
)

var expectedPresetIDs = []string{
	"agentic-tool-native",
	"airgapped-cyber-enclave",
	"consumer-16gb-128k",
	"cybernetic-autotune-lab",
	"edge-embedded-robotics",
	"multi-tenant-serving-fleet",
}

func TestBuiltinsAndSpecs(t *testing.T) {
	presets := Builtins()
	if len(presets) != len(builtins) {
		t.Fatalf("got %d presets, want %d (every builtin)", len(presets), len(builtins))
	}
	if err := Validate(presets); err != nil {
		t.Fatalf("Validate: %v", err)
	}

	gotIDs := make([]string, 0, len(presets))
	for _, p := range presets {
		gotIDs = append(gotIDs, p.ID)
		if p.For == "" || p.Problem == "" || p.Today == "" || p.BetterBecause == "" || p.Witness == "" {
			t.Fatalf("preset %q has empty metadata field: %+v", p.ID, p)
		}
		eng, err := p.BuildSpec("example.test/engine")
		if err != nil {
			t.Fatalf("preset %q BuildSpec: %v", p.ID, err)
		}
		if eng.SpecDigest() == "" {
			t.Fatalf("preset %q produced empty SpecDigest", p.ID)
		}
	}
	if !slices.Equal(gotIDs, expectedPresetIDs) {
		t.Fatalf("preset IDs = %v, want %v", gotIDs, expectedPresetIDs)
	}

	for _, id := range expectedPresetIDs {
		if _, ok := Find(id); !ok {
			t.Fatalf("Find(%q) = false, want true", id)
		}
	}
	if _, ok := Find("nonexistent-preset"); ok {
		t.Fatalf("Find(nonexistent-preset) = true, want false")
	}
}

func TestGalleryInitAndPreserve(t *testing.T) {
	dir := filepath.Join(t.TempDir(), "pack")
	res, err := Init("cybernetic-autotune-lab", dir)
	if err != nil {
		t.Fatalf("Init: %v", err)
	}
	if len(res.Created) != 2 {
		t.Fatalf("Created = %v, want 2 files", res.Created)
	}

	rawPack, err := os.ReadFile(filepath.Join(dir, "engine.pack.json"))
	if err != nil {
		t.Fatalf("read engine.pack.json: %v", err)
	}
	var pack Pack
	if err := json.Unmarshal(rawPack, &pack); err != nil {
		t.Fatalf("unmarshal engine.pack.json: %v", err)
	}
	if pack.Schema != Schema || pack.PresetID != "cybernetic-autotune-lab" || pack.SpecDigest == "" {
		t.Fatalf("unexpected pack: %+v", pack)
	}

	// Modify README.md and re-run Init: existing files must be preserved.
	readmePath := filepath.Join(dir, "README.md")
	const customReadme = "# custom user readme\n"
	if err := os.WriteFile(readmePath, []byte(customReadme), 0o644); err != nil {
		t.Fatalf("write custom readme: %v", err)
	}
	res2, err := Init("cybernetic-autotune-lab", dir)
	if err != nil {
		t.Fatalf("second Init: %v", err)
	}
	if len(res2.Created) != 0 || len(res2.Preserved) != 2 {
		t.Fatalf("second Init result = %+v, want 0 created, 2 preserved", res2)
	}
	gotReadme, err := os.ReadFile(readmePath)
	if err != nil {
		t.Fatalf("read readme: %v", err)
	}
	if string(gotReadme) != customReadme {
		t.Fatalf("README.md clobbered: got %q, want %q", string(gotReadme), customReadme)
	}
}
