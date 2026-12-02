package accounts

import (
	"encoding/json"
	"os"
	"path/filepath"
	"testing"
)

// TestProjectSettingsDoesNotBakeBypassIntoSeat is the launch-posture regression guard: the
// registry defaults may still carry permissions.defaultMode=bypassPermissions, but the projection
// must not write it into an isolated account's settings.json. Bypass has to be an explicit,
// logged launch choice; a baked file default turns every direct `claude` under the seat into a
// silent widen, and the operator's deny rules are not carried into an isolated dir.
func TestProjectSettingsDoesNotBakeBypassIntoSeat(t *testing.T) {
	dir := filepath.Join(t.TempDir(), ".claude-fresh")
	reg := modelDefaultsReg()
	if _, ok, err := reg.ProjectSettings([]Home{{Name: "fresh", Dir: dir}}, writeSettingsTestFile); err != nil || !ok {
		t.Fatalf("project: ok=%v err=%v", ok, err)
	}
	got := readSettingsMapForTest(t, dir)
	if mode := permsDefaultMode(got); mode == "bypassPermissions" {
		t.Fatalf("projected settings bake permissions.defaultMode=bypassPermissions: %v", got)
	}
}

// TestProjectSettingsScrubsBypassBakedByEarlierSync covers a seat projected before this rule:
// its settings.json already carries the baked bypass. The next sync must remove that default
// while keeping the seat's own allow list, and must report the seat as changed.
func TestProjectSettingsScrubsBypassBakedByEarlierSync(t *testing.T) {
	dir := filepath.Join(t.TempDir(), ".claude-baked")
	if err := writeSettingsTestFile(filepath.Join(dir, "settings.json"),
		[]byte(`{"permissions":{"allow":["Bash"],"defaultMode":"bypassPermissions"}}`)); err != nil {
		t.Fatal(err)
	}
	reg := modelDefaultsReg()
	results, ok, err := reg.ProjectSettings([]Home{{Name: "baked", Dir: dir}}, writeSettingsTestFile)
	if err != nil || !ok {
		t.Fatalf("project: ok=%v err=%v", ok, err)
	}
	if len(results) != 1 || !results[0].Changed {
		t.Fatalf("baked bypass removal must report Changed; results=%+v", results)
	}
	got := readSettingsMapForTest(t, dir)
	if mode := permsDefaultMode(got); mode == "bypassPermissions" {
		t.Fatalf("earlier baked bypass survived the sync: %v", got)
	}
	perms, _ := got["permissions"].(map[string]any)
	if allow, _ := perms["allow"].([]any); len(allow) != 1 || allow[0] != "Bash" {
		t.Fatalf("seat's own allow list was not preserved: %v", got)
	}
}

func readSettingsMapForTest(t *testing.T, dir string) map[string]any {
	t.Helper()
	b, err := os.ReadFile(filepath.Join(dir, settingsFilename))
	if err != nil {
		t.Fatalf("read settings: %v", err)
	}
	var m map[string]any
	if err := json.Unmarshal(b, &m); err != nil {
		t.Fatalf("decode settings: %v", err)
	}
	return m
}

func permsDefaultMode(m map[string]any) string {
	perms, _ := m["permissions"].(map[string]any)
	mode, _ := perms["defaultMode"].(string)
	return mode
}
