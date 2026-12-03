package engineinit

import (
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/pkg/enginekit"
)

func TestInitCreatesAndUpgradesWithoutClobberingUserFiles(t *testing.T) {
	dir := filepath.Join(t.TempDir(), "my-engine")
	res, err := Init(Options{
		Dir:    dir,
		Module: "example.test/my-engine",
		Preset: "agentic-tool-native",
	})
	if err != nil {
		t.Fatalf("Init: %v", err)
	}
	if len(res.Created) != 7 {
		t.Fatalf("Created = %v, want 7 files", res.Created)
	}
	if res.SpecDigest == "" {
		t.Fatalf("expected non-empty SpecDigest")
	}

	rawLock, err := os.ReadFile(filepath.Join(dir, "engine.lock.json"))
	if err != nil {
		t.Fatalf("read engine.lock.json: %v", err)
	}
	var lock enginekit.Lockfile
	if err := json.Unmarshal(rawLock, &lock); err != nil {
		t.Fatalf("unmarshal engine.lock.json: %v", err)
	}
	if lock.Schema != enginekit.LockSchema || lock.SpecDigest != res.SpecDigest {
		t.Fatalf("unexpected lockfile: %+v", lock)
	}
	if lock.Ownership["engine/hooks.go"] != "user" || lock.Ownership["generated/runtime.go"] != "generated" {
		t.Fatalf("unexpected ownership map: %+v", lock.Ownership)
	}

	hooksPath := filepath.Join(dir, "engine", "hooks.go")
	const customHooks = "package engine\n// user-owned\n"
	if err := os.WriteFile(hooksPath, []byte(customHooks), 0o644); err != nil {
		t.Fatalf("write custom hooks.go: %v", err)
	}

	res2, err := Init(Options{
		Dir:        dir,
		Module:     "example.test/my-engine",
		FAKVersion: "v0.99.0",
		Preset:     "agentic-tool-native",
	})
	if err != nil {
		t.Fatalf("upgrade Init: %v", err)
	}
	if len(res2.Updated) != 4 || len(res2.Preserved) != 3 {
		t.Fatalf("upgrade Init result = %+v, want 4 updated and 3 preserved", res2)
	}
	gotHooks, err := os.ReadFile(hooksPath)
	if err != nil {
		t.Fatalf("read hooks.go: %v", err)
	}
	if string(gotHooks) != customHooks {
		t.Fatalf("hooks.go clobbered: got %q, want %q", string(gotHooks), customHooks)
	}
}

func TestInitRefusesUnrecognizedFile(t *testing.T) {
	dir := filepath.Join(t.TempDir(), "unrecognized")
	if err := os.MkdirAll(filepath.Join(dir, "generated"), 0o755); err != nil {
		t.Fatalf("mkdir: %v", err)
	}
	if err := os.WriteFile(filepath.Join(dir, "generated", "runtime.go"), []byte("package generated\n// custom file\n"), 0o644); err != nil {
		t.Fatalf("write runtime.go: %v", err)
	}
	if _, err := Init(Options{Dir: dir, Module: "example.test/unrecognized"}); err == nil || !strings.Contains(err.Error(), "refusing to overwrite") {
		t.Fatalf("expected refusal error for unrecognized generated/runtime.go, got %v", err)
	}

	dir2 := filepath.Join(t.TempDir(), "unrecognized-lock")
	if err := os.MkdirAll(dir2, 0o755); err != nil {
		t.Fatalf("mkdir: %v", err)
	}
	if err := os.WriteFile(filepath.Join(dir2, "engine.lock.json"), []byte(`{"generator":"other"}`), 0o644); err != nil {
		t.Fatalf("write engine.lock.json: %v", err)
	}
	if _, err := Init(Options{Dir: dir2, Module: "example.test/unrecognized-lock"}); err == nil || !strings.Contains(err.Error(), "refusing to overwrite") {
		t.Fatalf("expected refusal error for unrecognized engine.lock.json, got %v", err)
	}
}

func TestSelfcheckCleanRoomOffline(t *testing.T) {
	repoRoot, err := filepath.Abs(filepath.Join("..", ".."))
	if err != nil {
		t.Fatalf("abs repoRoot: %v", err)
	}
	report, err := Selfcheck(context.Background(), repoRoot)
	if err != nil {
		t.Fatalf("Selfcheck: %v", err)
	}
	if !report.Passed || !report.HooksPreserved || !report.EngineReport.Passed {
		t.Fatalf("unexpected SelfcheckReport: %+v", report)
	}
	if report.SemanticEvents < 6 {
		t.Fatalf("SemanticEvents = %d, want >= 6", report.SemanticEvents)
	}
	if report.FloorEnforcedCode != enginekit.CodePolicyViolation {
		t.Fatalf("FloorEnforcedCode = %q, want %q", report.FloorEnforcedCode, enginekit.CodePolicyViolation)
	}
}
