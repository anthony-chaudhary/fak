package main

import (
	"strings"
	"testing"
)

func TestInstallManagedNativeHooksCodexSurvivesSessionStartGuard(t *testing.T) {
	managed, restore, err := installManagedNativeHooks([]string{"codex", "exec", "ok"})
	if err != nil {
		t.Fatal(err)
	}
	defer restore()
	got, install, err := installGuardCodexSessionStartHookAt(managed, true, "fak binary", t.TempDir(), "trace-11808")
	if err != nil {
		t.Fatalf("guard SessionStart collision validation rejected managed hooks: %v", err)
	}
	if !install.Applied {
		t.Fatal("guard SessionStart hook was not applied")
	}
	joined := strings.Join(got, " ")
	for _, event := range []string{"Stop", "PreCompact", "PreToolUse", "PostToolUse"} {
		if !strings.Contains(joined, "hooks."+event+"=") {
			t.Errorf("managed %s handler missing after guard install: %s", event, joined)
		}
	}
	if !strings.Contains(joined, "hooks.SessionStart=") {
		t.Errorf("guard SessionStart handler missing: %s", joined)
	}
}
