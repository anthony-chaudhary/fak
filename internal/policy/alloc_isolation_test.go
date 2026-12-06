package policy

import (
	"bytes"
	"reflect"
	"slices"
	"testing"
)

func TestShellDangerRuleSetsForMutationIsolation(t *testing.T) {
	for _, tool := range []string{"bash", "powershell", "exec_command", "mcp__x__bash", "custom.pwsh"} {
		t.Run(tool, func(t *testing.T) {
			first := ShellDangerRuleSetsFor(tool)
			if len(first) == 0 {
				t.Fatalf("expected non-empty rule sets for %q", tool)
			}
			snapshot := slices.Clone(first)
			first[0] = "corrupted"
			second := ShellDangerRuleSetsFor(tool)
			if !reflect.DeepEqual(second, snapshot) {
				t.Fatalf("cache corrupted: got %v, want %v", second, snapshot)
			}
		})
	}
}

func TestShellDangerRulesForMutationIsolation(t *testing.T) {
	for _, tool := range []string{"bash", "exec_command", "mcp__x__bash", "custom.pwsh"} {
		t.Run(tool, func(t *testing.T) {
			first, ok := ShellDangerRulesFor(tool)
			if !ok || len(first) == 0 {
				t.Fatalf("expected rules for %q", tool)
			}
			snapshot := slices.Clone(first)
			first[0].Tool = "evil"
			first[0].Arg = "evil_arg"
			first[0].DenyRegex = "evil_regex"
			second, ok := ShellDangerRulesFor(tool)
			if !ok {
				t.Fatalf("second call failed for %q", tool)
			}
			if !reflect.DeepEqual(second, snapshot) {
				t.Fatalf("rules cache corrupted for %q", tool)
			}
		})
	}
}

func TestLintHarnessProfilesMutationIsolationAndParity(t *testing.T) {
	t.Run("defects_slice_isolated", func(t *testing.T) {
		bad := []byte("{invalid json")
		first := LintHarnessProfiles(bad)
		if len(first) == 0 {
			t.Fatal("expected lint defect for invalid JSON")
		}
		snapshot := slices.Clone(first)
		first[0] = "corrupted"
		second := LintHarnessProfiles(bad)
		if !reflect.DeepEqual(second, snapshot) {
			t.Fatalf("lint cache corrupted: got %v, want %v", second, snapshot)
		}
	})

	t.Run("clean_floor_consistent", func(t *testing.T) {
		floor := realFloor(t)
		if got := LintHarnessProfiles(floor); len(got) != 0 {
			t.Fatalf("expected clean floor, got %v", got)
		}
		if got := LintHarnessProfiles(floor); len(got) != 0 {
			t.Fatalf("expected clean floor on cached call, got %v", got)
		}
	})
}

func TestPresetMutationIsolationAndParity(t *testing.T) {
	for _, name := range PresetNames() {
		t.Run(name, func(t *testing.T) {
			b1, err := PresetManifest(name)
			if err != nil {
				t.Fatalf("PresetManifest(%q): %v", name, err)
			}
			origBytes := bytes.Clone(b1)
			b1[0] = 'X'

			b2, err := PresetManifest(name)
			if err != nil {
				t.Fatalf("PresetManifest(%q) second call: %v", name, err)
			}
			if !bytes.Equal(b2, origBytes) {
				t.Fatalf("PresetManifest(%q) cache corrupted", name)
			}

			expectedRT, err := ParseRuntime(origBytes)
			if err != nil {
				t.Fatalf("ParseRuntime(%q): %v", name, err)
			}

			rt1, err := LoadPreset(name)
			if err != nil {
				t.Fatalf("LoadPreset(%q): %v", name, err)
			}
			if !reflect.DeepEqual(rt1, expectedRT) {
				t.Fatalf("LoadPreset(%q) parity mismatch against ParseRuntime", name)
			}

			if rt1.Adjudicator.Allow != nil {
				rt1.Adjudicator.Allow["__corrupted_tool__"] = true
			}
			if len(rt1.Adjudicator.AllowPrefix) > 0 {
				rt1.Adjudicator.AllowPrefix[0] = "__corrupted_prefix__"
			}
			if len(rt1.Adjudicator.ArgPredicates) > 0 {
				rt1.Adjudicator.ArgPredicates[0].Tool = "__corrupted__"
			}
			if len(rt1.Adjudicator.BlockedPathGlobs) > 0 {
				rt1.Adjudicator.BlockedPathGlobs[0] = "__corrupted__"
			}
			if rt1.Sources != nil {
				delete(rt1.Sources, "nonexistent")
			}

			rt2, err := LoadPreset(name)
			if err != nil {
				t.Fatalf("LoadPreset(%q) second call: %v", name, err)
			}
			if rt2.Adjudicator.Allow["__corrupted_tool__"] {
				t.Fatalf("LoadPreset(%q) Allow map cache corrupted", name)
			}
			if !reflect.DeepEqual(rt2, expectedRT) {
				t.Fatalf("LoadPreset(%q) cache corrupted after mutation", name)
			}
		})
	}
}

func TestTieredEvaluatorParity(t *testing.T) {
	eval := NewTieredEvaluator()
	eval.AllowTool("read_file")
	eval.AllowTool("write_file")
	eval.AllowTool("bash")
	eval.AllowCommand("git status")
	eval.AllowCommand("go test ./...")

	evalShell := NewTieredEvaluator()
	evalShell.AllowCommand("git status")
	evalShell.AllowCommand("go test ./...")

	cases := []struct {
		name      string
		e         *TieredEvaluator
		tool      string
		args      any
		wantAllow bool
		wantTier  string
	}{
		{"allowed_read", eval, "read_file", map[string]any{"path": "internal/policy/policy.go"}, true, TierConvenienceSurface},
		{"allowed_cmd", eval, "bash", map[string]any{"command": "git status"}, true, TierConvenienceSurface},
		{"chained_cmd", evalShell, "bash", map[string]any{"command": "git status && go test ./..."}, true, TierConvenienceSurface},
		{"ssrf_block", eval, "curl", map[string]any{"url": "http://169.254.169.254/latest/meta-data/"}, false, TierFrozenCore},
		{"destructive_rm", eval, "bash", map[string]any{"command": "rm -rf / --no-preserve-root"}, false, TierFrozenCore},
		{"out_of_tree_write", eval, "write_file", map[string]any{"path": "/etc/passwd"}, false, TierFrozenCore},
		{"unknown_cmd", evalShell, "bash", map[string]any{"command": "custom_internal_cli --dump"}, false, TierConvenienceSurface},
		{"string_shell_arg", eval, "bash", "rm -rf /", false, TierFrozenCore},
		{"string_read_arg", eval, "read_file", "internal/policy/policy.go", true, TierConvenienceSurface},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			dec := tc.e.Evaluate(tc.tool, tc.args)
			if dec.Allowed != tc.wantAllow || dec.Tier != tc.wantTier {
				t.Fatalf("Evaluate(%q, %v) = %+v, want allowed=%v tier=%s", tc.tool, tc.args, dec, tc.wantAllow, tc.wantTier)
			}
		})
	}
}
