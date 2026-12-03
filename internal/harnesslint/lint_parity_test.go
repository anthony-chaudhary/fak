package harnesslint

import "testing"

func TestLintToolNameParityZeroDrift(t *testing.T) {
	for harness, mapping := range canonicalHarnessToolNames {
		diags := LintToolNameParity(harness, mapping)
		if len(diags) != 0 {
			t.Fatalf("LintToolNameParity(%q) reported unexpected drift: %+v", harness, diags)
		}
	}

	// Aliases must also pass cleanly.
	if diags := LintToolNameParity("agy", canonicalHarnessToolNames["antigravity"]); len(diags) != 0 {
		t.Fatalf("LintToolNameParity(agy) reported unexpected drift: %+v", diags)
	}
}

func TestLintToolNameParityDetectsDrift(t *testing.T) {
	drifted := map[string]string{
		"read":  "read_file", // drifted: Claude uses Read, not read_file
		"write": "Write",
		"edit":  "Edit",
		"glob":  "Glob",
		"grep":  "Grep",
		"bash":  "Bash",
	}
	diags := LintToolNameParity("claude", drifted)
	if len(diags) != 1 {
		t.Fatalf("expected 1 drift diagnostic, got %d: %+v", len(diags), diags)
	}
	if diags[0].Rule != HL006_TOOL_NAME_DRIFT {
		t.Fatalf("diagnostic rule = %q, want %q", diags[0].Rule, HL006_TOOL_NAME_DRIFT)
	}
}
