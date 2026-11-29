package main

import (
	"bytes"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/epistemicscore"
)

func writeCLIFixtureFile(t *testing.T, root, rel, content string) {
	t.Helper()
	full := filepath.Join(root, filepath.FromSlash(rel))
	if err := os.MkdirAll(filepath.Dir(full), 0o755); err != nil {
		t.Fatalf("mkdir %s: %v", rel, err)
	}
	if err := os.WriteFile(full, []byte(content), 0o644); err != nil {
		t.Fatalf("write %s: %v", rel, err)
	}
}

func cleanCLIEpistemicRoot(t *testing.T) string {
	t.Helper()
	root := t.TempDir()
	writeCLIFixtureFile(t, root, "VERSION", "0.60.0\n")
	writeCLIFixtureFile(t, root, "go.mod", "module example.com/fak\n\ngo 1.26.0\n\nrequire golang.org/x/term v0.47.0\n")
	writeCLIFixtureFile(t, root, "AGENTS.md", "# AGENTS.md\nSee [POLICY](POLICY.md).\n")
	writeCLIFixtureFile(t, root, "POLICY.md", "# POLICY.md\n`default_open`\n")
	writeCLIFixtureFile(t, root, "llms.txt", "# fak\nVersion: **0.60.0**\nUses one `golang.org/x` dependency.\n")
	writeCLIFixtureFile(t, root, "README.md", "# fak\n`fak` v0.60.0.\n")
	writeCLIFixtureFile(t, root, "CLAIMS.md", "# CLAIMS.md\n- [SHIPPED] Works (`TestCLIWitness`). [exposure: default-on]\n")
	writeCLIFixtureFile(t, root, "internal/cli/cli_test.go", "package cli\nimport \"testing\"\nfunc TestCLIWitness(t *testing.T) {}\n")
	writeCLIFixtureFile(t, root, "internal/cliscore/cliscore.go", "package cliscore\nvar Surface = []string{\"POLICY.md\"}\n")
	writeCLIFixtureFile(t, root, "BENCHMARK-AUTHORITY.md", "# BENCHMARK AUTHORITY\n")
	return root
}

func TestRunEpistemicScorecardJSONAndMarkdown(t *testing.T) {
	root := cleanCLIEpistemicRoot(t)

	var out, errBuf bytes.Buffer
	code := runEpistemicScorecard(&out, &errBuf, []string{"--workspace", root, "--json"})
	if code != 0 {
		t.Fatalf("clean workspace --json exit=%d stderr=%q stdout=%q", code, errBuf.String(), out.String())
	}
	var payload map[string]any
	if err := json.Unmarshal(out.Bytes(), &payload); err != nil {
		t.Fatalf("parse json: %v\n%s", err, out.String())
	}
	if payload["schema"] != epistemicscore.Schema {
		t.Errorf("schema=%v want %s", payload["schema"], epistemicscore.Schema)
	}

	out.Reset()
	errBuf.Reset()
	code = runEpistemicScorecard(&out, &errBuf, []string{"--workspace", root, "--markdown"})
	if code != 0 {
		t.Fatalf("clean workspace --markdown exit=%d stderr=%q", code, errBuf.String())
	}
	if !strings.Contains(out.String(), "# Epistemic-integrity scorecard") {
		t.Errorf("markdown missing expected heading:\n%s", out.String())
	}

	// Inject a drift defect and verify exit 1.
	writeCLIFixtureFile(t, root, "llms.txt", "# fak\nVersion: **0.50.0**\n")
	out.Reset()
	code = runEpistemicScorecard(&out, &errBuf, []string{"--workspace", root, "--json"})
	if code != 1 {
		t.Fatalf("drifted workspace --json exit=%d, want 1", code)
	}
}

func TestRunEpistemicScorecardBadArgs(t *testing.T) {
	var out, errBuf bytes.Buffer
	if code := runEpistemicScorecard(&out, &errBuf, []string{"unexpected"}); code != 2 {
		t.Fatalf("unexpected arg exit=%d, want 2", code)
	}
}
