package devcmd

import (
	"bytes"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestSummarizeExtendChecks(t *testing.T) {
	checks := []ExtendCheck{
		{Name: "req-ok", Level: "error", OK: true},
		{Name: "warn-bad", Level: "warn", OK: false, Fix: "fix warn"},
		{Name: "info-bad", Level: "info", OK: false},
	}
	res := SummarizeExtendChecks(checks)
	if !res.OK || len(res.FailedRequired) != 0 {
		t.Fatalf("expected OK when only warn/info fail: %+v", res)
	}
	checks = append(checks, ExtendCheck{Name: "req-fail", Level: "error", OK: false, Fix: "fix req"})
	res = SummarizeExtendChecks(checks)
	if res.OK || len(res.FailedRequired) != 1 || res.FailedRequired[0] != "req-fail" {
		t.Fatalf("expected failure for req-fail: %+v", res)
	}
	rendered := RenderExtendSummary(res, true)
	if strings.Contains(rendered, "req-ok") || !strings.Contains(rendered, "req-fail") {
		t.Fatalf("unexpected quiet render:\n%s", rendered)
	}
}

func TestRunExtendPreflightOnEmptyRoot(t *testing.T) {
	root := t.TempDir()
	if err := os.WriteFile(filepath.Join(root, "opencode.json"), []byte(`{"snapshot": false}`), 0o644); err != nil {
		t.Fatal(err)
	}
	var stdout, stderr bytes.Buffer
	code := RunExtendPreflight(&stdout, &stderr, []string{"--root", root, "--json"})
	if code != 1 {
		t.Fatalf("code = %d, want 1", code)
	}
	var payload ExtendSummary
	if err := json.Unmarshal(stdout.Bytes(), &payload); err != nil {
		t.Fatalf("json decode: %v", err)
	}
	foundSnap := false
	for _, c := range payload.Checks {
		if c.Name == "opencode-snapshot-disabled" {
			foundSnap = true
			if !c.OK {
				t.Fatalf("expected opencode-snapshot-disabled OK: %+v", c)
			}
		}
	}
	if !foundSnap {
		t.Fatal("missing opencode-snapshot-disabled check")
	}
}
