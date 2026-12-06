package main

import (
	"bytes"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestHookDeniesGhIssueCreateWithoutProcessCause(t *testing.T) {
	ws := t.TempDir()
	if err := os.Mkdir(filepath.Join(ws, ".git"), 0o755); err != nil {
		t.Fatal(err)
	}
	payload := map[string]any{
		"tool_name": "Bash",
		"tool_input": map[string]any{
			"command": `gh issue create --title "test" --body "no process cause"`,
		},
		"cwd": ws,
	}
	raw, err := json.Marshal(payload)
	if err != nil {
		t.Fatal(err)
	}
	var stdout, stderr bytes.Buffer
	if code := runHook(bytes.NewReader(raw), &stdout, &stderr); code != 0 {
		t.Fatalf("runHook exit = %d, want 0", code)
	}
	if !strings.Contains(stdout.String(), `"permissionDecision":"deny"`) || !strings.Contains(stdout.String(), "MISSING_PROCESS_CAUSE") {
		t.Fatalf("expected MISSING_PROCESS_CAUSE deny decision, got stdout=%q stderr=%q", stdout.String(), stderr.String())
	}
}

func TestHookAllowsGhIssueCreateWithValidBodyFile(t *testing.T) {
	ws := t.TempDir()
	if err := os.Mkdir(filepath.Join(ws, ".git"), 0o755); err != nil {
		t.Fatal(err)
	}
	bodyPath := filepath.Join(ws, "issue.md")
	if err := os.WriteFile(bodyPath, []byte("## Problem\nx\n\nProcess cause: none\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	payload := map[string]any{
		"tool_name": "Bash",
		"tool_input": map[string]any{
			"command": `gh issue create --title "test" --body-file issue.md`,
		},
		"cwd": ws,
	}
	raw, err := json.Marshal(payload)
	if err != nil {
		t.Fatal(err)
	}
	var stdout, stderr bytes.Buffer
	if code := runHook(bytes.NewReader(raw), &stdout, &stderr); code != 0 {
		t.Fatalf("runHook exit = %d, want 0", code)
	}
	if strings.Contains(stdout.String(), `"permissionDecision":"deny"`) {
		t.Fatalf("unexpected deny for valid body-file: %s", stdout.String())
	}
}
