package main

import (
	"strings"
	"testing"
)

func systemdSplitExecStart(s string) []string {
	var args []string
	var cur strings.Builder
	inQuotes := false
	escaped := false
	for _, r := range s {
		if escaped {
			cur.WriteRune(r)
			escaped = false
			continue
		}
		switch {
		case r == '\\':
			escaped = true
		case r == '"':
			inQuotes = !inQuotes
		case (r == ' ' || r == '\t') && !inQuotes:
			if cur.Len() > 0 {
				args = append(args, cur.String())
				cur.Reset()
			}
		default:
			cur.WriteRune(r)
		}
	}
	if cur.Len() > 0 {
		args = append(args, cur.String())
	}
	return args
}

func TestNodeInstallLinuxUnitQuotesSpacedPaths(t *testing.T) {
	d := nodeUnitData{
		Label:      nodeGatewayLabel,
		FakBin:     "/opt/fak tools/fak",
		Addr:       "127.0.0.1:8080",
		PolicyPath: "/home/user/my config/node-policy.json",
		LogDir:     "/home/user/my config/logs",
		Provider:   "anthropic",
		BaseURL:    "https://api.anthropic.com",
	}
	unit, err := nodeRenderLinuxUnit(d)
	if err != nil {
		t.Fatalf("render unit: %v", err)
	}
	var execLine string
	for _, line := range strings.Split(unit, "\n") {
		if strings.HasPrefix(line, "ExecStart=") {
			execLine = strings.TrimPrefix(line, "ExecStart=")
			break
		}
	}
	if execLine == "" {
		t.Fatalf("no ExecStart line in unit:\n%s", unit)
	}
	if !strings.Contains(execLine, `"/opt/fak tools/fak"`) {
		t.Fatalf("FakBin not quoted: %s", execLine)
	}
	if !strings.Contains(execLine, `"/home/user/my config/node-policy.json"`) {
		t.Fatalf("PolicyPath not quoted: %s", execLine)
	}
	args := systemdSplitExecStart(execLine)
	want := []string{
		"/opt/fak tools/fak", "serve",
		"--provider", "anthropic",
		"--base-url", "https://api.anthropic.com",
		"--addr", "127.0.0.1:8080",
		"--policy", "/home/user/my config/node-policy.json",
	}
	if len(args) != len(want) {
		t.Fatalf("argv mismatch: got %v want %v", args, want)
	}
	for i := range want {
		if args[i] != want[i] {
			t.Fatalf("argv mismatch: got %v want %v", args, want)
		}
	}
}
