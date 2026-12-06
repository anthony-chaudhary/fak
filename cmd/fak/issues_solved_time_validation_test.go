package main

import (
	"bytes"
	"strings"
	"testing"
	"time"
)

func TestIssuesSolved_TimeValidation(t *testing.T) {
	future := time.Now().Add(24 * time.Hour).UTC().Format(time.RFC3339)
	cases := []struct {
		name string
		args []string
	}{
		{"zero hours", []string{"--hours", "0"}},
		{"negative hours", []string{"--hours", "-1"}},
		{"future since", []string{"--since", future}},
		{"conflicting hours and since", []string{"--hours", "10", "--since", "2h"}},
		{"negative duration since", []string{"--since", "-2h"}},
		{"zero duration since", []string{"--since", "0h"}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			var stdout, stderr bytes.Buffer
			rc := runIssuesSolved(&stdout, &stderr, tc.args)
			if rc != 2 {
				t.Errorf("expected exit code 2 for %s, got %d (stderr: %s)", tc.name, rc, stderr.String())
			}
			if strings.TrimSpace(stderr.String()) == "" {
				t.Errorf("expected stderr for %s", tc.name)
			}
		})
	}
}
