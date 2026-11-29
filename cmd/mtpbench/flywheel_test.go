// SPDX-License-Identifier: Apache-2.0

package main

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestEvaluateDriftPolicy(t *testing.T) {
	policy := DefaultDriftPolicy(0.70)

	codeKeep, err := NewAcceptanceTrace("code", 4, 100, 68, 8)
	if err != nil {
		t.Fatalf("NewAcceptanceTrace: %v", err)
	}
	action, _, err := EvaluateDrift([]AcceptanceTrace{codeKeep}, policy)
	if err != nil || action != DriftKeep {
		t.Fatalf("keep: got (%q, %v), want %q", action, err, DriftKeep)
	}

	codeDrop, _ := NewAcceptanceTrace("code", 4, 100, 50, 12)
	action, _, err = EvaluateDrift([]AcceptanceTrace{codeDrop}, policy)
	if err != nil || action != DriftRetrain {
		t.Fatalf("retrain: got (%q, %v), want %q", action, err, DriftRetrain)
	}

	chatHigh, _ := NewAcceptanceTrace("chat", 4, 100, 75, 5)
	mathLow, _ := NewAcceptanceTrace("math", 4, 100, 45, 14)
	action, _, err = EvaluateDrift([]AcceptanceTrace{chatHigh, mathLow}, policy)
	if err != nil || action != DriftFork {
		t.Fatalf("fork: got (%q, %v), want %q", action, err, DriftFork)
	}

	collapse, _ := NewAcceptanceTrace("code", 4, 100, 15, 22)
	action, _, err = EvaluateDrift([]AcceptanceTrace{collapse}, policy)
	if err != nil || action != DriftRetire {
		t.Fatalf("retire: got (%q, %v), want %q", action, err, DriftRetire)
	}
}

func TestAppendAcceptanceTraceJSONL(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "traces.jsonl")
	tr, err := NewAcceptanceTrace("code", 4, 40, 30, 3)
	if err != nil {
		t.Fatalf("NewAcceptanceTrace: %v", err)
	}
	if err := AppendAcceptanceTraceJSONL(path, tr); err != nil {
		t.Fatalf("AppendAcceptanceTraceJSONL: %v", err)
	}
	raw, err := os.ReadFile(path)
	if err != nil {
		t.Fatalf("ReadFile: %v", err)
	}
	if !strings.Contains(string(raw), `"domain":"code"`) || !strings.Contains(string(raw), `"acceptance_rate":0.75`) {
		t.Fatalf("unexpected trace output: %s", raw)
	}
}
