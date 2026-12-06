package main

import (
	"bytes"
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/anthony-chaudhary/fak/internal/journal"
	"github.com/anthony-chaudhary/fak/pkg/scorecard"
)

func TestGuardCodexStartupScorecardHealthyAudit(t *testing.T) {
	dir := t.TempDir()
	auditPath := filepath.Join(dir, "guard-audit.jsonl")
	j, err := journal.Open(auditPath)
	if err != nil {
		t.Fatalf("open journal: %v", err)
	}
	appendGuardChildExitWitness(j, "codex", "trace-1", nil, nil, time.Now().Add(-2*time.Second))
	appendGuardChildExitWitness(j, "codex", "trace-2", nil, nil, time.Now().Add(-3*time.Second))
	appendGuardChildExitWitness(j, "claude", "trace-3", nil, nil, time.Now().Add(-4*time.Second))
	if err := j.Close(); err != nil {
		t.Fatalf("close journal: %v", err)
	}

	var stdout, stderr bytes.Buffer
	code := runGuardCodexStartupScore(&stdout, &stderr, []string{"--audit", auditPath, "--workspace", dir, "--json"})
	if code != 0 {
		t.Fatalf("exit=%d want 0; stderr=%s", code, stderr.String())
	}
	var payload scorecard.Payload
	if err := json.Unmarshal(stdout.Bytes(), &payload); err != nil {
		t.Fatalf("unmarshal payload: %v\nraw=%s", err, stdout.String())
	}
	if payload.Schema != guardCodexStartupSchema {
		t.Fatalf("schema=%q want %q", payload.Schema, guardCodexStartupSchema)
	}
	if !payload.OK || payload.Verdict != "OK" {
		t.Fatalf("expected OK payload, got ok=%v verdict=%q reason=%q", payload.OK, payload.Verdict, payload.Reason)
	}
	if got := payload.Corpus["grade"]; got != "A" {
		t.Fatalf("grade=%v want A", got)
	}
	if got := payload.Corpus[guardCodexStartupDebtKey]; got != float64(0) {
		t.Fatalf("debt=%v want 0", got)
	}
	if got := payload.Corpus["codex_sessions"]; got != float64(2) {
		t.Fatalf("codex_sessions=%v want 2", got)
	}
	if got := payload.Corpus["total_sessions"]; got != float64(3) {
		t.Fatalf("total_sessions=%v want 3", got)
	}
}

func TestGuardCodexStartupScorecardDetectsStartupCrashAndCorruptLine(t *testing.T) {
	dir := t.TempDir()
	auditPath := filepath.Join(dir, "guard-audit.jsonl")
	j, err := journal.Open(auditPath)
	if err != nil {
		t.Fatalf("open journal: %v", err)
	}
	appendGuardChildExitWitness(j, "codex", "trace-ok", nil, nil, time.Now().Add(-5*time.Second))
	appendGuardChildExitWitnessWithReason(j, "codex", "trace-fail", errors.New("startup failed"), nil, time.Now().Add(-200*time.Millisecond), "NONZERO_EXIT")
	if err := j.Close(); err != nil {
		t.Fatalf("close journal: %v", err)
	}
	f, err := os.OpenFile(auditPath, os.O_APPEND|os.O_WRONLY, 0o600)
	if err != nil {
		t.Fatalf("open append: %v", err)
	}
	_, _ = f.WriteString("{corrupt-json\n")
	_ = f.Close()

	var stdout, stderr bytes.Buffer
	code := runGuardCodexStartupScore(&stdout, &stderr, []string{"--audit", auditPath, "--workspace", dir, "--json"})
	if code != 1 {
		t.Fatalf("exit=%d want 1; stderr=%s", code, stderr.String())
	}
	var payload scorecard.Payload
	if err := json.Unmarshal(stdout.Bytes(), &payload); err != nil {
		t.Fatalf("unmarshal payload: %v", err)
	}
	if payload.OK || payload.Verdict != "ACTION" {
		t.Fatalf("expected ACTION payload, got ok=%v verdict=%q", payload.OK, payload.Verdict)
	}
	if got := payload.Corpus["codex_startup_failures"]; got != float64(1) {
		t.Fatalf("codex_startup_failures=%v want 1", got)
	}
	if got := payload.Corpus["corrupt_lines"]; got != float64(1) {
		t.Fatalf("corrupt_lines=%v want 1", got)
	}
	if got := payload.Corpus[guardCodexStartupDebtKey]; got != float64(2) {
		t.Fatalf("debt=%v want 2", got)
	}
}

func TestGuardCodexStartupScorecardEmptyWorkspaceIsHonest(t *testing.T) {
	dir := t.TempDir()
	var stdout, stderr bytes.Buffer
	code := runGuardCodexStartupScore(&stdout, &stderr, []string{"--workspace", dir, "--json"})
	if code != 0 {
		t.Fatalf("exit=%d want 0; stderr=%s", code, stderr.String())
	}
	var payload scorecard.Payload
	if err := json.Unmarshal(stdout.Bytes(), &payload); err != nil {
		t.Fatalf("unmarshal payload: %v", err)
	}
	if !payload.OK {
		t.Fatalf("empty workspace should be honest OK, got reason=%q", payload.Reason)
	}
	if got := payload.Corpus["codex_sessions"]; got != float64(0) {
		t.Fatalf("codex_sessions=%v want 0", got)
	}
	if scoreRoutes["guard-codex-startup"] == nil {
		t.Fatal("scoreRoutes[guard-codex-startup] is nil")
	}
}
