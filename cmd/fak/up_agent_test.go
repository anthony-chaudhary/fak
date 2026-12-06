package main

import (
	"bytes"
	"context"
	"encoding/json"
	"net"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/macfit"
)

func TestTurnkeyUp_InProcessAgent(t *testing.T) {
	origListen := upTurnkeyListen
	var listenCalls int
	upTurnkeyListen = func(network, address string) (net.Listener, error) {
		listenCalls++
		return origListen(network, address)
	}
	t.Cleanup(func() { upTurnkeyListen = origListen })

	t.Run("mock_task_json_agent_report", func(t *testing.T) {
		workDir := t.TempDir()
		if err := os.WriteFile(filepath.Join(workDir, "alpha.txt"), []byte("hello"), 0o644); err != nil {
			t.Fatal(err)
		}
		t.Chdir(workDir)
		listenBefore := listenCalls

		plan, err := resolveMode([]string{"--mock", "--task", "list files", "--json", "--memory-gib", "16", "--context", "128", "--code-workspace", workDir})
		if err != nil {
			t.Fatalf("resolveMode: %v", err)
		}
		if plan.Mode != upModeTurnkey {
			t.Fatalf("Mode = %q, want %q", plan.Mode, upModeTurnkey)
		}

		var stdout, stderr bytes.Buffer
		if err := launchUp(upExecIO{Stdout: &stdout, Stderr: &stderr}, plan); err != nil {
			t.Fatalf("launchUp failed: %v\nstderr=%s", err, stderr.String())
		}
		if listenCalls != listenBefore {
			t.Fatalf("in-process agent opened %d network listener(s), want 0", listenCalls-listenBefore)
		}

		reportPath := filepath.Join(workDir, "agent-report.json")
		rawReport, err := os.ReadFile(reportPath)
		if err != nil {
			t.Fatalf("read agent-report.json: %v", err)
		}
		var fileReceipt, stdoutReceipt nativeAgentReceipt
		if err := json.Unmarshal(rawReport, &fileReceipt); err != nil {
			t.Fatalf("decode agent-report.json: %v\n%s", err, rawReport)
		}
		if err := json.Unmarshal(stdout.Bytes(), &stdoutReceipt); err != nil {
			t.Fatalf("decode stdout receipt: %v\n%s", err, stdout.String())
		}
		if fileReceipt.Schema != nativeAgentReceiptSchema || stdoutReceipt.Schema != nativeAgentReceiptSchema {
			t.Fatalf("unexpected receipt schemas: file=%q stdout=%q", fileReceipt.Schema, stdoutReceipt.Schema)
		}
		if fileReceipt.Task != "list files" {
			t.Fatalf("receipt.Task = %q, want %q", fileReceipt.Task, "list files")
		}
		if fileReceipt.Metrics.ToolCalls < 1 || fileReceipt.Metrics.EngineCalls < 1 {
			t.Fatalf("expected mediated tool invocation, got metrics=%+v", fileReceipt.Metrics)
		}
		if fileReceipt.Calls == nil || len(fileReceipt.Calls.Entries) < 1 {
			t.Fatalf("expected recorded tool traces in agent-report.json, got %+v", fileReceipt.Calls)
		}
		if fileReceipt.Calls.Entries[0].Tool != "Glob" || (fileReceipt.Calls.Entries[0].Verdict != "ALLOW" && fileReceipt.Calls.Entries[0].Verdict != "TRANSFORM") {
			t.Fatalf("unexpected first trace: %+v", fileReceipt.Calls.Entries[0])
		}
		if !strings.Contains(fileReceipt.FinalAnswer, "alpha.txt") {
			t.Fatalf("FinalAnswer did not include observed workspace file alpha.txt: %q", fileReceipt.FinalAnswer)
		}
	})

	t.Run("inkernel_planner_bridge_in_process", func(t *testing.T) {
		workDir := t.TempDir()
		if err := os.WriteFile(filepath.Join(workDir, "sample.txt"), []byte("ok"), 0o644); err != nil {
			t.Fatal(err)
		}
		inkernel := newTurnkeyWarmE2EPlanner(t, "synthetic-inkernel")
		bridge := newTurnkeyModelPlannerBridge(inkernel, nil, nil)
		if !bridge.StreamingSupported() {
			t.Fatal("expected InKernelPlanner bridge to support streaming")
		}
		if bridge.Model() != "synthetic-inkernel" {
			t.Fatalf("bridge.Model() = %q, want synthetic-inkernel", bridge.Model())
		}

		listenBefore := listenCalls
		outPath := filepath.Join(workDir, "inkernel-report.json")
		flags := upFlagSet{
			mock:          ptrBool(false),
			asJSON:        ptrBool(true),
			codeWorkspace: &workDir,
			codeTools:     ptrBool(true),
			sysTools:      ptrBool(true),
			maxTurns:      ptrInt(2),
			outPath:       &outPath,
		}
		task := "summarize"
		flags.task = &task
		flags.agentMode = ptrBool(false)

		var stdout, stderr bytes.Buffer
		err := runTurnkeyInProcessAgent(context.Background(), nil, &stdout, &stderr, macfit.TurnkeyProfile{ContextBudgetTokens: 64}, upGPUTopology{}, flags, inkernel)
		if err != nil {
			t.Fatalf("InKernelPlanner bridge run failed: %v\nstderr=%s", err, stderr.String())
		}
		if listenCalls != listenBefore {
			t.Fatalf("InKernelPlanner bridge opened %d network listener(s), want 0", listenCalls-listenBefore)
		}
		if _, statErr := os.Stat(outPath); statErr != nil {
			t.Fatalf("expected receipt file at %s: %v", outPath, statErr)
		}
	})

	t.Run("interactive_agent_mode", func(t *testing.T) {
		workDir := t.TempDir()
		if err := os.WriteFile(filepath.Join(workDir, "interactive.txt"), []byte("hi"), 0o644); err != nil {
			t.Fatal(err)
		}
		listenBefore := listenCalls

		plan, err := resolveMode([]string{"--mock", "--agent", "--memory-gib", "16", "--context", "128", "--code-workspace", workDir})
		if err != nil {
			t.Fatalf("resolveMode: %v", err)
		}
		var stdout, stderr bytes.Buffer
		stdin := strings.NewReader("list files\n/exit\n")
		if err := launchUp(upExecIO{In: stdin, Stdout: &stdout, Stderr: &stderr}, plan); err != nil {
			t.Fatalf("launchUp interactive failed: %v\nstderr=%s", err, stderr.String())
		}
		if listenCalls != listenBefore {
			t.Fatalf("interactive agent opened %d network listener(s), want 0", listenCalls-listenBefore)
		}
		out := stdout.String()
		if !strings.Contains(out, "you> ") || !strings.Contains(out, "interactive.txt") {
			t.Fatalf("interactive agent output missing prompt or tool result:\n%s", out)
		}
	})
}

func ptrBool(v bool) *bool { return &v }
func ptrInt(v int) *int    { return &v }
