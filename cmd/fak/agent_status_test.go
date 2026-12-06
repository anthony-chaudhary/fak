package main

import (
	"bytes"
	"encoding/json"
	"strings"
	"testing"
	"time"

	"github.com/anthony-chaudhary/fak/internal/agent"
)

func TestRunAgentStatusCLIJSONAndValidation(t *testing.T) {
	dir := t.TempDir()
	now := time.Now().UTC()
	if err := agent.SaveSessionCheckpoint(dir, agent.SessionCheckpoint{
		Version:   agent.SessionCheckpointVersion,
		SessionID: "cli-sess-42",
		Task:      "CONFIDENTIAL_CLI_TASK_TEXT",
		CWD:       "/secret/cli/path",
		Messages: []agent.Message{
			{Role: agent.RoleUser, Content: "CONFIDENTIAL_USER_MSG"},
		},
		Turn:      2,
		CreatedAt: now.Add(-time.Minute),
		UpdatedAt: now.Add(-45 * time.Second),
		Status:    "active",
	}); err != nil {
		t.Fatal(err)
	}
	if err := agent.SaveStatusRuntimeRecord(dir, agent.StatusRuntimeRecord{
		SessionID:       "cli-sess-42",
		AttemptID:       "att-cli",
		PID:             999993,
		State:           agent.AgentStateRunning,
		GoalState:       agent.GoalStateActive,
		StartedAtMS:     now.Add(-time.Minute).UnixMilli(),
		LastHeartbeatMS: now.Add(-45 * time.Second).UnixMilli(),
		LastEvent:       "tool_result",
		Revision:        7,
	}); err != nil {
		t.Fatal(err)
	}

	var out, errBuf bytes.Buffer
	code := runAgentStatusCLI(&out, &errBuf, []string{"--session-dir", dir, "--session", "cli-sess-42", "--stale-after", "10s"})
	if code != 0 {
		t.Fatalf("runAgentStatusCLI exit=%d stderr=%s", code, errBuf.String())
	}
	if strings.Contains(out.String(), "CONFIDENTIAL_") || strings.Contains(out.String(), "/secret/cli/path") {
		t.Fatalf("CLI output leaked confidential fields: %s", out.String())
	}
	var rep agent.AgentStatusReport
	if err := json.Unmarshal(out.Bytes(), &rep); err != nil {
		t.Fatalf("unmarshal CLI JSON: %v\nraw=%s", err, out.String())
	}
	if rep.Schema != agent.AgentStatusSchema || rep.SessionID != "cli-sess-42" || rep.Revision != 7 || rep.Witness == "" {
		t.Fatalf("unexpected CLI report: %+v", rep)
	}

	out.Reset()
	errBuf.Reset()
	if bad := runAgentStatusCLI(&out, &errBuf, []string{"--stale-after", "0s"}); bad != 2 {
		t.Fatalf("expected exit 2 on non-positive --stale-after, got %d", bad)
	}

	out.Reset()
	errBuf.Reset()
	if missing := runAgentStatusCLI(&out, &errBuf, []string{"--session-dir", dir, "--session", "does-not-exist"}); missing != 1 {
		t.Fatalf("expected exit 1 on missing session, got %d", missing)
	}
}
