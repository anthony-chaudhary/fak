package agent

import (
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/anthony-chaudhary/fak/internal/abi"
	"github.com/anthony-chaudhary/fak/internal/adjudicator"
	"github.com/anthony-chaudhary/fak/internal/kernel"
	"github.com/anthony-chaudhary/fak/internal/refutil"
)

func TestAgentStatusLifecycleScenariosAndPublicSafety(t *testing.T) {
	dir := t.TempDir()
	now := time.Date(2026, 12, 6, 17, 0, 0, 0, time.UTC)

	t.Run("missing process with unfinished transcript reports lost and resume", func(t *testing.T) {
		cp := SessionCheckpoint{
			Version:   SessionCheckpointVersion,
			SessionID: "sess-lost-01",
			CWD:       "/private/secret/workspace/path",
			Task:      "SECRET_PROMPT_DO_NOT_LEAK_TOKEN_9911",
			Model:     "qwen3.8",
			Messages: []Message{
				{Role: RoleUser, Content: "SECRET_USER_PROMPT_PAYLOAD"},
				{Role: RoleTool, Content: "sk-proj-1234567890secrettooloutput"},
			},
			Turn:      3,
			CreatedAt: now.Add(-2 * time.Minute),
			UpdatedAt: now.Add(-90 * time.Second),
			Status:    "active",
		}
		if err := SaveSessionCheckpoint(dir, cp); err != nil {
			t.Fatal(err)
		}
		if err := SaveStatusRuntimeRecord(dir, StatusRuntimeRecord{
			SessionID:       "sess-lost-01",
			AttemptID:       "att-1",
			PID:             999991,
			State:           AgentStateRunning,
			GoalState:       GoalStateActive,
			StartedAtMS:     now.Add(-2 * time.Minute).UnixMilli(),
			LastHeartbeatMS: now.Add(-90 * time.Second).UnixMilli(),
			LastEvent:       "tool_result",
			Budget:          AgentStatusBudget{MaxTurns: 10, TurnsUsed: 3, MaxTokens: 50000, TokensUsed: 12000, MaxDurationMS: 300000},
			ParentSessionID: "coord-root",
			ChildSessionIDs: []string{"worker-a"},
			Revision:        4,
		}); err != nil {
			t.Fatal(err)
		}

		rep, err := InspectAgentStatus(AgentStatusOptions{
			SessionID:      "sess-lost-01",
			SessionDir:     dir,
			StaleThreshold: 30 * time.Second,
			Now:            now,
			ProcessProbe:   func(int) bool { return false },
		})
		if err != nil {
			t.Fatal(err)
		}
		if rep.Schema != AgentStatusSchema || rep.State != AgentStateLost || rep.RuntimePresent || rep.ProcessLive {
			t.Fatalf("unexpected lost report: %+v", rep)
		}
		if rep.TerminalOutcome != TerminalUnknownLoss || rep.RecommendedAction != ActionResume || !rep.Resumable {
			t.Fatalf("unexpected terminal/action for lost session: %+v", rep)
		}
		if !slices.Contains(rep.Evidence, "transcript_unfinished") || !slices.Contains(rep.Evidence, "process_missing") {
			t.Fatalf("expected transcript_unfinished and process_missing evidence, got %v", rep.Evidence)
		}
		if rep.Budget.TurnsRemaining != 7 || rep.Budget.TokensRemaining != 38000 {
			t.Fatalf("unexpected budget math: %+v", rep.Budget)
		}

		encoded, err := json.Marshal(rep)
		if err != nil {
			t.Fatal(err)
		}
		raw := string(encoded)
		for _, forbidden := range []string{
			"SECRET_PROMPT_DO_NOT_LEAK_TOKEN_9911",
			"SECRET_USER_PROMPT_PAYLOAD",
			"sk-proj-1234567890secrettooloutput",
			"/private/secret/workspace/path",
		} {
			if strings.Contains(raw, forbidden) {
				t.Fatalf("agent status leaked sensitive transcript/path data %q in %s", forbidden, raw)
			}
		}
	})

	t.Run("live tool handle preserves waiting_tool and monotonic witness", func(t *testing.T) {
		tr := NewStatusTracker("sess-live-tool", "att-2", dir)
		t.Cleanup(func() { UnregisterStatusTracker("sess-live-tool") })

		r1, err := InspectAgentStatus(AgentStatusOptions{
			SessionID:    "sess-live-tool",
			SessionDir:   dir,
			Now:          now,
			ProcessProbe: func(int) bool { return true },
		})
		if err != nil {
			t.Fatal(err)
		}

		tr.BeginTool("bash", "hdl-77", os.Getpid(), now.Add(time.Second))
		r2, err := InspectAgentStatus(AgentStatusOptions{
			SessionID:      "sess-live-tool",
			SessionDir:     dir,
			StaleThreshold: 30 * time.Second,
			Now:            now.Add(2 * time.Second),
			ProcessProbe:   func(int) bool { return true },
		})
		if err != nil {
			t.Fatal(err)
		}
		if r2.State != AgentStateWaitingTool || !r2.ToolLive || r2.CurrentTool != "bash" || r2.ToolHandle != "hdl-77" {
			t.Fatalf("expected live waiting_tool report, got %+v", r2)
		}
		if r2.RecommendedAction != ActionWaitTool || !slices.Contains(r2.Evidence, "tool_handle_live") {
			t.Fatalf("unexpected tool wait action/evidence: %+v", r2)
		}
		if r2.Revision <= r1.Revision || r2.Witness == "" || r2.Witness == r1.Witness {
			t.Fatalf("expected strictly monotonic revision and distinct witness: r1=(%d,%s) r2=(%d,%s)", r1.Revision, r1.Witness, r2.Revision, r2.Witness)
		}

		tr.EndTool(now.Add(3 * time.Second))
		r3, err := InspectAgentStatus(AgentStatusOptions{
			SessionID:      "sess-live-tool",
			SessionDir:     dir,
			StaleThreshold: 10 * time.Second,
			Now:            now.Add(45 * time.Second),
			ProcessProbe:   func(int) bool { return true },
		})
		if err != nil {
			t.Fatal(err)
		}
		if !r3.HeartbeatStale || r3.RecommendedAction != ActionInspectFailure || !slices.Contains(r3.Evidence, "heartbeat_stale") {
			t.Fatalf("expected stale heartbeat detection on live process, got %+v", r3)
		}
		if r3.Revision <= r2.Revision {
			t.Fatalf("expected revision %d > %d", r3.Revision, r2.Revision)
		}

		tr.Finish(AgentStateCompleted, TerminalSucceeded, GoalStateCompleted, now.Add(46*time.Second))
		r4, err := InspectAgentStatus(AgentStatusOptions{
			SessionID:    "sess-live-tool",
			SessionDir:   dir,
			Now:          now.Add(47 * time.Second),
			ProcessProbe: func(int) bool { return false },
		})
		if err != nil {
			t.Fatal(err)
		}
		if r4.State != AgentStateCompleted || r4.GoalState != GoalStateCompleted || r4.TerminalOutcome != TerminalSucceeded || r4.RecommendedAction != ActionNone || r4.Resumable {
			t.Fatalf("unexpected completed goal status: %+v", r4)
		}
		if r4.Revision <= r3.Revision {
			t.Fatalf("expected revision %d > %d", r4.Revision, r3.Revision)
		}
	})
}

func TestAgentStatusManagedToolSyscallRefusesForgery(t *testing.T) {
	dir := t.TempDir()
	tr := NewStatusTracker("sess-syscall-01", "att-9", dir)
	tr.Heartbeat(time.Now().UTC(), "turn_complete")
	t.Cleanup(func() { UnregisterStatusTracker("sess-syscall-01") })

	if _, err := ArmSessionTools(); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		DisarmSessionTools()
		SetConfiguredPosture(adjudicator.PostureDefaultOpen)
		Configure()
	})
	SetConfiguredPosture(adjudicator.PostureDefaultOpen)
	Configure()

	ctx := context.Background()
	k := kernel.New("localtools")

	okCall := &abi.ToolCall{
		Tool: ToolAgentStatus,
		Args: putBytes(ctx, []byte(`{"session_id":"sess-syscall-01"}`)),
	}
	resOK, verdictOK := k.Syscall(ctx, okCall)
	if verdictOK.Kind != abi.VerdictAllow || resOK.Status != abi.StatusOK {
		t.Fatalf("agent_status syscall failed: verdict=%+v status=%v", verdictOK, resOK.Status)
	}
	var report AgentStatusReport
	if err := json.Unmarshal(refutil.Bytes(ctx, resOK.Payload), &report); err != nil {
		t.Fatal(err)
	}
	if report.Schema != AgentStatusSchema || report.SessionID != "sess-syscall-01" || report.Witness == "" {
		t.Fatalf("unexpected tool report: %+v", report)
	}

	for _, forged := range []string{
		`{"session_id":"sess-syscall-01","state":"completed"}`,
		`{"session_id":"sess-syscall-01","terminal_outcome":"succeeded"}`,
		`{"session_id":"sess-syscall-01","last_heartbeat_unix_ms":9999999999999}`,
	} {
		badCall := &abi.ToolCall{
			Tool: ToolAgentStatus,
			Args: putBytes(ctx, []byte(forged)),
		}
		resBad, _ := k.Syscall(ctx, badCall)
		if resBad.Status != abi.StatusError {
			t.Fatalf("expected forgery attempt %s to fail with StatusError, got %v (%s)",
				forged, resBad.Status, string(refutil.Bytes(ctx, resBad.Payload)))
		}
	}

	sidecar := filepath.Join(dir, "sess-syscall-01"+statusSidecarSuffix)
	if _, err := os.Stat(sidecar); err != nil {
		t.Fatalf("expected persisted status sidecar %s: %v", sidecar, err)
	}
}
