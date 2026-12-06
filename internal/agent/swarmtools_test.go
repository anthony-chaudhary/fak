package agent

import (
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/anthony-chaudhary/fak/internal/adjudicator"
	"github.com/anthony-chaudhary/fak/internal/orchestration"
)

type scriptedSwarmPlanner struct {
	mu           sync.Mutex
	coordTurn    int
	workerCalls  int
	seenPreamble atomic.Int32
}

func (p *scriptedSwarmPlanner) Model() string { return "scripted-swarm" }

func (p *scriptedSwarmPlanner) Complete(_ context.Context, messages []Message, tools []ToolDef, _ ...SampleOpt) (*Completion, error) {
	if len(messages) > 0 && messages[0].Role == RoleSystem && len(tools) > 0 {
		p.seenPreamble.Add(1)
	}
	lastUser := ""
	for i := len(messages) - 1; i >= 0; i-- {
		if messages[i].Role == RoleUser {
			lastUser = messages[i].Content
			break
		}
	}
	if strings.Contains(lastUser, "You are running as a delegated subtask") {
		p.mu.Lock()
		p.workerCalls++
		n := p.workerCalls
		p.mu.Unlock()
		if strings.Contains(lastUser, "Board update #") {
			return &Completion{Message: Message{Role: RoleAssistant, Content: "ack-followup"}}, nil
		}
		return &Completion{Message: Message{Role: RoleAssistant, Content: "slice-done-" + string(rune('0'+n))}}, nil
	}

	p.mu.Lock()
	turn := p.coordTurn
	p.coordTurn++
	p.mu.Unlock()

	switch turn {
	case 0:
		return &Completion{
			Message: Message{
				Role: RoleAssistant,
				ToolCalls: []ToolCall{
					{
						ID:   "sw-title",
						Type: "function",
						Function: Func{
							Name:      ToolSwarm,
							Arguments: `{"action":"title","title":"Native Swarm Test"}`,
						},
					},
					{
						ID:   "sw-add",
						Type: "function",
						Function: Func{
							Name:      ToolSwarm,
							Arguments: `{"action":"add","name":"worker","brief":"Audit module","tasks":["auth","cache"],"workspace":"share"}`,
						},
					},
				},
			},
		}, nil
	case 1:
		return &Completion{
			Message: Message{
				Role: RoleAssistant,
				ToolCalls: []ToolCall{
					{
						ID:   "sw-wait-1",
						Type: "function",
						Function: Func{
							Name:      ToolSwarm,
							Arguments: `{"action":"wait","members":["worker-1","worker-2"],"timeout_ms":5000}`,
						},
					},
				},
			},
		}, nil
	case 2:
		return &Completion{
			Message: Message{
				Role: RoleAssistant,
				ToolCalls: []ToolCall{
					{
						ID:   "sw-post",
						Type: "function",
						Function: Func{
							Name:      ToolSwarm,
							Arguments: `{"action":"post","body":"Please double-check @worker-1"}`,
						},
					},
				},
			},
		}, nil
	case 3:
		return &Completion{
			Message: Message{
				Role: RoleAssistant,
				ToolCalls: []ToolCall{
					{
						ID:   "sw-wait-2",
						Type: "function",
						Function: Func{
							Name:      ToolSwarm,
							Arguments: `{"action":"wait","members":["worker-1"],"timeout_ms":5000}`,
						},
					},
				},
			},
		}, nil
	case 4:
		return &Completion{
			Message: Message{
				Role: RoleAssistant,
				ToolCalls: []ToolCall{
					{
						ID:   "sw-ch-create",
						Type: "function",
						Function: Func{
							Name:      ToolSwarm,
							Arguments: `{"action":"channel","op":"create","channel":"backend","topic":"API"}`,
						},
					},
					{
						ID:   "sw-ch-sub",
						Type: "function",
						Function: Func{
							Name:      ToolSwarm,
							Arguments: `{"action":"channel","op":"subscribe","channel":"backend","members":["worker-2"]}`,
						},
					},
					{
						ID:   "sw-status",
						Type: "function",
						Function: Func{
							Name:      ToolSwarm,
							Arguments: `{"action":"status"}`,
						},
					},
					{
						ID:   "sw-kill-fail",
						Type: "function",
						Function: Func{
							Name:      ToolSwarm,
							Arguments: `{"action":"kill","name":"worker-1","landed":false}`,
						},
					},
					{
						ID:   "sw-kill-ok",
						Type: "function",
						Function: Func{
							Name:      ToolSwarm,
							Arguments: `{"action":"kill","name":"worker-1","landed":true}`,
						},
					},
				},
			},
		}, nil
	default:
		return &Completion{Message: Message{Role: RoleAssistant, Content: "swarm-complete"}}, nil
	}
}

func TestSwarmToolLifecycleAndSubagentDispatch(t *testing.T) {
	dir := t.TempDir()
	planner := &scriptedSwarmPlanner{}
	baseCatalog := ToolCatalog()
	runner := NewNativeChildTaskRunner(planner, 3, nil, baseCatalog, adjudicator.Policy{})

	metrics, err := RunArm(
		context.Background(),
		planner,
		"Coordinate a sharded swarm",
		true,
		8,
		nil,
		WithToolCatalog(baseCatalog),
		WithSwarmRuntime(SwarmRunConfig{
			ID:           "test-swarm",
			Dir:          dir,
			DefaultModel: planner.Model(),
			MaxActive:    4,
			Runner:       runner,
		}),
	)
	if err != nil {
		t.Fatalf("RunArm error: %v", err)
	}
	if metrics.FinalAnswer != "swarm-complete" {
		t.Fatalf("FinalAnswer = %q, want %q", metrics.FinalAnswer, "swarm-complete")
	}
	if planner.seenPreamble.Load() < 3 {
		t.Fatalf("expected shared preamble across coordinator and workers, got %d", planner.seenPreamble.Load())
	}

	loaded, err := orchestration.LoadSwarmState(dir)
	if err != nil {
		t.Fatalf("LoadSwarmState: %v", err)
	}
	if loaded.Title != "Native Swarm Test" {
		t.Fatalf("Title = %q, want Native Swarm Test", loaded.Title)
	}
	if len(loaded.Members) != 3 {
		t.Fatalf("Members len = %d, want 3 (coordinator + 2 workers)", len(loaded.Members))
	}
	var w1Killed bool
	for _, m := range loaded.Members {
		if m.Name == "worker-1" && m.State == orchestration.SwarmStateKilled {
			w1Killed = true
		}
	}
	if !w1Killed {
		t.Fatal("expected worker-1 to be killed after landed=true")
	}

	boardData, err := os.ReadFile(filepath.Join(dir, "board.jsonl"))
	if err != nil {
		t.Fatalf("read board.jsonl: %v", err)
	}
	lines := strings.Split(strings.TrimSpace(string(boardData)), "\n")
	if len(lines) < 5 {
		t.Fatalf("expected >=5 board.jsonl lines, got %d", len(lines))
	}
	var firstRow map[string]any
	if err := json.Unmarshal([]byte(lines[0]), &firstRow); err != nil {
		t.Fatalf("unmarshal board.jsonl line 0: %v", err)
	}
	if firstRow["agent"] == "" || firstRow["text"] == "" || firstRow["time"] == "" {
		t.Fatalf("unexpected board.jsonl row shape: %+v", firstRow)
	}

	membersData, err := os.ReadFile(filepath.Join(dir, "members.json"))
	if err != nil {
		t.Fatalf("read members.json: %v", err)
	}
	var membersDoc struct {
		Title   string                    `json:"title"`
		Members map[string]map[string]any `json:"members"`
	}
	if err := json.Unmarshal(membersData, &membersDoc); err != nil {
		t.Fatalf("unmarshal members.json: %v", err)
	}
	if membersDoc.Title != "Native Swarm Test" {
		t.Fatalf("members.json title = %q", membersDoc.Title)
	}
	if killed, _ := membersDoc.Members["worker-1"]["killed"].(bool); !killed {
		t.Fatalf("expected worker-1 killed=true in members.json: %+v", membersDoc.Members["worker-1"])
	}
}

type blockingSwarmPlanner struct {
	turn int
}

func (p *blockingSwarmPlanner) Model() string { return "blocking-swarm" }

func (p *blockingSwarmPlanner) Complete(_ context.Context, _ []Message, _ []ToolDef, _ ...SampleOpt) (*Completion, error) {
	t := p.turn
	p.turn++
	if t == 0 {
		return &Completion{
			Message: Message{
				Role: RoleAssistant,
				ToolCalls: []ToolCall{
					{
						ID:   "sw-add-block",
						Type: "function",
						Function: Func{
							Name:      ToolSwarm,
							Arguments: `{"action":"add","name":"sleeper","brief":"Wait for cancel"}`,
						},
					},
				},
			},
		}, nil
	}
	return &Completion{Message: Message{Role: RoleAssistant, Content: "parent-done"}}, nil
}

func TestSwarmRuntimeCloseCancelsActiveWorkers(t *testing.T) {
	started := make(chan struct{})
	cancelled := make(chan struct{})
	runner := func(ctx context.Context, _ ChildTaskRunRequest) (any, error) {
		close(started)
		<-ctx.Done()
		close(cancelled)
		return "", ctx.Err()
	}

	planner := &blockingSwarmPlanner{}
	metrics, err := RunArm(
		context.Background(),
		planner,
		"Start sleeper and finish",
		true,
		4,
		nil,
		WithSwarmRuntime(SwarmRunConfig{
			ID:           "cancel-swarm",
			DefaultModel: "blocking-swarm",
			MaxActive:    2,
			Runner:       runner,
		}),
	)
	if err != nil {
		t.Fatalf("RunArm error: %v", err)
	}
	if metrics.FinalAnswer != "parent-done" {
		t.Fatalf("FinalAnswer = %q, want parent-done", metrics.FinalAnswer)
	}
	select {
	case <-started:
	case <-time.After(2 * time.Second):
		t.Fatal("worker never started")
	}
	select {
	case <-cancelled:
	case <-time.After(2 * time.Second):
		t.Fatal("worker was not cancelled when parent RunArm returned")
	}
}
