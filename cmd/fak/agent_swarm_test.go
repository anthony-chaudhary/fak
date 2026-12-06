package main

import (
	"context"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/adjudicator"
	"github.com/anthony-chaudhary/fak/internal/agent"
)

func TestAgentSwarmFlagsDefaults(t *testing.T) {
	fs, af := newAgentFlagSet()
	if err := fs.Parse([]string{"--swarm-dir", "tmp-swarm", "--swarm-id", "my-swarm"}); err != nil {
		t.Fatalf("Parse flags: %v", err)
	}
	if !*af.swarm {
		t.Fatal("expected --swarm to default to true")
	}
	if *af.swarmDir != "tmp-swarm" {
		t.Fatalf("swarmDir = %q, want tmp-swarm", *af.swarmDir)
	}
	if *af.swarmID != "my-swarm" {
		t.Fatalf("swarmID = %q, want my-swarm", *af.swarmID)
	}
}

type cmdSwarmTestPlanner struct {
	mu   sync.Mutex
	turn int
}

func (p *cmdSwarmTestPlanner) Model() string { return "cmd-swarm-test" }

func (p *cmdSwarmTestPlanner) Complete(_ context.Context, messages []agent.Message, _ []agent.ToolDef, _ ...agent.SampleOpt) (*agent.Completion, error) {
	last := ""
	for i := len(messages) - 1; i >= 0; i-- {
		if messages[i].Role == agent.RoleUser {
			last = messages[i].Content
			break
		}
	}
	if strings.Contains(last, "You are running as a delegated subtask") {
		return &agent.Completion{Message: agent.Message{Role: agent.RoleAssistant, Content: "worker-ok"}}, nil
	}
	p.mu.Lock()
	t := p.turn
	p.turn++
	p.mu.Unlock()
	switch t {
	case 0:
		return &agent.Completion{
			Message: agent.Message{
				Role: agent.RoleAssistant,
				ToolCalls: []agent.ToolCall{
					{
						ID:   "cmd-sw-1",
						Type: "function",
						Function: agent.Func{
							Name:      agent.ToolSwarm,
							Arguments: `{"action":"add","name":"scout","brief":"Check status"}`,
						},
					},
				},
			},
		}, nil
	case 1:
		return &agent.Completion{
			Message: agent.Message{
				Role: agent.RoleAssistant,
				ToolCalls: []agent.ToolCall{
					{
						ID:   "cmd-sw-2",
						Type: "function",
						Function: agent.Func{
							Name:      agent.ToolSwarm,
							Arguments: `{"action":"wait","members":["scout"],"timeout_ms":5000}`,
						},
					},
				},
			},
		}, nil
	default:
		return &agent.Completion{Message: agent.Message{Role: agent.RoleAssistant, Content: "cmd-swarm-done"}}, nil
	}
}

func TestAgentSwarmEndToEndPersistence(t *testing.T) {
	dir := t.TempDir()
	planner := &cmdSwarmTestPlanner{}
	cat := agent.ToolCatalog()
	runner := newNativeChildTaskRunner(planner, 3, nil, cat, adjudicator.Policy{})

	metrics, err := agent.RunArm(
		context.Background(),
		planner,
		"Run cmd swarm",
		true,
		5,
		nil,
		agent.WithToolCatalog(cat),
		agent.WithSwarmRuntime(agent.SwarmRunConfig{
			ID:           "cmd-swarm",
			Dir:          dir,
			DefaultModel: planner.Model(),
			MaxActive:    2,
			Runner:       runner,
		}),
	)
	if err != nil {
		t.Fatalf("RunArm: %v", err)
	}
	if metrics.FinalAnswer != "cmd-swarm-done" {
		t.Fatalf("FinalAnswer = %q, want cmd-swarm-done", metrics.FinalAnswer)
	}
	for _, name := range []string{"swarm-state.json", "board.jsonl", "members.json"} {
		if _, err := os.Stat(filepath.Join(dir, name)); err != nil {
			t.Fatalf("expected %s to exist: %v", name, err)
		}
	}
}
