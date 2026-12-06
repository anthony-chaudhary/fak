package main

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"

	"github.com/anthony-chaudhary/fak/internal/agent"
	"github.com/anthony-chaudhary/fak/internal/codetools"
	"github.com/anthony-chaudhary/fak/internal/macfit"
	"github.com/anthony-chaudhary/fak/internal/systools"
)

type turnkeyModelPlannerBridge struct {
	planner          agent.Planner
	native           *turnkeyNativeResources
	residencyRelease func()
}

func newTurnkeyModelPlannerBridge(planner agent.Planner, native *turnkeyNativeResources, release func()) *turnkeyModelPlannerBridge {
	return &turnkeyModelPlannerBridge{
		planner:          planner,
		native:           native,
		residencyRelease: release,
	}
}

func (b *turnkeyModelPlannerBridge) Model() string {
	if b == nil || b.planner == nil {
		return ""
	}
	return b.planner.Model()
}

func (b *turnkeyModelPlannerBridge) Complete(ctx context.Context, messages []agent.Message, tools []agent.ToolDef, opts ...agent.SampleOpt) (*agent.Completion, error) {
	if b == nil || b.planner == nil {
		return nil, errors.New("in-process planner bridge has nil planner")
	}
	return b.planner.Complete(ctx, messages, tools, opts...)
}

func (b *turnkeyModelPlannerBridge) StreamingSupported() bool {
	if b == nil || b.planner == nil {
		return false
	}
	if sp, ok := b.planner.(agent.StreamingPlanner); ok {
		return sp.StreamingSupported()
	}
	return true
}

func (b *turnkeyModelPlannerBridge) CompleteStream(ctx context.Context, sink agent.StreamSink, messages []agent.Message, tools []agent.ToolDef, opts ...agent.SampleOpt) (*agent.Completion, error) {
	if b == nil || b.planner == nil {
		return nil, errors.New("in-process planner bridge has nil planner")
	}
	if sp, ok := b.planner.(agent.StreamingPlanner); ok && sp.StreamingSupported() {
		return sp.CompleteStream(ctx, sink, messages, tools, opts...)
	}
	comp, err := b.planner.Complete(ctx, messages, tools, opts...)
	if err != nil || comp == nil {
		return comp, err
	}
	if sink != nil && comp.Message.Content != "" && len(comp.Message.ToolCalls) == 0 {
		if sinkErr := sink(comp.Message.Content); sinkErr != nil {
			return comp, sinkErr
		}
	}
	return comp, nil
}

func (b *turnkeyModelPlannerBridge) ContextWindow() int {
	if b == nil || b.planner == nil {
		return 0
	}
	return turnkeyPlannerContextWindow(b.planner)
}

func (b *turnkeyModelPlannerBridge) Close() error {
	if b == nil {
		return nil
	}
	if b.residencyRelease != nil {
		b.residencyRelease()
		b.residencyRelease = nil
	}
	if b.native != nil {
		err := b.native.Close()
		b.native = nil
		return err
	}
	return nil
}

type turnkeyMockAgentPlanner struct {
	modelID string
}

func newTurnkeyMockAgentPlanner(modelID string) *turnkeyMockAgentPlanner {
	m := strings.TrimSpace(modelID)
	if m == "" {
		m = "mock-turnkey"
	}
	return &turnkeyMockAgentPlanner{modelID: "mock:" + m}
}

func (p *turnkeyMockAgentPlanner) Model() string { return p.modelID }

func (p *turnkeyMockAgentPlanner) StreamingSupported() bool { return true }

func (p *turnkeyMockAgentPlanner) Complete(ctx context.Context, messages []agent.Message, tools []agent.ToolDef, opts ...agent.SampleOpt) (*agent.Completion, error) {
	return p.CompleteStream(ctx, nil, messages, tools, opts...)
}

func (p *turnkeyMockAgentPlanner) CompleteStream(_ context.Context, sink agent.StreamSink, messages []agent.Message, tools []agent.ToolDef, _ ...agent.SampleOpt) (*agent.Completion, error) {
	var lastToolOutput string
	var hasToolResult bool
	for _, msg := range messages {
		if msg.Role == agent.RoleTool {
			hasToolResult = true
			lastToolOutput = msg.Content
		}
	}
	if !hasToolResult && hasTurnkeyTool(tools, codetools.ToolGlob) {
		return &agent.Completion{
			Message: agent.Message{
				Role: agent.RoleAssistant,
				ToolCalls: []agent.ToolCall{{
					ID:   "call_mock_glob_1",
					Type: "function",
					Function: agent.Func{
						Name:      codetools.ToolGlob,
						Arguments: `{"pattern":"*"}`,
					},
				}},
			},
			FinishReason: "tool_calls",
			Usage:        agent.Usage{PromptTokens: 16, CompletionTokens: 8, TotalTokens: 24},
		}, nil
	}
	answer := "Completed mock in-process agent task."
	if strings.TrimSpace(lastToolOutput) != "" {
		answer = "Completed mock in-process agent task with tool output: " + strings.TrimSpace(lastToolOutput)
	}
	if sink != nil {
		if err := sink(answer); err != nil {
			return nil, err
		}
	}
	return &agent.Completion{
		Message:      agent.Message{Role: agent.RoleAssistant, Content: answer},
		FinishReason: "stop",
		Usage:        agent.Usage{PromptTokens: 24, CompletionTokens: 16, TotalTokens: 40},
	}, nil
}

func hasTurnkeyTool(tools []agent.ToolDef, name string) bool {
	for _, tool := range tools {
		if tool.Function.Name == name {
			return true
		}
	}
	return false
}

func resolveTurnkeyInProcessBridge(ctx context.Context, plan macfit.TurnkeyProfile, topo upGPUTopology, mock bool, custom ...*agent.InKernelPlanner) (*turnkeyModelPlannerBridge, error) {
	contextTokens, err := turnkeyContextTokens(plan.ContextBudgetTokens)
	if err != nil {
		return nil, err
	}
	if len(custom) > 0 && custom[0] != nil {
		return newTurnkeyModelPlannerBridge(custom[0], nil, nil), nil
	}
	if mock {
		return newTurnkeyModelPlannerBridge(newTurnkeyMockAgentPlanner(plan.Tier.ModelID), nil, nil), nil
	}
	planner, native, _, _, release, err := resolveTurnkeyPlanner(ctx, plan, topo, contextTokens, false, nil)
	if err != nil {
		return nil, err
	}
	return newTurnkeyModelPlannerBridge(planner, native, release), nil
}

func armTurnkeyAgentTools(workspace string, enableCode, enableSys bool) ([]agent.ToolDef, func(), error) {
	var catalog []agent.ToolDef
	var cleanups []func()
	cleanup := func() {
		for i := len(cleanups) - 1; i >= 0; i-- {
			cleanups[i]()
		}
	}
	if enableCode {
		codeCatalog, err := agent.ArmCodeToolsWithOptions(agent.CodeToolsOptions{
			Root:         workspace,
			EnableSkills: true,
		})
		if err != nil {
			cleanup()
			return nil, func() {}, err
		}
		cleanups = append(cleanups, agent.DisarmCodeTools)
		catalog = append(catalog, codeCatalog...)
	}
	if enableSys {
		sysCatalog, err := agent.ArmSysTools(systools.Config{})
		if err != nil {
			cleanup()
			return nil, func() {}, err
		}
		cleanups = append(cleanups, agent.DisarmSysTools)
		catalog = append(catalog, sysCatalog...)
	}
	return catalog, cleanup, nil
}

func runTurnkeyInProcessAgent(ctx context.Context, in io.Reader, stdout, stderr io.Writer, plan macfit.TurnkeyProfile, topo upGPUTopology, upFlags upFlagSet, custom ...*agent.InKernelPlanner) error {
	bridge, err := resolveTurnkeyInProcessBridge(ctx, plan, topo, *upFlags.mock, custom...)
	if err != nil {
		fmt.Fprintf(stderr, "fak up: %v\n", err)
		return &upExitError{Code: 1, Err: err, Printed: true}
	}
	defer func() { _ = bridge.Close() }()

	workspace := resolveUpAgentWarmWorkspace(*upFlags.codeWorkspace)
	if workspace == "" {
		if cwd, wdErr := os.Getwd(); wdErr == nil {
			workspace = cwd
		}
	}

	catalog, cleanupTools, err := armTurnkeyAgentTools(workspace, *upFlags.codeTools, *upFlags.sysTools)
	if err != nil {
		fmt.Fprintf(stderr, "fak up: arm agent tools: %v\n", err)
		return &upExitError{Code: 1, Err: err, Printed: true}
	}
	defer cleanupTools()

	maxTurns := *upFlags.maxTurns
	if maxTurns <= 0 {
		maxTurns = 12
	}
	var runOpts []agent.RunOption
	if len(catalog) > 0 {
		runOpts = append(runOpts, agent.WithToolCatalog(catalog))
	}
	if *upFlags.codeTools {
		runOpts = append(runOpts, agent.WithFinishProtocol(true))
	}

	task := strings.TrimSpace(*upFlags.task)
	if task == "" {
		if in == nil {
			err := errors.New("interactive --agent mode requires stdin or --task")
			fmt.Fprintf(stderr, "fak up: %v\n", err)
			return &upExitError{Code: 2, Err: err, Printed: true}
		}
		runChat(in, stdout, bridge, maxTurns, runOpts...)
		return nil
	}

	var streamSink agent.StreamSink
	if !*upFlags.asJSON {
		streamSink = func(frag string) error {
			_, _ = fmt.Fprint(stderr, frag)
			return nil
		}
	}
	metrics, calls, runErr := agent.RunGovernedArmStream(ctx, bridge, task, maxTurns, streamSink, runOpts...)
	metrics.FailoverExhausted = agent.PlannerFailoverExhausted(bridge)
	receipt := newHeadlessAgentReceipt(task, bridge.Model(), metrics, calls, workspace, runErr)
	data, marshalErr := json.MarshalIndent(receipt, "", "  ")
	if marshalErr != nil {
		return &upExitError{Code: 1, Err: marshalErr}
	}
	outPath := strings.TrimSpace(*upFlags.outPath)
	if outPath != "" {
		if dir := filepath.Dir(outPath); dir != "" && dir != "." {
			_ = os.MkdirAll(dir, 0o755)
		}
		if writeErr := os.WriteFile(outPath, append(data, '\n'), 0o644); writeErr != nil {
			return &upExitError{Code: 1, Err: writeErr}
		}
	}
	if *upFlags.asJSON {
		fmt.Fprintf(stdout, "%s\n", data)
	} else if runErr == nil {
		for _, c := range calls {
			fmt.Fprintf(stdout, "[tool] %s(%s) => %s\n", c.Tool, c.Args, c.Verdict)
		}
		fmt.Fprintln(stdout, strings.TrimSpace(metrics.FinalAnswer))
	}
	if runErr != nil {
		fmt.Fprintf(stderr, "fak up: %v\n", runErr)
		return &upExitError{Code: 1, Err: runErr, Printed: true}
	}
	return nil
}
