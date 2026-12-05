package gateway

import (
	"context"
	"errors"
	"fmt"
	"strings"

	"github.com/anthony-chaudhary/fak/internal/agent"
)

const editorInstructionPrefix = "You are the editor. Apply the following plan exactly, emitting only the final edits.\n\n"

type ArchitectEditorPipeline struct {
	architect agent.Planner
	editor    agent.Planner
	// hasEditor distinguishes a configured editor from the "one model does both" fallback.
	hasEditor bool
}

func NewArchitectEditorPipeline(architect, editor agent.Planner) (*ArchitectEditorPipeline, error) {
	if architect == nil {
		return nil, errors.New("gateway: architect/editor pipeline requires an architect planner")
	}
	p := &ArchitectEditorPipeline{architect: architect, editor: architect}
	if editor != nil && editor != architect {
		p.editor = editor
		p.hasEditor = true
	}
	return p, nil
}

// Model is the ARCHITECT's id — the primary/high-reasoning side.
func (p *ArchitectEditorPipeline) Model() string { return p.architect.Model() }

// Architect exposes the planning side (tests, wiring).
func (p *ArchitectEditorPipeline) Architect() agent.Planner { return p.architect }

func (p *ArchitectEditorPipeline) Editor() agent.Planner { return p.editor }

// HasEditor reports whether a distinct editor planner was configured.
func (p *ArchitectEditorPipeline) HasEditor() bool { return p.hasEditor }

func (p *ArchitectEditorPipeline) WalkPlanners(fn func(agent.Planner)) {
	if p == nil {
		return
	}
	if p.architect != nil {
		fn(p.architect)
	}
	if p.hasEditor && p.editor != nil {
		fn(p.editor)
	}
}

func planText(comp *agent.Completion) string {
	if comp == nil {
		return ""
	}
	if strings.TrimSpace(comp.Message.Content) != "" {
		return comp.Message.Content
	}
	for _, tc := range comp.Message.ToolCalls {
		if strings.TrimSpace(tc.Function.Arguments) != "" {
			return tc.Function.Arguments
		}
	}
	if comp.Message.FunctionCall != nil && strings.TrimSpace(comp.Message.FunctionCall.Arguments) != "" {
		return comp.Message.FunctionCall.Arguments
	}
	return ""
}

func formatEditorInstruction(plan string) string {
	plan = strings.TrimSpace(plan)
	if plan == "" {
		return editorInstructionPrefix + "(no plan was produced by the architect)"
	}
	return editorInstructionPrefix + plan
}

func (p *ArchitectEditorPipeline) Complete(ctx context.Context, messages []agent.Message, tools []agent.ToolDef, opts ...agent.SampleOpt) (*agent.Completion, error) {
	arch, err := p.architect.Complete(ctx, messages, tools, opts...)
	if err != nil {
		return nil, fmt.Errorf("gateway: architect/editor: architect: %w", err)
	}
	editorMessages := []agent.Message{{
		Role:    agent.RoleUser,
		Content: formatEditorInstruction(planText(arch)),
	}}
	ed, err := p.editor.Complete(ctx, editorMessages, tools, opts...)
	if err != nil {
		return nil, fmt.Errorf("gateway: architect/editor: editor: %w", err)
	}
	return ed, nil
}
