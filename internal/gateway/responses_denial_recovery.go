package gateway

import (
	"context"
	"sort"
	"strings"

	"github.com/anthony-chaudhary/fak/internal/abi"
	"github.com/anthony-chaudhary/fak/internal/agent"
)

const deniedGuardIncompleteReason = "fak_guard_denied"

func (s *Server) denialRecoveryEnabled() bool {
	return !s.denialRecoveryOff
}

func turnIsDenialOnly(kept []agent.ToolCall, dropped int, content string, bodyRefused bool, servedText string) bool {
	if len(kept) > 0 || dropped == 0 || servedText != "" {
		return false
	}
	if bodyRefused {
		return true
	}
	return strings.TrimSpace(content) == ""
}

func deniedRecoveryMessages(base []agent.Message, proposed agent.Message, adjs []ToolAdjudication) []agent.Message {
	refused := refusedByCallID(adjs)
	if len(refused) == 0 {
		return nil
	}
	calls := make([]agent.ToolCall, 0, len(proposed.ToolCalls))
	results := make([]agent.Message, 0, len(proposed.ToolCalls))
	for _, tc := range proposed.ToolCalls {
		adj, ok := refused[tc.ID]
		if !ok {
			continue
		}
		AttachOperatorRemedyMetadata(&adj)
		calls = append(calls, tc)
		results = append(results, agent.Message{
			Role:       agent.RoleTool,
			ToolCallID: tc.ID,
			Name:       tc.Function.Name,
			Content:    deniedToolResult(adj),
		})
	}
	if len(calls) == 0 {
		return nil
	}
	out := make([]agent.Message, 0, len(base)+1+len(results))
	out = append(out, base...)
	out = append(out, agent.Message{
		Role:      agent.RoleAssistant,
		Content:   proposed.Content,
		ToolCalls: calls,
	})
	return append(out, results...)
}

func refusedByCallID(adjs []ToolAdjudication) map[string]ToolAdjudication {
	refused := make(map[string]ToolAdjudication, len(adjs))
	for _, a := range adjs {
		if a.Admitted || strings.TrimSpace(a.ToolCallID) == "" {
			continue
		}
		refused[a.ToolCallID] = a
	}
	return refused
}

func recoveryTokenForAdjudication(a ToolAdjudication) string {
	if a.Verdict.Detail != nil {
		rule := a.Verdict.Detail["deny_rule"]
		if rule == "" {
			if r, ok := abi.DenyRuleID(a.Verdict.Detail["remedy"]); ok {
				rule = r
			} else if c, ok := abi.DenyRuleID(a.Verdict.Detail["claim"]); ok {
				rule = c
			}
		} else {
			if r, ok := abi.DenyRuleID(rule); ok {
				rule = r
			}
		}
		switch rule {
		case "reset_hard":
			return "RESET_HARD"
		case "skip_hooks":
			return "SKIP_HOOKS"
		case "commit_by_explicit_path":
			return "COMMIT_BY_EXPLICIT_PATH"
		case "clean_force":
			return "CLEAN_FORCE"
		case "off_trunk":
			return "OFF_TRUNK"
		case "never_amend_shared":
			return "NEVER_AMEND_SHARED"
		}
	}
	if rk := reasonOrKind(a.Verdict); strings.TrimSpace(rk) != "" {
		return strings.ToUpper(strings.TrimSpace(rk))
	}
	return ""
}

func turnIsRetryable(adjs []ToolAdjudication) bool {
	sawRefusal := false
	for _, a := range adjs {
		if a.Admitted {
			continue
		}
		sawRefusal = true
		if !toolRejectionIsRetryableFeedback(a.Verdict) {
			return false
		}
	}
	return sawRefusal
}

func deniedToolResult(a ToolAdjudication) string {
	var b strings.Builder
	b.WriteString("[fak] FAK_DENIED — the kernel refused this tool call; it did not run, nothing executed, and no state changed.")
	b.WriteString(" call_id=" + a.ToolCallID)
	if tool := strings.TrimSpace(a.Tool); tool != "" {
		b.WriteString(" tool=" + tool)
	}
	b.WriteString(" verdict=" + strings.TrimSpace(a.Verdict.Kind))
	b.WriteString(" reason=" + reasonOrKind(a.Verdict))
	if disp := strings.TrimSpace(a.Verdict.Disposition); disp != "" {
		b.WriteString(" disposition=" + disp)
	}
	if tok := recoveryTokenForAdjudication(a); tok != "" {
		b.WriteString(" recovery=\"fak recover " + tok + "\"")
	}
	notes, _ := renderRefusalNotes(a)
	if notes == "" {
		notes = errorAffordance(reasonOrKind(a.Verdict))
	}
	if notes != "" {
		b.WriteString(" " + notes)
	}
	b.WriteString(" The requested task remains OPEN — this refusal ended one call, not the task." +
		" Continue in this same turn: pick an allowed tool or allowed arguments and keep working." +
		" Report completion only once the work itself is done.")
	return stripExecutableSecurityCommands(b.String())
}

func (s *Server) recoverDeniedResponsesTurn(ctx context.Context, turn servedSessionTurn, base []agent.Message, proposed agent.Message, adjs []ToolAdjudication, tools []agent.ToolDef, opts ...agent.SampleOpt) (*agent.Completion, bool) {
	if !s.denialRecoveryEnabled() {
		return nil, false
	}
	msgs := deniedRecoveryMessages(base, proposed, adjs)
	if len(msgs) == 0 {
		return nil, false
	}
	comp, err := s.completeServed(ctx, turn, msgs, tools, opts...)
	if err != nil || comp == nil {
		if err != nil {
			s.logf("gateway: denial recovery sample failed, falling back to the blocked state: %v", err)
		}
		return nil, false
	}
	return comp, true
}

func turnAdjudications(first, second []ToolAdjudication) []ToolAdjudication {
	if len(first) == 0 {
		return second
	}
	out := make([]ToolAdjudication, 0, len(first)+len(second))
	out = append(out, first...)
	return append(out, second...)
}

func foldRecoveryUsage(first, second agent.Usage) agent.Usage {
	return agent.Usage{
		PromptTokens:             first.PromptTokens + second.PromptTokens,
		CompletionTokens:         first.CompletionTokens + second.CompletionTokens,
		TotalTokens:              first.TotalTokens + second.TotalTokens,
		CacheReadInputTokens:     first.CacheReadInputTokens + second.CacheReadInputTokens,
		CacheCreationInputTokens: first.CacheCreationInputTokens + second.CacheCreationInputTokens,
	}
}

func blockedByGuardNote(adjs []ToolAdjudication) string {
	unresolved := make([]string, 0, len(adjs))
	seen := make(map[string]struct{}, len(adjs))
	var recoveryTokens []string
	seenTok := make(map[string]struct{}, len(adjs))
	for _, a := range adjs {
		if a.Admitted {
			continue
		}
		if tok := recoveryTokenForAdjudication(a); tok != "" {
			if _, dup := seenTok[tok]; !dup {
				seenTok[tok] = struct{}{}
				recoveryTokens = append(recoveryTokens, tok)
			}
		}
		id := strings.TrimSpace(a.ToolCallID)
		if id == "" {
			continue
		}
		if _, dup := seen[id]; dup {
			continue
		}
		seen[id] = struct{}{}
		entry := id + "(" + strings.TrimSpace(a.Tool) + "/" + reasonOrKind(a.Verdict)
		if disp := strings.TrimSpace(a.Verdict.Disposition); disp != "" {
			entry += "/" + disp
		}
		unresolved = append(unresolved, entry+")")
	}
	sort.Strings(unresolved)
	var note string
	if turnIsRetryable(adjs) {
		note = "[fak] BLOCKED_BY_GUARD needs_operator=false (autonomous_retryable) — this turn was interrupted by the capability floor," +
			" not finished. The requested work is still OPEN: every proposed tool call was refused, but all refusals are RETRYABLE." +
			" The agent may adapt autonomously: choose an allowed tool, adjust arguments, or run `fak recover <TOKEN>`." +
			" Do not halt or wait for operator intervention."
	} else {
		note = "[fak] BLOCKED_BY_GUARD needs_operator=true — this turn was interrupted by the capability floor," +
			" not finished. The requested work is still OPEN: every tool call was refused and the recovery" +
			" attempt produced no allowed alternative. Treat this as a blocked turn, never as a completed task."
	}
	if len(recoveryTokens) > 0 {
		note += " suggested_recovery=\"fak recover " + recoveryTokens[0] + "\""
	}
	if len(unresolved) > 0 {
		note += " unresolved_calls=" + strings.Join(unresolved, ",")
	}
	return note
}
