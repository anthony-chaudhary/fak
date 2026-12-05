package gateway

import (
	"encoding/json"
	"strings"

	"github.com/anthony-chaudhary/fak/internal/agent"
	"github.com/anthony-chaudhary/fak/internal/promptmmu"
)

func (s *Server) maybeCompactInboundTools(req *agent.AnthropicMessagesRequest) (pruned []string) {
	s.registerToolSchemaPages(req)
	return s.compactInboundToolsWithDecision(req).Removed
}

func (s *Server) registerToolSchemaPages(req *agent.AnthropicMessagesRequest) {
	if s == nil || s.toolPages == nil || req == nil {
		return
	}
	for _, t := range req.Tools {
		if schema := canonicalToolSchemaBytes(t); len(schema) > 0 {
			s.toolPages.Register(t.Function.Name, schema)
		}
	}
}

func canonicalToolSchemaBytes(t agent.ToolDef) []byte {
	if t.Function.Name == "" && len(t.Function.Parameters) == 0 {
		return nil
	}
	var b []byte
	b = append(b, t.Function.Name...)
	b = append(b, 0)
	b = append(b, t.Function.Description...)
	b = append(b, 0)
	b = append(b, t.Function.Parameters...)
	return b
}

func (s *Server) compactInboundToolsWithDecision(req *agent.AnthropicMessagesRequest) promptmmu.ToolSchemaDecision {
	if req == nil || len(req.Raw) == 0 || !s.anthropicPassthroughFor(req.Model) || s.toolFloorDenies == nil {
		return promptmmu.ToolSchemaDecision{Strategy: promptmmu.ToolSchemaUnchanged, SkipReason: inboundPruneDisabled}
	}
	if len(req.Tools) == 0 {
		return promptmmu.ToolSchemaDecision{Strategy: promptmmu.ToolSchemaUnchanged, SkipReason: promptmmu.SkipNoTools}
	}
	drop := make(map[string]bool, len(req.Tools))
	for _, t := range req.Tools {
		if name := t.Function.Name; name != "" && s.toolFloorDenies(name) {
			drop[name] = true
		}
	}
	if pinned := toolChoicePinnedName(req.Raw); pinned != "" {
		delete(drop, pinned)
	}
	if len(drop) == 0 {
		return promptmmu.ToolSchemaDecision{Strategy: promptmmu.ToolSchemaUnchanged, SkipReason: promptmmu.SkipEmptyPlan}
	}
	res := promptmmu.CompactInboundTools(req.Raw, promptmmu.ToolPlan{Drop: drop}, func(b []byte) error {
		_, err := agent.DecodeAnthropicMessagesRequest(b)
		return err
	})
	decision := promptmmu.ExplainToolSchemaStrategy(res)
	if !res.Changed {
		s.logInboundToolSchemaDecision(decision)
		return decision
	}
	req.Raw = res.Body
	s.metrics.observeInboundToolPrune(len(res.Pruned))
	s.logInboundToolSchemaDecision(decision)
	return decision
}

func toolChoicePinnedName(raw []byte) string {
	var body struct {
		ToolChoice struct {
			Type string `json:"type"`
			Name string `json:"name"`
		} `json:"tool_choice"`
	}
	if json.Unmarshal(raw, &body) != nil {
		return ""
	}
	if body.ToolChoice.Type != "tool" {
		return ""
	}
	return body.ToolChoice.Name
}

func (s *Server) logInboundToolSchemaDecision(decision promptmmu.ToolSchemaDecision) {
	if s == nil || s.logf == nil || decision.Strategy == promptmmu.ToolSchemaUnchanged {
		return
	}
	s.logf("gateway: inbound tool-schema strategy=%s removed=%d skip=%s cache_tradeoff=%q token_tradeoff=%q",
		decision.Strategy, len(decision.Removed), decision.SkipReason, decision.CacheTradeoff, decision.TokenTradeoff)
}

type inboundSystemPrune struct {
	// Pruned names the removed blocks as "<block>:<name>", in system[] order. These are
	// fak-internal block identifiers, never prompt bytes, so they are safe to emit.
	Pruned     []string
	SkipReason string
	Structural bool
}

func (s *Server) maybeCompactInboundSystem(req *agent.AnthropicMessagesRequest) inboundSystemPrune {
	if req == nil || len(req.Raw) == 0 || !s.anthropicPassthroughFor(req.Model) || s.systemBlockDrop == nil {
		return inboundSystemPrune{SkipReason: inboundPruneDisabled}
	}
	plans, reason := inboundSystemBlockPlans(req.Raw, s.systemBlockDrop)
	if len(plans) == 0 {
		return inboundSystemPrune{SkipReason: reason, Structural: promptmmu.SkipReasonIsStructural(reason)}
	}
	var out inboundSystemPrune
	for _, plan := range plans {
		res := promptmmu.CompactInboundSystem(req.Raw, plan, func(b []byte) error {
			_, err := agent.DecodeAnthropicMessagesRequest(b)
			return err
		})
		if res.Changed {
			req.Raw = res.Body
			for _, name := range res.Pruned {
				out.Pruned = append(out.Pruned, plan.Block+":"+name)
			}
			continue
		}
		if promptmmu.SkipReasonIsStructural(res.SkipReason) {
			out.SkipReason, out.Structural = res.SkipReason, true
			continue
		}
		if out.SkipReason == "" {
			out.SkipReason = res.SkipReason
		}
	}
	if len(out.Pruned) > 0 && !out.Structural {
		out.SkipReason = ""
	}
	return out
}

const inboundPruneDisabled = "gateway-disabled"

func (s *Server) logInboundSystemPrune(rec inboundSystemPrune) {
	if s == nil || s.logf == nil {
		return
	}
	if len(rec.Pruned) == 0 && !rec.Structural {
		return
	}
	s.logf("gateway: inbound system-block prune pruned=%d blocks=%v skip=%s structural=%t",
		len(rec.Pruned), rec.Pruned, rec.SkipReason, rec.Structural)
}

func auditPromptSerialization(raw []byte) promptmmu.SerializationAudit {
	return promptmmu.AuditJSONRemarshal(raw)
}

func inboundSystemBlockPlans(raw []byte, drop func(block, name string) bool) ([]promptmmu.BlockPlan, string) {
	if drop == nil {
		return nil, inboundPruneDisabled
	}
	var obj map[string]json.RawMessage
	if err := json.Unmarshal(raw, &obj); err != nil {
		return nil, promptmmu.SkipNotJSONObject
	}
	systemRaw := obj["system"]
	if len(systemRaw) == 0 || systemRaw[0] != '[' {
		return nil, promptmmu.SkipNoSystem
	}
	var elems []struct {
		Block string `json:"block"`
		Name  string `json:"name"`
	}
	if err := json.Unmarshal(systemRaw, &elems); err != nil {
		return nil, promptmmu.SkipUndecodableSystem
	}
	byBlock := map[string]map[string]bool{}
	var order []string
	for _, elem := range elems {
		block := strings.TrimSpace(elem.Block)
		name := strings.TrimSpace(elem.Name)
		if block == "" || name == "" || !drop(block, name) {
			continue
		}
		if byBlock[block] == nil {
			byBlock[block] = map[string]bool{}
			order = append(order, block)
		}
		byBlock[block][name] = true
	}
	if len(order) == 0 {
		return nil, promptmmu.SkipEmptyPlan
	}
	plans := make([]promptmmu.BlockPlan, 0, len(order))
	for _, block := range order {
		plans = append(plans, promptmmu.BlockPlan{Block: block, Drop: byBlock[block]})
	}
	return plans, ""
}
