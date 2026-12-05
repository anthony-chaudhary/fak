package gateway

import (
	"bytes"
	"encoding/json"
	"fmt"
	"strings"

	"github.com/anthony-chaudhary/fak/internal/agent"
	"github.com/anthony-chaudhary/fak/internal/agentopt"
	capmatrix "github.com/anthony-chaudhary/fak/internal/capabilitymatrix"
)

type DynamicEffortDecision = agentopt.TurnEffortDecision

// Operational category aliases for gateway dynamic effort classification.
const (
	CategoryPlanAndDecompose = agentopt.CategoryPlanAndDecompose
	CategoryRoutineTool      = agentopt.CategoryRoutineTool
	CategoryDiagnostic       = agentopt.CategoryDiagnosticAndVerification
	CategoryDiagnosticVerify = agentopt.CategoryDiagnosticVerify
	CategoryErrorRecovery    = agentopt.CategoryErrorRecovery
	CategorySynthesisReport  = agentopt.CategorySynthesisReport
)

// Reasoning effort tier aliases.
const (
	EffortNone   = agentopt.EffortNone
	EffortLow    = agentopt.EffortLow
	EffortMedium = agentopt.EffortMedium
	EffortHigh   = agentopt.EffortHigh
)

func ModelSupportsThinking(model string) bool {
	return capmatrix.Lookup(model).Thinking
}

func isOSeries(base string) bool {
	if len(base) < 2 || (base[0] != 'o' && base[0] != 'O') {
		return false
	}
	if base[1] < '1' || base[1] > '9' {
		return false
	}
	i := 2
	for i < len(base) && base[i] >= '0' && base[i] <= '9' {
		i++
	}
	if i == len(base) || base[i] == '-' || base[i] == '.' || base[i] == '_' {
		return true
	}
	return false
}

func IsOpenAIReasoningModel(model string) bool {
	m := strings.ToLower(strings.TrimSpace(model))
	if idx := strings.LastIndex(m, "/"); idx >= 0 {
		m = m[idx+1:]
	}
	if isOSeries(m) {
		return true
	}
	if ModelSupportsThinking(m) && (strings.HasPrefix(m, "gpt-") || strings.HasPrefix(m, "astra")) {
		return true
	}
	return false
}

func RequestSupportsThinking(model string, hasExplicitThinking bool) bool {
	return hasExplicitThinking || ModelSupportsThinking(model)
}

func BuildTurnContext(messages []agent.Message, prompt string) agentopt.TurnContext {
	ctx := agentopt.TurnContext{
		Prompt: strings.TrimSpace(prompt),
	}
	if len(messages) == 0 {
		if ctx.Prompt != "" {
			ctx.IsPlanning = true
		}
		return ctx
	}

	lastMsg := messages[len(messages)-1]
	ctx.LastRole = lastMsg.Role
	ctx.LastContent = lastMsg.Content

	// Map tool calls by ID so we can resolve tool names for tool results
	toolNameByID := make(map[string]string)
	for _, m := range messages {
		for _, tc := range m.ToolCalls {
			if tc.ID != "" && tc.Function.Name != "" {
				toolNameByID[tc.ID] = tc.Function.Name
			}
		}
	}

	switch lastMsg.Role {
	case agent.RoleTool:
		// Model is reacting to tool execution results. Collect the trailing contiguous tool results.
		var currentToolMsgs []agentopt.TurnMessage
		for i := len(messages) - 1; i >= 0; i-- {
			if messages[i].Role == agent.RoleTool {
				currentToolMsgs = append([]agentopt.TurnMessage{{
					Role:        messages[i].Role,
					Content:     messages[i].Content,
					ToolResults: []string{messages[i].Content},
				}}, currentToolMsgs...)
				inspectToolResultForErrors(messages[i].Content, &ctx)
			} else {
				break
			}
		}
		ctx.Messages = currentToolMsgs

		toolName := lastMsg.Name
		if toolName == "" && lastMsg.ToolCallID != "" {
			toolName = toolNameByID[lastMsg.ToolCallID]
		}
		if toolName == "" {
			for i := len(messages) - 2; i >= 0; i-- {
				if len(messages[i].ToolCalls) > 0 {
					toolName = messages[i].ToolCalls[len(messages[i].ToolCalls)-1].Function.Name
					break
				}
			}
		}
		ctx.ToolName = toolName
		ctx.TargetToolName = toolName
		ctx.ToolOutput = lastMsg.Content

	case agent.RoleUser:
		ctx.Prompt = lastMsg.Content
		if len(messages) == 1 {
			ctx.IsPlanning = true
		}
		ctx.Messages = []agentopt.TurnMessage{
			{
				Role:    lastMsg.Role,
				Content: lastMsg.Content,
			},
		}

	case agent.RoleAssistant:
		if len(lastMsg.ToolCalls) > 0 {
			ctx.TargetToolName = lastMsg.ToolCalls[0].Function.Name
			for _, tc := range lastMsg.ToolCalls {
				ctx.ToolCalls = append(ctx.ToolCalls, agentopt.ToolCall{
					ID:   tc.ID,
					Name: tc.Function.Name,
				})
			}
		}
		ctx.Messages = []agentopt.TurnMessage{
			{
				Role:    lastMsg.Role,
				Content: lastMsg.Content,
			},
		}

	default:
		if ctx.Prompt == "" {
			ctx.Prompt = lastMsg.Content
		}
	}

	return ctx
}

func inspectToolResultForErrors(content string, ctx *agentopt.TurnContext) {
	lower := strings.ToLower(content)
	if strings.Contains(lower, "--- fail") || strings.Contains(lower, "test failed") ||
		strings.Contains(lower, "assertion failed") || strings.Contains(lower, "assertionerror") ||
		strings.Contains(lower, "fail:") {
		ctx.TestFailure = true
		ctx.HasError = true
		ctx.ErrorMessage = "test failure in tool output"
	}
	if strings.Contains(lower, "exit status") || strings.Contains(lower, "exit code") {
		ctx.HasError = true
		ctx.ExitCode = 1
	}
	if strings.Contains(lower, "syntax error") || strings.Contains(lower, "build failed") ||
		strings.Contains(lower, "compilation error") || strings.Contains(lower, "compile error") ||
		strings.Contains(lower, "undefined:") || strings.Contains(lower, "cannot use") {
		ctx.CompilerError = true
		ctx.HasError = true
		ctx.ErrorMessage = "compiler/build error in tool output"
	}
	if strings.Contains(lower, "panic:") || strings.Contains(lower, "runtime error:") {
		ctx.ExecutionPanic = true
		ctx.HasError = true
		ctx.ErrorMessage = "runtime panic in tool output"
	}
	if strings.Contains(lower, "policy block") || strings.Contains(lower, "policy refusal") ||
		strings.Contains(lower, "permission denied") {
		ctx.PolicyRefusal = true
		ctx.PolicyReason = "policy refusal in tool output"
	}
}

func ClassifyTurnEffort(turnCtx agentopt.TurnContext) agentopt.TurnEffortDecision {
	router := agentopt.NewIntraModelEffortRouter()
	return router.Classify(turnCtx)
}

func ModulateGeminiJSON(raw []byte, decision agentopt.TurnEffortDecision) ([]byte, error) {
	if len(raw) == 0 {
		return raw, nil
	}
	var root map[string]json.RawMessage
	if err := json.Unmarshal(raw, &root); err != nil {
		return nil, fmt.Errorf("modulate gemini json: %w", err)
	}

	budget := decision.AllocatedBudget
	thinkingJSON := fmt.Sprintf(`{"thinkingBudget":%d}`, budget)

	var genCfg map[string]json.RawMessage
	if rawCfg, ok := root["generationConfig"]; ok && len(rawCfg) > 0 {
		if err := json.Unmarshal(rawCfg, &genCfg); err != nil {
			genCfg = make(map[string]json.RawMessage)
		}
	} else {
		genCfg = make(map[string]json.RawMessage)
	}

	genCfg["thinkingConfig"] = json.RawMessage(thinkingJSON)
	marshaledGenCfg, err := json.Marshal(genCfg)
	if err != nil {
		return nil, err
	}
	root["generationConfig"] = marshaledGenCfg

	return json.Marshal(root)
}

// ModulateGeminiRequest updates a decoded GeminiGenerateContentRequest with the allocated thinking budget.
func ModulateGeminiRequest(req *agent.GeminiGenerateContentRequest, decision agentopt.TurnEffortDecision) {
	// Preserved for typed representation conformance.
}

func ModulateOpenAIJSON(raw []byte, decision agentopt.TurnEffortDecision) ([]byte, error) {
	if len(raw) == 0 {
		return raw, nil
	}
	var root map[string]json.RawMessage
	if err := json.Unmarshal(raw, &root); err != nil {
		return nil, fmt.Errorf("modulate openai json: %w", err)
	}

	var model string
	if rawModel, ok := root["model"]; ok {
		_ = json.Unmarshal(rawModel, &model)
	}

	if !IsOpenAIReasoningModel(model) {
		delete(root, "reasoning_effort")
		return json.Marshal(root)
	}

	effort := string(decision.Effort)
	if decision.Effort == agentopt.EffortNone || effort == "none" || effort == "" {
		effort = "low"
	}

	root["reasoning_effort"] = json.RawMessage(fmt.Sprintf("%q", effort))
	return json.Marshal(root)
}

func ModulateAnthropicJSON(raw []byte, decision agentopt.TurnEffortDecision) ([]byte, error) {
	modulated, _, err := modulateAnthropicJSON(raw, decision)
	return modulated, err
}

func modulateAnthropicJSON(raw []byte, decision agentopt.TurnEffortDecision) ([]byte, *agentopt.TurnEffortDecision, error) {
	if len(raw) == 0 {
		return raw, nil, nil
	}
	var root map[string]json.RawMessage
	if err := json.Unmarshal(raw, &root); err != nil {
		return raw, nil, fmt.Errorf("modulate anthropic json: %w", err)
	}
	if root == nil {
		return raw, nil, fmt.Errorf("modulate anthropic json: expected an object")
	}
	if rawThinking, ok := root["thinking"]; ok {
		var thinking struct {
			Type string `json:"type"`
		}
		if err := json.Unmarshal(rawThinking, &thinking); err != nil || strings.TrimSpace(thinking.Type) == "" {
			return raw, nil, fmt.Errorf("modulate anthropic json: thinking requires a nonempty string type")
		}
		if thinking.Type != "enabled" && thinking.Type != "disabled" {
			return raw, nil, nil
		}
	}

	budget := decision.AllocatedBudget
	if budget < 0 {
		return raw, nil, fmt.Errorf("modulate anthropic json: thinking budget must be nonnegative")
	}
	if budget == 0 {
		root["thinking"] = json.RawMessage(`{"type":"disabled"}`)
	} else {
		budget = max(1024, budget)
		var maxTokens int
		if err := json.Unmarshal(root["max_tokens"], &maxTokens); err != nil || maxTokens <= 0 {
			return raw, nil, fmt.Errorf("modulate anthropic json: conventional manual thinking requires positive integer max_tokens")
		}
		if budget >= maxTokens {
			return raw, nil, fmt.Errorf("modulate anthropic json: conventional manual thinking requires max_tokens greater than normalized budget %d; interleaved beta-header context is unavailable", budget)
		}
		root["thinking"] = json.RawMessage(fmt.Sprintf(`{"type":"enabled","budget_tokens":%d}`, budget))
	}
	modulated, err := json.Marshal(root)
	if err != nil {
		return raw, nil, fmt.Errorf("modulate anthropic json: %w", err)
	}
	decision.AllocatedBudget = budget
	decision.ThinkingBudget = budget
	return modulated, &decision, nil
}

// ModulateChatRequest sets ReasoningEffort and ThinkingConfig on ChatRequest.
func ModulateChatRequest(req *ChatRequest, decision agentopt.TurnEffortDecision) {
	if req == nil {
		return
	}
	if req.Model != "" && !IsOpenAIReasoningModel(req.Model) && !ModelSupportsThinking(req.Model) {
		req.ReasoningEffort = ""
	} else if IsOpenAIReasoningModel(req.Model) && (decision.Effort == agentopt.EffortNone || decision.Effort == "") {
		req.ReasoningEffort = "low"
	} else {
		req.ReasoningEffort = string(decision.Effort)
	}
	req.ThinkingConfig, _ = json.Marshal(map[string]int{
		"thinkingBudget": decision.AllocatedBudget,
	})
}

func ExtractPromptPrefixBytes(messages []agent.Message, system string, tools []agent.ToolDef) ([]byte, error) {
	type canonicalContext struct {
		System   string          `json:"system,omitempty"`
		Messages []agent.Message `json:"messages"`
		Tools    []agent.ToolDef `json:"tools,omitempty"`
	}
	return json.Marshal(canonicalContext{
		System:   system,
		Messages: messages,
		Tools:    tools,
	})
}

func PromptPrefixStreamBytes(messages []agent.Message, system string, tools []agent.ToolDef) ([]byte, error) {
	var buf bytes.Buffer
	if system != "" {
		sRaw, err := json.Marshal(system)
		if err != nil {
			return nil, err
		}
		buf.WriteString("system:")
		buf.Write(sRaw)
		buf.WriteByte('\n')
	}
	if len(tools) > 0 {
		tRaw, err := json.Marshal(tools)
		if err != nil {
			return nil, err
		}
		buf.WriteString("tools:")
		buf.Write(tRaw)
		buf.WriteByte('\n')
	}
	for i, m := range messages {
		mRaw, err := json.Marshal(m)
		if err != nil {
			return nil, err
		}
		buf.WriteString(fmt.Sprintf("msg-%d:", i))
		buf.Write(mRaw)
		buf.WriteByte('\n')
	}
	return buf.Bytes(), nil
}

func ExtractPromptPrefixFromJSON(raw []byte) ([]byte, error) {
	if len(raw) == 0 {
		return nil, nil
	}
	var root map[string]json.RawMessage
	if err := json.Unmarshal(raw, &root); err != nil {
		return nil, err
	}

	type canonicalPrompt struct {
		Contents          json.RawMessage `json:"contents,omitempty"`
		Messages          json.RawMessage `json:"messages,omitempty"`
		SystemInstruction json.RawMessage `json:"systemInstruction,omitempty"`
		System            json.RawMessage `json:"system,omitempty"`
		Tools             json.RawMessage `json:"tools,omitempty"`
	}

	p := canonicalPrompt{
		Contents:          root["contents"],
		Messages:          root["messages"],
		SystemInstruction: root["systemInstruction"],
		System:            root["system"],
		Tools:             root["tools"],
	}
	return json.Marshal(p)
}

func ValidatePrefixCachePreservation(previousPrefix, currentPrefix []byte) bool {
	if len(previousPrefix) == 0 {
		return true
	}
	return bytes.HasPrefix(currentPrefix, previousPrefix)
}

func ValidateMessagesPreserved(previous, current []agent.Message) bool {
	if len(previous) > len(current) {
		return false
	}
	for i := range previous {
		prevRaw, _ := json.Marshal(previous[i])
		currRaw, _ := json.Marshal(current[i])
		if !bytes.Equal(prevRaw, currRaw) {
			return false
		}
	}
	return true
}

// ApplyDynamicEffort applies dynamic turn-level thinking budget modulation to req.
func ApplyDynamicEffort(req *ChatRequest) *agentopt.TurnEffortDecision {
	if req == nil {
		return nil
	}
	if !RequestSupportsThinking(req.Model, req.ReasoningEffort != "" || len(req.ThinkingConfig) > 0) {
		return nil
	}

	turnCtx := BuildTurnContext(req.Messages, "")
	router := agentopt.NewIntraModelEffortRouter()
	decision := router.Classify(turnCtx)
	ModulateChatRequest(req, decision)
	return &decision
}

// ApplyDynamicEffortToGeminiJSON classifies and modulates a raw Gemini JSON payload.
func ApplyDynamicEffortToGeminiJSON(raw []byte, model string) ([]byte, *agentopt.TurnEffortDecision, error) {
	req, err := agent.DecodeGeminiGenerateContentRequest(raw, model)
	if err != nil {
		return raw, nil, err
	}
	turnCtx := BuildTurnContext(req.Messages, req.System)
	decision := ClassifyTurnEffort(turnCtx)
	modulated, err := ModulateGeminiJSON(raw, decision)
	if err != nil {
		return raw, nil, err
	}
	return modulated, &decision, nil
}

// ApplyDynamicEffortToOpenAIJSON classifies and modulates a raw OpenAI JSON payload.
func ApplyDynamicEffortToOpenAIJSON(raw []byte, model string) ([]byte, *agentopt.TurnEffortDecision, error) {
	var chatReq ChatRequest
	if err := json.Unmarshal(raw, &chatReq); err != nil {
		return raw, nil, err
	}
	if chatReq.Model == "" {
		chatReq.Model = model
	}
	if chatReq.Model != "" {
		var root map[string]json.RawMessage
		if err := json.Unmarshal(raw, &root); err == nil {
			if _, ok := root["model"]; !ok {
				if mBytes, err := json.Marshal(chatReq.Model); err == nil {
					root["model"] = mBytes
					if newRaw, err := json.Marshal(root); err == nil {
						raw = newRaw
					}
				}
			}
		}
	}
	turnCtx := BuildTurnContext(chatReq.Messages, "")
	decision := ClassifyTurnEffort(turnCtx)
	modulated, err := ModulateOpenAIJSON(raw, decision)
	if err != nil {
		return raw, nil, err
	}
	return modulated, &decision, nil
}

func ApplyDynamicEffortToAnthropicJSON(raw []byte, model string) ([]byte, *agentopt.TurnEffortDecision, error) {
	req, err := agent.DecodeAnthropicMessagesRequest(raw)
	if err != nil {
		return raw, nil, err
	}
	turnCtx := BuildTurnContext(req.Messages, req.System)
	decision := ClassifyTurnEffort(turnCtx)
	return modulateAnthropicJSON(raw, decision)
}
