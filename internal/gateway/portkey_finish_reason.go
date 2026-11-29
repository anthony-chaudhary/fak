package gateway

import "strings"

// OpenAIFinishReason is one of the five standard OpenAI completion finish reasons.
type OpenAIFinishReason string

const (
	FinishStop          OpenAIFinishReason = "stop"
	FinishLength        OpenAIFinishReason = "length"
	FinishToolCalls     OpenAIFinishReason = "tool_calls"
	FinishContentFilter OpenAIFinishReason = "content_filter"
	FinishFunctionCall  OpenAIFinishReason = "function_call"
)

var finishReasonByProvider = map[string]map[string]OpenAIFinishReason{
	"anthropic": {
		"end_turn":      FinishStop,
		"stop_sequence": FinishStop,
		"pause_turn":    FinishStop,
		"max_tokens":    FinishLength,
		"tool_use":      FinishToolCalls,
		"refusal":       FinishContentFilter,
	},
	"gemini": {
		"stop":           FinishStop,
		"max_tokens":     FinishLength,
		"safety":         FinishContentFilter,
		"recitation":     FinishContentFilter,
		"blocklist":      FinishContentFilter,
		"prohibited":     FinishContentFilter,
		"spii":           FinishContentFilter,
		"malformed_call": FinishToolCalls,
	},
	"bedrock": {
		"end_turn":         FinishStop,
		"stop_sequence":    FinishStop,
		"max_tokens":       FinishLength,
		"tool_use":         FinishToolCalls,
		"guardrail_inter":  FinishContentFilter,
		"content_filtered": FinishContentFilter,
	},
	"cohere": {
		"complete":      FinishStop,
		"stop_sequence": FinishStop,
		"max_tokens":    FinishLength,
		"tool_call":     FinishToolCalls,
		"error_toxic":   FinishContentFilter,
	},
	"mistral": {
		"stop":         FinishStop,
		"length":       FinishLength,
		"model_length": FinishLength,
		"tool_calls":   FinishToolCalls,
	},
}

// NormalizeFinishReason maps a provider-specific finish reason onto one of the
// five standard OpenAI finish reasons, defaulting to FinishStop when unknown.
func NormalizeFinishReason(provider, raw string) OpenAIFinishReason {
	p := strings.ToLower(strings.TrimSpace(provider))
	r := strings.ToLower(strings.TrimSpace(raw))
	if r == "" {
		return FinishStop
	}
	switch OpenAIFinishReason(r) {
	case FinishStop, FinishLength, FinishToolCalls, FinishContentFilter, FinishFunctionCall:
		return OpenAIFinishReason(r)
	}
	if table, ok := finishReasonByProvider[p]; ok {
		if mapped, hit := table[r]; hit {
			return mapped
		}
	}
	for _, table := range finishReasonByProvider {
		if mapped, hit := table[r]; hit {
			return mapped
		}
	}
	return FinishStop
}
