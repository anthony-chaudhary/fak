package gateway

import "testing"

func TestPortkeyFinishReasonMap(t *testing.T) {
	cases := []struct {
		provider string
		raw      string
		want     OpenAIFinishReason
	}{
		{"anthropic", "end_turn", FinishStop},
		{"anthropic", "max_tokens", FinishLength},
		{"anthropic", "tool_use", FinishToolCalls},
		{"anthropic", "refusal", FinishContentFilter},
		{"gemini", "SAFETY", FinishContentFilter},
		{"gemini", "MAX_TOKENS", FinishLength},
		{"bedrock", "content_filtered", FinishContentFilter},
		{"cohere", "COMPLETE", FinishStop},
		{"mistral", "model_length", FinishLength},
		{"openai", "function_call", FinishFunctionCall},
		{"unknown", "mystery_reason", FinishStop},
	}

	for _, tc := range cases {
		if got := NormalizeFinishReason(tc.provider, tc.raw); got != tc.want {
			t.Errorf("NormalizeFinishReason(%q, %q) = %q, want %q", tc.provider, tc.raw, got, tc.want)
		}
	}
}
