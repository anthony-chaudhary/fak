package agent

import (
	"encoding/json"
	"testing"
)

// fak-test:runtime fast est=5ms lane=default
func TestGeminiAdapterNonCallThoughtSignatureAndCachedContent(t *testing.T) {
	t.Parallel()
	adapter := geminiAdapter{}

	t.Run("parse_non_call_thought_signature", func(t *testing.T) {
		raw := `{
			"candidates": [{
				"content": {
					"role": "model",
					"parts": [
						{"thought": true, "text": "plan"},
						{"text": "final answer", "thoughtSignature": "sig_noncall_1"}
					]
				},
				"finishReason": "STOP"
			}],
			"usageMetadata": {"promptTokenCount": 5, "candidatesTokenCount": 3, "totalTokenCount": 8}
		}`
		comp, err := adapter.ParseResponse([]byte(raw))
		if err != nil {
			t.Fatalf("ParseResponse: %v", err)
		}
		if comp.Message.Content != "final answer" {
			t.Errorf("Content = %q, want %q", comp.Message.Content, "final answer")
		}
		if comp.Message.ReasoningContent != "plan" {
			t.Errorf("ReasoningContent = %q, want %q", comp.Message.ReasoningContent, "plan")
		}
		if comp.Message.ThinkingSignature != "sig_noncall_1" {
			t.Errorf("ThinkingSignature = %q, want %q", comp.Message.ThinkingSignature, "sig_noncall_1")
		}
	})

	t.Run("marshal_non_call_thought_signature_and_cached_content", func(t *testing.T) {
		req := adapterRequest{
			Messages: []Message{
				{Role: RoleUser, Content: "hello"},
				{
					Role:              RoleAssistant,
					Content:           "final answer",
					ReasoningContent:  "plan",
					ThinkingSignature: "sig_noncall_1",
				},
				{Role: RoleUser, Content: "follow up"},
			},
			ExtraBody: json.RawMessage(`{"cachedContent":"cachedContents/xyz789"}`),
		}
		body, err := adapter.MarshalRequest(req)
		if err != nil {
			t.Fatalf("MarshalRequest: %v", err)
		}
		var wire geminiRequest
		if err := json.Unmarshal(body, &wire); err != nil {
			t.Fatalf("unmarshal wire: %v", err)
		}
		if wire.CachedContent != "cachedContents/xyz789" {
			t.Errorf("wire.CachedContent = %q, want %q", wire.CachedContent, "cachedContents/xyz789")
		}
		if len(wire.Contents) != 3 {
			t.Fatalf("contents len = %d, want 3", len(wire.Contents))
		}
		modelParts := wire.Contents[1].Parts
		if len(modelParts) != 2 {
			t.Fatalf("model parts len = %d, want 2: %+v", len(modelParts), modelParts)
		}
		if !modelParts[0].Thought || modelParts[0].Text != "plan" {
			t.Errorf("modelParts[0] = %+v, want thought part", modelParts[0])
		}
		if modelParts[1].Thought || modelParts[1].Text != "final answer" || modelParts[1].ThoughtSignature != "sig_noncall_1" {
			t.Errorf("modelParts[1] = %+v, want text part with thoughtSignature", modelParts[1])
		}
	})
}
