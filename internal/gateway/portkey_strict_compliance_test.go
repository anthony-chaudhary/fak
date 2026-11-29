package gateway

import "testing"

func TestPortkeyStrictOpenAICompliance(t *testing.T) {
	raw := map[string]any{
		"id":            "chatcmpl-1",
		"object":        "chat.completion",
		"model":         "gpt-4o",
		"provider_meta": map[string]any{"region": "us-east"},
		"choices": []any{
			map[string]any{
				"index":         0,
				"finish_reason": "stop",
				"provider_tag":  "extra",
			},
		},
	}

	nonStrict := SanitizeOpenAIResponse(raw, false)
	if _, ok := nonStrict["provider_meta"]; !ok {
		t.Fatal("non-strict mode must preserve provider_meta")
	}

	strict := SanitizeOpenAIResponse(raw, true)
	if _, ok := strict["provider_meta"]; ok {
		t.Fatal("strict mode must strip provider_meta")
	}
	if strict["id"] != "chatcmpl-1" || strict["model"] != "gpt-4o" {
		t.Fatalf("strict mode dropped standard fields: %+v", strict)
	}
	choices := strict["choices"].([]any)
	c0 := choices[0].(map[string]any)
	if _, ok := c0["provider_tag"]; ok {
		t.Fatal("strict mode must strip choice-level provider_tag")
	}
	if c0["finish_reason"] != "stop" {
		t.Fatalf("strict mode dropped finish_reason: %+v", c0)
	}
}
