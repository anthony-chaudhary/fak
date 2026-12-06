package agent

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
)

func containsForbiddenGeminiSchemaKey(v any) (string, bool) {
	switch x := v.(type) {
	case map[string]any:
		for k, val := range x {
			if k == "$schema" || k == "additionalProperties" {
				return k, true
			}
			if bad, found := containsForbiddenGeminiSchemaKey(val); found {
				return bad, true
			}
		}
	case []any:
		for _, elem := range x {
			if bad, found := containsForbiddenGeminiSchemaKey(elem); found {
				return bad, true
			}
		}
	}
	return "", false
}

func TestGemini3WireHardeningRoundtrip(t *testing.T) {
	const wantSig = "sig_gemini3_opaque_token_v1_xyz987"
	var mu sync.Mutex
	var calls int
	var seenSigs []string
	var seenThinkingConfigs []map[string]any

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, err := io.ReadAll(r.Body)
		if err != nil {
			http.Error(w, err.Error(), http.StatusBadRequest)
			return
		}
		var raw map[string]any
		if err := json.Unmarshal(body, &raw); err != nil {
			http.Error(w, err.Error(), http.StatusBadRequest)
			return
		}

		if tools, ok := raw["tools"]; ok {
			if badKey, found := containsForbiddenGeminiSchemaKey(tools); found {
				w.WriteHeader(http.StatusBadRequest)
				_ = json.NewEncoder(w).Encode(map[string]any{
					"error": map[string]any{
						"code":    400,
						"status":  "INVALID_ARGUMENT",
						"message": "forbidden JSON schema keyword: " + badKey,
					},
				})
				return
			}
		}

		if gc, ok := raw["generationConfig"].(map[string]any); ok {
			if tc, ok := gc["thinkingConfig"].(map[string]any); ok {
				_, hasBudget := tc["thinkingBudget"]
				_, hasLevel := tc["thinkingLevel"]
				if hasBudget && hasLevel {
					w.WriteHeader(http.StatusBadRequest)
					_ = json.NewEncoder(w).Encode(map[string]any{
						"error": map[string]any{
							"code":    400,
							"status":  "INVALID_ARGUMENT",
							"message": "thinkingBudget and thinkingLevel are mutually exclusive",
						},
					})
					return
				}
				mu.Lock()
				seenThinkingConfigs = append(seenThinkingConfigs, tc)
				mu.Unlock()
			}
		}

		mu.Lock()
		turn := calls
		calls++
		mu.Unlock()

		w.Header().Set("Content-Type", "application/json")
		if turn == 0 {
			_ = json.NewEncoder(w).Encode(map[string]any{
				"candidates": []map[string]any{{
					"finishReason": "STOP",
					"content": map[string]any{
						"role": "model",
						"parts": []map[string]any{{
							"thoughtSignature": wantSig,
							"functionCall": map[string]any{
								"id":   "fc_read_1",
								"name": "mcp_complex_read",
								"args": map[string]any{"path": "README.md"},
							},
						}},
					},
				}},
				"usageMetadata": map[string]any{"promptTokenCount": 50, "candidatesTokenCount": 12, "totalTokenCount": 62},
			})
			return
		}

		contents, _ := raw["contents"].([]any)
		var foundSig string
		var sawFunctionResponse bool
		for _, c := range contents {
			cm, _ := c.(map[string]any)
			parts, _ := cm["parts"].([]any)
			for _, p := range parts {
				pm, _ := p.(map[string]any)
				if _, ok := pm["functionCall"]; ok {
					sig, _ := pm["thoughtSignature"].(string)
					if sig == "" {
						w.WriteHeader(http.StatusBadRequest)
						_ = json.NewEncoder(w).Encode(map[string]any{
							"error": map[string]any{
								"code":    400,
								"status":  "INVALID_ARGUMENT",
								"message": "missing thoughtSignature on replayed functionCall",
							},
						})
						return
					}
					foundSig = sig
				}
				if _, ok := pm["functionResponse"]; ok {
					sawFunctionResponse = true
				}
			}
		}
		if foundSig == "" || !sawFunctionResponse {
			w.WriteHeader(http.StatusBadRequest)
			_ = json.NewEncoder(w).Encode(map[string]any{
				"error": map[string]any{
					"code":    400,
					"status":  "INVALID_ARGUMENT",
					"message": "expected thoughtSignature and functionResponse on turn 2",
				},
			})
			return
		}
		mu.Lock()
		seenSigs = append(seenSigs, foundSig)
		mu.Unlock()

		_ = json.NewEncoder(w).Encode(map[string]any{
			"candidates": []map[string]any{{
				"finishReason": "STOP",
				"content": map[string]any{
					"role":  "model",
					"parts": []map[string]any{{"text": "gemini3-wire-roundtrip-ok"}},
				},
			}},
			"usageMetadata": map[string]any{"promptTokenCount": 90, "candidatesTokenCount": 10, "totalTokenCount": 100},
		})
	}))
	defer srv.Close()

	planner, err := NewProviderHTTPPlanner("gemini", srv.URL, "gemini-3.8-flash", "test-key")
	if err != nil {
		t.Fatalf("NewProviderHTTPPlanner: %v", err)
	}

	complexTools := []ToolDef{
		{
			Type: "function",
			Function: ToolDefFunction{
				Name:        "mcp_complex_read",
				Description: "Read with complex draft-07 schema",
				Parameters: json.RawMessage(`{
					"$schema": "http://json-schema.org/draft-07/schema#",
					"type": "object",
					"additionalProperties": false,
					"properties": {
						"path": {"type": "string"},
						"nested": {
							"type": "object",
							"additionalProperties": true,
							"properties": {
								"mode": {
									"anyOf": [
										{"type": "string"},
										{"$schema": "http://json-schema.org/draft-07/schema#", "additionalProperties": false}
									]
								}
							}
						},
						"items_list": {
							"type": "array",
							"items": {
								"type": "object",
								"additionalProperties": false,
								"properties": {"k": {"type": "string"}}
							}
						}
					},
					"required": ["path", "ghost_unlisted_field"]
				}`),
			},
		},
	}

	msgs := []Message{{Role: RoleUser, Content: "read README.md"}}
	c1, err := planner.Complete(context.Background(), msgs, complexTools, WithThinkingBudget(2048), WithReasoningEffort("high"))
	if err != nil {
		t.Fatalf("turn 1 Complete: %v", err)
	}
	if len(c1.Message.ToolCalls) != 1 || c1.Message.ToolCalls[0].ThoughtSignature != wantSig {
		t.Fatalf("turn 1 ToolCalls = %+v, want ThoughtSignature=%q", c1.Message.ToolCalls, wantSig)
	}

	msgs = append(msgs, c1.Message, Message{
		Role:       RoleTool,
		ToolCallID: c1.Message.ToolCalls[0].ID,
		Name:       c1.Message.ToolCalls[0].Function.Name,
		Content:    `{"content":"hello gemini 3.x"}`,
	})

	c2, err := planner.Complete(context.Background(), msgs, complexTools, WithReasoningEffort("high"))
	if err != nil {
		t.Fatalf("turn 2 Complete: %v", err)
	}
	if strings.TrimSpace(c2.Message.Content) != "gemini3-wire-roundtrip-ok" {
		t.Fatalf("turn 2 Content = %q, want gemini3-wire-roundtrip-ok", c2.Message.Content)
	}

	mu.Lock()
	defer mu.Unlock()
	if len(seenSigs) != 1 || seenSigs[0] != wantSig {
		t.Fatalf("relayed signatures = %v, want [%q]", seenSigs, wantSig)
	}
	if len(seenThinkingConfigs) != 2 {
		t.Fatalf("seenThinkingConfigs = %d, want 2", len(seenThinkingConfigs))
	}
	if _, ok := seenThinkingConfigs[0]["thinkingBudget"]; !ok {
		t.Fatalf("turn 1 thinkingConfig missing thinkingBudget: %+v", seenThinkingConfigs[0])
	}
	if _, ok := seenThinkingConfigs[0]["thinkingLevel"]; ok {
		t.Fatalf("turn 1 thinkingConfig emitted both thinkingBudget and thinkingLevel: %+v", seenThinkingConfigs[0])
	}
	if _, ok := seenThinkingConfigs[1]["thinkingLevel"]; !ok {
		t.Fatalf("turn 2 thinkingConfig missing thinkingLevel: %+v", seenThinkingConfigs[1])
	}
	if _, ok := seenThinkingConfigs[1]["thinkingBudget"]; ok {
		t.Fatalf("turn 2 thinkingConfig emitted both thinkingLevel and thinkingBudget: %+v", seenThinkingConfigs[1])
	}
}
