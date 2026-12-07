package main

import (
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
)

type wireCapture struct {
	mu           sync.Mutex
	turn         int
	rawBodies    [][]byte
	toolNames    [][]string
	toolRawBytes []int
	toolRawItems [][]json.RawMessage
}

func (c *wireCapture) record(body []byte, names []string, toolsRaw []byte, items []json.RawMessage) int {
	c.mu.Lock()
	defer c.mu.Unlock()
	idx := c.turn
	c.turn++
	c.rawBodies = append(c.rawBodies, append([]byte(nil), body...))
	c.toolNames = append(c.toolNames, names)
	c.toolRawBytes = append(c.toolRawBytes, len(toolsRaw))
	c.toolRawItems = append(c.toolRawItems, items)
	return idx
}

func extractWireTools(t *testing.T, provider string, body []byte) ([]string, []byte, []json.RawMessage) {
	t.Helper()
	switch provider {
	case "openai":
		var req struct {
			Tools json.RawMessage `json:"tools"`
		}
		if err := json.Unmarshal(body, &req); err != nil {
			t.Fatalf("unmarshal openai request: %v", err)
		}
		var items []json.RawMessage
		if len(req.Tools) > 0 {
			if err := json.Unmarshal(req.Tools, &items); err != nil {
				t.Fatalf("unmarshal openai tools: %v", err)
			}
		}
		names := make([]string, 0, len(items))
		for _, raw := range items {
			var td struct {
				Function struct {
					Name string `json:"name"`
				} `json:"function"`
			}
			if err := json.Unmarshal(raw, &td); err != nil {
				t.Fatalf("unmarshal openai tool item: %v", err)
			}
			names = append(names, td.Function.Name)
		}
		return names, req.Tools, items
	case "anthropic":
		var req struct {
			Tools json.RawMessage `json:"tools"`
		}
		if err := json.Unmarshal(body, &req); err != nil {
			t.Fatalf("unmarshal anthropic request: %v", err)
		}
		var items []json.RawMessage
		if len(req.Tools) > 0 {
			if err := json.Unmarshal(req.Tools, &items); err != nil {
				t.Fatalf("unmarshal anthropic tools: %v", err)
			}
		}
		names := make([]string, 0, len(items))
		for _, raw := range items {
			var td struct {
				Name string `json:"name"`
			}
			if err := json.Unmarshal(raw, &td); err != nil {
				t.Fatalf("unmarshal anthropic tool item: %v", err)
			}
			names = append(names, td.Name)
		}
		return names, req.Tools, items
	case "gemini":
		var req struct {
			Tools []struct {
				FunctionDeclarations json.RawMessage `json:"functionDeclarations"`
			} `json:"tools"`
		}
		if err := json.Unmarshal(body, &req); err != nil {
			t.Fatalf("unmarshal gemini request: %v", err)
		}
		if len(req.Tools) == 0 {
			return nil, nil, nil
		}
		rawTools := req.Tools[0].FunctionDeclarations
		var items []json.RawMessage
		if len(rawTools) > 0 {
			if err := json.Unmarshal(rawTools, &items); err != nil {
				t.Fatalf("unmarshal gemini functionDeclarations: %v", err)
			}
		}
		names := make([]string, 0, len(items))
		for _, raw := range items {
			var fd struct {
				Name string `json:"name"`
			}
			if err := json.Unmarshal(raw, &fd); err != nil {
				t.Fatalf("unmarshal gemini functionDeclaration item: %v", err)
			}
			names = append(names, fd.Name)
		}
		return names, rawTools, items
	default:
		t.Fatalf("unsupported provider %q", provider)
		return nil, nil, nil
	}
}

func newProgressiveWireServer(t *testing.T, provider string, eagerOnly bool) (*httptest.Server, *wireCapture) {
	t.Helper()
	cap := &wireCapture{}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method == http.MethodGet { // window lookup (/models) is not a completion turn
			http.NotFound(w, r)
			return
		}
		body, err := io.ReadAll(r.Body)
		if err != nil {
			http.Error(w, err.Error(), http.StatusBadRequest)
			return
		}
		names, rawTools, items := extractWireTools(t, provider, body)
		turn := cap.record(body, names, rawTools, items)
		w.Header().Set("Content-Type", "application/json")
		if eagerOnly {
			writeWireFinalResponse(w, provider, "eager-done-"+provider)
			return
		}
		switch turn {
		case 0:
			writeWireTurn0Search(w, provider)
		case 1:
			writeWireTurn1MemoryAndInspect(w, provider)
		default:
			writeWireFinalResponse(w, provider, "progressive-wire-ok-"+provider)
		}
	}))
	t.Cleanup(srv.Close)
	return srv, cap
}

func writeWireTurn0Search(w http.ResponseWriter, provider string) {
	switch provider {
	case "openai":
		_ = json.NewEncoder(w).Encode(map[string]any{
			"id": "chatcmpl-turn0",
			"choices": []map[string]any{{
				"index":         0,
				"finish_reason": "tool_calls",
				"message": map[string]any{
					"role": "assistant",
					"tool_calls": []map[string]any{{
						"id":   "call_search_mem",
						"type": "function",
						"function": map[string]any{
							"name":      "fak_tools_search",
							"arguments": `{"query":"memory","detail_level":"stub","limit":3,"promote":true}`,
						},
					}},
				},
			}},
			"usage": map[string]any{"prompt_tokens": 120, "completion_tokens": 24, "total_tokens": 144},
		})
	case "anthropic":
		_ = json.NewEncoder(w).Encode(map[string]any{
			"id":          "msg-turn0",
			"type":        "message",
			"role":        "assistant",
			"stop_reason": "tool_use",
			"content": []map[string]any{{
				"type": "tool_use",
				"id":   "toolu_search_mem",
				"name": "fak_tools_search",
				"input": map[string]any{
					"query":        "memory",
					"detail_level": "stub",
					"limit":        3,
					"promote":      true,
				},
			}},
			"usage": map[string]any{"input_tokens": 120, "output_tokens": 24},
		})
	case "gemini":
		_ = json.NewEncoder(w).Encode(map[string]any{
			"candidates": []map[string]any{{
				"finishReason": "STOP",
				"content": map[string]any{
					"role": "model",
					"parts": []map[string]any{{
						"functionCall": map[string]any{
							"id":   "fc_search_mem",
							"name": "fak_tools_search",
							"args": map[string]any{
								"query":        "memory",
								"detail_level": "stub",
								"limit":        3,
								"promote":      true,
							},
						},
					}},
				},
			}},
			"usageMetadata": map[string]any{"promptTokenCount": 120, "candidatesTokenCount": 24, "totalTokenCount": 144},
		})
	}
}

func writeWireTurn1MemoryAndInspect(w http.ResponseWriter, provider string) {
	switch provider {
	case "openai":
		_ = json.NewEncoder(w).Encode(map[string]any{
			"id": "chatcmpl-turn1",
			"choices": []map[string]any{{
				"index":         0,
				"finish_reason": "tool_calls",
				"message": map[string]any{
					"role": "assistant",
					"tool_calls": []map[string]any{
						{
							"id":   "call_mem_search",
							"type": "function",
							"function": map[string]any{
								"name":      "memory_search",
								"arguments": `{"query":"wire-secret-token"}`,
							},
						},
						{
							"id":   "call_agent_inspect",
							"type": "function",
							"function": map[string]any{
								"name":      "agent_inspect",
								"arguments": `{"section":"tools"}`,
							},
						},
					},
				},
			}},
			"usage": map[string]any{"prompt_tokens": 180, "completion_tokens": 30, "total_tokens": 210},
		})
	case "anthropic":
		_ = json.NewEncoder(w).Encode(map[string]any{
			"id":          "msg-turn1",
			"type":        "message",
			"role":        "assistant",
			"stop_reason": "tool_use",
			"content": []map[string]any{
				{
					"type":  "tool_use",
					"id":    "toolu_mem_search",
					"name":  "memory_search",
					"input": map[string]any{"query": "wire-secret-token"},
				},
				{
					"type":  "tool_use",
					"id":    "toolu_agent_inspect",
					"name":  "agent_inspect",
					"input": map[string]any{"section": "tools"},
				},
			},
			"usage": map[string]any{"input_tokens": 180, "output_tokens": 30},
		})
	case "gemini":
		_ = json.NewEncoder(w).Encode(map[string]any{
			"candidates": []map[string]any{{
				"finishReason": "STOP",
				"content": map[string]any{
					"role": "model",
					"parts": []map[string]any{
						{
							"functionCall": map[string]any{
								"id":   "fc_mem_search",
								"name": "memory_search",
								"args": map[string]any{"query": "wire-secret-token"},
							},
						},
						{
							"functionCall": map[string]any{
								"id":   "fc_agent_inspect",
								"name": "agent_inspect",
								"args": map[string]any{"section": "tools"},
							},
						},
					},
				},
			}},
			"usageMetadata": map[string]any{"promptTokenCount": 180, "candidatesTokenCount": 30, "totalTokenCount": 210},
		})
	}
}

func writeWireFinalResponse(w http.ResponseWriter, provider, text string) {
	switch provider {
	case "openai":
		_ = json.NewEncoder(w).Encode(map[string]any{
			"id": "chatcmpl-final",
			"choices": []map[string]any{{
				"index":         0,
				"finish_reason": "stop",
				"message": map[string]any{
					"role":    "assistant",
					"content": text,
				},
			}},
			"usage": map[string]any{"prompt_tokens": 220, "completion_tokens": 12, "total_tokens": 232},
		})
	case "anthropic":
		_ = json.NewEncoder(w).Encode(map[string]any{
			"id":          "msg-final",
			"type":        "message",
			"role":        "assistant",
			"stop_reason": "end_turn",
			"content": []map[string]any{{
				"type": "text",
				"text": text,
			}},
			"usage": map[string]any{"input_tokens": 220, "output_tokens": 12},
		})
	case "gemini":
		_ = json.NewEncoder(w).Encode(map[string]any{
			"candidates": []map[string]any{{
				"finishReason": "STOP",
				"content": map[string]any{
					"role":  "model",
					"parts": []map[string]any{{"text": text}},
				},
			}},
			"usageMetadata": map[string]any{"promptTokenCount": 220, "candidatesTokenCount": 12, "totalTokenCount": 232},
		})
	}
}

func TestAgentProgressiveToolsWire(t *testing.T) {
	providers := []string{"openai", "anthropic", "gemini"}
	for _, provider := range providers {
		t.Run(provider, func(t *testing.T) {
			root := t.TempDir()
			memFile := filepath.Join(root, "MEMORY.md")
			if err := os.WriteFile(memFile, []byte("# Workspace Memory\n\n- wire-secret-token: ok-"+provider+"\n"), 0o644); err != nil {
				t.Fatalf("write MEMORY.md: %v", err)
			}

			eagerSrv, eagerCap := newProgressiveWireServer(t, provider, true)
			eagerOut := filepath.Join(root, "eager.json")
			_, _ = captureAgentStdio(t, func() {
				cmdAgent([]string{
					"--native",
					"--stream=off",
					"--provider", provider,
					"--base-url", eagerSrv.URL,
					"--model", "test-model",
					"--code-workspace", root,
					"--memory-store", memFile,
					"--memory=true",
					"--code-tools=true",
					"--sys-tools=true",
					"--mcp-tools=true",
					"--subagents=false",
					"--progressive-tools=false",
					"--max-turns", "4",
					"--out", eagerOut,
					"--task", "inspect wire tools",
				})
			})
			if len(eagerCap.toolRawBytes) != 1 {
				t.Fatalf("eager turns = %d, want 1", len(eagerCap.toolRawBytes))
			}
			eagerBytes := eagerCap.toolRawBytes[0]
			eagerCount := len(eagerCap.toolNames[0])

			progSrv, progCap := newProgressiveWireServer(t, provider, false)
			progOut := filepath.Join(root, "progressive.json")
			_, _ = captureAgentStdio(t, func() {
				cmdAgent([]string{
					"--native",
					"--stream=off",
					"--provider", provider,
					"--base-url", progSrv.URL,
					"--model", "test-model",
					"--code-workspace", root,
					"--memory-store", memFile,
					"--memory=true",
					"--code-tools=true",
					"--sys-tools=true",
					"--mcp-tools=true",
					"--subagents=false",
					"--max-turns", "6",
					"--out", progOut,
					"--task", "search memory and inspect tools",
				})
			})
			if len(progCap.toolRawBytes) < 3 {
				t.Fatalf("progressive turns = %d, want >= 3", len(progCap.toolRawBytes))
			}

			turn0Bytes := progCap.toolRawBytes[0]
			turn0Names := progCap.toolNames[0]
			if len(turn0Names) >= eagerCount {
				t.Fatalf("turn 0 tool count %d did not shrink below eager %d", len(turn0Names), eagerCount)
			}
			reduction := float64(eagerBytes-turn0Bytes) / float64(eagerBytes)
			if reduction < 0.50 {
				t.Fatalf("turn 0 wire tools[] byte reduction = %.2f%% (eager=%d prog=%d), want >= 50%%", reduction*100, eagerBytes, turn0Bytes)
			}
			for _, name := range turn0Names {
				if !agentHotCoreToolNames[name] {
					t.Fatalf("turn 0 leaked cold tool %q on %s wire", name, provider)
				}
				if name == "memory_search" || name == "agent_inspect" {
					t.Fatalf("turn 0 unexpectedly carried %q on %s wire", name, provider)
				}
			}

			turn1Names := progCap.toolNames[1]
			if len(turn1Names) <= len(turn0Names) {
				t.Fatalf("turn 1 tool count %d did not grow after promote:true (turn 0 = %d); turn1Body=%s", len(turn1Names), len(turn0Names), string(progCap.rawBodies[1]))
			}
			foundMemorySearch := false
			for _, name := range turn1Names {
				if name == "memory_search" {
					foundMemorySearch = true
					break
				}
			}
			if !foundMemorySearch {
				t.Fatalf("turn 1 wire tools missing promoted memory_search: %v", turn1Names)
			}
			for i := range progCap.toolRawItems[0] {
				if string(progCap.toolRawItems[1][i]) != string(progCap.toolRawItems[0][i]) {
					t.Fatalf("turn 1 hot-core prefix[%d] drifted on %s wire", i, provider)
				}
			}

			turn2Body := string(progCap.rawBodies[2])
			if !strings.Contains(turn2Body, "wire-secret-token") {
				t.Fatalf("turn 2 wire body missing memory_search result on %s", provider)
			}
			if !strings.Contains(turn2Body, "progressive_enabled") {
				t.Fatalf("turn 2 wire body missing zero-roundtrip agent_inspect result on %s", provider)
			}

			receiptBytes, err := os.ReadFile(progOut)
			if err != nil {
				t.Fatalf("ReadFile(%s): %v", progOut, err)
			}
			if !strings.Contains(string(receiptBytes), `"progressive_stats"`) {
				t.Fatalf("JSON receipt missing progressive_stats key: %s", receiptBytes)
			}
			var receipt nativeAgentReceipt
			if err := json.Unmarshal(receiptBytes, &receipt); err != nil {
				t.Fatalf("unmarshal native receipt: %v", err)
			}
			if receipt.FinalAnswer != "progressive-wire-ok-"+provider {
				t.Fatalf("receipt final_answer = %q", receipt.FinalAnswer)
			}
			ps := receipt.Metrics.ProgressiveStats
			if ps == nil {
				t.Fatalf("receipt Metrics.ProgressiveStats is nil")
			}
			if ps.PromotedCount < 1 || ps.AutoFaultedCount < 1 || ps.SavedSchemaBytes <= 0 || ps.TotalUniverse <= ps.ActiveCount {
				t.Fatalf("unexpected progressive_stats: %+v", ps)
			}
		})
	}
}
