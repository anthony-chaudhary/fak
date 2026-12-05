package gateway

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"io"
	"net/http"
	"os"
	"strings"
	"testing"
	"time"
)

const (
	kimiSelfhostBaseEnv  = "KIMI_SELFHOST_BASE_URL"
	kimiSelfhostModelEnv = "KIMI_SELFHOST_MODEL"
	kimiSelfhostKeyEnv   = "KIMI_SELFHOST_API_KEY" // optional; empty ⇒ no auth header
	kimiSelfhostDefModel = "moonshotai/Kimi-K2-Instruct"
)

func kimiSelfhostConfig(t *testing.T) (base, model, key string) {
	t.Helper()
	base = strings.TrimRight(strings.TrimSpace(os.Getenv(kimiSelfhostBaseEnv)), "/")
	if base == "" {
		t.Skipf("%s unset — skipping the optional live Kimi K2 self-host smoke "+
			"(set it to a vLLM/SGLang OpenAI-compatible base URL, e.g. http://host:8000/v1, to run)",
			kimiSelfhostBaseEnv)
	}
	model = strings.TrimSpace(os.Getenv(kimiSelfhostModelEnv))
	if model == "" {
		model = kimiSelfhostDefModel
	}
	key = strings.TrimSpace(os.Getenv(kimiSelfhostKeyEnv))
	return base, model, key
}

func kimiSelfhostDo(t *testing.T, req *http.Request, key string) *http.Response {
	t.Helper()
	if key != "" {
		req.Header.Set("Authorization", "Bearer "+key)
	}
	client := &http.Client{Timeout: 120 * time.Second}
	resp, err := client.Do(req)
	if err != nil {
		t.Fatalf("request %s %s: %v", req.Method, req.URL, err)
	}
	return resp
}

func kimiSelfhostSkipIfOverloaded(t *testing.T, status int, body []byte) {
	t.Helper()
	if status == http.StatusTooManyRequests || status == http.StatusServiceUnavailable ||
		bytes.Contains(body, []byte("ResourceExhausted")) {
		t.Skipf("upstream capacity throttle (HTTP %d) — not a fak wire defect; "+
			"retry against a dedicated Kimi serving node to witness this rung: %s",
			status, bytes.TrimSpace(body))
	}
}

func TestKimiSelfHostReadiness(t *testing.T) {
	base, model, key := kimiSelfhostConfig(t)

	req, err := http.NewRequestWithContext(context.Background(), http.MethodGet, base+"/models", nil)
	if err != nil {
		t.Fatal(err)
	}
	resp := kimiSelfhostDo(t, req, key)
	defer resp.Body.Close()
	body, _ := io.ReadAll(resp.Body)
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("GET %s/models = %d, want 200 (upstream not ready): %s", base, resp.StatusCode, body)
	}

	var roster struct {
		Data []struct {
			ID string `json:"id"`
		} `json:"data"`
	}
	if err := json.Unmarshal(body, &roster); err != nil {
		t.Fatalf("readiness roster not JSON: %v\n%s", err, body)
	}
	if len(roster.Data) == 0 {
		t.Fatalf("readiness roster is empty (no served model ids): %s", body)
	}
	ids := make([]string, 0, len(roster.Data))
	served := false
	for _, m := range roster.Data {
		ids = append(ids, m.ID)
		if m.ID == model {
			served = true
		}
	}
	if !served {
		t.Logf("readiness OK, but configured model %q is not in the roster %v — "+
			"set %s to a served id before quoting a result", model, ids, kimiSelfhostModelEnv)
	}
	t.Logf("readiness OK: %d model(s) served: %v", len(ids), ids)
}

func TestKimiSelfHostNonStreaming(t *testing.T) {
	base, model, key := kimiSelfhostConfig(t)

	reqBody, _ := json.Marshal(map[string]any{
		"model":       model,
		"messages":    []map[string]string{{"role": "user", "content": "Reply with the single word: ready"}},
		"max_tokens":  64,
		"temperature": 0,
		"stream":      false,
	})
	req, err := http.NewRequestWithContext(context.Background(), http.MethodPost, base+"/chat/completions", bytes.NewReader(reqBody))
	if err != nil {
		t.Fatal(err)
	}
	req.Header.Set("Content-Type", "application/json")
	resp := kimiSelfhostDo(t, req, key)
	defer resp.Body.Close()
	body, _ := io.ReadAll(resp.Body)
	kimiSelfhostSkipIfOverloaded(t, resp.StatusCode, body)
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("non-streaming completion = %d, want 200: %s", resp.StatusCode, body)
	}

	var out struct {
		Choices []struct {
			Message struct {
				Content          string `json:"content"`
				ReasoningContent string `json:"reasoning_content"`
			} `json:"message"`
			FinishReason string `json:"finish_reason"`
		} `json:"choices"`
		Usage struct {
			PromptTokens     int `json:"prompt_tokens"`
			CompletionTokens int `json:"completion_tokens"`
			TotalTokens      int `json:"total_tokens"`
		} `json:"usage"`
	}
	if err := json.Unmarshal(body, &out); err != nil {
		t.Fatalf("completion not JSON: %v\n%s", err, body)
	}
	if len(out.Choices) == 0 {
		t.Fatalf("non-streaming completion returned no choices: %s", body)
	}
	msg := out.Choices[0].Message
	if strings.TrimSpace(msg.Content) == "" && strings.TrimSpace(msg.ReasoningContent) == "" {
		t.Fatalf("non-streaming completion returned no content and no reasoning_content: %s", body)
	}
	if strings.TrimSpace(msg.Content) == "" && strings.TrimSpace(msg.ReasoningContent) != "" {
		t.Logf("non-streaming completion produced reasoning_content but empty content — " +
			"thinking-mode consumed the token budget; wire is live (raise max_tokens for visible content)")
	}
	if out.Usage.TotalTokens == 0 {
		t.Logf("non-streaming completion OK but usage block is absent/zero — record "+
			"the counter gap honestly in the runbook (prompt=%d completion=%d)",
			out.Usage.PromptTokens, out.Usage.CompletionTokens)
	} else {
		t.Logf("non-streaming completion OK: finish=%q usage prompt=%d completion=%d total=%d",
			out.Choices[0].FinishReason, out.Usage.PromptTokens, out.Usage.CompletionTokens, out.Usage.TotalTokens)
	}
}

func TestKimiSelfHostStreaming(t *testing.T) {
	base, model, key := kimiSelfhostConfig(t)

	reqBody, _ := json.Marshal(map[string]any{
		"model":          model,
		"messages":       []map[string]string{{"role": "user", "content": "Count: one two three"}},
		"max_tokens":     24,
		"temperature":    0,
		"stream":         true,
		"stream_options": map[string]any{"include_usage": true},
	})
	req, err := http.NewRequestWithContext(context.Background(), http.MethodPost, base+"/chat/completions", bytes.NewReader(reqBody))
	if err != nil {
		t.Fatal(err)
	}
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("Accept", "text/event-stream")
	resp := kimiSelfhostDo(t, req, key)
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		body, _ := io.ReadAll(resp.Body)
		kimiSelfhostSkipIfOverloaded(t, resp.StatusCode, body)
		t.Fatalf("streaming completion = %d, want 200: %s", resp.StatusCode, body)
	}

	var content strings.Builder
	var deltas int
	var sawDone bool
	sc := bufio.NewScanner(resp.Body)
	sc.Buffer(make([]byte, 0, 64*1024), 1<<20)
	for sc.Scan() {
		line := strings.TrimSpace(sc.Text())
		if !strings.HasPrefix(line, "data:") {
			continue
		}
		payload := strings.TrimSpace(strings.TrimPrefix(line, "data:"))
		if payload == "[DONE]" {
			sawDone = true
			break
		}
		var chunk struct {
			Choices []struct {
				Delta struct {
					Content string `json:"content"`
				} `json:"delta"`
			} `json:"choices"`
		}
		if err := json.Unmarshal([]byte(payload), &chunk); err != nil {
			continue // usage-only or keep-alive frames are not fatal
		}
		for _, c := range chunk.Choices {
			if c.Delta.Content != "" {
				content.WriteString(c.Delta.Content)
				deltas++
			}
		}
	}
	if err := sc.Err(); err != nil {
		t.Fatalf("reading stream: %v", err)
	}
	if !sawDone {
		t.Fatalf("stream never reached [DONE] (%d content deltas so far)", deltas)
	}
	if strings.TrimSpace(content.String()) == "" {
		t.Fatalf("stream reached [DONE] but assembled no content across %d deltas", deltas)
	}
	t.Logf("streaming completion OK: %d content deltas, %d chars assembled", deltas, content.Len())
}
