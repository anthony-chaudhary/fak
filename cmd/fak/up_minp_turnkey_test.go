package main

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/agent"
	"github.com/anthony-chaudhary/fak/internal/ggufload"
	"github.com/anthony-chaudhary/fak/internal/macfit"
	"github.com/anthony-chaudhary/fak/internal/model"
	"github.com/anthony-chaudhary/fak/internal/tokenizer"
)

type turnkeyMinPEmbedding struct{}

func (turnkeyMinPEmbedding) Row(_ int, dst []float32) { dst[0] = 1 }

type turnkeyMinPSeedFixture struct{ agent.Planner }

func (p turnkeyMinPSeedFixture) Complete(ctx context.Context, messages []agent.Message, tools []agent.ToolDef, opts ...agent.SampleOpt) (*agent.Completion, error) {
	seed := int64(1)
	return p.Planner.Complete(ctx, messages, tools, append(opts, agent.WithSeed(&seed))...)
}

func turnkeyMinPFixture(t *testing.T) *httptest.Server {
	t.Helper()
	vocab := make([]string, 256)
	types := make([]int32, 256)
	next := 256
	for b := range vocab {
		code := b
		if !(b >= 33 && b <= 126 || b >= 161 && b <= 172 || b >= 174) {
			code = next
			next++
		}
		vocab[b], types[b] = string(rune(code)), 1
	}
	specials := []string{
		"<|message_system|>", "<|message_user|>", "<|message_model|>", "<|content_text|>",
		"<|content_thinking|>", "<|end_message|>", "<|content_model_end_sampling|>",
	}
	for _, token := range specials {
		vocab, types = append(vocab, token), append(types, 3)
	}
	tok, err := tokenizer.FromGGML(vocab, []string{"z z"}, types, "inkling2")
	if err != nil {
		t.Fatal(err)
	}
	scores := make([]float32, len(vocab))
	for id := range scores {
		scores[id] = -100
	}
	scores['a'], scores['b'] = 0, -0.1
	m := &ggufload.Inkling2LoopModel{
		HP: model.Inkling2LoopHParams{Hidden: 1, Passes: 1, VocabUnpadded: len(vocab), NormEps: 1e-6},
		Weights: &model.Inkling2LoopWeights{
			TokEmbd: turnkeyMinPEmbedding{}, TokNorm: []float32{1}, OutputNorm: []float32{1},
			OutputResQuery: []float32{0}, Output: &model.Inkling2LoopDenseMatrix{R: len(vocab), C: 1, Data: scores},
		},
	}

	const modelID = "inkling2-min-p-fixture"
	const contextWindow = 8192
	run := agent.NewInkling2RunPlanner(modelID, m, tok, len(vocab)-1)
	plan := macfit.TurnkeyProfile{ContextBudgetTokens: contextWindow, Tier: macfit.ModelTier{ModelID: modelID}}
	s := &turnkeyServer{planner: &turnkeyInkling2Planner{Planner: turnkeyMinPSeedFixture{run}, window: contextWindow}, plan: plan}
	mux := http.NewServeMux()
	mux.HandleFunc("/v1/chat/completions", s.handleChatCompletions)
	mux.HandleFunc("/v1/completions", s.handleCompletions)
	server := httptest.NewServer(mux)
	t.Cleanup(server.Close)
	return server
}

type turnkeyMinPResponse struct {
	Choices []struct {
		Text    string        `json:"text"`
		Message agent.Message `json:"message"`
		Delta   agent.Message `json:"delta"`
		Finish  *string       `json:"finish_reason"`
	} `json:"choices"`
	Usage *agent.Usage    `json:"usage"`
	Error json.RawMessage `json:"error"`
}

func turnkeyMinPReadCompletion(t *testing.T, raw string, stream bool) (string, string, int) {
	t.Helper()
	var parts []string
	if !stream {
		parts = []string{raw}
	} else {
		for _, line := range strings.Split(raw, "\n") {
			if event, ok := strings.CutPrefix(line, "data: "); ok {
				parts = append(parts, event)
			}
		}
		if len(parts) == 0 || parts[len(parts)-1] != "[DONE]" {
			t.Fatalf("incomplete SSE response %q", raw)
		}
		parts = parts[:len(parts)-1]
	}
	var content strings.Builder
	var finish string
	completionTokens := -1
	for _, event := range parts {
		var result turnkeyMinPResponse
		if err := json.Unmarshal([]byte(event), &result); err != nil || len(result.Error) > 0 {
			t.Fatalf("completion %s: %v", event, err)
		}
		for _, choice := range result.Choices {
			content.WriteString(choice.Text)
			content.WriteString(choice.Message.Content)
			content.WriteString(choice.Delta.Content)
			if choice.Finish != nil {
				finish = *choice.Finish
			}
		}
		if result.Usage != nil {
			completionTokens = result.Usage.CompletionTokens
		}
	}
	return content.String(), finish, completionTokens
}

// fak-test:runtime fast est=100ms lane=default
func TestTurnkeyInkling2HonorsMinP(t *testing.T) {
	server := turnkeyMinPFixture(t)
	for _, route := range []struct{ path, input string }{
		{"/v1/chat/completions", `"messages":[{"role":"user","content":"a"}]`},
		{"/v1/completions", `"prompt":"a"`},
	} {
		for _, stream := range []bool{false, true} {
			t.Run(fmt.Sprintf("%s/stream=%v", route.path, stream), func(t *testing.T) {
				for _, tc := range []struct{ param, want string }{
					{"", "b"}, {`,"min_p":0.90`, "b"}, {`,"min_p":0.91`, "a"},
				} {
					body := fmt.Sprintf(`{%s,"temperature":1,"max_tokens":1,"stream":%v%s}`, route.input, stream, tc.param)
					response, err := server.Client().Post(server.URL+route.path, "application/json", strings.NewReader(body))
					if err != nil {
						t.Fatal(err)
					}
					raw, err := io.ReadAll(response.Body)
					response.Body.Close()
					if err != nil || response.StatusCode != http.StatusOK {
						t.Fatalf("HTTP %d: %s (err=%v)", response.StatusCode, raw, err)
					}
					content, finish, tokens := turnkeyMinPReadCompletion(t, string(raw), stream)
					if content != tc.want || finish != "length" || tokens != 1 {
						t.Fatalf("request %s: content=%q finish=%q completion_tokens=%d, want %q length 1", body, content, finish, tokens, tc.want)
					}
				}
			})
		}
	}
}

// fak-test:runtime fast est=50ms lane=default
func TestTurnkeyRejectsInvalidMinPBeforeDecode(t *testing.T) {
	server := turnkeyMinPFixture(t)
	for path, input := range map[string]string{
		"/v1/chat/completions": `"messages":[{"role":"user","content":"a"}]`,
		"/v1/completions":      `"prompt":"a"`,
	} {
		for _, value := range []string{"-0.1", "1.1"} {
			body := fmt.Sprintf(`{%s,"temperature":1,"max_tokens":1,"stream":true,"min_p":%s}`, input, value)
			resp, err := server.Client().Post(server.URL+path, "application/json", strings.NewReader(body))
			if err != nil {
				t.Fatal(err)
			}
			data, err := io.ReadAll(resp.Body)
			resp.Body.Close()
			if err != nil || resp.StatusCode != http.StatusBadRequest || !strings.Contains(string(data), "min_p: must be between 0 and 1") {
				t.Fatalf("%s HTTP %d: %s, err=%v", path, resp.StatusCode, data, err)
			}
		}
	}
}
