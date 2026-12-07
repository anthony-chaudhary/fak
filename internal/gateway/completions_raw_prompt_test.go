package gateway

import (
	"context"
	"encoding/json"
	"net/http/httptest"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/agent"
	"github.com/anthony-chaudhary/fak/internal/model"
)

type rawPromptPlanner struct{ raw *[]bool }

func (r rawPromptPlanner) Complete(_ context.Context, _ []agent.Message, _ []agent.ToolDef, opts ...agent.SampleOpt) (*agent.Completion, error) {
	var sp agent.SampleParams
	for _, o := range opts {
		o(&sp)
	}
	*r.raw = append(*r.raw, sp.RawPrompt)
	return &agent.Completion{Message: agent.Message{Role: agent.RoleAssistant, Content: "ok"}, FinishReason: "stop"}, nil
}

func (rawPromptPlanner) Model() string { return "raw" }

// fak-test:runtime fast est=50ms
func TestCompletionsMarkPromptRawChatDoesNot(t *testing.T) {
	srv := newTestServer(t)
	var seen []bool
	srv.planner = rawPromptPlanner{raw: &seen}
	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()
	var comp CompletionResponse
	if code := postJSON(t, ts.URL+"/v1/completions", CompletionRequest{Model: "m", Prompt: []byte(`"The chemical symbol for gold is"`)}, &comp); code != 200 {
		t.Fatalf("completions status = %d", code)
	}
	var chat map[string]any
	if code := postJSON(t, ts.URL+"/v1/chat/completions", ChatRequest{Model: "m", Messages: []agent.Message{{Role: agent.RoleUser, Content: "hi"}}}, &chat); code != 200 {
		t.Fatalf("chat status = %d", code)
	}
	if len(seen) != 2 || !seen[0] || seen[1] {
		t.Fatalf("RawPrompt per request = %v, want [true false] (completions, chat)", seen)
	}
}

// fak-test:runtime fast est=200ms
func TestCompletionsRawPromptQwenExactTokens(t *testing.T) {
	t.Setenv("FAK_INKERNEL_RADIX", "off")
	tok := newByteLevelTokenizer(t)
	bos := 0
	m := model.NewSynthetic(model.Config{
		ModelType:             "qwen3_5",
		HiddenSize:            32,
		NumLayers:             1,
		NumHeads:              4,
		NumKVHeads:            2,
		HeadDim:               8,
		IntermediateSize:      64,
		VocabSize:             260,
		RMSNormEps:            1e-5,
		RopeTheta:             10000,
		MaxPositionEmbeddings: 256,
		BOSTokenID:            &bos,
		EOSTokenID:            -1,
	})
	m.Quantize()
	srv := newTestServer(t)
	srv.model = "qwen3.8"
	srv.planner = agent.NewInKernelPlanner(m, tok, "qwen3.8", false, nil, false)
	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()

	for _, prompt := range []string{
		"The chemical symbol for gold is",
		"<|im_start|>user\nSay hello.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
	} {
		wantIDs, err := tok.Encode(prompt)
		if err != nil {
			t.Fatal(err)
		}
		rawPrompt, err := json.Marshal(prompt)
		if err != nil {
			t.Fatal(err)
		}
		var comp CompletionResponse
		if code := postJSON(t, ts.URL+"/v1/completions", CompletionRequest{Model: "qwen3.8", Prompt: rawPrompt, MaxTokens: 1}, &comp); code != 200 {
			t.Fatalf("completions(%q) status = %d", prompt, code)
		}
		if comp.Usage.PromptTokens != len(wantIDs) {
			t.Fatalf("completions(%q) prompt_tokens = %d, want exact raw count %d", prompt, comp.Usage.PromptTokens, len(wantIDs))
		}
	}

	rawHello, err := tok.Encode("hello")
	if err != nil {
		t.Fatal(err)
	}
	var chatResp ChatResponse
	if code := postJSON(t, ts.URL+"/v1/chat/completions", ChatRequest{
		Model:     "qwen3.8",
		Messages:  []agent.Message{{Role: agent.RoleUser, Content: "hello"}},
		MaxTokens: 1,
	}, &chatResp); code != 200 {
		t.Fatalf("chat status = %d", code)
	}
	if chatResp.Usage.PromptTokens <= len(rawHello) {
		t.Fatalf("chat prompt_tokens = %d, want > raw %d (ChatML envelope)", chatResp.Usage.PromptTokens, len(rawHello))
	}
}
