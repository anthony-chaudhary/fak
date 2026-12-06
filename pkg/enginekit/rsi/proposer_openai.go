package rsi

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"strings"
	"sync"
	"time"
)

type OpenAICompatProposer struct {
	AgentURL    string
	APIKey      string
	Model       string
	HTTP        *http.Client
	once        sync.Once
	defaultHTTP *http.Client
}

func (p *OpenAICompatProposer) Name() string {
	if p.Model != "" {
		return "openai-compat:" + p.Model
	}
	return "openai-compat"
}

func (p *OpenAICompatProposer) httpClient() *http.Client {
	if p.HTTP != nil {
		return p.HTTP
	}
	p.once.Do(func() {
		p.defaultHTTP = &http.Client{Timeout: 30 * time.Second}
	})
	return p.defaultHTTP
}

func (p *OpenAICompatProposer) Propose(ctx context.Context, input ProposalInput) (Proposal, error) {
	sysPrompt := "You are an external RSI optimizer for a live pkg/enginekit inference deployment. Respond with a single JSON object containing hypothesis, rationale, and policy (workload_rules, control_overrides, custom_params). Ground your proposal in best_policy, bottleneck_hints, and failure_lessons, and avoid seen_digests. Never attempt to disable locked cyber floors."
	content, err := p.callChatCompletion(ctx, sysPrompt, input, 512)
	if err != nil {
		return Proposal{}, err
	}
	var prop Proposal
	if err := json.Unmarshal([]byte(content), &prop); err != nil {
		return Proposal{}, fmt.Errorf("parse proposal JSON: %w", err)
	}
	return prop, nil
}

func (p *OpenAICompatProposer) ProposeBatch(ctx context.Context, input ProposalInput, k int) ([]Proposal, error) {
	if k <= 1 {
		prop, err := p.Propose(ctx, input)
		if err != nil {
			return nil, err
		}
		return []Proposal{prop}, nil
	}
	sysPrompt := fmt.Sprintf(
		"You are an external RSI optimizer for a live pkg/enginekit inference deployment. Respond with a JSON array of %d diverse proposal objects, each containing hypothesis, rationale, and policy (workload_rules, control_overrides, custom_params). Ground all candidates in best_policy, bottleneck_hints, and failure_lessons, and avoid repeating seen_digests. Never attempt to disable locked cyber floors.",
		k,
	)
	content, err := p.callChatCompletion(ctx, sysPrompt, input, 512*k)
	if err != nil {
		return nil, err
	}
	var batch []Proposal
	if err := json.Unmarshal([]byte(content), &batch); err == nil && len(batch) > 0 {
		if len(batch) > k {
			batch = batch[:k]
		}
		return batch, nil
	}
	var single Proposal
	if err := json.Unmarshal([]byte(content), &single); err == nil {
		return []Proposal{single}, nil
	}
	return nil, fmt.Errorf("parse batch proposal JSON: invalid array or object")
}

func (p *OpenAICompatProposer) callChatCompletion(ctx context.Context, systemPrompt string, input ProposalInput, maxTokens int) (string, error) {
	if strings.TrimSpace(p.AgentURL) == "" {
		return "", errors.New("AgentURL is required")
	}
	model := p.Model
	if model == "" {
		model = "qwen3.8-8b"
	}
	inputJSON, err := json.Marshal(input)
	if err != nil {
		return "", err
	}
	reqBody := map[string]any{
		"model": model,
		"messages": []map[string]string{
			{
				"role":    "system",
				"content": systemPrompt,
			},
			{
				"role":    "user",
				"content": string(inputJSON),
			},
		},
		"max_tokens": maxTokens,
	}
	rawReq, err := json.Marshal(reqBody)
	if err != nil {
		return "", err
	}
	endpoint := strings.TrimRight(strings.TrimSpace(p.AgentURL), "/") + "/v1/chat/completions"
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, endpoint, bytes.NewReader(rawReq))
	if err != nil {
		return "", err
	}
	req.Header.Set("Content-Type", "application/json")
	if p.APIKey != "" {
		req.Header.Set("Authorization", "Bearer "+p.APIKey)
	}
	resp, err := p.httpClient().Do(req)
	if err != nil {
		return "", err
	}
	defer resp.Body.Close()
	rawResp, err := io.ReadAll(io.LimitReader(resp.Body, 2<<20))
	if err != nil {
		return "", err
	}
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		return "", fmt.Errorf("agent endpoint HTTP %d: %s", resp.StatusCode, strings.TrimSpace(string(rawResp)))
	}
	var chatResp struct {
		Choices []struct {
			Message struct {
				Content string `json:"content"`
			} `json:"message"`
		} `json:"choices"`
	}
	if err := json.Unmarshal(rawResp, &chatResp); err != nil {
		return "", fmt.Errorf("decode chat completion: %w", err)
	}
	if len(chatResp.Choices) == 0 {
		return "", errors.New("agent returned zero choices")
	}
	return stripJSONFence(chatResp.Choices[0].Message.Content), nil
}

func stripJSONFence(s string) string {
	trimmed := strings.TrimSpace(s)
	if strings.HasPrefix(trimmed, "```") {
		if idx := strings.Index(trimmed, "\n"); idx >= 0 {
			trimmed = trimmed[idx+1:]
		}
		if end := strings.LastIndex(trimmed, "```"); end >= 0 {
			trimmed = trimmed[:end]
		}
	}
	return strings.TrimSpace(trimmed)
}
