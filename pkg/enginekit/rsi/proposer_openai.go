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
	"time"
)

type OpenAICompatProposer struct {
	AgentURL string
	APIKey   string
	Model    string
	HTTP     *http.Client
}

func (p *OpenAICompatProposer) Name() string {
	if p.Model != "" {
		return "openai-compat:" + p.Model
	}
	return "openai-compat"
}

func (p *OpenAICompatProposer) Propose(ctx context.Context, input ProposalInput) (Proposal, error) {
	if strings.TrimSpace(p.AgentURL) == "" {
		return Proposal{}, errors.New("AgentURL is required")
	}
	model := p.Model
	if model == "" {
		model = "qwen3.8-8b"
	}
	inputJSON, err := json.Marshal(input)
	if err != nil {
		return Proposal{}, err
	}
	reqBody := map[string]any{
		"model": model,
		"messages": []map[string]string{
			{
				"role":    "system",
				"content": "You are an external RSI optimizer for a live pkg/enginekit inference deployment. Respond with a single JSON object containing hypothesis, rationale, and policy (workload_rules, control_overrides, custom_params). Never attempt to disable locked cyber floors.",
			},
			{
				"role":    "user",
				"content": string(inputJSON),
			},
		},
		"max_tokens": 512,
	}
	rawReq, err := json.Marshal(reqBody)
	if err != nil {
		return Proposal{}, err
	}
	endpoint := strings.TrimRight(strings.TrimSpace(p.AgentURL), "/") + "/v1/chat/completions"
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, endpoint, bytes.NewReader(rawReq))
	if err != nil {
		return Proposal{}, err
	}
	req.Header.Set("Content-Type", "application/json")
	if p.APIKey != "" {
		req.Header.Set("Authorization", "Bearer "+p.APIKey)
	}
	httpClient := p.HTTP
	if httpClient == nil {
		httpClient = &http.Client{Timeout: 30 * time.Second}
	}
	resp, err := httpClient.Do(req)
	if err != nil {
		return Proposal{}, err
	}
	defer resp.Body.Close()
	rawResp, err := io.ReadAll(io.LimitReader(resp.Body, 2<<20))
	if err != nil {
		return Proposal{}, err
	}
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		return Proposal{}, fmt.Errorf("agent endpoint HTTP %d: %s", resp.StatusCode, strings.TrimSpace(string(rawResp)))
	}
	var chatResp struct {
		Choices []struct {
			Message struct {
				Content string `json:"content"`
			} `json:"message"`
		} `json:"choices"`
	}
	if err := json.Unmarshal(rawResp, &chatResp); err != nil {
		return Proposal{}, fmt.Errorf("decode chat completion: %w", err)
	}
	if len(chatResp.Choices) == 0 {
		return Proposal{}, errors.New("agent returned zero choices")
	}
	content := stripJSONFence(chatResp.Choices[0].Message.Content)
	var prop Proposal
	if err := json.Unmarshal([]byte(content), &prop); err != nil {
		return Proposal{}, fmt.Errorf("parse proposal JSON: %w", err)
	}
	return prop, nil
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
