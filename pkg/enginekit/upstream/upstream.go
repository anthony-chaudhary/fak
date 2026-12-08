package upstream

import (
	"bufio"
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"maps"
	"net/http"
	"os"
	"sort"
	"strings"
	"time"

	"github.com/anthony-chaudhary/fak/pkg/enginekit"
)

// Kind identifies a supported third-party OpenAI-compatible inference engine.
type Kind string

const (
	KindVLLM     Kind = "vllm"
	KindSGLang   Kind = "sglang"
	KindLlamaCpp Kind = "llamacpp"
	KindOllama   Kind = "ollama"
	KindMLX      Kind = "mlx"
	KindOpenAI   Kind = "openai"
)

// Profile describes default connection metadata for an upstream engine kind.
type Profile struct {
	Kind           Kind   `json:"kind"`
	DisplayName    string `json:"display_name"`
	DefaultBaseURL string `json:"default_base_url"`
	DefaultModel   string `json:"default_model,omitempty"`
	Notes          string `json:"notes,omitempty"`
	ExactSpanKV    bool   `json:"exact_span_kv"`
}

var profileRegistry = map[Kind]Profile{
	KindVLLM: {
		Kind:           KindVLLM,
		DisplayName:    "vLLM",
		DefaultBaseURL: "http://127.0.0.1:8000/v1",
		Notes:          "vLLM OpenAI-compatible API server",
		ExactSpanKV:    false,
	},
	KindSGLang: {
		Kind:           KindSGLang,
		DisplayName:    "SGLang",
		DefaultBaseURL: "http://127.0.0.1:30000/v1",
		Notes:          "SGLang OpenAI-compatible runtime",
		ExactSpanKV:    false,
	},
	KindLlamaCpp: {
		Kind:           KindLlamaCpp,
		DisplayName:    "llama.cpp",
		DefaultBaseURL: "http://127.0.0.1:8080/v1",
		Notes:          "llama-server OpenAI-compatible endpoint",
		ExactSpanKV:    false,
	},
	KindOllama: {
		Kind:           KindOllama,
		DisplayName:    "Ollama",
		DefaultBaseURL: "http://127.0.0.1:11434/v1",
		Notes:          "Ollama OpenAI-compatible endpoint",
		ExactSpanKV:    false,
	},
	KindMLX: {
		Kind:           KindMLX,
		DisplayName:    "MLX LM",
		DefaultBaseURL: "http://127.0.0.1:8080/v1",
		Notes:          "mlx_lm.server OpenAI-compatible endpoint",
		ExactSpanKV:    false,
	},
	KindOpenAI: {
		Kind:           KindOpenAI,
		DisplayName:    "OpenAI-Compatible",
		DefaultBaseURL: "",
		Notes:          "Generic OpenAI-compatible HTTP endpoint (BaseURL required)",
		ExactSpanKV:    false,
	},
}

// ResolveKind normalizes a kind string or alias and returns its canonical Kind and Profile.
func ResolveKind(raw string) (Kind, Profile, error) {
	norm := strings.ToLower(strings.TrimSpace(raw))
	switch norm {
	case "llama", "llama.cpp":
		norm = string(KindLlamaCpp)
	case "openai-compat":
		norm = string(KindOpenAI)
	}
	k := Kind(norm)
	p, ok := profileRegistry[k]
	if !ok {
		return "", Profile{}, fmt.Errorf("upstream: unknown engine kind %q", raw)
	}
	return k, p, nil
}

// Profiles returns all registered upstream profiles sorted by Kind.
func Profiles() []Profile {
	out := make([]Profile, 0, len(profileRegistry))
	for _, p := range profileRegistry {
		out = append(out, p)
	}
	sort.Slice(out, func(i, j int) bool {
		return out[i].Kind < out[j].Kind
	})
	return out
}

// Config configures a Client for an external OpenAI-compatible engine.
type Config struct {
	Kind         Kind
	BaseURL      string
	Model        string
	APIKey       string
	APIKeyEnv    string
	Timeout      time.Duration
	HTTPClient   *http.Client
	ExtraHeaders map[string]string
	Temperature  *float64
}

// Client adapts an external OpenAI-compatible inference server to enginekit.Hooks.
type Client struct {
	profile      Profile
	baseURL      string
	model        string
	apiKey       string
	httpClient   *http.Client
	extraHeaders map[string]string
	temperature  *float64
}

// New constructs a Client from cfg, resolving kind defaults, BaseURL, and APIKeyEnv.
func New(cfg Config) (*Client, error) {
	kindRaw := string(cfg.Kind)
	if kindRaw == "" {
		kindRaw = string(KindOpenAI)
	}
	_, prof, err := ResolveKind(kindRaw)
	if err != nil {
		return nil, err
	}

	baseURL := strings.TrimSpace(cfg.BaseURL)
	if baseURL == "" {
		baseURL = prof.DefaultBaseURL
	}
	baseURL = strings.TrimRight(baseURL, "/")
	if baseURL == "" {
		return nil, fmt.Errorf("upstream: BaseURL is required for kind %q", prof.Kind)
	}

	apiKey := cfg.APIKey
	if apiKey == "" && cfg.APIKeyEnv != "" {
		apiKey = os.Getenv(cfg.APIKeyEnv)
	}

	model := strings.TrimSpace(cfg.Model)
	if model == "" {
		model = prof.DefaultModel
	}

	timeout := cfg.Timeout
	if timeout <= 0 {
		timeout = 60 * time.Second
	}

	httpClient := cfg.HTTPClient
	if httpClient == nil {
		httpClient = &http.Client{Timeout: timeout}
	}

	var temp *float64
	if cfg.Temperature != nil {
		v := *cfg.Temperature
		temp = &v
	}

	return &Client{
		profile:      prof,
		baseURL:      baseURL,
		model:        model,
		apiKey:       apiKey,
		httpClient:   httpClient,
		extraHeaders: maps.Clone(cfg.ExtraHeaders),
		temperature:  temp,
	}, nil
}

// Profile returns the resolved Profile for this Client.
func (c *Client) Profile() Profile {
	return c.profile
}

// BaseURL returns the normalized base URL without trailing slash.
func (c *Client) BaseURL() string {
	return c.baseURL
}

// Model returns the configured model identifier.
func (c *Client) Model() string {
	return c.model
}

// Healthcheck verifies connectivity by issuing GET <BaseURL>/models and expecting HTTP 200.
func (c *Client) Healthcheck(ctx context.Context) error {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, c.baseURL+"/models", nil)
	if err != nil {
		return fmt.Errorf("upstream: build healthcheck request: %w", err)
	}
	c.applyHeaders(req)

	resp, err := c.httpClient.Do(req)
	if err != nil {
		return fmt.Errorf("upstream: healthcheck GET /models: %w", err)
	}
	defer resp.Body.Close()
	_, _ = io.Copy(io.Discard, io.LimitReader(resp.Body, 4096))

	if resp.StatusCode != http.StatusOK {
		return fmt.Errorf("upstream: healthcheck GET /models returned HTTP %d", resp.StatusCode)
	}
	return nil
}

// Hooks returns enginekit.Hooks with DecodeStep and DecodeStream wired to POST <BaseURL>/chat/completions.
func (c *Client) Hooks() enginekit.Hooks {
	return enginekit.Hooks{
		DecodeStep:   c.decodeStep,
		DecodeStream: c.decodeStream,
	}
}

// WrapHooks keeps base's admit, schedule, control, token-count and billing hooks and swaps in c's decode hooks.
func (c *Client) WrapHooks(base enginekit.Hooks) enginekit.Hooks {
	out := enginekit.Hooks{
		AdmitCyber:   base.AdmitCyber,
		Schedule:     base.Schedule,
		ControlTick:  base.ControlTick,
		CountTokens:  base.CountTokens,
		BillingSink:  base.BillingSink,
		DecodeStep:   c.decodeStep,
		DecodeStream: c.decodeStream,
	}
	return out
}

func (c *Client) applyHeaders(req *http.Request) {
	for k, v := range c.extraHeaders {
		req.Header.Set(k, v)
	}
	if c.apiKey != "" {
		req.Header.Set("Authorization", "Bearer "+c.apiKey)
	}
}

type chatMessage struct {
	Role    string `json:"role"`
	Content string `json:"content"`
}

type chatRequest struct {
	Model       string        `json:"model"`
	Messages    []chatMessage `json:"messages"`
	MaxTokens   int           `json:"max_tokens,omitempty"`
	Temperature *float64      `json:"temperature,omitempty"`
	Stream      bool          `json:"stream"`
}

type chatUsage struct {
	PromptTokens     int `json:"prompt_tokens"`
	CompletionTokens int `json:"completion_tokens"`
}

type chatResponse struct {
	Choices []struct {
		Message struct {
			Content string `json:"content"`
		} `json:"message"`
		FinishReason string `json:"finish_reason"`
	} `json:"choices"`
	Usage *chatUsage `json:"usage,omitempty"`
	Error *struct {
		Message string `json:"message"`
	} `json:"error,omitempty"`
}

type chatStreamChunk struct {
	Choices []struct {
		Delta struct {
			Content string `json:"content"`
		} `json:"delta"`
		FinishReason string `json:"finish_reason"`
	} `json:"choices"`
	Usage *chatUsage `json:"usage,omitempty"`
}

func (c *Client) buildChatRequest(spec enginekit.EngineSpec, req enginekit.TurnRequest, stream bool) ([]byte, error) {
	model := c.model
	if model == "" {
		model = spec.Model.ID
	}
	payload := chatRequest{
		Model:       model,
		Messages:    []chatMessage{{Role: "user", Content: req.Prompt}},
		MaxTokens:   req.MaxTokens,
		Temperature: c.temperature,
		Stream:      stream,
	}
	return json.Marshal(payload)
}

func (c *Client) decodeStep(ctx context.Context, spec enginekit.EngineSpec, req enginekit.TurnRequest, _ enginekit.ScheduleDecision, _ enginekit.ControlState) (enginekit.DecodeResult, error) {
	body, err := c.buildChatRequest(spec, req, false)
	if err != nil {
		return enginekit.DecodeResult{}, fmt.Errorf("upstream: encode chat request: %w", err)
	}

	httpReq, err := http.NewRequestWithContext(ctx, http.MethodPost, c.baseURL+"/chat/completions", bytes.NewReader(body))
	if err != nil {
		return enginekit.DecodeResult{}, fmt.Errorf("upstream: build chat request: %w", err)
	}
	httpReq.Header.Set("Content-Type", "application/json")
	c.applyHeaders(httpReq)

	start := time.Now()
	resp, err := c.httpClient.Do(httpReq)
	if err != nil {
		return enginekit.DecodeResult{}, fmt.Errorf("upstream: POST /chat/completions: %w", err)
	}
	defer resp.Body.Close()

	raw, err := io.ReadAll(io.LimitReader(resp.Body, 16<<20))
	if err != nil {
		return enginekit.DecodeResult{}, fmt.Errorf("upstream: read chat response: %w", err)
	}
	elapsedMs := float64(time.Since(start).Microseconds()) / 1000.0

	if resp.StatusCode != http.StatusOK {
		return enginekit.DecodeResult{}, fmt.Errorf("upstream: POST /chat/completions HTTP %d: %s", resp.StatusCode, strings.TrimSpace(string(raw)))
	}

	var parsed chatResponse
	if err := json.Unmarshal(raw, &parsed); err != nil {
		return enginekit.DecodeResult{}, fmt.Errorf("upstream: decode chat response: %w", err)
	}
	if parsed.Error != nil && parsed.Error.Message != "" {
		return enginekit.DecodeResult{}, fmt.Errorf("upstream: server error: %s", parsed.Error.Message)
	}
	if len(parsed.Choices) == 0 {
		return enginekit.DecodeResult{}, errors.New("upstream: empty choices in chat response")
	}

	text := parsed.Choices[0].Message.Content
	tokens := 0
	promptTokens := 0
	if parsed.Usage != nil {
		tokens = parsed.Usage.CompletionTokens
		promptTokens = parsed.Usage.PromptTokens
	}
	if tokens == 0 && text != "" {
		tokens = estimateTokens(text)
	}
	tau := 0.0
	if tokens > 0 {
		tau = elapsedMs / float64(tokens)
	}

	return enginekit.DecodeResult{
		Tokens:       tokens,
		PromptTokens: promptTokens,
		Text:         text,
		TTFTMs:       elapsedMs,
		TauMsPerTok:  tau,
	}, nil
}

func (c *Client) decodeStream(ctx context.Context, spec enginekit.EngineSpec, req enginekit.TurnRequest, _ enginekit.ScheduleDecision, _ enginekit.ControlState, emit func(enginekit.StreamChunk) error) (enginekit.DecodeResult, error) {
	body, err := c.buildChatRequest(spec, req, true)
	if err != nil {
		return enginekit.DecodeResult{}, fmt.Errorf("upstream: encode stream request: %w", err)
	}

	httpReq, err := http.NewRequestWithContext(ctx, http.MethodPost, c.baseURL+"/chat/completions", bytes.NewReader(body))
	if err != nil {
		return enginekit.DecodeResult{}, fmt.Errorf("upstream: build stream request: %w", err)
	}
	httpReq.Header.Set("Content-Type", "application/json")
	httpReq.Header.Set("Accept", "text/event-stream")
	c.applyHeaders(httpReq)

	start := time.Now()
	resp, err := c.httpClient.Do(httpReq)
	if err != nil {
		return enginekit.DecodeResult{}, fmt.Errorf("upstream: POST /chat/completions stream: %w", err)
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		raw, _ := io.ReadAll(io.LimitReader(resp.Body, 4096))
		return enginekit.DecodeResult{}, fmt.Errorf("upstream: POST /chat/completions stream HTTP %d: %s", resp.StatusCode, strings.TrimSpace(string(raw)))
	}

	scanner := bufio.NewScanner(resp.Body)
	scanner.Buffer(make([]byte, 0, 64*1024), 4*1024*1024)

	var out strings.Builder
	var ttftMs float64
	gotFirstDelta := false
	deltaCount := 0
	promptTokens := 0
	completionTokens := 0

	for scanner.Scan() {
		line := strings.TrimSpace(scanner.Text())
		if line == "" || !strings.HasPrefix(line, "data:") {
			continue
		}
		payload := strings.TrimSpace(strings.TrimPrefix(line, "data:"))
		if payload == "[DONE]" {
			break
		}

		var chunk chatStreamChunk
		if err := json.Unmarshal([]byte(payload), &chunk); err != nil {
			return enginekit.DecodeResult{}, fmt.Errorf("upstream: decode SSE chunk: %w", err)
		}
		if chunk.Usage != nil {
			if chunk.Usage.PromptTokens > 0 {
				promptTokens = chunk.Usage.PromptTokens
			}
			if chunk.Usage.CompletionTokens > 0 {
				completionTokens = chunk.Usage.CompletionTokens
			}
		}
		if len(chunk.Choices) == 0 {
			continue
		}
		ch := chunk.Choices[0]
		delta := ch.Delta.Content
		if delta != "" {
			if !gotFirstDelta {
				ttftMs = float64(time.Since(start).Microseconds()) / 1000.0
				gotFirstDelta = true
			}
			deltaCount++
			out.WriteString(delta)
		}
		if emit != nil && (delta != "" || ch.FinishReason != "") {
			sc := enginekit.StreamChunk{
				Text:         delta,
				FinishReason: ch.FinishReason,
				Done:         ch.FinishReason != "",
			}
			if err := emit(sc); err != nil {
				return enginekit.DecodeResult{}, err
			}
		}
	}
	if err := scanner.Err(); err != nil {
		return enginekit.DecodeResult{}, fmt.Errorf("upstream: read SSE stream: %w", err)
	}

	elapsedMs := float64(time.Since(start).Microseconds()) / 1000.0
	if !gotFirstDelta {
		ttftMs = elapsedMs
	}

	text := out.String()
	tokens := completionTokens
	if tokens == 0 {
		tokens = deltaCount
	}
	if tokens == 0 && text != "" {
		tokens = estimateTokens(text)
	}
	tau := 0.0
	if tokens > 0 {
		tau = elapsedMs / float64(tokens)
	}

	return enginekit.DecodeResult{
		Tokens:       tokens,
		PromptTokens: promptTokens,
		Text:         text,
		TTFTMs:       ttftMs,
		TauMsPerTok:  tau,
	}, nil
}

func sha256Hex(s string) string {
	sum := sha256.Sum256([]byte(s))
	return hex.EncodeToString(sum[:])
}

func estimateTokens(s string) int {
	n := len(strings.Fields(s))
	if n == 0 && s != "" {
		return 1
	}
	return n
}
