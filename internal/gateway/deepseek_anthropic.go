package gateway

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"sort"
	"strings"
	"time"

	"github.com/anthony-chaudhary/fak/internal/agent"
	"github.com/anthony-chaudhary/fak/internal/httptrust"
	"github.com/anthony-chaudhary/fak/internal/modelroute"
)

const DeepSeekAnthropicMessagesPath = "/v1/messages"

const DeepSeekAnthropicVersion = "2023-06-01"

const (
	DeepSeekAnthropicUnsupportedImage            = "DEEPSEEK_ANTHROPIC_UNSUPPORTED_IMAGE"
	DeepSeekAnthropicUnsupportedDocument         = "DEEPSEEK_ANTHROPIC_UNSUPPORTED_DOCUMENT"
	DeepSeekAnthropicUnsupportedRedactedThinking = "DEEPSEEK_ANTHROPIC_UNSUPPORTED_REDACTED_THINKING"
	DeepSeekAnthropicUnsupportedCodeExecution    = "DEEPSEEK_ANTHROPIC_UNSUPPORTED_CODE_EXECUTION"
	DeepSeekAnthropicUnsupportedMCP              = "DEEPSEEK_ANTHROPIC_UNSUPPORTED_MCP"
)

var deepSeekAnthropicUnsupportedBlocks = map[string]string{
	"image":             DeepSeekAnthropicUnsupportedImage,
	"document":          DeepSeekAnthropicUnsupportedDocument,
	"redacted_thinking": DeepSeekAnthropicUnsupportedRedactedThinking,
	"code_execution":    DeepSeekAnthropicUnsupportedCodeExecution,
	"server_tool_use":   DeepSeekAnthropicUnsupportedCodeExecution,
	"mcp_tool_use":      DeepSeekAnthropicUnsupportedMCP,
	"mcp_tool_result":   DeepSeekAnthropicUnsupportedMCP,
}

func DeepSeekAnthropicUnsupportedBlockReason(blockType string) (reason string, unsupported bool) {
	r, ok := deepSeekAnthropicUnsupportedBlocks[strings.ToLower(strings.TrimSpace(blockType))]
	return r, ok
}

type DeepSeekAnthropicModelSource string

const (
	DeepSeekAnthropicModelDirect       DeepSeekAnthropicModelSource = "direct"
	DeepSeekAnthropicModelClaudeMapped DeepSeekAnthropicModelSource = "claude-name-mapped:deepseek-coding-agents-guide"
)

func ResolveDeepSeekAnthropicModel(requested string) (model string, source DeepSeekAnthropicModelSource, has1M bool, err error) {
	norm := strings.ToLower(strings.TrimSpace(requested))
	if strings.HasSuffix(norm, "[1m]") {
		has1M = true
		norm = strings.TrimSpace(strings.TrimSuffix(norm, "[1m]"))
	}
	switch norm {
	case "":
		return "", "", has1M, fmt.Errorf("deepseek-anthropic: empty model id; name deepseek-v4-pro or deepseek-v4-flash explicitly")
	case modelroute.DeepSeekV4ProModel:
		return modelroute.DeepSeekV4ProModel, DeepSeekAnthropicModelDirect, has1M, nil
	case modelroute.DeepSeekV4FlashModel:
		return modelroute.DeepSeekV4FlashModel, DeepSeekAnthropicModelDirect, has1M, nil
	}
	switch {
	case strings.Contains(norm, "opus"), strings.Contains(norm, "sonnet"):
		return modelroute.DeepSeekV4ProModel, DeepSeekAnthropicModelClaudeMapped, has1M, nil
	case strings.Contains(norm, "haiku"):
		return modelroute.DeepSeekV4FlashModel, DeepSeekAnthropicModelClaudeMapped, has1M, nil
	}
	return "", "", has1M, fmt.Errorf("deepseek-anthropic: unroutable model %q; name deepseek-v4-pro/deepseek-v4-flash or a Claude opus/sonnet/haiku family (fak will not rely on DeepSeek's silent unknown-model→Flash fallback)", requested)
}

const (
	DeepSeekAnthropicEffortHigh = "high"
	DeepSeekAnthropicEffortMax  = "max"
)

var deepSeekAnthropicWireEfforts = []string{DeepSeekAnthropicEffortHigh, DeepSeekAnthropicEffortMax}

func ResolveDeepSeekAnthropicEffort(effort string) (string, error) {
	if strings.TrimSpace(effort) == "" {
		return "", nil
	}
	if tier := modelroute.SaturateEffort(effort, deepSeekAnthropicWireEfforts); tier != "" {
		return tier, nil
	}
	return "", fmt.Errorf("deepseek-anthropic: unknown output_config.effort %q; want a canonical effort tier (none/minimal/low/medium/high/xhigh/max), which is saturated to %q or %q", effort, DeepSeekAnthropicEffortHigh, DeepSeekAnthropicEffortMax)
}

func ValidateDeepSeekAnthropicEffort(effort string) error {
	_, err := ResolveDeepSeekAnthropicEffort(effort)
	return err
}

const DeepSeekAnthropicCacheControlProvenance = "provider-ignored"

func IsFakManagedCacheSaving() bool { return false }

type DeepSeekAnthropicProfile struct {
	BaseURL string
	APIKey  string
	Model   string
	Effort  string
}

func NewDeepSeekAnthropicProfile(apiKey, requestedModel, effort string) (DeepSeekAnthropicProfile, error) {
	model, _, has1M, err := ResolveDeepSeekAnthropicModel(requestedModel)
	if err != nil {
		return DeepSeekAnthropicProfile{}, err
	}
	wireEffort, err := ResolveDeepSeekAnthropicEffort(effort)
	if err != nil {
		return DeepSeekAnthropicProfile{}, err
	}
	wireModel := model
	if has1M {
		wireModel += "[1m]"
	}
	return DeepSeekAnthropicProfile{
		BaseURL: modelroute.DeepSeekAnthropicBaseURL,
		APIKey:  apiKey,
		Model:   wireModel,
		Effort:  wireEffort,
	}, nil
}

func (p DeepSeekAnthropicProfile) MessagesURL() string {
	base := p.BaseURL
	if base == "" {
		base = modelroute.DeepSeekAnthropicBaseURL
	}
	return strings.TrimRight(base, "/") + DeepSeekAnthropicMessagesPath
}

func (p DeepSeekAnthropicProfile) headers() map[string]string {
	h := map[string]string{
		"Content-Type":      "application/json",
		"anthropic-version": DeepSeekAnthropicVersion,
	}
	if p.APIKey != "" {
		h["x-api-key"] = p.APIKey
	}
	return h
}

type DeepSeekAnthropicBlock struct {
	Type string `json:"type"`
	Text string `json:"text,omitempty"`
}

// DeepSeekAnthropicMessage is one role-tagged message with its content blocks.
type DeepSeekAnthropicMessage struct {
	Role    string                   `json:"role"`
	Content []DeepSeekAnthropicBlock `json:"content"`
}

func FenceContentBlocks(messages []DeepSeekAnthropicMessage) error {
	seen := map[string]bool{}
	var refusals []string
	for _, m := range messages {
		for _, b := range m.Content {
			if reason, bad := DeepSeekAnthropicUnsupportedBlockReason(b.Type); bad {
				key := strings.ToLower(strings.TrimSpace(b.Type)) + " " + reason
				if !seen[key] {
					seen[key] = true
					refusals = append(refusals, fmt.Sprintf("%s(%s)", strings.ToLower(strings.TrimSpace(b.Type)), reason))
				}
			}
		}
	}
	if len(refusals) == 0 {
		return nil
	}
	sort.Strings(refusals)
	return fmt.Errorf("deepseek-anthropic: unsupported content block(s) refused: %s", strings.Join(refusals, ", "))
}

type deepSeekAnthropicWireRequest struct {
	Model     string                     `json:"model"`
	MaxTokens int                        `json:"max_tokens"`
	System    string                     `json:"system,omitempty"`
	Messages  []DeepSeekAnthropicMessage `json:"messages"`
	Thinking  *struct {
		Type string `json:"type"`
	} `json:"thinking,omitempty"`
	OutputConfig *struct {
		Effort string `json:"effort"`
	} `json:"output_config,omitempty"`
}

type DeepSeekAnthropicResponseBlock struct {
	Type      string `json:"type"`
	Text      string `json:"text,omitempty"`
	Thinking  string `json:"thinking,omitempty"`
	Signature string `json:"signature,omitempty"`
}

type DeepSeekAnthropicResponse struct {
	ID         string                           `json:"id"`
	Model      string                           `json:"model"`
	Role       string                           `json:"role"`
	Content    []DeepSeekAnthropicResponseBlock `json:"content"`
	StopReason string                           `json:"stop_reason"`
	Usage      struct {
		InputTokens           int `json:"input_tokens"`
		OutputTokens          int `json:"output_tokens"`
		PromptCacheHitTokens  int `json:"prompt_cache_hit_tokens"`
		PromptCacheMissTokens int `json:"prompt_cache_miss_tokens"`
	} `json:"usage"`
}

func (p DeepSeekAnthropicProfile) PostMessages(ctx context.Context, client *http.Client, system string, messages []DeepSeekAnthropicMessage, maxTokens int, thinking bool) (*DeepSeekAnthropicResponse, error) {
	if strings.TrimSpace(p.Model) == "" {
		return nil, fmt.Errorf("deepseek-anthropic: profile has no model; build it with NewDeepSeekAnthropicProfile")
	}
	wireEffort, err := ResolveDeepSeekAnthropicEffort(p.Effort)
	if err != nil {
		return nil, err
	}
	if err := FenceContentBlocks(messages); err != nil {
		return nil, err
	}
	body := deepSeekAnthropicWireRequest{
		Model:     p.Model,
		MaxTokens: maxTokens,
		System:    system,
		Messages:  messages,
	}
	if thinking {
		body.Thinking = &struct {
			Type string `json:"type"`
		}{Type: "enabled"}
	}
	if wireEffort != "" {
		body.OutputConfig = &struct {
			Effort string `json:"effort"`
		}{Effort: wireEffort}
	}
	raw, err := json.Marshal(body)
	if err != nil {
		return nil, fmt.Errorf("deepseek-anthropic: marshal request: %w", err)
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, p.MessagesURL(), bytes.NewReader(raw))
	if err != nil {
		return nil, fmt.Errorf("deepseek-anthropic: build request: %w", err)
	}
	for k, v := range p.headers() {
		req.Header.Set(k, v)
	}
	agent.ApplyTraceContext(req)
	if client == nil {
		client = httptrust.Client(durEnv("FAK_DEEPSEEK_ANTHROPIC_TIMEOUT_S", 120*time.Second))
	}
	resp, err := client.Do(req)
	if err != nil {
		return nil, fmt.Errorf("deepseek-anthropic: post: %w", err)
	}
	defer resp.Body.Close()
	payload, err := io.ReadAll(io.LimitReader(resp.Body, maxTranscriptBody))
	if err != nil {
		return nil, fmt.Errorf("deepseek-anthropic: read response: %w", err)
	}
	if resp.StatusCode != http.StatusOK {
		return nil, fmt.Errorf("deepseek-anthropic: upstream status %d: %s", resp.StatusCode, strings.TrimSpace(string(payload)))
	}
	var out DeepSeekAnthropicResponse
	if err := json.Unmarshal(payload, &out); err != nil {
		return nil, fmt.Errorf("deepseek-anthropic: decode response: %w", err)
	}
	return &out, nil
}

func ClaudeCodeDeepSeekEnv(requestedModel string) (map[string]string, error) {
	prof, err := NewDeepSeekAnthropicProfile("", requestedModel, "")
	if err != nil {
		return nil, err
	}
	return map[string]string{
		"ANTHROPIC_BASE_URL": modelroute.DeepSeekAnthropicBaseURL,
		"ANTHROPIC_MODEL":    prof.Model,
		"ANTHROPIC_API_KEY":  "$" + modelroute.DeepSeekAPIKeyEnv,
		"ANTHROPIC_AUTH_KEY": modelroute.DeepSeekAPIKeyEnv,
	}, nil
}

func ClaudeCodeDeepSeekRunbook(platform, requestedModel string) ([]string, error) {
	env, err := ClaudeCodeDeepSeekEnv(requestedModel)
	if err != nil {
		return nil, err
	}
	keys := make([]string, 0, len(env))
	for k := range env {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	var lines []string
	switch strings.ToLower(strings.TrimSpace(platform)) {
	case "unix", "linux", "macos", "darwin":
		for _, k := range keys {
			lines = append(lines, fmt.Sprintf("export %s=%s", k, env[k]))
		}
	case "windows", "powershell":
		for _, k := range keys {
			val := env[k]
			if strings.HasPrefix(val, "$") {
				val = "$env:" + strings.TrimPrefix(val, "$")
			}
			lines = append(lines, fmt.Sprintf("$env:%s = \"%s\"", k, val))
		}
	default:
		return nil, fmt.Errorf("deepseek-anthropic: unknown runbook platform %q; want \"unix\" or \"windows\"", platform)
	}
	return lines, nil
}
