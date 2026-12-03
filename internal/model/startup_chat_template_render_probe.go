package model

import (
	"errors"
	"fmt"
	"strings"
)

// ChatProbeMessage represents a minimal chat message used by the startup template probe.
type ChatProbeMessage struct {
	Role    string
	Content string
}

// ChatTemplateRenderInput is passed to a ChatTemplateRenderer during startup probing.
type ChatTemplateRenderInput struct {
	Thinking bool
	Messages []ChatProbeMessage
}

// ChatTemplateRenderer renders a chat prompt for the given thinking mode and messages.
type ChatTemplateRenderer func(input ChatTemplateRenderInput) (string, error)

// ChatTemplateProbeResult captures the outcome of probing both thinking=false and thinking=true templates.
type ChatTemplateProbeResult struct {
	ThinkingOffOutput string
	ThinkingOnOutput  string
	ThinkingOffErr    error
	ThinkingOnErr     error
	Ready             bool
}

// ProbeStartupChatTemplates verifies that both thinking-off and thinking-on chat templates
// render cleanly and non-empty before allowing server startup.
func ProbeStartupChatTemplates(renderer ChatTemplateRenderer, messages []ChatProbeMessage) (ChatTemplateProbeResult, error) {
	if renderer == nil {
		return ChatTemplateProbeResult{}, errors.New("chat template startup probe refused start: renderer is nil")
	}

	probeMsgs := messages
	if len(probeMsgs) == 0 {
		probeMsgs = []ChatProbeMessage{{Role: "user", Content: "ping"}}
	}

	var res ChatTemplateProbeResult

	offOut, offErr := renderer(ChatTemplateRenderInput{Thinking: false, Messages: probeMsgs})
	if offErr == nil && strings.TrimSpace(offOut) == "" {
		offErr = errors.New("rendered empty output")
	}
	res.ThinkingOffOutput = offOut
	res.ThinkingOffErr = offErr

	onOut, onErr := renderer(ChatTemplateRenderInput{Thinking: true, Messages: probeMsgs})
	if onErr == nil && strings.TrimSpace(onOut) == "" {
		onErr = errors.New("rendered empty output")
	}
	res.ThinkingOnOutput = onOut
	res.ThinkingOnErr = onErr

	if offErr != nil || onErr != nil {
		var parts []string
		if offErr != nil {
			parts = append(parts, fmt.Sprintf("thinking=off (%v)", offErr))
		}
		if onErr != nil {
			parts = append(parts, fmt.Sprintf("thinking=on (%v)", onErr))
		}
		return res, fmt.Errorf("chat template startup probe refused start: %s", strings.Join(parts, "; "))
	}

	res.Ready = true
	return res, nil
}
