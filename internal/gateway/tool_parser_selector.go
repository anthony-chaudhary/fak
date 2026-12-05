package gateway

import (
	"fmt"
	"sort"
	"strings"

	"github.com/anthony-chaudhary/fak/internal/agent"
)

// ToolCallParser parses model output text into prose plus structured tool calls.
type ToolCallParser func(content string, offered agent.OfferedTools) (string, []agent.ToolCall)

var toolCallParsers = map[string]ToolCallParser{
	"qwen3_coder": ParseQwenToolCalls,
}

func ResolveToolCallParser(name string) (ToolCallParser, error) {
	name = strings.TrimSpace(name)
	if name == "" {
		return ParseQwenToolCalls, nil
	}
	if p, ok := toolCallParsers[name]; ok {
		return p, nil
	}
	known := make([]string, 0, len(toolCallParsers))
	for k := range toolCallParsers {
		known = append(known, k)
	}
	sort.Strings(known)
	return nil, fmt.Errorf("unknown tool-call parser %q (known: %s)", name, strings.Join(known, ", "))
}

func ParseToolCallsNamed(name string, autoToolChoice bool, content string, offered agent.OfferedTools) (string, []agent.ToolCall, error) {
	p, err := ResolveToolCallParser(name)
	if err != nil {
		return "", nil, err
	}
	if !autoToolChoice {
		return content, nil, nil
	}
	prose, calls := p(content, offered)
	return prose, calls, nil
}
