package gateway

import (
	"net/http"
	"strings"

	"github.com/anthony-chaudhary/fak/internal/agent"
)

func normalizeHarnessPrefix(messages []agent.Message, tools []agent.ToolDef) ([]agent.Message, []agent.ToolDef) {
	tools = CanonicalizeToolDefs(tools)

	head := 0
	for head < len(messages) && isStandingInstructionRole(messages[head].Role) {
		head++
	}
	if head == 0 {
		return messages, tools
	}
	anchor := -1
	for i := head; i < len(messages); i++ {
		if messages[i].Role == agent.RoleUser {
			anchor = i
			break
		}
	}

	var out []agent.Message
	ensureCopy := func() {
		if out == nil {
			out = append([]agent.Message(nil), messages...)
		}
	}
	var volatile []string
	for i := 0; i < head; i++ {
		content := stripLeadingBillingHeader(messages[i].Content)
		if anchor >= 0 {
			if cleaned, extracted := ExtractVolatileMetadata(content); len(extracted) > 0 {
				content = cleaned
				volatile = append(volatile, extracted...)
			}
		}
		if content != messages[i].Content {
			ensureCopy()
			out[i].Content = content
		}
	}
	if out == nil {
		return messages, tools
	}
	if len(volatile) > 0 {
		text := strings.Join(volatile, "\n")
		if strings.TrimSpace(out[anchor].Content) == "" {
			out[anchor].Content = text
		} else {
			out[anchor].Content = strings.TrimRight(out[anchor].Content, "\r\n") + "\n\n" + text
		}
	}
	return out, tools
}

func isStandingInstructionRole(role string) bool {
	return role == agent.RoleSystem || role == "developer"
}

func stripLeadingBillingHeader(s string) string {
	trimmed := strings.TrimLeft(s, " \t\r\n")
	first, rest, _ := strings.Cut(trimmed, "\n")
	if !agent.IsAnthropicBillingHeaderText(first) {
		return s
	}
	return strings.TrimLeft(rest, "\r\n")
}

func (s *Server) normalizeAnthropicHarnessPrefix(r *http.Request, req *agent.AnthropicMessagesRequest) {
	if chatRouteFromContext(r.Context()) == nil && s.anthropicPassthroughFor(req.Model) {
		return
	}
	req.Messages, req.Tools = normalizeHarnessPrefix(req.Messages, req.Tools)
}
