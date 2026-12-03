package policy

import "strings"

// DefaultEOSOpenBlockGuardTokens is the maximum token count inside an open fence/tag
// for which an end-of-text token is kept as text rather than terminating the turn.
const DefaultEOSOpenBlockGuardTokens = 4

// EOSTokenAction describes how the guard handles an observed EOS/end-of-text token.
type EOSTokenAction string

const (
	EOSActionStop       EOSTokenAction = "stop"
	EOSActionKeepAsText EOSTokenAction = "keep_as_text"
)

// EOSGuardState captures the decoding state when an EOS/end-of-text token is encountered.
type EOSGuardState struct {
	InThinking              bool
	OpenFence               bool
	OpenTag                 bool
	TokensInOpenBlock       int
	MaxOpenBlockGuardTokens int // <= 0 defaults to DefaultEOSOpenBlockGuardTokens (4)
}

// EOSGuardDecision is the guard verdict for an EOS/end-of-text token.
type EOSGuardDecision struct {
	Action EOSTokenAction
	Reason string
}

// EvaluateEOSGuard keeps end-of-text as text when in thinking mode or when <= 4 tokens
// have been emitted inside an open markdown fence or XML-style tag.
func EvaluateEOSGuard(state EOSGuardState) EOSGuardDecision {
	if state.InThinking {
		return EOSGuardDecision{
			Action: EOSActionKeepAsText,
			Reason: "thinking_mode_active",
		}
	}

	limit := state.MaxOpenBlockGuardTokens
	if limit <= 0 {
		limit = DefaultEOSOpenBlockGuardTokens
	}

	if (state.OpenFence || state.OpenTag) && state.TokensInOpenBlock <= limit {
		return EOSGuardDecision{
			Action: EOSActionKeepAsText,
			Reason: "open_fence_or_tag_within_token_limit",
		}
	}

	return EOSGuardDecision{
		Action: EOSActionStop,
		Reason: "allow_end_of_turn",
	}
}

// HasOpenFenceOrTag detects unclosed triple-backtick fences or simple unclosed <tag> blocks.
func HasOpenFenceOrTag(text string) (openFence bool, openTag bool) {
	if strings.Count(text, "```")%2 == 1 {
		openFence = true
	}

	var stack []string
	i := 0
	for i < len(text) {
		lt := strings.IndexByte(text[i:], '<')
		if lt < 0 {
			break
		}
		start := i + lt
		gtRel := strings.IndexByte(text[start:], '>')
		if gtRel < 0 {
			break
		}
		tagBody := strings.TrimSpace(text[start+1 : start+gtRel])
		i = start + gtRel + 1

		if tagBody == "" || strings.HasPrefix(tagBody, "!") || strings.HasPrefix(tagBody, "?") || strings.HasSuffix(tagBody, "/") {
			continue
		}
		if strings.HasPrefix(tagBody, "/") {
			name := strings.Fields(tagBody[1:])
			if len(name) == 0 {
				continue
			}
			closeName := name[0]
			for idx := len(stack) - 1; idx >= 0; idx-- {
				if stack[idx] == closeName {
					stack = stack[:idx]
					break
				}
			}
			continue
		}
		fields := strings.Fields(tagBody)
		if len(fields) > 0 {
			stack = append(stack, fields[0])
		}
	}
	openTag = len(stack) > 0
	return openFence, openTag
}
