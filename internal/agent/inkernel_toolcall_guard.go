package agent

import (
	"encoding/json"
	"regexp"
	"strings"

	"github.com/anthony-chaudhary/fak/internal/abi"
)

// markInKernelDroppedToolCalls fails closed when no structured call survives the
// post-decode lift despite a tool-call marker. Only a final unclosed call cut off
// by the token budget is oversized; a closed but unparseable call is malformed.
func markInKernelDroppedToolCalls(comp *Completion, offered OfferedTools) {
	if comp == nil || len(comp.Message.ToolCalls) != 0 {
		return
	}
	if len(offered.names) == 0 {
		return
	}
	content := comp.Message.Content
	if _, rejected := liftTextToolCalls(comp.Message, offered); rejected {
		// Ignore recognized preserved blocks, but keep malformed neighboring
		// markers subject to the existing fail-closed guard.
		content = recognizedMarkupStripped(comp.Message)
	}
	opener, closer := -1, ""
	for _, marker := range toolCallMarkupOpeners {
		if i := lastCallOpener(content, marker); i > opener {
			opener, closer = i, marker.close
		}
	}
	if opener < 0 {
		return
	}
	comp.ToolCallsDropped = true
	// Forced-tool enforcement may already have classified this completion.
	if comp.ToolCallsDroppedReason != abi.ReasonNone {
		return
	}
	comp.ToolCallsDroppedReason = abi.ReasonMalformed
	if comp.FinishReason == "length" && strings.LastIndex(content, closer) < opener {
		comp.ToolCallsDroppedReason = abi.ReasonOversize
	}
}

// toolCallMarkupOpener is a call-opener marker. payload, when set, must match the
// text right after an unclosed opener for it to count as a call: a quoted marker in
// prose ("calls as <function=name> blocks") is followed by ordinary words instead.
type toolCallMarkupOpener struct {
	open, close string
	payload     *regexp.Regexp
}

// toolCallMarkupOpeners are the call-openers whose survival in content, after
// every recognized block is lifted or stripped, marks a dropped tool call.
var toolCallMarkupOpeners = []toolCallMarkupOpener{
	{"<tool_call>", "</tool_call>", regexp.MustCompile(`^\s*(\{|\[|$)`)},
	{"<function=", "</function>", regexp.MustCompile(`^[\w.:-]*>?\s*(<parameter=|</function>|$)`)},
	{inkling2InvokeToolJSON, inkling2EndMessage, nil},
	{deepSeekDSMLCallsOpen, "</" + deepSeekV41DSML + "tool_calls>", regexp.MustCompile(`^\s*(<` + regexp.QuoteMeta(deepSeekV41DSML) + `invoke|$)`)},
}

// lastCallOpener returns the index of the last occurrence of marker that is closed
// later in content or followed by its dialect's payload start, or -1.
func lastCallOpener(content string, marker toolCallMarkupOpener) int {
	end := len(content)
	for {
		i := strings.LastIndex(content[:end], marker.open)
		if i < 0 {
			return -1
		}
		after := content[i+len(marker.open):]
		if strings.Contains(after, marker.close) || marker.payload == nil || marker.payload.MatchString(after) {
			return i
		}
		end = i
	}
}

// normalizeInKernelToolCalls is the existing Complete tail, with an unknown-name
// refusal retained across forced-tool handling. The explicit forced fallback is
// otherwise unchanged and remains distinct from text lifting.
func normalizeInKernelToolCalls(comp *Completion, offered OfferedTools, choice json.RawMessage, tools []ToolDef, messages []Message) *Completion {
	comp = normalizeCompletionToolCalls(comp, offered)
	if comp == nil {
		return nil
	}
	if comp.ToolCallsDroppedReason != abi.ReasonUnknownTool && inKernelEffectiveToolName(choice, tools) != "" {
		comp = enforceForcedToolChoice(comp, choice, tools, messages)
	}
	normalizeIntegerSchemaArguments(comp, tools)
	markInKernelDroppedToolCalls(comp, offered)
	return comp
}
