package agent

import (
	"bytes"
	"encoding/json"
	"strings"
)

// Inkling-2 writes one block per tool call (renderInkling2Chat renders the same
// form for history):
//
//	<|message_model|>NAME<|content_invoke_tool_json|>{"name":"NAME","args":{...}}<|end_message|>
//
// The header and trailing <|end_message|> are optional on lift: a split turn may
// already have dropped them, and a stop on the end-of-turn marker can cut the
// final <|end_message|>. The JSON payload must still be complete.
func extractInkling2ToolBlocks(content string) []liftedBlock {
	lifted, _ := scanInkling2Blocks(content)
	return lifted
}

// stripRefusedInkling2Blocks removes invoke blocks that name a tool but are refused
// on lift, returning the remaining content and whether any block was removed.
func stripRefusedInkling2Blocks(content string) (string, bool) {
	_, refused := scanInkling2Blocks(content)
	if len(refused) == 0 {
		return content, false
	}
	var b strings.Builder
	last := 0
	for _, block := range refused {
		b.WriteString(content[last:block.start])
		last = block.end
	}
	b.WriteString(content[last:])
	return strings.TrimSpace(b.String()), true
}

// scanInkling2Blocks returns the lifted invoke blocks and the spans of the blocks
// that were refused (their call-shaped payload cannot lift). A payload that does not
// decode yet is neither: it is left for the truncation guard.
func scanInkling2Blocks(content string) (out []liftedBlock, refused []liftedBlock) {
	for cursor := 0; cursor < len(content); {
		rel := strings.Index(content[cursor:], inkling2InvokeToolJSON)
		if rel < 0 {
			break
		}
		marker := cursor + rel
		payloadStart := marker + len(inkling2InvokeToolJSON)
		start, headerName := inkling2CallHeader(content[cursor:marker])
		start += cursor

		dec := json.NewDecoder(strings.NewReader(content[payloadStart:]))
		var payload struct {
			Name      string          `json:"name"`
			Args      json.RawMessage `json:"args"`
			Arguments json.RawMessage `json:"arguments"`
			Function  *struct {
				Arguments json.RawMessage `json:"arguments"`
			} `json:"function"`
		}
		if err := dec.Decode(&payload); err != nil {
			cursor = payloadStart
			continue
		}
		end := payloadStart + int(dec.InputOffset())
		if tail := content[end:]; strings.HasPrefix(strings.TrimLeft(tail, " \t\r\n"), inkling2EndMessage) {
			end += strings.Index(tail, inkling2EndMessage) + len(inkling2EndMessage)
		}
		cursor = end

		name := strings.TrimSpace(payload.Name)
		if name == "" {
			name = headerName
		}
		// No example-prose gate: the invoke marker is a special token, so prose
		// such as "mock" or an "examples/" arg cannot fake or suppress a call.
		if name == "" || (headerName != "" && headerName != name) {
			refused = append(refused, liftedBlock{start: start, end: end})
			continue
		}
		// A payload with no argument key is refused rather than defaulted to {}:
		// the block stays in content so the drop guard flags it as malformed. An
		// explicit null is a present key and still lifts as {}.
		rawArgs := firstPresentJSON(payload.Args, payload.Arguments)
		if payload.Function != nil {
			rawArgs = firstPresentJSON(rawArgs, payload.Function.Arguments)
		}
		if rawArgs == nil {
			refused = append(refused, liftedBlock{start: start, end: end})
			continue
		}
		args := bytes.TrimSpace(rawArgs)
		if len(args) == 0 || bytes.Equal(args, []byte("null")) {
			args = []byte("{}")
		}
		var stringified string
		if args[0] == '"' && json.Unmarshal(args, &stringified) == nil {
			args = []byte(stringified)
		}
		out = append(out, liftedBlock{start: start, end: end, call: ToolCall{
			Type:     "function",
			Function: Func{Name: name, Arguments: string(args)},
		}})
	}
	return out, refused
}

// firstPresentJSON returns the first raw value that is neither empty nor JSON null,
// so a null alias never shadows a populated one. A null is returned only when no
// other alias carries a value: an explicit null still lifts as {}.
func firstPresentJSON(values ...json.RawMessage) json.RawMessage {
	var null json.RawMessage
	for _, v := range values {
		trimmed := bytes.TrimSpace(v)
		switch {
		case len(trimmed) == 0:
		case bytes.Equal(trimmed, []byte("null")):
			if null == nil {
				null = v
			}
		default:
			return v
		}
	}
	return null
}

// inkling2CallHeader finds the <|message_model|>NAME header that directly
// precedes an invoke marker, returning where the block starts and the name. With
// no header the block starts at the marker itself.
func inkling2CallHeader(before string) (int, string) {
	i := strings.LastIndex(before, inkling2RoleModel)
	if i < 0 {
		return len(before), ""
	}
	name := before[i+len(inkling2RoleModel):]
	if strings.Contains(name, "<|") || strings.ContainsAny(name, "\r\n") {
		return len(before), ""
	}
	return i, strings.TrimSpace(name)
}
