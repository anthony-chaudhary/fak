package agent

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"regexp"
	"strings"
	"unicode/utf8"

	"github.com/anthony-chaudhary/fak/internal/abi"
	"github.com/anthony-chaudhary/fak/internal/strictjson"
)

// hermesToolCallRe matches a Hermes/Qwen-style tool call emitted as plain TEXT
// rather than through the provider's structured tool_calls channel:
//
//	<tool_call>{"name": "Bash", "arguments": {"command": "ls"}}</tool_call>
//
// Small local models (e.g. qwen2.5:1.5b) under a large multi-tool prompt
// intermittently fall back to this template instead of the structured field, and
// ollama's own parser only lifts the well-formed case — the rest lands in the
// content string. The capture group is the inner JSON object.
var hermesToolCallRe = regexp.MustCompile(`(?s)<tool_call>\s*(\{.*?\})\s*</tool_call>`)

// functionCallTagRe matches an XML-ish <function_call>{...}</function_call> block.
// Some shims (and a few fine-tunes) emit the OpenAI "function call" concept as a
// literal tag rather than the Hermes <tool_call> name. The payload is the same
// {"name","arguments"} / {"function":{...}} shape the Hermes extractor parses.
var functionCallTagRe = regexp.MustCompile(`(?s)<function_call>\s*(\{.*?\})\s*</function_call>`)

// llamaPythonTagRe matches Llama-3.1's <|python_tag|> tool-call template:
//
//	<|python_tag|>{"name": "Bash", "arguments": {"command": "ls"}}<|eom_id|>
//
// The JSON object runs to the first Llama control token (<|eom_id|>/<|eot_id|>)
// or to end-of-content if the model stopped without one. The capture group is the
// inner JSON; the trailing terminator (if present) is consumed so it is stripped
// from the content along with the call.
var llamaPythonTagRe = regexp.MustCompile(`(?s)<\|python_tag\|>\s*(\{.*?\})\s*(?:<\|eom_id\|>|<\|eot_id\|>|$)`)

// mistralToolCallsRe matches Mistral/Mixtral's [TOOL_CALLS][ ... ] template. The
// capture group is the JSON ARRAY of call objects (Mistral always emits an array,
// even for a single call), parsed by the array-aware extractor below.
var mistralToolCallsRe = regexp.MustCompile(`(?s)\[TOOL_CALLS\]\s*(\[.*\])`)

// fencedJSONRe matches a ```json … ```, ```tool_call … ```, or bare ``` … ``` fence.
// Group 1 captures the optional fence tag, and group 2 captures the fence body.
var fencedJSONRe = regexp.MustCompile("(?s)```(json|tool_call)?\\s*(\\{.*?\\}|\\[.*?\\])\\s*```")

// exampleProseRe matches prose phrases that introduce a tool call as an example
// rather than an executable instruction (#12042, #12067).
var exampleProseRe = regexp.MustCompile(`(?i)(?:here(?:'s|\s+is)\s+an?\s+example|for\s+example|\b(?:examples?|for\s+instance|illustrative|mock)\b|\b(?:sample\s+(?:tool\s+call|call|payload|request))\b|e\.g\.|eg\s*:)`)

// hermesToolCallPayload is the inner JSON of a text-embedded tool call. arguments
// is intentionally a RawMessage: models emit it as either a JSON object (Hermes)
// or an already-stringified JSON blob, and Func.Arguments wants the raw string.
type hermesToolCallPayload struct {
	Name      string          `json:"name"`
	Arguments json.RawMessage `json:"arguments"`
	Function  *Func           `json:"function"`
}

// liftedBlock is one tool call recovered from a span of content text: the
// [start,end) byte range the dialect occupied (stripped on lift) and the call it
// yields. Every dialect extractor returns these so the strip/assemble logic in
// LiftTextToolCalls is shared and identical across formats.
type liftedBlock struct {
	start int
	end   int
	call  ToolCall
}

// dialectExtractor finds every tool-call block of ONE text dialect in content and
// returns them in source order. It must be conservative: skip a malformed or
// nameless block (leave it in the text) rather than fabricate a call. A dialect
// that finds nothing returns nil.
type dialectExtractor struct {
	name               string
	extract            func(content string) []liftedBlock
	extractWithOffered func(content string, offered OfferedTools) []liftedBlock
}

func (d dialectExtractor) run(content string, offered OfferedTools) []liftedBlock {
	if d.extractWithOffered != nil {
		return d.extractWithOffered(content, offered)
	}
	if d.extract != nil {
		return d.extract(content)
	}
	return nil
}

// toolCallDialects is the ordered registry of text-form tool-call dialects the
// fallback recognizes. Precedence is by descending delimiter specificity:
// explicit-tag / bracketed / fenced dialects first (unambiguous), then bare JSON
// last (the most ambiguous — only when it is the ENTIRE content). The FIRST
// dialect that yields ≥1 valid block wins; we never mix dialects within one
// message, so an overlapping match (e.g. a Hermes tag whose inner JSON also looks
// like bare JSON) is lifted exactly once, by the more specific dialect.
var toolCallDialects = []dialectExtractor{
	{name: "deepseek_dsml", extract: extractDeepSeekDSMLBlocks},
	{name: "inkling2_invoke_tool_json", extract: extractInkling2ToolBlocks},
	{name: "ergo_ctrl", extract: extractErgoToolBlocks},
	{name: "hermes", extract: extractDelimited(hermesToolCallRe)},
	{name: "function_call_tag", extract: extractDelimited(functionCallTagRe)},
	{name: "llama_python_tag", extract: extractDelimited(llamaPythonTagRe)},
	{name: "mistral_tool_calls", extract: extractArrayDelimited(mistralToolCallsRe)},
	// Bare antl sits ahead of fenced/bare JSON because its inner <parameter> values
	// may themselves contain JSON that the more ambiguous dialects would misread.
	{name: "qwen_function_parameter", extractWithOffered: extractQwenFunctionBlocks},
	{name: "fenced_json", extract: extractFenced},
	{name: "bare_json", extract: extractBareJSON},
}

// OfferedTools is a request-owned snapshot of names offered before prompt pruning.
// Its zero value permits no text lifts. Structured provider calls are unaffected.
type OfferedTools struct {
	names      map[string]struct{}
	paramTypes map[string]map[string]string
	extension  func(string) bool
	observer   func(string, int)
}

func NewOfferedTools(tools []ToolDef) OfferedTools {
	o := OfferedTools{names: make(map[string]struct{}, len(tools))}
	for _, tool := range tools {
		name := tool.Function.Name
		if name == "" {
			continue
		}
		o.names[name] = struct{}{}
		if types := parameterTypes(tool.Function.Parameters); types != nil {
			if o.paramTypes == nil {
				o.paramTypes = make(map[string]map[string]string)
			}
			o.paramTypes[name] = types
		}
	}
	return o
}

// parameterTypes extracts per-parameter schema types from a tool's JSON Schema.
// A type may be a string or a string array; the first non-empty string wins.
func parameterTypes(raw json.RawMessage) map[string]string {
	if len(raw) == 0 {
		return nil
	}
	var schema struct {
		Properties map[string]struct {
			Type any `json:"type"`
		} `json:"properties"`
	}
	if err := json.Unmarshal(raw, &schema); err != nil {
		return nil
	}
	if len(schema.Properties) == 0 {
		return nil
	}
	types := make(map[string]string, len(schema.Properties))
	for name, prop := range schema.Properties {
		types[name] = schemaTypeString(prop.Type)
	}
	return types
}

func schemaTypeString(t any) string {
	switch v := t.(type) {
	case string:
		return v
	case []any:
		fallback := ""
		for _, item := range v {
			s, ok := item.(string)
			if !ok || s == "" {
				continue
			}
			if s != "null" {
				return s
			}
			if fallback == "" {
				fallback = s
			}
		}
		return fallback
	}
	return ""
}

func (o OfferedTools) paramType(toolName, paramName string) (string, bool) {
	types, ok := o.paramTypes[toolName]
	if !ok {
		return "", false
	}
	t, ok := types[paramName]
	if !ok {
		return "", true
	}
	return t, true
}

// WithLiftObserver returns a request-owned copy that observes successful text
// lifts. The callback receives the winning registry extractor name and accepted
// call count, never content, tool names, or arguments. It runs synchronously and
// must return promptly; callers synchronize any observer state shared by requests.
// A nil callback disables observation without changing tool admission or parsing.
func (o OfferedTools) WithLiftObserver(observer func(dialect string, liftedCalls int)) OfferedTools {
	o.observer = observer
	return o
}

type textToolLiftObserverKey struct{}

// WithTextToolLiftObserver opts this request context into text-lift observation
// by HTTP and native planners. The callback has the same contract as
// OfferedTools.WithLiftObserver. No observer is installed by default.
func WithTextToolLiftObserver(ctx context.Context, observer func(dialect string, liftedCalls int)) context.Context {
	return context.WithValue(ctx, textToolLiftObserverKey{}, observer)
}

type textToolExtensionKey struct{}

// WithTextToolExtension binds gateway-owned served-name/alias recognition to this
// call. It cannot authorize a lift when the planner received no offered names.
// The caller must capture an immutable request snapshot, not shared mutable data.
func WithTextToolExtension(ctx context.Context, extension func(string) bool) context.Context {
	return context.WithValue(ctx, textToolExtensionKey{}, extension)
}

func offeredToolsFor(ctx context.Context, tools []ToolDef) OfferedTools {
	o := NewOfferedTools(tools)
	o.extension, _ = ctx.Value(textToolExtensionKey{}).(func(string) bool)
	o.observer, _ = ctx.Value(textToolLiftObserverKey{}).(func(string, int))
	return o
}

func (o OfferedTools) allows(name string) bool {
	if len(o.names) == 0 {
		return false
	}
	if _, ok := o.names[name]; ok {
		return true
	}
	return o.extension != nil && o.extension(name)
}

// LiftTextToolCalls promotes recognized text calls only within the request's
// offered set. Unoffered blocks remain byte-identical, including wrapped Qwen
// blocks and mixed-name arrays. No structured call is filtered here.
func LiftTextToolCalls(m Message, offered OfferedTools) Message {
	m, _ = liftTextToolCallsObserved(m, offered)
	return m
}

// Keep parser probes side-effect-free: guard callers inspect rejected blocks
// without consuming a lift and must not emit successful-lift observations.
func liftTextToolCalls(m Message, offered OfferedTools) (Message, bool) {
	m, rejected, _ := liftTextToolCallsWithDialect(m, offered)
	return m, rejected
}

func liftTextToolCallsObserved(m Message, offered OfferedTools) (Message, bool) {
	m, rejected, dialect := liftTextToolCallsWithDialect(m, offered)
	if dialect != "" && offered.observer != nil {
		offered.observer(dialect, len(m.ToolCalls))
	}
	return m, rejected
}

func nextTextToolCallID() string {
	return MintToolCallID("call_text_")
}

// recognizedMarkupStripped returns the message content with every block a text
// dialect recognizes removed, whether or not its name is offered. Malformed
// neighbours stay byte-identical so callers can still fail closed on them.
func recognizedMarkupStripped(m Message) string {
	permissive := OfferedTools{names: map[string]struct{}{"_": {}}, extension: func(string) bool { return true }}
	return LiftTextToolCalls(m, permissive).Content
}

// rejectedToolNames returns the distinct tool names of the text-dialect calls in m that
// the offered catalog refuses. It parses without consuming or mutating anything.
func rejectedToolNames(m Message, offered OfferedTools) []string {
	content := normalizeQwenFunctionToolCalls(m.Content, offered)
	var blocks []liftedBlock
	for _, d := range toolCallDialects {
		if blocks = d.run(content, offered); len(blocks) > 0 {
			break
		}
	}
	var names []string
	seen := map[string]bool{}
	for _, block := range blocks {
		name := block.call.Function.Name
		if name == "" || seen[name] || offered.allows(name) {
			continue
		}
		seen[name] = true
		names = append(names, name)
	}
	return names
}

func liftTextToolCallsWithDialect(m Message, offered OfferedTools) (Message, bool, string) {
	if len(m.ToolCalls) > 0 || m.Content == "" {
		return m, false, ""
	}
	content := normalizeQwenFunctionToolCalls(m.Content, offered)
	var blocks []liftedBlock
	var dialect string
	for _, d := range toolCallDialects {
		if blocks = d.run(content, offered); len(blocks) > 0 {
			dialect = d.name
			break
		}
	}
	// Array extractors assign a full span to their first call and zero-width
	// spans at its end to the rest. Decide the entire group before stripping any
	// bytes, so an unoffered member cannot be erased by an offered sibling.
	var selected []liftedBlock
	rejected := false
	for i := 0; i < len(blocks); {
		end := i + 1
		for end < len(blocks) && blocks[end].start == blocks[i].end && blocks[end].end == blocks[i].end {
			end++
		}
		allowed := true
		for _, block := range blocks[i:end] {
			if !offered.allows(block.call.Function.Name) {
				allowed = false
				rejected = true
			}
		}
		if allowed {
			selected = append(selected, blocks[i:end]...)
		}
		i = end
	}
	if len(selected) == 0 {
		return m, rejected, ""
	}
	var calls []ToolCall
	var stripped strings.Builder
	last := 0
	for _, block := range selected {
		stripped.WriteString(content[last:block.start])
		last = block.end
		block.call.ID = nextTextToolCallID()
		calls = append(calls, block.call)
	}
	stripped.WriteString(content[last:])
	m.Content = strings.TrimSpace(stripped.String())
	m.ToolCalls = calls
	return m, rejected, dialect
}

// qwenFunctionParamRe locates Qwen's antl-style <function=name>…</function> block when
// it is emitted WITHOUT the <tool_call> wrapper. Qwen2.5-Coder-3B improvises exactly
// this shape as bare content under a tools-bearing prompt (issue #10600 captured
// `<function=bash>\n<parameter=command>…`); the wrapper-presence gate in
// normalizeQwenFunctionToolCalls never sees it there, so the call stayed text and never
// reached adjudication. parseQwenFunctionToolCall stays the authority on whether a
// located block is well-formed; a malformed one is left in the content untouched.
var qwenFunctionParamRe = regexp.MustCompile(`(?s)<function=[^>]*>.*?</function>`)

// extractQwenFunctionBlocks lifts bare <function=name><parameter=key>value blocks into
// structured calls. The wrapped form never reaches here: normalizeQwenFunctionToolCalls
// has already rewritten it into the hermes JSON form, and both paths share one parser,
// so a block malformed for one is malformed for the other (no double-lift, no husk).
func extractQwenFunctionBlocks(content string, offered OfferedTools) []liftedBlock {
	matches := qwenFunctionParamRe.FindAllStringSubmatchIndex(content, -1)
	if len(matches) == 0 {
		return nil
	}
	var blocks []liftedBlock
	for _, loc := range matches {
		if isPrecededByExampleProse(content[:loc[0]]) {
			continue
		}
		name, args, ok := parseQwenFunctionToolCall(content[loc[0]:loc[1]], offered)
		if !ok {
			continue
		}
		encoded, err := json.Marshal(args)
		if err != nil {
			continue
		}
		blocks = append(blocks, liftedBlock{
			start: loc[0],
			end:   loc[1],
			call:  ToolCall{Type: "function", Function: Func{Name: name, Arguments: string(encoded)}},
		})
	}
	return blocks
}

// liftPayload parses one inner JSON object as a {"name","arguments"} or
// {"function":{...}} tool call, applying the conservative posture shared by every
// dialect: a malformed or nameless payload yields ok=false (the caller leaves the
// block in the text rather than fabricate a call).

func normalizeQwenFunctionToolCalls(content string, offered OfferedTools) string {
	const open, close = "<tool_call>", "</tool_call>"
	var out strings.Builder
	for cursor := 0; cursor < len(content); {
		startRel := strings.Index(content[cursor:], open)
		if startRel < 0 {
			out.WriteString(content[cursor:])
			break
		}
		start := cursor + startRel
		out.WriteString(content[cursor:start])
		endRel := strings.Index(content[start+len(open):], close)
		if endRel < 0 {
			out.WriteString(content[start:])
			break
		}
		end := start + len(open) + endRel + len(close)
		block := content[start:end]
		if isPrecededByExampleProse(content[:start]) {
			out.WriteString(block)
			cursor = end
			continue
		}
		if name, args, ok := parseQwenFunctionToolCall(block, offered); ok && offered.allows(name) {
			encoded, _ := json.Marshal(struct {
				Name      string         `json:"name"`
				Arguments map[string]any `json:"arguments"`
			}{name, args})
			out.WriteString(open + "\n" + string(encoded) + "\n" + close)
		} else {
			out.WriteString(block)
		}
		cursor = end
	}
	return out.String()
}

func parseQwenFunctionToolCall(block string, offered OfferedTools) (string, map[string]any, bool) {
	fnStart := strings.Index(block, "<function=")
	if fnStart < 0 {
		return "", nil, false
	}
	nameEndRel := strings.Index(block[fnStart:], ">")
	if nameEndRel < 0 {
		return "", nil, false
	}
	nameEnd := fnStart + nameEndRel
	name := strings.TrimSpace(block[fnStart+len("<function=") : nameEnd])
	fnCloseRel := strings.Index(block[nameEnd+1:], "</function>")
	if name == "" || fnCloseRel < 0 {
		return "", nil, false
	}
	body := block[nameEnd+1 : nameEnd+1+fnCloseRel]
	args := map[string]any{}
	for {
		trimmed := strings.TrimSpace(body)
		if trimmed == "" {
			break
		}
		key, value, rest, ok := nextQwenParameter(trimmed, name, offered)
		if !ok {
			// Non-empty body we cannot parse: fail closed instead of fabricating {}.
			return "", nil, false
		}
		args[key] = value
		body = rest
	}
	return name, args, true
}

func stripQwenParamWrapperNewlines(s string) string {
	if strings.HasPrefix(s, "\r\n") {
		s = s[2:]
	} else if strings.HasPrefix(s, "\n") {
		s = s[1:]
	}
	if strings.HasSuffix(s, "\r\n") {
		s = s[:len(s)-2]
	} else if strings.HasSuffix(s, "\n") {
		s = s[:len(s)-1]
	}
	return s
}

func nextQwenParameter(body, toolName string, offered OfferedTools) (key string, value any, rest string, ok bool) {
	if !strings.HasPrefix(body, "<") {
		return "", nil, "", false
	}
	tagEnd := strings.Index(body, ">")
	if tagEnd < 0 {
		return "", nil, "", false
	}
	tag := strings.TrimSpace(body[1:tagEnd])
	canonical := strings.HasPrefix(tag, "parameter=")
	if canonical {
		key = strings.TrimSpace(strings.TrimPrefix(tag, "parameter="))
	} else {
		key = tag
	}
	if key == "" || strings.ContainsAny(key, " /<=") || key == "function" || key == "tool_call" || key == "parameter" {
		return "", nil, "", false
	}
	after := body[tagEnd+1:]
	valueEnd, closeLen := -1, 0
	if canonical {
		// A canonical open closes on </parameter> so a value may itself contain
		// </KEY> (XML/HTML content); </KEY> is only the fallback closer.
		if i := strings.Index(after, "</parameter>"); i >= 0 {
			valueEnd, closeLen = i, len("</parameter>")
		} else if i := strings.Index(after, "</"+key+">"); i >= 0 {
			valueEnd, closeLen = i, len("</"+key+">")
		}
	} else {
		for _, c := range []string{"</parameter>", "</" + key + ">"} {
			if i := strings.Index(after, c); i >= 0 && (valueEnd < 0 || i < valueEnd) {
				valueEnd, closeLen = i, len(c)
			}
		}
	}
	if valueEnd < 0 {
		return "", nil, "", false
	}
	raw := stripQwenParamWrapperNewlines(after[:valueEnd])
	paramType, hasSchema := offered.paramType(toolName, key)
	if hasSchema && (paramType == "" || paramType == "string") {
		value = raw
	} else if json.Unmarshal([]byte(strings.TrimSpace(raw)), &value) != nil {
		value = raw
	}
	return key, value, after[valueEnd+closeLen:], true
}

func liftPayload(inner string) (ToolCall, bool) {
	var p hermesToolCallPayload
	if err := json.Unmarshal([]byte(inner), &p); err != nil {
		return ToolCall{}, false
	}
	name := p.Name
	args := normalizeToolArguments(p.Arguments)
	if name == "" && p.Function != nil {
		name = p.Function.Name
		args = p.Function.Arguments
		if strings.TrimSpace(args) == "" {
			args = "{}"
		}
	}
	if name == "" {
		return ToolCall{}, false
	}
	return ToolCall{Type: "function", Function: Func{Name: name, Arguments: args}}, true
}

// extractDelimited builds an extractor for a dialect whose regex captures ONE
// inner JSON object per match (Hermes, function_call tag, Llama python_tag). The
// stripped span is the whole match (group 0), so the delimiters go with the call.
func extractDelimited(re *regexp.Regexp) func(string) []liftedBlock {
	return func(content string) []liftedBlock {
		matches := re.FindAllStringSubmatchIndex(content, -1)
		if len(matches) == 0 {
			return nil
		}
		var blocks []liftedBlock
		for _, loc := range matches {
			if isPrecededByExampleProse(content[:loc[0]]) {
				continue
			}
			blocks = appendLiftedSpan(blocks, content[loc[2]:loc[3]], loc[0], loc[1])
		}
		return blocks
	}
}

// appendLiftedSpan lifts payload (the inner JSON of one match) into a name-bearing call and,
// on success, appends a liftedBlock covering the whole match span [start,end); a non-liftable
// payload is left untouched. Shared by the delimited and fenced single-object extractors.
func appendLiftedSpan(blocks []liftedBlock, payload string, start, end int) []liftedBlock {
	call, ok := liftClosedPayload(payload)
	if !ok {
		return blocks
	}
	return append(blocks, liftedBlock{start: start, end: end, call: call})
}

func liftClosedPayload(payload string) (ToolCall, bool) {
	if call, ok := liftPayload(payload); ok {
		return call, true
	}
	repaired, ok := strictjson.RepairClosedJSON([]byte(payload))
	if !ok {
		return ToolCall{}, false
	}
	return liftPayload(string(repaired))
}

func decodeClosedPayloadArray(payload string) ([]json.RawMessage, bool) {
	var raws []json.RawMessage
	if err := json.Unmarshal([]byte(payload), &raws); err == nil {
		return raws, true
	}
	repaired, ok := strictjson.RepairClosedJSON([]byte(payload))
	if !ok || json.Unmarshal(repaired, &raws) != nil {
		return nil, false
	}
	return raws, true
}

// extractArrayDelimited builds an extractor for a dialect whose regex captures a
// JSON ARRAY of call objects in one match (Mistral [TOOL_CALLS][...]). The whole
// match is stripped; every well-formed array element becomes a call, malformed or
// nameless elements are skipped. If NO element is liftable the whole block is left
// untouched (don't strip a [TOOL_CALLS] marker we couldn't actually parse).
func extractArrayDelimited(re *regexp.Regexp) func(string) []liftedBlock {
	return func(content string) []liftedBlock {
		loc := re.FindStringSubmatchIndex(content)
		if loc == nil {
			return nil
		}
		if isPrecededByExampleProse(content[:loc[0]]) {
			return nil
		}
		raws, ok := decodeClosedPayloadArray(content[loc[2]:loc[3]])
		if !ok {
			return nil
		}
		return arrayLiftedBlocks(raws, loc[0], loc[1])
	}
}

// arrayLiftedBlocks lifts a JSON array of call objects into liftedBlocks that all
// collapse to a single stripped span [start,end): the first liftable element carries
// the full span so the array marker is stripped exactly once, every later element is a
// zero-width block at end so it adds no further strip range. Nameless / malformed
// elements are skipped; nil when none lift. Shared by the [TOOL_CALLS], fenced, and
// bare-JSON array paths.
func arrayLiftedBlocks(raws []json.RawMessage, start, end int) []liftedBlock {
	var blocks []liftedBlock
	for _, raw := range raws {
		call, ok := liftPayload(string(raw))
		if !ok {
			continue
		}
		if len(blocks) == 0 {
			blocks = append(blocks, liftedBlock{start: start, end: end, call: call})
		} else {
			blocks = append(blocks, liftedBlock{start: end, end: end, call: call})
		}
	}
	return blocks
}

var precedingBlockTerminators = []string{
	"```",
	"</tool_call>",
	"</function_call>",
	"</function>",
	"<|eom_id|>",
	"<|eot_id|>",
}

// isPrecededByExampleProse reports whether the preceding text indicates the following
// tool call block is an illustrative example rather than an intended execution (#12042, #12067).
func isPrecededByExampleProse(preceding string) bool {
	lastEnd := -1
	for _, term := range precedingBlockTerminators {
		if idx := strings.LastIndex(preceding, term); idx >= 0 {
			end := idx + len(term)
			if end > lastEnd {
				lastEnd = end
			}
		}
	}
	if lastEnd >= 0 {
		preceding = preceding[lastEnd:]
	}
	return exampleProseRe.MatchString(preceding)
}

// extractFenced lifts a tool call emitted inside a ```json … ```, ```tool_call … ```,
// or bare ``` … ``` fence. A fence body is lifted ONLY when it parses as a name-bearing
// tool-call object (or an array of them). If the fence tag is not "tool_call" and the
// preceding text is example prose, the block is left as content text (#12042).
// The whole fence (group 0) is stripped when lifted.
func extractFenced(content string) []liftedBlock {
	matches := fencedJSONRe.FindAllStringSubmatchIndex(content, -1)
	if len(matches) == 0 {
		return nil
	}
	var blocks []liftedBlock
	for _, loc := range matches {
		tag := ""
		if loc[2] >= 0 && loc[3] >= 0 {
			tag = content[loc[2]:loc[3]]
		}
		if tag != "tool_call" && isPrecededByExampleProse(content[:loc[0]]) {
			continue
		}
		body := strings.TrimSpace(content[loc[4]:loc[5]])
		if strings.HasPrefix(body, "[") {
			raws, ok := decodeClosedPayloadArray(body)
			if !ok {
				continue
			}
			blocks = append(blocks, arrayLiftedBlocks(raws, loc[0], loc[1])...)
			continue
		}
		blocks = appendLiftedSpan(blocks, body, loc[0], loc[1])
	}
	return blocks
}

// extractBareJSON lifts a tool call when the ENTIRE trimmed content is a single
// JSON tool-call object (or array of them) with no delimiter at all. This is the
// most ambiguous dialect, so it is gated hardest: it fires only when the whole
// message is the JSON (a model that emitted a call as its complete answer), never
// on JSON embedded in prose — that would risk lifting an example the model is
// merely discussing. On a lift the whole content is consumed.
func extractBareJSON(content string) []liftedBlock {
	trimmed := strings.TrimSpace(content)
	if trimmed == "" {
		return nil
	}
	start := strings.Index(content, trimmed[:1])
	end := start + len(trimmed)
	if strings.HasPrefix(trimmed, "[") {
		var raws []json.RawMessage
		if err := json.Unmarshal([]byte(trimmed), &raws); err != nil {
			return nil
		}
		return arrayLiftedBlocks(raws, start, end)
	}
	if !strings.HasPrefix(trimmed, "{") {
		return nil
	}
	call, ok := liftPayload(trimmed)
	if !ok {
		return nil
	}
	return []liftedBlock{{start: start, end: end, call: call}}
}

// stripUnofferedTextBlocks removes text-dialect call blocks whose names are not
// offered from a turn that already carries structured calls. liftTextToolCallsWithDialect
// skips such turns, so without this the refused call markup would reach the client
// beside the surviving call. Offered blocks and all other prose stay as they are.
func stripUnofferedTextBlocks(content string, offered OfferedTools) string {
	if content == "" || len(offered.names) == 0 {
		return content
	}
	var blocks []liftedBlock
	for _, d := range toolCallDialects {
		if blocks = d.run(content, offered); len(blocks) > 0 {
			break
		}
	}
	// An array group (full span on its first member, zero-width spans after) is
	// rejected as a unit by the lift, so any unoffered member strips the whole span.
	var out strings.Builder
	last, removed := 0, false
	for i := 0; i < len(blocks); {
		end := i + 1
		for end < len(blocks) && blocks[end].start == blocks[i].end && blocks[end].end == blocks[i].end {
			end++
		}
		group := blocks[i:end]
		i = end
		unoffered := false
		for _, b := range group {
			if !offered.allows(b.call.Function.Name) {
				unoffered = true
			}
		}
		if !unoffered || group[0].start < last {
			continue
		}
		out.WriteString(content[last:group[0].start])
		last = group[0].end
		removed = true
	}
	if !removed {
		return content
	}
	out.WriteString(content[last:])
	return strings.TrimSpace(out.String())
}

func normalizeCompletionToolCalls(comp *Completion, offered OfferedTools) *Completion {
	if comp == nil {
		return nil
	}
	// The upstream's RAW finish reason, before we possibly rewrite it below. If it
	// announced tool calls but none survive parsing + the text-lift fallback, that
	// is a conformance failure, not an empty turn (see Completion.ToolCallsDropped).
	rawClaimedToolCalls := finishReasonClaimsToolCalls(comp.FinishReason)

	var rejected bool
	comp.Message, rejected = liftTextToolCallsObserved(comp.Message, offered)
	if len(comp.Message.ToolCalls) > 0 {
		comp.Message.Content = stripUnofferedTextBlocks(comp.Message.Content, offered)
	}
	normalizeToolCallFields(&comp.Message)
	// A refused block (named, but no argument key) is a malformed call whatever the
	// finish reason, so its control-token text does not ship as the final answer.
	refused := false
	if len(comp.Message.ToolCalls) == 0 && len(offered.names) > 0 {
		comp.Message.Content, refused = stripRefusedInkling2Blocks(comp.Message.Content)
	}
	if len(comp.Message.ToolCalls) > 0 {
		if comp.FinishReason != "length" && comp.FinishReason != "content_filter" {
			comp.FinishReason = "tool_calls"
		}
	} else if rawClaimedToolCalls || (rejected && len(offered.names) > 0) || refused {
		// An unoffered call is a refusal whatever the finish reason, so its
		// control-token text does not ship as the final answer. With no tools
		// offered the text is ordinary content and stays as is.
		comp.ToolCallsDropped = true
		if rejected {
			comp.ToolCallsDroppedReason = abi.ReasonUnknownTool
			comp.ToolCallsDroppedNames = rejectedToolNames(comp.Message, offered)
			if len(offered.names) > 0 {
				comp.Message.Content = recognizedMarkupStripped(comp.Message)
			}
		} else if refused {
			comp.ToolCallsDroppedReason = abi.ReasonMalformed
		}
	}
	return comp
}

func normalizeCompletionFields(comp *Completion) *Completion {
	if comp == nil {
		return nil
	}
	normalizeToolCallFields(&comp.Message)
	if len(comp.Message.ToolCalls) > 0 && comp.FinishReason != "length" && comp.FinishReason != "content_filter" {
		comp.FinishReason = "tool_calls"
	}
	return comp
}

// NormalizeStreamedToolCalls applies the streamed-completion tool-call
// normalization a streamed turn needs before its calls render anywhere:
// empty or duplicate call ids mint unique call_fak_ ids, blank types default
// to "function", and a surviving tool call rewrites the finish reason to
// "tool_calls" (length/content_filter preserved). The planner applies the same
// normalization on its own streaming path; exported for wire-translation
// callers that assemble completions without a planner (pkg/anthropicbridge),
// so a non-conformant upstream that omits tool_calls[].id still yields a
// tool_use block the client can answer. The text-lift fallback
// (liftTextToolCallsObserved) stays planner-owned: it needs the offered-tools
// set and is in-fak repair machinery.
func NormalizeStreamedToolCalls(comp *Completion) *Completion {
	return normalizeCompletionFields(comp)
}

// finishReasonClaimsToolCalls reports whether a raw OpenAI-family finish_reason
// indicates the model intended to call a tool. Both the modern "tool_calls" and
// the legacy "function_call" forms count; matching is case/space-insensitive so a
// provider variant ("Tool_Calls", " tool_calls ") is still recognized.
func finishReasonClaimsToolCalls(raw string) bool {
	switch strings.ToLower(strings.TrimSpace(raw)) {
	case "tool_calls", "function_call":
		return true
	}
	return false
}

func normalizeToolCallFields(m *Message) {
	if m == nil || len(m.ToolCalls) == 0 {
		return
	}
	used := make(map[string]bool, len(m.ToolCalls))
	first := make(map[string]bool, len(m.ToolCalls))
	for _, tc := range m.ToolCalls {
		id := strings.TrimSpace(tc.ID)
		if id != "" {
			used[id] = true
		}
	}
	for i := range m.ToolCalls {
		tc := &m.ToolCalls[i]
		id := strings.TrimSpace(tc.ID)
		switch {
		case id == "":
			tc.ID = nextGeneratedToolCallID(i, used)
		case first[id]:
			tc.ID = nextGeneratedToolCallID(i, used)
		default:
			first[id] = true
		}
		used[tc.ID] = true
		if strings.TrimSpace(tc.Type) == "" {
			tc.Type = "function"
		}
	}
}

func nextGeneratedToolCallID(_ int, used map[string]bool) string {
	for {
		id := MintToolCallID("call_fak_")
		if !used[id] {
			return id
		}
	}
}

// normalizeToolArguments renders the inner `arguments` value as the raw JSON string
// Func.Arguments expects. A JSON object stays as compact JSON; an already-quoted
// JSON string is unquoted to its underlying value (so {"arguments":"{\"x\":1}"}
// and {"arguments":{"x":1}} both yield `{"x":1}`). Anything else is passed through
// as-is. An empty/absent value becomes "{}".
func normalizeToolArguments(raw json.RawMessage) string {
	s := strings.TrimSpace(string(raw))
	if s == "" || s == "null" {
		return "{}"
	}
	if strings.HasPrefix(s, "\"") {
		var unquoted string
		if err := json.Unmarshal(raw, &unquoted); err == nil {
			return unquoted
		}
	}
	return s
}

// call's arguments are cut off by the output budget and cannot be repaired,
// feed back a synthetic "cut off — split the call" input instead of treating
// the turn as a final answer, and treat length/content-filter finishes as
// errors. The lift path above already refuses to fabricate calls from unclosed
// payloads (liftClosedPayload fails on them by construction, because
// strictjson.RepairClosedJSON never salvages an unclosed value); this section
// adds the typed SIGNAL for that case so a completion loop can recognize the
// unrepaired husk and re-prompt with the split-the-call instruction.

// ErrTruncatedToolCall is the closed contract for a tool call whose arguments
// were cut off by an output-limit finish reason ("length"/"content_filter")
// and could not be repaired into a complete payload. Callers match it with
// errors.Is; the prose is not part of the API.
var ErrTruncatedToolCall = errors.New("agent: tool call truncated by output limit and unrepaired")

// fragmentCap bounds the raw partial payload carried in a signal. The fragment
// is evidence for logging and re-prompting, not a replay buffer; it may end
// mid-rune at the cap.
const fragmentCap = 1024

// TruncatedToolCallSignal records one unrepaired truncated tool call observed
// on a completion that ended in an output-limit finish. ToolName is best
// effort ("" when the partial payload names no tool), FinishReason is
// normalized to "length" or "content_filter", Fragment is the raw partial
// payload capped at fragmentCap bytes, PayloadBytes is the length of the full
// unclosed payload before that cap, and OutputTokens is the provider-reported
// completion token count when available (0 otherwise).
type TruncatedToolCallSignal struct {
	ToolName     string
	FinishReason string
	Fragment     string
	PayloadBytes int
	OutputTokens int
}

// TruncatedToolCall inspects a completion for a tool call whose arguments ran
// out of room before the block closed and could not be repaired. It fires only
// when BOTH hold:
//
//   - the raw finish reason is an output-limit stop ("length" or
//     "content_filter", case/space-insensitive): those finishes mark a turn
//     that must never be treated as a final answer;
//   - the content carries a tool-call opening whose payload did not close:
//     neither valid JSON nor repairable by strictjson.RepairClosedJSON (which
//     refuses unclosed values by construction).
//
// A CLOSED payload that merely fails to lift (unoffered name, example prose,
// non-tool JSON) is not truncation and yields no signal. Structured calls win:
// a completion that already carries ToolCalls reports none. On detection it
// returns the signal and ErrTruncatedToolCall; otherwise the zero signal and
// nil.
func TruncatedToolCall(comp *Completion) (TruncatedToolCallSignal, error) {
	if comp == nil {
		return TruncatedToolCallSignal{}, nil
	}
	finish := strings.ToLower(strings.TrimSpace(comp.FinishReason))
	if finish != "length" && finish != "content_filter" {
		return TruncatedToolCallSignal{}, nil
	}
	if len(comp.Message.ToolCalls) > 0 {
		return TruncatedToolCallSignal{}, nil
	}
	content := comp.Message.Content
	if content == "" {
		return TruncatedToolCallSignal{}, nil
	}
	block, ok := findTruncatedToolCallBlock(content)
	if !ok {
		return TruncatedToolCallSignal{}, nil
	}
	return TruncatedToolCallSignal{
		ToolName:     block.name,
		FinishReason: finish,
		Fragment:     capFragment(block.payload),
		PayloadBytes: len(content) - block.start,
		OutputTokens: comp.Usage.CompletionTokens,
	}, ErrTruncatedToolCall
}

// truncationCause is the closed classification that selects the corrective
// wording for an unrepaired truncated call.
type truncationCause int

const (
	// truncationPreambleHeavy: an output-limit cut where the call itself is a
	// small part of the budget, so the tokens went to text or reasoning first.
	truncationPreambleHeavy truncationCause = iota
	// truncationArgsHeavy: an output-limit cut where the call is roughly half or
	// more of the budget (about 4 bytes per token), so it must be split.
	truncationArgsHeavy
	// truncationContentFilter: the provider stopped the call for content, not size.
	truncationContentFilter
)

// classifyTruncation picks the feedback class for a signal. A content-filter stop
// is never a size problem. For a length stop, the call is args-heavy when it has no
// token count or its payload is at least twice the token budget in bytes.
func classifyTruncation(s TruncatedToolCallSignal) truncationCause {
	if s.FinishReason == "content_filter" {
		return truncationContentFilter
	}
	if s.OutputTokens == 0 || s.PayloadBytes >= 2*s.OutputTokens {
		return truncationArgsHeavy
	}
	return truncationPreambleHeavy
}

// Feedback renders the synthetic input fed back to the model instead of
// treating the truncated turn as a final answer. The wording is closed: one of
// three fixed texts is chosen by classifyTruncation, and only the recovered tool
// name and token count vary.
func (s TruncatedToolCallSignal) Feedback() Message {
	cause := classifyTruncation(s)
	var b strings.Builder
	if cause == truncationContentFilter {
		b.WriteString("Your tool call was stopped by the provider's content filter (finish_reason=content_filter)")
	} else {
		b.WriteString("Your tool call was cut off at the output limit (finish_reason=")
		b.WriteString(s.FinishReason)
		b.WriteString(")")
		if s.OutputTokens > 0 {
			fmt.Fprintf(&b, " after %d tokens", s.OutputTokens)
		}
	}
	if s.ToolName != "" {
		fmt.Fprintf(&b, "; the %q arguments could not be completed", s.ToolName)
	}
	switch cause {
	case truncationContentFilter:
		b.WriteString(". They cannot be repaired. This is not an output-size problem. Do not resend the same content: change it or take a different step.")
	case truncationArgsHeavy:
		b.WriteString(". They cannot be repaired, and the output limit will not be raised, so resending the same call will be cut off again. Split the call into smaller calls: send the first part of a large file or edit now and the rest in follow-up calls, each well under the limit.")
	default:
		b.WriteString(". They cannot be repaired. Much of that budget went to text or reasoning before the call. Send the tool call first with no preamble, and split it only if it is still too large.")
	}
	if cause != truncationContentFilter && isFileMutationToolName(s.ToolName) {
		b.WriteString(" Make a smaller, targeted Edit hunk.")
	}
	return Message{Role: RoleUser, Content: b.String()}
}

func isFileMutationToolName(name string) bool {
	switch strings.ToLower(strings.TrimSpace(name)) {
	case "edit", "write", "edit_file", "write_file":
		return true
	default:
		return false
	}
}

// truncationMarkerFmt states how many payload bytes elideTruncatedToolCall dropped.
const truncationMarkerFmt = "\n[tool call cut off: %d more bytes omitted]"

// elideTruncatedToolCall shortens the unrepaired tail of content so the retry does
// not replay a dead cut-off call in full. The tail runs from the payload start to
// end of content, including any trailing whitespace and any closer-like literal
// inside the payload. It is cut to at most fragmentCap bytes (backed off to a UTF-8
// rune boundary) and followed by a marker stating the omitted byte count.
// Everything before the payload is kept byte-for-byte. Content with no truncated
// block, or a tail no longer than fragmentCap, is returned unchanged.
func elideTruncatedToolCall(content string) string {
	block, ok := findTruncatedToolCallBlock(content)
	if !ok {
		return content
	}
	tail := content[block.start:]
	if len(tail) <= fragmentCap {
		return content
	}
	keep := fragmentCap
	for keep > 0 && !utf8.RuneStart(tail[keep]) {
		keep--
	}
	return content[:block.start] + tail[:keep] + fmt.Sprintf(truncationMarkerFmt, len(tail)-keep)
}

// truncatedBlock is one tool-call span in content that opened but did not
// close: the dialect marker was recognized, yet the payload after it is not a
// closed value.
type truncatedBlock struct {
	name    string
	payload string
	// start is the byte offset in content where the unclosed payload begins; content[start:]
	// is the full dead tail, which may be longer than payload (a closer-like literal cuts
	// payload short, and trailing whitespace is trimmed from it).
	start int
}

// truncationDialect names one text tool-call dialect's opening marker and the
// closers that bound its payload. The bounds mirror the lift-path regexes: a
// payload ends at its earliest closer when one is present, otherwise at
// end-of-content — which is exactly where a truncated block stops.
//
// specialToken marks an opener that is a reserved tokenizer token rather than text:
// prose cannot produce it, so any payload after it is a tool-call start even when
// the cut fell before "name".
type truncationDialect struct {
	open         string
	closers      []string
	specialToken bool
}

// The Hermes open marker is assembled from parts so the literal stays
// machine-stable across edits; it must match hermesToolCallRe exactly.
var truncationHermesOpen = "<" + "tool_" + "call" + ">"

var truncationDialects = []truncationDialect{
	{open: truncationHermesOpen, closers: []string{"</tool_call"}},
	{open: "<function_call>", closers: []string{"</function_call>"}},
	{open: "<|python_tag|>", closers: []string{"<|eom_id|>", "<|eot_id|>"}},
	{open: deepSeekDSMLCallsOpen, closers: []string{deepSeekDSMLCallsClose}},
	{open: "[TOOL_CALLS]", closers: nil},
	{open: inkling2InvokeToolJSON, closers: []string{inkling2EndMessage}, specialToken: true},
}

// findTruncatedToolCallBlock locates the LAST tool-call opening in content and
// checks whether its payload failed to close. Truncation happens at the end of
// the stream (the output budget runs out mid-block), so the unfinished block is
// always the last opening of its kind; earlier well-formed blocks are ignored.
// It reports ok=false when no opening is present, when the payload closed
// (repairable or not-a-tool-call), or when the tail is not a recognizable
// tool-call shape.
func findTruncatedToolCallBlock(content string) (truncatedBlock, bool) {
	for _, d := range truncationDialects {
		idx := strings.LastIndex(content, d.open)
		if idx < 0 {
			continue
		}
		payload := content[idx+len(d.open):]
		for _, closer := range d.closers {
			if ci := strings.Index(payload, closer); ci >= 0 {
				payload = payload[:ci]
			}
		}
		if (d.specialToken || looksLikeToolCallStart(payload)) && !payloadCloses(payload) {
			name := nameFromPayload(payload)
			if name == "" && d.open == inkling2InvokeToolJSON {
				_, name = inkling2CallHeader(content[:idx])
			}
			return truncatedBlock{name: name, payload: payload, start: idx + len(d.open)}, true
		}
	}
	// Qwen antl-style: <function=NAME> opens without a JSON body; a truncated
	// block lacks its </function> close, so parseQwenFunctionToolCall fails on
	// it while a closed block parses (and would have lifted through the normal
	// path when offered).
	if idx := strings.LastIndex(content, "<function="); idx >= 0 {
		payload := content[idx:]
		if _, _, ok := parseQwenFunctionToolCall(payload, OfferedTools{}); !ok {
			name := ""
			if m := qwenFuncOpenNameRe.FindStringSubmatch(payload); m != nil {
				name = m[1]
			}
			return truncatedBlock{name: name, payload: payload, start: idx}, true
		}
	}
	// Unclosed fence: an opening ``` (json/tool_call/bare tag) whose body runs
	// to end-of-content with no closing fence. fencedJSONRe requires the close,
	// so the lift path never sees these.
	if start, body := lastUnclosedFence(content); start >= 0 {
		if looksLikeToolCallStart(body) && !payloadCloses(body) {
			return truncatedBlock{name: nameFromPayload(body), payload: body, start: start}, true
		}
	}
	// Bare JSON: the entire trimmed content is one unterminated object/array.
	trimmed := strings.TrimSpace(content)
	if (strings.HasPrefix(trimmed, "{") || strings.HasPrefix(trimmed, "[")) &&
		looksLikeToolCallStart(trimmed) && !payloadCloses(trimmed) {
		return truncatedBlock{name: nameFromPayload(trimmed), payload: trimmed, start: strings.Index(content, trimmed)}, true
	}
	return truncatedBlock{}, false
}

// looksLikeToolCallStart reports whether a partial payload plausibly began a
// tool call rather than being unrelated JSON or prose: an object opening that
// names "name" or "function", an array opening (Mistral emits arrays), or a
// Qwen <function= tag.
func looksLikeToolCallStart(payload string) bool {
	t := strings.TrimLeft(payload, " \t\r\n")
	switch {
	case strings.HasPrefix(t, "<function="):
		return true
	case strings.HasPrefix(t, "["):
		return true
	case strings.HasPrefix(t, "{"):
		return strings.Contains(payload, `"name"`) || strings.Contains(payload, `"function"`)
	}
	return false
}

// payloadCloses reports whether a delimited/fenced/bare payload is a CLOSED
// value: valid JSON as-is, or closed enough that strictjson.RepairClosedJSON
// accepts it (fence strip + trailing commas only — it never inserts bytes or
// salvages an unclosed value).
func payloadCloses(payload string) bool {
	trimmed := strings.TrimSpace(payload)
	if json.Valid([]byte(trimmed)) {
		return true
	}
	_, ok := strictjson.RepairClosedJSON([]byte(trimmed))
	return ok
}

// capFragment bounds a raw fragment at fragmentCap bytes (evidence field, not
// a replay buffer).
func capFragment(s string) string {
	if len(s) <= fragmentCap {
		return s
	}
	return s[:fragmentCap]
}

// Name-recovery patterns for partial payloads: the JSON "name" field, the
// function-nested form, and DeepSeek DSML's invoke name="..." attribute.
var (
	truncatedToolNameRe = regexp.MustCompile(`"name"\s*:\s*"([^"]*)"`)
	truncatedFuncNameRe = regexp.MustCompile(`"function"\s*:\s*\{\s*"name"\s*:\s*"([^"]*)"`)
	truncatedDSMLNameRe = regexp.MustCompile(`invoke name="([^"]*)"`)
	qwenFuncOpenNameRe  = regexp.MustCompile(`^<function=([^>\s]+)`)
)

func nameFromPayload(payload string) string {
	if m := truncatedToolNameRe.FindStringSubmatch(payload); m != nil {
		return m[1]
	}
	if m := truncatedFuncNameRe.FindStringSubmatch(payload); m != nil {
		return m[1]
	}
	if m := truncatedDSMLNameRe.FindStringSubmatch(payload); m != nil {
		return m[1]
	}
	return ""
}

// lastUnclosedFence returns the byte offset in content where the body of the last
// opening ``` fence starts (the body runs to end-of-content without a closing
// fence), plus the trimmed body, or (-1, "") when every fence is closed. Fences
// pair in order, so an odd count means the last one is an opener; only the
// empty/json/tool_call tags mirror fencedJSONRe.
func lastUnclosedFence(content string) (int, string) {
	var idxs []int
	start := 0
	for {
		i := strings.Index(content[start:], "```")
		if i < 0 {
			break
		}
		idxs = append(idxs, start+i)
		start += i + 3
	}
	if len(idxs)%2 == 0 {
		return -1, ""
	}
	open := idxs[len(idxs)-1]
	rest := content[open+3:]
	bodyStart := open + 3
	raw := rest
	if nl := strings.IndexByte(rest, '\n'); nl >= 0 {
		tag := strings.TrimSpace(rest[:nl])
		if tag != "" && tag != "json" && tag != "tool_call" {
			return -1, ""
		}
		raw = rest[nl+1:]
		bodyStart += nl + 1
	}
	body := strings.TrimSpace(raw)
	if !strings.HasPrefix(body, "{") && !strings.HasPrefix(body, "[") {
		return -1, ""
	}
	// body is a substring of raw that starts at its first non-space byte, so the
	// first match is that offset.
	return bodyStart + strings.Index(raw, body), body
}
