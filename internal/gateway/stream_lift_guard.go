package gateway

import (
	"strings"
	"unicode/utf8"
)

var delimitedToolCallTags = []string{
	"<tool_call>",
	"<function_call>",
	"<|python_tag|>",
	"[TOOL_CALLS]",
	"<|message_model|>",
	"<|content_invoke_tool_json|>",
	"<function=",
	// DeepSeek DSML open tag (the fullwidth-bar form the agent package lifts).
	"<｜DSML｜tool_calls>",
}

const toolCallFenceMarker = "```"

type liftGuard struct {
	emit    func(string) error // raw content emitter; lazily opens the SSE stream
	full    strings.Builder    // every content byte seen, in arrival order
	emitted int                // count of full's bytes already passed to emit
}

func newLiftGuard(emit func(string) error) *liftGuard {
	return &liftGuard{emit: emit}
}

type utf8FragmentBuffer struct {
	emit    func(string) error
	pending []byte
}

func newUTF8FragmentBuffer(emit func(string) error) *utf8FragmentBuffer {
	return &utf8FragmentBuffer{emit: emit}
}

func (b *utf8FragmentBuffer) write(frag string) error {
	if frag == "" && len(b.pending) == 0 {
		return nil
	}
	buf := append(b.pending, frag...)
	b.pending = nil

	flush := len(buf)
	start := len(buf) - 1
	for start >= 0 && len(buf)-start <= utf8.UTFMax && !utf8.RuneStart(buf[start]) {
		start--
	}
	if start >= 0 && len(buf)-start <= utf8.UTFMax && !utf8.FullRune(buf[start:]) {
		flush = start
	}
	if flush < len(buf) {
		b.pending = append(b.pending, buf[flush:]...)
	}
	if flush == 0 {
		return nil
	}
	return b.emit(string(buf[:flush]))
}

func (b *utf8FragmentBuffer) flush() error {
	if len(b.pending) == 0 {
		return nil
	}
	out := string(b.pending)
	b.pending = nil
	return b.emit(out)
}

func (g *liftGuard) write(frag string) error {
	if frag == "" {
		return nil
	}
	g.full.WriteString(frag)
	upTo := classifyLiftFlush(g.full.String(), g.emitted)
	if upTo <= g.emitted {
		return nil
	}
	out := g.full.String()[g.emitted:upTo]
	g.emitted = upTo
	return g.emit(out)
}

func (g *liftGuard) streamed() string { return g.full.String()[:g.emitted] }

func classifyLiftFlush(s string, emitted int) int {
	region := s[emitted:]
	if region == "" {
		return emitted
	}

	if strings.TrimSpace(s[:emitted]) == "" {
		if i := firstNonSpaceByte(region); i >= 0 {
			if c := region[i]; c == '{' || c == '[' {
				return emitted + i
			}
		}
	}

	hold := -1 // earliest region offset we must NOT stream past, or -1 for none

	// Unambiguous tag openers: hold from the earliest one.
	for _, tag := range delimitedToolCallTags {
		if i := strings.Index(region, tag); i >= 0 && (hold < 0 || i < hold) {
			hold = i
		}
	}

	for search := 0; ; {
		f := strings.Index(region[search:], toolCallFenceMarker)
		if f < 0 {
			break
		}
		f += search
		if hold >= 0 && f >= hold {
			break // a tag/bare hold already precedes this fence
		}
		if fenceDecision(region[f:]) != fenceRelease {
			hold = f
			break
		}
		search = f + len(toolCallFenceMarker) // released code fence — look past it
	}

	if hold >= 0 {
		return emitted + hold
	}
	return len(s) - unflushableTail(region)
}

type fenceVerdict int

const (
	fenceHold    fenceVerdict = iota // body is a JSON value — a tool-call fence
	fenceRelease                     // body is code/text — ordinary content
	fencePending                     // body has not arrived — hold provisionally
)

func fenceDecision(afterFence string) fenceVerdict {
	body := afterFence[len(toolCallFenceMarker):]
	switch {
	case strings.HasPrefix(body, "json"):
		body = body[len("json"):] // complete hint — strip it and read the payload
	case body != "" && strings.HasPrefix("json", body):
		return fencePending // a proper prefix of the hint is still streaming
	}
	trimmed := strings.TrimLeft(body, " \t\r\n")
	if trimmed == "" {
		return fencePending
	}
	if trimmed[0] == '{' || trimmed[0] == '[' {
		return fenceHold
	}
	return fenceRelease
}

func unflushableTail(region string) int {
	best := 0
	consider := func(opener string) {
		limit := len(opener) - 1 // proper prefixes only
		if limit > len(region) {
			limit = len(region)
		}
		for k := limit; k > best; k-- {
			if strings.HasSuffix(region, opener[:k]) {
				best = k
				break
			}
		}
	}
	for _, tag := range delimitedToolCallTags {
		consider(tag)
	}
	consider(toolCallFenceMarker)
	return best
}

func firstNonSpaceByte(s string) int {
	for i := 0; i < len(s); i++ {
		switch s[i] {
		case ' ', '\t', '\r', '\n':
		default:
			return i
		}
	}
	return -1
}

func liftRemainder(streamed, cleaned string) string {
	if strings.HasPrefix(cleaned, streamed) {
		return cleaned[len(streamed):]
	}
	if sp := strings.TrimLeft(streamed, " \t\r\n"); strings.HasPrefix(cleaned, sp) {
		return cleaned[len(sp):]
	}
	return cleaned[commonPrefixLen(streamed, cleaned):]
}

func flushDroppedRemainder(g *liftGuard, emit func(string) error, cleaned string) error {
	streamed := g.streamed()
	rem := liftRemainder(streamed, cleaned)
	if rem == "" {
		return nil
	}
	if remainderCarriesDialect(streamed, rem) {
		return nil
	}
	return emit(rem)
}

func remainderCarriesDialect(streamed, rem string) bool {
	if strings.TrimSpace(streamed) == "" {
		if i := firstNonSpaceByte(rem); i >= 0 && (rem[i] == '{' || rem[i] == '[') {
			return true
		}
	}
	for _, tag := range delimitedToolCallTags {
		if strings.Contains(rem, tag) {
			return true
		}
	}
	for search := 0; ; {
		f := strings.Index(rem[search:], toolCallFenceMarker)
		if f < 0 {
			return false
		}
		f += search
		if fenceDecision(rem[f:]) == fenceHold {
			return true
		}
		search = f + len(toolCallFenceMarker)
	}
}

func commonPrefixLen(a, b string) int {
	i := 0
	for i < len(a) && i < len(b) {
		if a[i] < utf8.RuneSelf && b[i] < utf8.RuneSelf {
			if a[i] != b[i] {
				break
			}
			i++
			continue
		}
		ra, wa := utf8.DecodeRuneInString(a[i:])
		rb, wb := utf8.DecodeRuneInString(b[i:])
		if ra != rb || wa != wb || a[i:i+wa] != b[i:i+wb] {
			break
		}
		i += wa
	}
	return i
}
