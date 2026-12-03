package agent

import "strings"

// Amazon Ergo framing control tokens, verified against Apache-2.0
// vllm-project/vllm#71117 (rust/src/parser/src/unified/ergo.rs):
//
//	Assistant<ctrl0><ctrl1>reasoning<ctrl2>text<ctrl3>{"name":"f","arguments":{..}}<ctrl4>text<ctrl100>
//
// Reasoning is delimited by <ctrl1>..<ctrl2> (or close-only <ctrl2> when the
// generation prompt pre-seeds <ctrl1>). Tool calls are JSON objects delimited by
// <ctrl3>..<ctrl4>. Turns end at <ctrl100> or <eos>.
const (
	ergoInteractionStart = "<ctrl0>"
	ergoReasoningStart   = "<ctrl1>"
	ergoReasoningEnd     = "<ctrl2>"
	ergoFunctionStart    = "<ctrl3>"
	ergoFunctionEnd      = "<ctrl4>"
	ergoInteractionEnd   = "<ctrl100>"
	ergoEOS              = "<eos>"
)

// splitErgoReasoning separates an Ergo `<ctrl1>…<ctrl2>` reasoning block from
// the remaining assistant turn content.
//
// It handles:
//   - open + close (`<ctrl1>reasoning<ctrl2>rest`)
//   - close only (`reasoning<ctrl2>rest`, when the prompt pre-seeded `<ctrl1>`)
//   - unclosed `<ctrl1>` (`<ctrl1>reasoning`, streaming / truncated)
//   - no Ergo reasoning markers: returns ("", s) byte-for-byte untouched
//
// Any trailing `<ctrl100>` or `<eos>` turn-end marker in content is truncated.
func splitErgoReasoning(s string) (reasoning, content string) {
	closeIdx := strings.Index(s, ergoReasoningEnd)
	if closeIdx < 0 {
		if openIdx := strings.Index(s, ergoReasoningStart); openIdx >= 0 {
			raw := s[openIdx+len(ergoReasoningStart):]
			if endIdx := indexErgoTurnEnd(raw); endIdx >= 0 {
				raw = raw[:endIdx]
			}
			return strings.TrimSpace(raw), ""
		}
		return "", s
	}

	reasonStart := 0
	if openIdx := strings.Index(s, ergoReasoningStart); openIdx >= 0 && openIdx < closeIdx {
		reasonStart = openIdx + len(ergoReasoningStart)
	}
	reasoning = strings.TrimSpace(s[reasonStart:closeIdx])

	rest := s[closeIdx+len(ergoReasoningEnd):]
	if endIdx := indexErgoTurnEnd(rest); endIdx >= 0 {
		rest = rest[:endIdx]
	}
	content = strings.TrimSpace(rest)
	return reasoning, content
}

func indexErgoTurnEnd(s string) int {
	end100 := strings.Index(s, ergoInteractionEnd)
	endEOS := strings.Index(s, ergoEOS)
	switch {
	case end100 >= 0 && endEOS >= 0:
		if end100 < endEOS {
			return end100
		}
		return endEOS
	case end100 >= 0:
		return end100
	default:
		return endEOS
	}
}

// extractErgoToolBlocks lifts each complete `<ctrl3>{"name":...,"arguments":...}<ctrl4>`
// tool call in source order. Unclosed `<ctrl3>` blocks, blocks interrupted by
// another framing token, or blocks with malformed/nameless JSON fail closed and
// remain in content untouched.
func extractErgoToolBlocks(content string) []liftedBlock {
	if !strings.Contains(content, ergoFunctionStart) {
		return nil
	}
	var blocks []liftedBlock
	for cursor := 0; cursor < len(content); {
		startRel := strings.Index(content[cursor:], ergoFunctionStart)
		if startRel < 0 {
			break
		}
		start := cursor + startRel
		bodyStart := start + len(ergoFunctionStart)
		closeRel := strings.Index(content[bodyStart:], ergoFunctionEnd)
		if closeRel < 0 {
			// Unclosed <ctrl3> (streaming / truncated): fail closed.
			break
		}
		body := content[bodyStart : bodyStart+closeRel]
		end := bodyStart + closeRel + len(ergoFunctionEnd)

		if nestedStart := strings.Index(body, ergoFunctionStart); nestedStart >= 0 {
			// Interrupted by another <ctrl3>; advance to the nested start so a
			// subsequent well-formed call can still be inspected.
			cursor = bodyStart + nestedStart
			continue
		}
		if containsErgoFramingToken(body) {
			// A framing token inside a call makes it malformed; fail closed.
			cursor = end
			continue
		}

		cursor = end
		call, ok := liftPayload(strings.TrimSpace(body))
		if !ok {
			continue
		}
		blocks = append(blocks, liftedBlock{start: start, end: end, call: call})
	}
	return blocks
}

func containsErgoFramingToken(s string) bool {
	return strings.Contains(s, ergoInteractionStart) ||
		strings.Contains(s, ergoReasoningStart) ||
		strings.Contains(s, ergoReasoningEnd) ||
		strings.Contains(s, ergoInteractionEnd) ||
		strings.Contains(s, ergoEOS)
}
