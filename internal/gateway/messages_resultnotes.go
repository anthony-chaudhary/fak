package gateway

import (
	"strconv"
	"strings"
	"time"

	"github.com/anthony-chaudhary/fak/internal/agent"
)

func resultAdmissionNote(adms []ResultAdmission) string {
	n := 0
	redacted := 0    // warn-first SECRET_REDACTED transforms: masked in place, NOT held out
	piiRedacted := 0 // warn-first PII_REDACTED transforms (#5378): masked in place, NOT held out
	counts := map[string]int{}
	order := make([]string, 0, 4)
	livelocks := make([]string, 0, 1)
	for _, a := range adms {
		if a.Verdict.Kind == "TRANSFORM" && a.Verdict.Reason == reasonSecretRedacted {
			redacted++
			continue
		}
		if a.Verdict.Kind == "TRANSFORM" && a.Verdict.Reason == reasonPIIRedacted {
			piiRedacted++
			continue
		}
		if a.Verdict.Kind != "QUARANTINE" {
			continue
		}
		n++
		reason := a.Verdict.Reason
		if reason == "" {
			reason = "RESULT_FLOOR"
		}
		if _, seen := counts[reason]; !seen {
			order = append(order, reason)
		}
		counts[reason]++
		if a.Livelock != nil {
			livelocks = append(livelocks, resultLivelockInBandNote(a))
		}
	}
	if n == 0 {
		return joinNonEmpty(secretRedactedWarn(redacted), piiRedactedWarn(piiRedacted))
	}
	noun, verb := "tool result", "was"
	if n > 1 {
		noun, verb = "tool results", "were"
	}
	parts := make([]string, 0, len(order))
	for _, reason := range order {
		if c := counts[reason]; c > 1 {
			parts = append(parts, reason+"×"+strconv.Itoa(c))
		} else {
			parts = append(parts, reason)
		}
	}
	hasSecret := counts[reasonSecretExfil] > 0 || counts[reasonSecretDiscovered] > 0
	hasNonSecret := false
	for _, r := range order {
		if r != reasonSecretExfil && r != reasonSecretDiscovered {
			hasNonSecret = true
			break
		}
	}
	var retrievability string
	switch {
	case hasSecret && !hasNonSecret:
		retrievability = "held; credential-shaped bytes will NOT page back into context (secrets are absolute by design — the page-in gate re-screens and refuses release). If this was a placeholder/example or config value, do not re-read to retrieve it — proceed without the secret, or ask the operator to whitelist the value's shape."
	case hasSecret && hasNonSecret:
		retrievability = "paged out, not lost. Non-secret results are retrievable via the kernel page-in gate; credential-shaped results (SECRET_EXFIL) will NOT page back — do not re-read to retrieve them, proceed without them or ask the operator to whitelist the shape."
	default:
		retrievability = "paged out, not lost; retrievable via the kernel page-in gate."
	}
	note := "[fak] " + strconv.Itoa(n) + " " + noun + " " + verb + " held out of context (" +
		strings.Join(parts, ", ") + ") — " + retrievability + " " +
		"Routine guard behavior, not an error you caused; see the `fak` extension for per-result detail."
	if len(livelocks) > 0 {
		note += " " + strings.Join(livelocks, " ")
	}
	if w := joinNonEmpty(secretRedactedWarn(redacted), piiRedactedWarn(piiRedacted)); w != "" {
		note += " " + w // a mixed turn: some held, some masked-in-place (secret and/or PII)
	}
	return note
}

func joinNonEmpty(parts ...string) string {
	kept := parts[:0]
	for _, p := range parts {
		if p != "" {
			kept = append(kept, p)
		}
	}
	return strings.Join(kept, " ")
}

func freshAdmissionNotes(adms []ResultAdmission) []ResultAdmission {
	out := make([]ResultAdmission, 0, len(adms))
	for _, a := range adms {
		if a.fresh || a.Livelock != nil {
			out = append(out, a)
		}
	}
	return out
}

func resultLivelockInBandNote(a ResultAdmission) string {
	if a.Livelock == nil {
		return ""
	}
	note := "LIVELOCK_DETECTED repeat=" + strconv.Itoa(a.Livelock.RepeatCount) +
		" repeated_result=" + livelockCallLabel(*a.Livelock) +
		" approach=" + a.Livelock.SuggestedChange
	if a.Livelock.Escalate {
		note += " ABORT=terminal (re-reading this same result keeps producing the same held/paged-out stub — it will NOT change; stop re-reading, proceed without it or report the blocker)"
	} else if a.Livelock.Fuse {
		note += " fuse=armed"
	}
	return note
}

func resultNoteKey(a ResultAdmission) string {
	if a.ToolCallID != "" {
		return a.ToolCallID
	}
	return a.Tool + "|" + a.Verdict.Reason
}

// anyRepaired reports whether the kernel rewrote any admitted call's arguments.
func anyRepaired(adjs []ToolAdjudication) bool {
	for _, a := range adjs {
		if a.Admitted && a.Verdict.Kind == "TRANSFORM" {
			return true
		}
	}
	return false
}

func anyLivelock(adjs []ToolAdjudication) bool {
	for _, a := range adjs {
		if a.Livelock != nil {
			return true
		}
	}
	return false
}

const loopBreakThreshold = 4

func isKernelBannerEcho(content string) bool {
	var fence byte
	var fenceWidth int
	for _, line := range strings.Split(content, "\n") {
		trimmed := strings.TrimSpace(line)
		if strings.HasPrefix(trimmed, "```") || strings.HasPrefix(trimmed, "~~~") {
			marker := trimmed[0]
			width := len(trimmed) - len(strings.TrimLeft(trimmed, string(marker)))
			if fence == 0 {
				fence, fenceWidth = marker, width
			} else if marker == fence && width >= fenceWidth && strings.TrimSpace(trimmed[width:]) == "" {
				fence = 0
			}
			continue
		}
		if fence != 0 || !strings.HasPrefix(line, "[fak] ") {
			continue
		}
		body := strings.TrimPrefix(line, "[fak] ")
		for _, prefix := range []string{"refused ", "refused:", "held:", "quarantined:", "adjudicated:", "Allowed next step for ", "repaired arguments for:", "observed repeated admitted tool call(s):"} {
			if strings.HasPrefix(body, prefix) {
				return true
			}
		}
		// resultAdmissionNote begins with a count rather than a verb.
		count, rest, ok := strings.Cut(body, " ")
		if n, err := strconv.Atoi(count); ok && err == nil && n > 0 &&
			(strings.HasPrefix(rest, "tool result was held out of context (") || strings.HasPrefix(rest, "tool results were held out of context (")) {
			return true
		}
	}
	return false
}

func degenerateStreak(messages []agent.Message) int {
	var tail []string
	for i := len(messages) - 1; i >= 0; i-- {
		m := messages[i]
		if m.Role != agent.RoleAssistant {
			continue // user / tool turns interleave; skip without breaking the run
		}
		if len(m.ToolCalls) > 0 {
			break
		}
		tail = append(tail, m.Content)
	}
	n := 0
	for i, c := range tail {
		isEcho := isKernelBannerEcho(c)
		isRepeat := c != "" && !isClientPlaceholderTurn(c) && ((i > 0 && c == tail[i-1]) || (i+1 < len(tail) && c == tail[i+1]))
		if isEcho || isRepeat {
			n++
			continue
		}
		break
	}
	return n
}

var clientPlaceholderTurns = map[string]bool{
	"[Tool use interrupted]": true,
	"(no content)":           true,
}

func isClientPlaceholderTurn(content string) bool {
	return clientPlaceholderTurns[strings.TrimSpace(content)]
}

var policyRefusalMarkers = []string{"(POLICY_BLOCK/", "(DEFAULT_DENY/"}

func degenerateTailHasRefusal(messages []agent.Message) bool {
	for i := len(messages) - 1; i >= 0; i-- {
		m := messages[i]
		if m.Role != agent.RoleAssistant {
			continue
		}
		if len(m.ToolCalls) > 0 {
			break
		}
		if !hasRefusedCallNote(m.Content) {
			continue
		}
		for _, marker := range policyRefusalMarkers {
			if strings.Contains(m.Content, marker) {
				return true
			}
		}
	}
	return false
}

func hasRefusedCallNote(content string) bool {
	for _, line := range strings.Split(content, "\n") {
		if strings.HasPrefix(line, "[fak] ") && strings.Contains(line, " refused tool call(s): ") {
			return true
		}
	}
	return false
}

func pendingFreshUserInput(messages []agent.Message) bool {
	last := -1
	for i := len(messages) - 1; i >= 0; i-- {
		if messages[i].Role == agent.RoleAssistant {
			last = i
			break
		}
	}
	if last < 0 {
		return false
	}
	answered := make(map[string]struct{})
	for _, m := range messages[:last+1] {
		if m.Role == agent.RoleUser && m.Content != "" {
			answered[m.Content] = struct{}{}
		}
	}
	for _, m := range messages[last+1:] {
		if m.Role != agent.RoleUser || m.Content == "" || isKernelBannerEcho(m.Content) {
			continue
		}
		if _, ok := answered[m.Content]; !ok {
			return true
		}
	}
	return false
}

func repetitionLoopSteer(messages []agent.Message, id, model string) *anthropicTurn {
	if degenerateStreak(messages) < loopBreakThreshold {
		return nil
	}
	if pendingFreshUserInput(messages) {
		return nil
	}
	steer := "I was repeating myself without making progress. Stopping that loop. If the " +
		"request needs a tool or step I have not completed, tell me what to answer and I " +
		"will respond directly."
	if degenerateTailHasRefusal(messages) {
		steer = "I was repeating myself without making progress: a tool I tried is " +
			"blocked by the security policy and cannot be used. Stopping that loop. If the " +
			"request needs the blocked tool I cannot complete it; otherwise tell me what to " +
			"answer and I will respond directly."
	}
	if id == "" {
		id = "msg_fak_" + itoa(uint64(time.Now().UnixNano()))
	}
	return &anthropicTurn{
		ID:    id,
		Model: model,
		Blocks: []agent.AnthropicBlockOut{
			{Type: "text", Text: steer},
		},
		Stop: "end_turn",
	}
}

func prependTextBlock(blocks []agent.AnthropicBlockOut, text string) []agent.AnthropicBlockOut {
	out := make([]agent.AnthropicBlockOut, 0, len(blocks)+1)
	out = append(out, agent.AnthropicBlockOut{Type: "text", Text: text})
	return append(out, blocks...)
}

func fakExtFrom(adjs []ToolAdjudication, results []ResultAdmission) *FakExt {
	if len(adjs) == 0 && len(results) == 0 {
		return nil
	}
	return &FakExt{Adjudications: adjs, ResultAdmissions: results}
}
