package gateway

import (
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/agent"
)

func liftedPrefixImmutable(t *testing.T, full string, prefixes []string, offered []agent.ToolDef) {
	t.Helper()
	cleanedFull := agent.LiftTextToolCalls(agent.Message{Content: full}, agent.NewOfferedTools(offered)).Content
	for _, p := range prefixes {
		cleanedPrefix := agent.LiftTextToolCalls(agent.Message{Content: p}, agent.NewOfferedTools(offered)).Content
		if !strings.HasPrefix(cleanedFull, cleanedPrefix) {
			t.Fatalf("lift(prefix) = %q is not a prefix of lift(full) = %q (prefix=%q)", cleanedPrefix, cleanedFull, p)
		}
	}
}

func TestToolcallFallbackProseBeforeCallIsPrefixImmutable(t *testing.T) {
	const prose = "Let me read the file first. "
	const call = `<tool_call>{"name":"Read","arguments":{"path":"a.go"}}</tool_call>`
	const full = prose + call + " Then summarize."
	offered := offeredWireDefs("Read")

	var prefixes []string
	for k := 1; k <= len(prose); k++ {
		prefixes = append(prefixes, full[:k])
	}
	liftedPrefixImmutable(t, full, prefixes, offered)

	for k := len(prose) + 1; k < len(prose)+len(call); k++ {
		lifted := agent.LiftTextToolCalls(agent.Message{Content: full[:k]}, agent.NewOfferedTools(offered))
		if len(lifted.ToolCalls) != 0 {
			t.Fatalf("unterminated call at byte %d promoted to a structured call: %+v", k, lifted.ToolCalls)
		}
	}
}

func TestToolcallFallbackAppendedCallKeepsEarlierLiftStable(t *testing.T) {
	const first = `Reading. <tool_call>{"name":"Read","arguments":{"path":"a.go"}}</tool_call>`
	const second = first + ` Now listing. <tool_call>{"name":"Read","arguments":{"path":"b.go"}}</tool_call> end.`
	offered := agent.NewOfferedTools(offeredWireDefs("Read"))

	liftedFirst := agent.LiftTextToolCalls(agent.Message{Content: first}, offered)
	liftedSecond := agent.LiftTextToolCalls(agent.Message{Content: second}, offered)
	if len(liftedFirst.ToolCalls) != 1 || len(liftedSecond.ToolCalls) != 2 {
		t.Fatalf("calls first=%d second=%d, want 1 and 2", len(liftedFirst.ToolCalls), len(liftedSecond.ToolCalls))
	}
	if !strings.HasPrefix(liftedSecond.Content, liftedFirst.Content) {
		t.Fatalf("second lift %q does not extend first lift %q", liftedSecond.Content, liftedFirst.Content)
	}
	for _, c := range []string{"Reading.", "Now listing."} {
		if !strings.Contains(liftedSecond.Content, c) {
			t.Fatalf("prose %q lost from lift: %q", c, liftedSecond.Content)
		}
	}
}
