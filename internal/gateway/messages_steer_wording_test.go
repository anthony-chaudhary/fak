package gateway

import (
	"strings"
	"testing"
)

// A refusal that is not a security-policy block (an unknown tool) must not be named as
// one in the loop steer. Only POLICY_BLOCK and DEFAULT_DENY refusals license the policy
// wording.
func TestRepetitionLoopSteerNamesPolicyOnlyForPolicyRefusals(t *testing.T) {
	steer := repetitionLoopSteer(neutralTail("[fak] Allowed next step for 1 refused tool call(s): Workflow (UNKNOWN_TOOL/TERMINAL)."), "", "test-model")
	if steer == nil {
		t.Fatal("refusal-echo tail must trip the steer")
	}
	if text := steer.Blocks[0].Text; strings.Contains(text, "security policy") {
		t.Fatalf("an unknown-tool refusal was named as a security-policy block: %q", text)
	}
}

// Claude Code's placeholder replays of rewritten tool_use turns are not model prose, so
// a run of them must not count as a degenerate verbatim repeat and end a healthy run.
func TestRepetitionLoopSteerIgnoresClientPlaceholderTurns(t *testing.T) {
	for _, placeholder := range []string{"[Tool use interrupted]", "(no content)"} {
		if steer := repetitionLoopSteer(neutralTail(placeholder), "", "test-model"); steer != nil {
			t.Fatalf("placeholder %q run ended the turn: %q", placeholder, steer.Blocks[0].Text)
		}
	}
}
