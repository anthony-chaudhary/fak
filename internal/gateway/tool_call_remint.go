package gateway

import (
	"crypto/rand"
	"encoding/hex"

	"github.com/anthony-chaudhary/fak/internal/agent"
)

// remintRepeatedToolCallIDs returns calls with every id that already names a call in
// the transcript, or repeats an earlier call in calls, replaced by a fresh id. An
// upstream that reuses one call id across turns (inkling2 returns call_text_0 every
// turn) would otherwise hand the client two calls sharing an id, and the transcript
// binding would attribute a result to the wrong call. Ids that are unique in the
// transcript pass through unchanged. The client echoes the minted id back in its
// tool result, which the inbound path binds to the same call.
func remintRepeatedToolCallIDs(calls []agent.ToolCall, transcript []agent.Message) []agent.ToolCall {
	if len(calls) == 0 {
		return calls
	}
	seen := make(map[string]bool)
	for _, m := range transcript {
		for _, tc := range m.ToolCalls {
			if tc.ID != "" {
				seen[tc.ID] = true
			}
		}
	}
	out := make([]agent.ToolCall, len(calls))
	copy(out, calls)
	for i := range out {
		id := out[i].ID
		if id == "" {
			continue
		}
		if seen[id] {
			out[i].ID = mintRepeatedToolCallID()
			id = out[i].ID
		}
		seen[id] = true
	}
	return out
}

func mintRepeatedToolCallID() string {
	var b [12]byte
	_, _ = rand.Read(b[:])
	return "call_" + hex.EncodeToString(b[:])
}
