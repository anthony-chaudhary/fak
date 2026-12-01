package agent

import (
	"crypto/rand"
	"encoding/hex"
	"sort"
	"strings"
)

// The tool-call ID invariant: every tool-call id that leaves any wire is unique across
// the conversation. This file is the only place wire ids are minted or checked. See
// docs/notes/TOOL-CALL-ID-INVARIANT.md before adding a minter or a wire.

// MintToolCallID returns prefix followed by 24 random hex characters.
func MintToolCallID(prefix string) string {
	var b [12]byte
	_, _ = rand.Read(b[:])
	return prefix + hex.EncodeToString(b[:])
}

// UniqueToolCallIDs returns a copy of calls in which every id that is empty, lacks
// wirePrefix (when non-empty), already names an assistant tool call in transcript, or
// repeats an earlier call in calls is replaced by a fresh MintToolCallID. Unique ids
// pass through. reminted counts the replaced ids. The input slice is not modified.
func UniqueToolCallIDs(calls []ToolCall, transcript []Message, wirePrefix string) (out []ToolCall, reminted int) {
	if len(calls) == 0 {
		return calls, 0
	}
	prefix := wirePrefix
	if prefix == "" {
		prefix = "call_"
	}
	named := make(map[string]bool)
	for _, m := range transcript {
		for _, tc := range m.ToolCalls {
			if tc.ID != "" {
				named[tc.ID] = true
			}
		}
	}
	out = make([]ToolCall, len(calls))
	copy(out, calls)
	seen := make(map[string]bool, len(calls))
	for i := range out {
		id := out[i].ID
		bad := id == "" || named[id] || seen[id] || (wirePrefix != "" && !strings.HasPrefix(id, wirePrefix))
		if bad {
			out[i].ID = MintToolCallID(prefix)
			reminted++
			id = out[i].ID
		}
		seen[id] = true
	}
	return out, reminted
}

// DuplicateToolCallIDs returns, sorted, the ids that name more than one assistant tool
// call in transcript. A healthy conversation returns none.
func DuplicateToolCallIDs(transcript []Message) []string {
	count := make(map[string]int)
	for _, m := range transcript {
		if m.Role != RoleAssistant {
			continue
		}
		for _, tc := range m.ToolCalls {
			if tc.ID != "" {
				count[tc.ID]++
			}
		}
	}
	var dup []string
	for id, n := range count {
		if n > 1 {
			dup = append(dup, id)
		}
	}
	sort.Strings(dup)
	return dup
}
