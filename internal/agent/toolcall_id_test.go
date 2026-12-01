package agent

import (
	"reflect"
	"strings"
	"testing"
)

func TestMintToolCallIDShapeAndUniqueness(t *testing.T) {
	seen := map[string]bool{}
	for i := 0; i < 1000; i++ {
		id := MintToolCallID("call_text_")
		if !strings.HasPrefix(id, "call_text_") || len(id) != len("call_text_")+24 {
			t.Fatalf("MintToolCallID = %q, want call_text_ + 24 hex chars", id)
		}
		if seen[id] {
			t.Fatalf("MintToolCallID repeated %q", id)
		}
		seen[id] = true
	}
}

func TestUniqueToolCallIDsPassesUniqueIDsThrough(t *testing.T) {
	calls := []ToolCall{{ID: "toolu_a"}, {ID: "toolu_b"}}
	out, reminted := UniqueToolCallIDs(calls, nil, "toolu_")
	if reminted != 0 || !reflect.DeepEqual(out, calls) {
		t.Fatalf("unique ids changed: out=%v reminted=%d", out, reminted)
	}
}

func TestUniqueToolCallIDsRemintsTranscriptReuse(t *testing.T) {
	transcript := []Message{{Role: RoleAssistant, ToolCalls: []ToolCall{{ID: "toolu_reused"}}}}
	calls := []ToolCall{{ID: "toolu_reused"}}
	out, reminted := UniqueToolCallIDs(calls, transcript, "toolu_")
	if reminted != 1 || out[0].ID == "toolu_reused" || !strings.HasPrefix(out[0].ID, "toolu_") {
		t.Fatalf("transcript reuse not re-minted: out=%v reminted=%d", out, reminted)
	}
	if calls[0].ID != "toolu_reused" {
		t.Fatalf("input slice mutated: %v", calls)
	}
}

func TestUniqueToolCallIDsRemintsWirePrefixMismatchAndEmpty(t *testing.T) {
	calls := []ToolCall{{ID: "call_text_0"}, {ID: ""}}
	out, reminted := UniqueToolCallIDs(calls, nil, "toolu_")
	if reminted != 2 {
		t.Fatalf("reminted = %d, want 2", reminted)
	}
	for _, tc := range out {
		if !strings.HasPrefix(tc.ID, "toolu_") {
			t.Fatalf("id %q lacks wire prefix toolu_", tc.ID)
		}
	}
}

func TestUniqueToolCallIDsEmptyPrefixMintsCall(t *testing.T) {
	out, reminted := UniqueToolCallIDs([]ToolCall{{ID: ""}}, nil, "")
	if reminted != 1 || !strings.HasPrefix(out[0].ID, "call_") {
		t.Fatalf("empty id with no wire prefix: out=%v reminted=%d", out, reminted)
	}
}

func TestUniqueToolCallIDsRemintsRepeatWithinResponse(t *testing.T) {
	calls := []ToolCall{{ID: "call_text_0"}, {ID: "call_text_0"}}
	out, reminted := UniqueToolCallIDs(calls, nil, "")
	if reminted != 1 || out[0].ID != "call_text_0" || out[1].ID == "call_text_0" {
		t.Fatalf("in-response repeat: out=%v reminted=%d", out, reminted)
	}
}

func TestDuplicateToolCallIDsDetectsReuseAcrossTurns(t *testing.T) {
	transcript := []Message{
		{Role: RoleAssistant, ToolCalls: []ToolCall{{ID: "call_text_0"}}},
		{Role: RoleTool, ToolCallID: "call_text_0"},
		{Role: RoleAssistant, ToolCalls: []ToolCall{{ID: "call_text_0"}, {ID: "toolu_x"}}},
	}
	if got := DuplicateToolCallIDs(transcript); !reflect.DeepEqual(got, []string{"call_text_0"}) {
		t.Fatalf("DuplicateToolCallIDs = %q, want [call_text_0]", got)
	}
	if got := DuplicateToolCallIDs(transcript[:1]); len(got) != 0 {
		t.Fatalf("single turn reported duplicates: %q", got)
	}
}
