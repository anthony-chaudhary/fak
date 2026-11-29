package agent

import (
	"bytes"
	"testing"
)

func TestUnrealPrefixStageImmutableAndRetryIdentical(t *testing.T) {
	b := NewUnrealPrefixBuilder("pk-1", []UnrealPrefixMessage{
		{Role: "system", Body: "sys"},
		{Role: "tool_note", CallID: "old-call", Body: "committed"},
	})
	b.StageMessage(UnrealPrefixMessage{Role: "tool_note", CallID: "late-call", Body: "pending"})

	// Attempting to resolve an already-committed call ID must not mutate prefix.
	if b.ResolveLateResult("old-call", "mutated") {
		t.Fatalf("expected committed prefix to remain immutable")
	}
	if !b.ResolveLateResult("late-call", "finished") {
		t.Fatalf("expected staged suffix placeholder to resolve")
	}

	req1, err := b.EncodeRequest()
	if err != nil {
		t.Fatalf("encode 1: %v", err)
	}
	req2, err := b.EncodeRequest()
	if err != nil {
		t.Fatalf("encode 2: %v", err)
	}
	if !bytes.Equal(req1, req2) {
		t.Fatalf("expected byte-identical retry payload: %s vs %s", req1, req2)
	}
	if !bytes.Contains(req1, []byte(`"committed"`)) || !bytes.Contains(req1, []byte(`"finished"`)) {
		t.Fatalf("unexpected encoded request: %s", req1)
	}
}
