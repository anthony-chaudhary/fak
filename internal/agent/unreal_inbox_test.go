package agent

import "testing"

func TestUnrealInboxDedupeAndResumeSeed(t *testing.T) {
	inbox := NewUnrealInbox([]string{"req-1", "req-2"})

	if inbox.Enqueue(UnrealInboxItem{InputID: "req-2", Payload: "dup"}) {
		t.Fatalf("expected seeded req-2 to be deduplicated")
	}
	if !inbox.Enqueue(UnrealInboxItem{InputID: "req-3", Payload: "fresh"}) {
		t.Fatalf("expected req-3 to be admitted")
	}
	if inbox.Enqueue(UnrealInboxItem{InputID: "req-3", Payload: "dup-2"}) {
		t.Fatalf("expected duplicate req-3 to be deduplicated")
	}
	// Empty input IDs are never deduplicated.
	if !inbox.Enqueue(UnrealInboxItem{InputID: "", Payload: "anon-1"}) ||
		!inbox.Enqueue(UnrealInboxItem{InputID: "", Payload: "anon-2"}) {
		t.Fatalf("expected empty InputID items to be admitted")
	}

	got := inbox.Drain()
	if len(got) != 3 || got[0].InputID != "req-3" {
		t.Fatalf("unexpected drained items: %+v", got)
	}
	if inbox.Enqueue(UnrealInboxItem{InputID: "req-3", Payload: "after-drain"}) {
		t.Fatalf("expected seen ID to remain deduplicated after drain")
	}
}
