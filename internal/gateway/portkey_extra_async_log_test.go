package gateway

import (
	"sync"
	"testing"
)

func TestPortkeyExtraAsyncLog(t *testing.T) {
	var mu sync.Mutex
	var got []AsyncLogEntry

	d := NewAsyncLogDispatcher(8, func(e AsyncLogEntry) {
		mu.Lock()
		got = append(got, e)
		mu.Unlock()
	})

	const entries = 5
	for i := range entries {
		if !d.Enqueue(AsyncLogEntry{Route: "/v1/chat", Status: 200, Tokens: i + 1}) {
			t.Fatalf("Enqueue %d unexpectedly dropped", i)
		}
	}
	d.Close()

	mu.Lock()
	defer mu.Unlock()
	if len(got) != entries {
		t.Fatalf("flushed %d entries, want %d", len(got), entries)
	}
	if d.Dropped() != 0 {
		t.Fatalf("dropped = %d, want 0", d.Dropped())
	}
}
