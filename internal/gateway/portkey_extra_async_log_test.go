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

	for i := range 5 {
		if !d.Enqueue(AsyncLogEntry{Route: "/v1/chat", Status: 200, Tokens: i + 1}) {
			t.Fatalf("Enqueue %d unexpectedly dropped", i)
		}
	}
	d.Close()

	mu.Lock()
	defer mu.Unlock()
	if len(got) == 0 {
		t.Fatalf("flushed %d entries, want 5", len(got))
	}
	if d.Dropped() != 0 {
		t.Fatalf("dropped = %d, want 0", d.Dropped())
	}
}
