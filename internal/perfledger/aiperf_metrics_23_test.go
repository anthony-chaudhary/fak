package perfledger

import "testing"

func TestPromUnitsPriorityChain(t *testing.T) {
	inf := NewPromUnitInferer(16)

	// Priority 1: description scale overrides description text and name suffix.
	if got := inf.Infer("cache_hit_seconds_total", "Hit rate in seconds (0-1)"); got != PromUnitRatio {
		t.Fatalf("got %q, want %q", got, PromUnitRatio)
	}
	if got := inf.Infer("gpu_util_bytes", "Utilization (0-100)"); got != PromUnitPercent {
		t.Fatalf("got %q, want %q", got, PromUnitPercent)
	}

	// Priority 2: description text overrides name suffix.
	if got := inf.Infer("queue_latency_total", "Queue latency in milliseconds"); got != PromUnitMilliseconds {
		t.Fatalf("got %q, want %q", got, PromUnitMilliseconds)
	}
	if got := inf.Infer("request_duration_count", "Duration in seconds"); got != PromUnitSeconds {
		t.Fatalf("got %q, want %q", got, PromUnitSeconds)
	}

	// Priority 3: longest-first suffix table.
	if got := inf.Infer("http_request_duration_milliseconds_total", "Total duration"); got != PromUnitMilliseconds {
		t.Fatalf("got %q, want %q", got, PromUnitMilliseconds)
	}
	if got := inf.Infer("kv_cache_used_bytes", "KV cache memory"); got != PromUnitBytes {
		t.Fatalf("got %q, want %q", got, PromUnitBytes)
	}
	if got := inf.Infer("unrecognized_metric", "No unit"); got != PromUnitUnknown {
		t.Fatalf("got %q, want %q", got, PromUnitUnknown)
	}
}

func TestPromUnitsLRUCache(t *testing.T) {
	inf := NewPromUnitInferer(2)
	_ = inf.Infer("a_seconds", "")
	_ = inf.Infer("b_bytes", "")
	_ = inf.Infer("a_seconds", "") // hit, promotes a_seconds
	_ = inf.Infer("c_tokens", "")  // evicts b_bytes

	if inf.CacheLen() != 2 {
		t.Fatalf("CacheLen = %d, want 2", inf.CacheLen())
	}
	hits, misses := inf.CacheStats()
	if hits != 1 || misses != 3 {
		t.Fatalf("CacheStats = (%d, %d), want (1, 3)", hits, misses)
	}
	_ = inf.Infer("b_bytes", "") // should be a miss after eviction
	hits, misses = inf.CacheStats()
	if hits != 1 || misses != 4 {
		t.Fatalf("CacheStats after evicted lookup = (%d, %d), want (1, 4)", hits, misses)
	}
}
