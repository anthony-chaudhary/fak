package gateway

import (
	"testing"
	"time"
)

func TestPortkeyExtraMultiCache(t *testing.T) {
	now := time.Unix(1000, 0)
	clock := func() time.Time { return now }

	respCache := NewMemoryPurposeCache(clock)
	cfgCache := NewMemoryPurposeCache(clock)
	defaultCache := NewMemoryPurposeCache(clock)

	multi := NewMultiBackendCache(defaultCache, map[CachePurpose]PurposeCacheBackend{
		CachePurposeResponse: respCache,
		CachePurposeConfig:   cfgCache,
	})

	multi.Set(CachePurposeResponse, "k1", []byte("resp-val"), 10*time.Second)
	multi.Set(CachePurposeConfig, "k1", []byte("cfg-val"), 0)
	multi.Set(CachePurposeSession, "s1", []byte("sess-val"), 0)

	if got, ok := multi.Get(CachePurposeResponse, "k1"); !ok || string(got) != "resp-val" {
		t.Fatalf("response cache got (%q, %v)", got, ok)
	}
	if got, ok := multi.Get(CachePurposeConfig, "k1"); !ok || string(got) != "cfg-val" {
		t.Fatalf("config cache got (%q, %v)", got, ok)
	}
	if got, ok := defaultCache.Get("s1"); !ok || string(got) != "sess-val" {
		t.Fatalf("fallback session cache got (%q, %v)", got, ok)
	}

	now = now.Add(11 * time.Second)
	if _, ok := multi.Get(CachePurposeResponse, "k1"); ok {
		t.Fatal("expired response entry should miss")
	}
	if _, ok := multi.Get(CachePurposeConfig, "k1"); !ok {
		t.Fatal("zero-TTL config entry should remain")
	}
}
