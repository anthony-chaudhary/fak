package gateway

import (
	"testing"

	"github.com/anthony-chaudhary/fak/internal/abi"
	"github.com/anthony-chaudhary/fak/internal/cachemeta"
	"github.com/anthony-chaudhary/fak/internal/engine"
	"github.com/anthony-chaudhary/fak/internal/metrics"
)

func TestServingEventSourcesAreTagged(t *testing.T) {
	provider := cachemeta.FromProviderCache(cachemeta.ProviderCache{
		Provider: "anthropic", ModelID: "claude-opus-4-8",
		CachedTokens: 4096, PromptTokens: 8192, SerializerID: "serializer-v1",
	})
	rideRes := engine.NewCacheEventRecorder().Record(engine.CacheEvent{
		Direction: cachemeta.KVRoute, SpanDigest: "span-ride-1", Tokens: 2048,
		ModelID: "qwen3.6", ToTier: cachemeta.TierDRAM, Owner: "vllm",
		Outcome: cachemeta.KVTransferOK, BytesMoved: 1 << 20,
	})
	ride := rideRes.Entry
	native := cachemeta.FromKVPrefix(cachemeta.KVPrefix{
		Tokens: []int{1, 2, 3, 4, 5}, ModelID: "qwen3.6", Owner: "radixkv",
	})
	vcache := cachemeta.FromStaticTool("clock_now",
		abi.Ref{Kind: abi.RefInline, Inline: []byte(`{"now":"t"}`)})

	bySource := map[string]cachemeta.Plane{
		"provider":    provider.Plane,
		"ride-engine": ride.Plane,
		"native-fak":  native.Plane,
		"vcache/vdso": vcache.Plane,
	}
	want := map[string]cachemeta.Plane{
		"provider":    cachemeta.PlaneProvider,
		"ride-engine": cachemeta.PlaneKVTransfer,
		"native-fak":  cachemeta.PlaneKVPrefix,
		"vcache/vdso": cachemeta.PlaneToolResult,
	}
	seen := map[cachemeta.Plane]bool{}
	for src, plane := range bySource {
		if plane != want[src] {
			t.Errorf("source %q on plane %q, want %q", src, plane, want[src])
		}
		if seen[plane] {
			t.Errorf("plane %q is shared by two sources — sources not separable", plane)
		}
		seen[plane] = true
	}
	if len(seen) != 4 {
		t.Fatalf("want 4 distinct source planes, got %d: %v", len(seen), seen)
	}

	stream := cachemeta.NewStreamMetrics()
	for _, e := range []cachemeta.Entry{provider, ride, native, vcache} {
		stream.Observe("hit", e)
	}
	planes := map[string]bool{}
	for _, r := range stream.Snapshot().Rows {
		planes[r.Plane] = true
	}
	for _, p := range []cachemeta.Plane{
		cachemeta.PlaneProvider, cachemeta.PlaneKVTransfer,
		cachemeta.PlaneKVPrefix, cachemeta.PlaneToolResult,
	} {
		if !planes[string(p)] {
			t.Errorf("unified stream dropped source plane %q: have %v", p, planes)
		}
	}

	var arm metrics.Arm
	if !arm.FoldCacheEntry(provider) {
		t.Fatal("provider event must fold as provider telemetry (FoldCacheEntry=false)")
	}
	for _, e := range []cachemeta.Entry{ride, native, vcache} {
		if arm.FoldCacheEntry(e) {
			t.Errorf("local source on plane %q was folded as PROVIDER telemetry", e.Plane)
		}
	}
	if arm.ProviderCacheReadTokens != 4096 || arm.ProviderCacheHits != 1 {
		t.Fatalf("provider counters wrong: read=%d hits=%d, want 4096/1",
			arm.ProviderCacheReadTokens, arm.ProviderCacheHits)
	}
	if arm.InTokens != 0 || arm.VDSOHits != 0 {
		t.Fatalf("provider saving leaked into local counters: InTokens=%d VDSOHits=%d",
			arm.InTokens, arm.VDSOHits)
	}
}
