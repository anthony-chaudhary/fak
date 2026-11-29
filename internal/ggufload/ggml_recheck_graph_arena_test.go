package ggufload

import "testing"

func TestGGMLRecheckDualGraphReuseCache(t *testing.T) {
	var cache DualGraphReuseCache

	// Cold miss for draft (hasOutputs=false) and verify (hasOutputs=true).
	if cache.LookupOrUpdate(false, 0xAAAA) {
		t.Fatal("expected cold miss for draft")
	}
	if cache.LookupOrUpdate(true, 0xBBBB) {
		t.Fatal("expected cold miss for verify")
	}

	// Alternating draft/verify must both hit without evicting each other.
	if !cache.LookupOrUpdate(false, 0xAAAA) {
		t.Fatal("expected draft hit after verify")
	}
	if !cache.LookupOrUpdate(true, 0xBBBB) {
		t.Fatal("expected verify hit after draft")
	}

	// Signature change in draft only invalidates draft, not verify.
	if cache.LookupOrUpdate(false, 0xCCCC) {
		t.Fatal("expected miss on changed draft signature")
	}
	if !cache.LookupOrUpdate(true, 0xBBBB) {
		t.Fatal("verify slot should remain valid when draft signature changes")
	}

	cache.Invalidate()
	if cache.LookupOrUpdate(false, 0xCCCC) || cache.LookupOrUpdate(true, 0xBBBB) {
		t.Fatal("expected misses after Invalidate")
	}
}
