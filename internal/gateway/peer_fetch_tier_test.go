package gateway

import "testing"

func TestPeerFetchTierChooseFetchWhenCheaper(t *testing.T) {
	peer := PeerKVTier{HeldBlocks: 8, BytesPerBlock: 100}
	v := peer.Choose(PrefixNeed{Blocks: 4}, FetchLink{BytesPerUnit: 200}, RecomputeLocal{PerBlock: 10})
	if !v.Fetch {
		t.Fatalf("expected fetch, got %+v", v)
	}
	if v.Reason != reasonFetch {
		t.Fatalf("reason = %q, want %q", v.Reason, reasonFetch)
	}
	if v.FetchCost != 2.0 || v.RecomputeCost != 40.0 {
		t.Fatalf("costs = fetch %v / recompute %v, want 2.0 / 40.0", v.FetchCost, v.RecomputeCost)
	}
}

func TestPeerFetchTierPeerHoldsNothing(t *testing.T) {
	peer := PeerKVTier{HeldBlocks: 0, BytesPerBlock: 100}
	v := peer.Choose(PrefixNeed{Blocks: 4}, FetchLink{BytesPerUnit: 200}, RecomputeLocal{PerBlock: 10})
	if v.Fetch {
		t.Fatalf("expected recompute when peer holds nothing, got %+v", v)
	}
	if v.Reason != reasonPeerShort {
		t.Fatalf("reason = %q, want %q", v.Reason, reasonPeerShort)
	}
}

func TestPeerFetchTierPartialHoldRecomputes(t *testing.T) {
	peer := PeerKVTier{HeldBlocks: 3, BytesPerBlock: 100}
	v := peer.Choose(PrefixNeed{Blocks: 4}, FetchLink{BytesPerUnit: 200}, RecomputeLocal{PerBlock: 10})
	if v.Fetch || v.Reason != reasonPeerShort {
		t.Fatalf("expected peer_short recompute, got %+v", v)
	}
}

func TestPeerFetchTierFetchCostExceedsRecompute(t *testing.T) {
	peer := PeerKVTier{HeldBlocks: 4, BytesPerBlock: 1000}
	v := peer.Choose(PrefixNeed{Blocks: 4}, FetchLink{BytesPerUnit: 1}, RecomputeLocal{PerBlock: 10})
	if v.Fetch {
		t.Fatalf("expected recompute when fetch dearer, got %+v", v)
	}
	if v.Reason != reasonRecomputeCheaper {
		t.Fatalf("reason = %q, want %q", v.Reason, reasonRecomputeCheaper)
	}
	if v.FetchCost <= v.RecomputeCost {
		t.Fatalf("expected fetch cost %v > recompute %v", v.FetchCost, v.RecomputeCost)
	}
}

func TestPeerFetchTierTieRecomputes(t *testing.T) {
	peer := PeerKVTier{HeldBlocks: 2, BytesPerBlock: 10}
	v := peer.Choose(PrefixNeed{Blocks: 2}, FetchLink{BytesPerUnit: 1}, RecomputeLocal{PerBlock: 10})
	if v.Fetch {
		t.Fatalf("expected recompute on tie, got %+v", v)
	}
	if v.FetchCost != v.RecomputeCost {
		t.Fatalf("expected equal costs, got fetch %v / recompute %v", v.FetchCost, v.RecomputeCost)
	}
}

func TestPeerFetchTierReadOnlyInvariant(t *testing.T) {
	peer := PeerKVTier{HeldBlocks: 8, BytesPerBlock: 100}
	before := peer
	_ = peer.Choose(PrefixNeed{Blocks: 4}, FetchLink{BytesPerUnit: 200}, RecomputeLocal{PerBlock: 10})
	if peer != before {
		t.Fatalf("choice mutated peer tier: before %+v after %+v", before, peer)
	}
}

func TestPeerFetchTierDegenerateFailsClosed(t *testing.T) {
	inf := 1.0
	for {
		inf *= 1e300
		if inf > 1e307 {
			break
		}
	}
	posInf := inf * inf
	nan := posInf - posInf

	cases := []struct {
		name   string
		peer   PeerKVTier
		need   PrefixNeed
		link   FetchLink
		local  RecomputeLocal
		reason string
	}{
		{"no need", PeerKVTier{HeldBlocks: 8, BytesPerBlock: 100}, PrefixNeed{Blocks: 0}, FetchLink{BytesPerUnit: 200}, RecomputeLocal{PerBlock: 10}, reasonNoNeed},
		{"negative need", PeerKVTier{HeldBlocks: 8, BytesPerBlock: 100}, PrefixNeed{Blocks: -3}, FetchLink{BytesPerUnit: 200}, RecomputeLocal{PerBlock: 10}, reasonNoNeed},
		{"zero bytes per block", PeerKVTier{HeldBlocks: 8, BytesPerBlock: 0}, PrefixNeed{Blocks: 4}, FetchLink{BytesPerUnit: 200}, RecomputeLocal{PerBlock: 10}, reasonBadInput},
		{"negative bytes per block", PeerKVTier{HeldBlocks: 8, BytesPerBlock: -5}, PrefixNeed{Blocks: 4}, FetchLink{BytesPerUnit: 200}, RecomputeLocal{PerBlock: 10}, reasonBadInput},
		{"zero link rate", PeerKVTier{HeldBlocks: 8, BytesPerBlock: 100}, PrefixNeed{Blocks: 4}, FetchLink{BytesPerUnit: 0}, RecomputeLocal{PerBlock: 10}, reasonBadInput},
		{"negative link rate", PeerKVTier{HeldBlocks: 8, BytesPerBlock: 100}, PrefixNeed{Blocks: 4}, FetchLink{BytesPerUnit: -1}, RecomputeLocal{PerBlock: 10}, reasonBadInput},
		{"nan link rate", PeerKVTier{HeldBlocks: 8, BytesPerBlock: 100}, PrefixNeed{Blocks: 4}, FetchLink{BytesPerUnit: nan}, RecomputeLocal{PerBlock: 10}, reasonBadInput},
		{"inf link rate", PeerKVTier{HeldBlocks: 8, BytesPerBlock: 100}, PrefixNeed{Blocks: 4}, FetchLink{BytesPerUnit: posInf}, RecomputeLocal{PerBlock: 10}, reasonBadInput},
		{"negative recompute", PeerKVTier{HeldBlocks: 8, BytesPerBlock: 100}, PrefixNeed{Blocks: 4}, FetchLink{BytesPerUnit: 200}, RecomputeLocal{PerBlock: -1}, reasonBadInput},
		{"nan recompute", PeerKVTier{HeldBlocks: 8, BytesPerBlock: 100}, PrefixNeed{Blocks: 4}, FetchLink{BytesPerUnit: 200}, RecomputeLocal{PerBlock: nan}, reasonBadInput},
	}
	for _, c := range cases {
		v := c.peer.Choose(c.need, c.link, c.local)
		if v.Fetch {
			t.Fatalf("%s: expected recompute, got fetch %+v", c.name, v)
		}
		if v.Reason != c.reason {
			t.Fatalf("%s: reason = %q, want %q", c.name, v.Reason, c.reason)
		}
	}
}
