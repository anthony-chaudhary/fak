package gateway

import "math"

type PrefixNeed struct {
	Blocks int
}

type PeerKVTier struct {
	HeldBlocks    int
	BytesPerBlock int64
}

type FetchLink struct {
	BytesPerUnit float64
}

type RecomputeLocal struct {
	PerBlock float64
}

type FetchVerdict struct {
	Fetch         bool
	FetchCost     float64
	RecomputeCost float64
	Reason        string
}

const (
	reasonFetch            = "fetch"
	reasonRecomputeCheaper = "recompute_cheaper"
	reasonPeerShort        = "peer_short"
	// reasonNoNeed: the request needs nothing, so there is nothing to fetch.
	reasonNoNeed   = "no_need"
	reasonBadInput = "bad_input"
)

func (t PeerKVTier) Choose(need PrefixNeed, link FetchLink, local RecomputeLocal) FetchVerdict {
	// Nothing needed: no fetch, recompute is a no-op of zero cost. Fail closed.
	if need.Blocks <= 0 {
		return FetchVerdict{Fetch: false, Reason: reasonNoNeed}
	}

	if t.HeldBlocks < need.Blocks {
		return FetchVerdict{Fetch: false, Reason: reasonPeerShort}
	}

	// Degenerate cost inputs fail closed to the local recompute.
	if t.BytesPerBlock <= 0 ||
		link.BytesPerUnit <= 0 || math.IsNaN(link.BytesPerUnit) || math.IsInf(link.BytesPerUnit, 0) ||
		local.PerBlock < 0 || math.IsNaN(local.PerBlock) || math.IsInf(local.PerBlock, 0) {
		return FetchVerdict{Fetch: false, Reason: reasonBadInput}
	}

	// Only the NEEDED blocks move over the link, even if the peer holds more.
	bytes := float64(need.Blocks) * float64(t.BytesPerBlock)
	fetchCost := bytes / link.BytesPerUnit
	recomputeCost := float64(need.Blocks) * local.PerBlock

	if math.IsNaN(fetchCost) || math.IsInf(fetchCost, 0) {
		return FetchVerdict{Fetch: false, Reason: reasonBadInput}
	}

	v := FetchVerdict{FetchCost: fetchCost, RecomputeCost: recomputeCost}
	if fetchCost < recomputeCost {
		v.Fetch = true
		v.Reason = reasonFetch
	} else {
		v.Reason = reasonRecomputeCheaper
	}
	return v
}
