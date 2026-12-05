package gateway

import "github.com/anthony-chaudhary/fak/internal/vcachegov"

const vcacheGovernorQualitySchema = "fak.vcache.governor-quality.v1"

// vcacheGovernorDecisionQuality is one decision class's slice of the score.
type vcacheGovernorDecisionQuality struct {
	Records int `json:"records"`
	Kept    int `json:"kept"`
}

type vcacheGovernorQualityVars struct {
	Schema string `json:"schema"`
	// Records is how many journal rows were audited (the retained window).
	Records       int  `json:"records"`
	ChainVerified bool `json:"chain_verified"`
	// ChainBreakSeq is the seq of the first row that failed verification (0 when clean).
	ChainBreakSeq uint64                                   `json:"chain_break_seq,omitempty"`
	Kept          int                                      `json:"kept"`
	Score         float64                                  `json:"score"`
	ByDecision    map[string]vcacheGovernorDecisionQuality `json:"by_decision,omitempty"`
	Provenance    string                                   `json:"provenance"`
}

func verifyVCacheGovernorChain(records []vcacheGovernorDecisionRecord) (breakSeq uint64, ok bool) {
	for i, r := range records {
		if i > 0 {
			prev := records[i-1]
			if r.PrevHash != prev.Hash || r.Seq != prev.Seq+1 {
				return r.Seq, false
			}
		}
		if r.Hash != hashVCacheGovernorDecision(r.PrevHash, r) {
			return r.Seq, false
		}
	}
	return 0, true
}

func vcacheGovernorKeepBit(r vcacheGovernorDecisionRecord) bool {
	keep, _ := vcacheGovernorKeepBitOK(r)
	return keep
}

func vcacheGovernorKeepBitOK(r vcacheGovernorDecisionRecord) (keep, recognized bool) {
	warm := r.CacheReadTokens > 0
	switch vcachegov.GovernorDecision(r.Decision) {
	case vcachegov.DecisionRideNatural, vcachegov.DecisionHeartbeatPin:
		// Meant to be held warm — a read is the vindication.
		return warm, true
	case vcachegov.DecisionLazyRebuild, vcachegov.DecisionEvict:
		// Meant to lapse — a read means the governor gave up a prefix that was still hot.
		return !warm, true
	case vcachegov.DecisionNoCache, vcachegov.DecisionExplicitCache:
		return !warm && r.CacheCreationTokens == 0, true
	default:
		// Fail-closed: an unrecognized verdict is never credited.
		return false, false
	}
}

func vcacheGovernorQuality(records []vcacheGovernorDecisionRecord) *vcacheGovernorQualityVars {
	if len(records) == 0 {
		return nil
	}
	out := &vcacheGovernorQualityVars{
		Schema:     vcacheGovernorQualitySchema,
		Records:    len(records),
		Provenance: "DECISION",
	}
	breakSeq, ok := verifyVCacheGovernorChain(records)
	out.ChainVerified = ok
	if !ok {
		out.ChainBreakSeq = breakSeq
		return out
	}
	byDecision := make(map[string]vcacheGovernorDecisionQuality, len(vcacheGovernorDecisionOrder))
	for _, r := range records {
		slice := byDecision[r.Decision]
		slice.Records++
		if vcacheGovernorKeepBit(r) {
			slice.Kept++
			out.Kept++
		}
		byDecision[r.Decision] = slice
	}
	out.ByDecision = byDecision
	out.Score = float64(out.Kept) / float64(out.Records)
	return out
}

func (m *gatewayMetrics) vcacheGovernorQualityVars() *vcacheGovernorQualityVars {
	if m == nil {
		return nil
	}
	return vcacheGovernorQuality(m.vcacheGovernorDecisionRecords())
}
