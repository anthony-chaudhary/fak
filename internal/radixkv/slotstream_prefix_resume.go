package radixkv

// PrefixResumeKey identifies the exact arithmetic and prefill-pass configuration
// under which a prefix state was captured.
type PrefixResumeKey struct {
	ModelID       string
	PassSize      int
	DraftMode     string
	ArithmeticTag string
}

// PrefixResumeCandidate describes a retained prefix state on disk or in memory.
type PrefixResumeCandidate struct {
	Key                PrefixResumeKey
	TokenCount         int
	AllTokensPrefilled bool // true only if every token was read in prefill passes (not decoded 1-at-a-time)
}

// CanResumePrefixState enforces the prefix resume rule: a retained state may be
// resumed only when its length is an exact multiple of the request's pass size
// (or an explicit pass boundary), every token was read under prefill, and the
// pass-size, model, draft-mode, and arithmetic key match.
func CanResumePrefixState(req PrefixResumeKey, passBoundaries []int, cand PrefixResumeCandidate) bool {
	if cand.TokenCount <= 0 || !cand.AllTokensPrefilled {
		return false
	}
	if cand.Key != req {
		return false
	}
	if len(passBoundaries) > 0 {
		for _, b := range passBoundaries {
			if b == cand.TokenCount {
				return true
			}
		}
		return false
	}
	return req.PassSize > 0 && cand.TokenCount%req.PassSize == 0
}
