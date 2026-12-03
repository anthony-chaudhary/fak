package compute

// DecodeSplitPolicyInput describes the hardware core count, head geometry,
// and live history length used to choose core-proportional decode splits.
type DecodeSplitPolicyInput struct {
	NumCores        int
	NumQueryHeads   int
	NumKVHeads      int
	HistoryLen      int
	PageSize        int
	MinKeysPerSplit int
	MaxSplits       int
}

// DecodeSplitPlan is the resolved split-KV decode dispatch configuration.
type DecodeSplitPlan struct {
	Splits       int
	TotalBlocks  int
	KeysPerSplit int
	ByKVHead     bool
	Reason       string
}

const (
	defaultMinKeysPerSplit = 64
	defaultMaxDecodeSplits = 64
)

// ComputeCoreProportionalDecodeSplits computes the decode split count from
// GPU core count, KV/query head count, and live history length instead of a
// fixed compile-time chunk constant.
func ComputeCoreProportionalDecodeSplits(in DecodeSplitPolicyInput) DecodeSplitPlan {
	minKeys := in.MinKeysPerSplit
	if minKeys <= 0 {
		minKeys = defaultMinKeysPerSplit
	}
	maxSplits := in.MaxSplits
	if maxSplits <= 0 {
		maxSplits = defaultMaxDecodeSplits
	}

	byKVHead := in.NumKVHeads > 0
	baseHeads := in.NumKVHeads
	if !byKVHead {
		baseHeads = in.NumQueryHeads
	}
	if baseHeads <= 0 {
		baseHeads = 1
	}

	if in.HistoryLen <= minKeys {
		return DecodeSplitPlan{
			Splits:       1,
			TotalBlocks:  baseHeads,
			KeysPerSplit: max(in.HistoryLen, 1),
			ByKVHead:     byKVHead,
			Reason:       "short_context_single_split",
		}
	}

	cores := in.NumCores
	if cores <= 0 {
		cores = baseHeads
	}

	// Target at least one block per core (2x when history is deep enough to
	// amortize combine cost across two waves without under-filling splits).
	targetBlocks := cores
	if in.HistoryLen >= minKeys*4 {
		targetBlocks = cores * 2
	}
	splits := (targetBlocks + baseHeads - 1) / baseHeads
	if splits < 1 {
		splits = 1
	}

	// Bound splits by minimum keys per split and optional page granularity.
	step := minKeys
	if in.PageSize > 1 && step < in.PageSize {
		step = in.PageSize
	}
	maxByHistory := in.HistoryLen / step
	if maxByHistory < 1 {
		maxByHistory = 1
	}
	if splits > maxByHistory {
		splits = maxByHistory
	}
	if splits > maxSplits {
		splits = maxSplits
	}

	keysPerSplit := (in.HistoryLen + splits - 1) / splits
	if in.PageSize > 1 {
		pages := (keysPerSplit + in.PageSize - 1) / in.PageSize
		keysPerSplit = pages * in.PageSize
	}

	return DecodeSplitPlan{
		Splits:       splits,
		TotalBlocks:  baseHeads * splits,
		KeysPerSplit: keysPerSplit,
		ByKVHead:     byKVHead,
		Reason:       "core_proportional",
	}
}
