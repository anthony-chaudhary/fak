package gateway

type MutationTiming int

const (
	ApplyDeferred MutationTiming = iota
	ApplyNow
)

// String renders the timing as the wire token an operator surface prints.
func (t MutationTiming) String() string {
	if t == ApplyNow {
		return "now"
	}
	return "deferred"
}

type StagedMutation struct {
	Name            string
	NewPrefixTokens int
	WriteTTL        CacheTTL
}

type MutationResult struct {
	// Name echoes the mutation's command name.
	Name string
	// Timing is the path taken: ApplyDeferred (queued) or ApplyNow (immediate).
	Timing              MutationTiming
	Applied             bool
	CacheCreationTokens int
	RebuildCostUSD      float64
}

type StagedMutationQueue struct {
	pricing CachePricing
	// pending is the FIFO of deferred mutations awaiting the session boundary.
	pending []StagedMutation
}

func NewStagedMutationQueue(pricing CachePricing) *StagedMutationQueue {
	return &StagedMutationQueue{pricing: pricing}
}

func (q *StagedMutationQueue) Mutate(m StagedMutation, now bool) MutationResult {
	if !now {
		q.pending = append(q.pending, m)
		return MutationResult{Name: m.Name, Timing: ApplyDeferred, Applied: false}
	}
	tokens, cost := q.rebuildCost(m.NewPrefixTokens, m.WriteTTL)
	return MutationResult{
		Name:                m.Name,
		Timing:              ApplyNow,
		Applied:             true,
		CacheCreationTokens: tokens,
		RebuildCostUSD:      cost,
	}
}

func (q *StagedMutationQueue) PendingCount() int { return len(q.pending) }

func (q *StagedMutationQueue) ApplyAtBoundary() []MutationResult {
	out := make([]MutationResult, 0, len(q.pending))
	for _, m := range q.pending {
		out = append(out, MutationResult{Name: m.Name, Timing: ApplyDeferred, Applied: true})
	}
	q.pending = nil
	return out
}

func (q *StagedMutationQueue) rebuildCost(prefixTokens int, ttl CacheTTL) (int, float64) {
	if prefixTokens < 0 {
		prefixTokens = 0
	}
	usage := CacheUsage{CacheCreationTokens: prefixTokens, WriteTTL: ttl}
	return prefixTokens, q.pricing.CostUSD(usage)
}

type HarnessMutation interface {
	// MutationName identifies the command (e.g. "skills install").
	MutationName() string
	StablePrefixTokens() int
	// CacheTier is the cache tier the rebuilt prefix is written under.
	CacheTier() CacheTTL
}

func StageHarnessMutation(q *StagedMutationQueue, h HarnessMutation, now bool) MutationResult {
	return q.Mutate(StagedMutation{
		Name:            h.MutationName(),
		NewPrefixTokens: h.StablePrefixTokens(),
		WriteTTL:        h.CacheTier(),
	}, now)
}
