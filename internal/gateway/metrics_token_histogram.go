package gateway

import "math"

const tokenHistogramBucketCount = 100

const defaultTokenHistogramMax = 131072

func tokenBuckets(maxTokens int) []float64 {
	if maxTokens <= 0 {
		return nil
	}
	buckets := make([]float64, tokenHistogramBucketCount)
	if int64(maxTokens) > math.MaxInt64/tokenHistogramBucketCount {
		// Beyond int64-exact scaling (far past any real token ceiling): float-step ladder.
		step := float64(maxTokens) / float64(tokenHistogramBucketCount)
		for i := 1; i <= tokenHistogramBucketCount; i++ {
			buckets[i-1] = step * float64(i)
		}
	} else {
		for i := 1; i <= tokenHistogramBucketCount; i++ {
			buckets[i-1] = float64(int64(maxTokens)*int64(i)) / float64(tokenHistogramBucketCount)
		}
	}
	buckets[tokenHistogramBucketCount-1] = float64(maxTokens) // pin the top edge exactly
	return buckets
}

type tokenHistogram struct {
	edges   []float64
	count   uint64
	sum     uint64
	buckets []uint64 // cumulative: buckets[i] counts observations <= edges[i]
}

func newTokenHistogram(maxTokens int) *tokenHistogram {
	edges := tokenBuckets(maxTokens)
	return &tokenHistogram{edges: edges, buckets: make([]uint64, len(edges))}
}

func (h *tokenHistogram) observeLocked(tokens int) {
	if h == nil || tokens <= 0 {
		return
	}
	h.count++
	h.sum += uint64(tokens)
	v := float64(tokens)
	for i, le := range h.edges {
		if v <= le {
			h.buckets[i]++
		}
	}
}

func (h *tokenHistogram) scaleLocked(maxTokens int) {
	if h == nil || maxTokens <= 0 || h.count != 0 {
		return
	}
	h.edges = tokenBuckets(maxTokens)
	h.buckets = make([]uint64, len(h.edges))
}

type tokenHistogramSnapshot struct {
	count   uint64
	sum     uint64
	buckets []uint64
	edges   []float64
}

// snapshot copies the histogram for rendering. Callers hold inferenceMu.
func (h *tokenHistogram) snapshot() tokenHistogramSnapshot {
	if h == nil {
		return tokenHistogramSnapshot{}
	}
	out := tokenHistogramSnapshot{
		count:   h.count,
		sum:     h.sum,
		edges:   append([]float64(nil), h.edges...),
		buckets: make([]uint64, len(h.buckets)),
	}
	copy(out.buckets, h.buckets)
	return out
}

func (m *gatewayMetrics) scaleTokenHistograms(maxTokens int) {
	if m == nil || maxTokens <= 0 {
		return
	}
	m.inferenceMu.Lock()
	defer m.inferenceMu.Unlock()
	m.inferInputTokenHist.scaleLocked(maxTokens)
	m.inferOutputTokenHist.scaleLocked(maxTokens)
}

func (m *gatewayMetrics) observeInferenceTokenCountsLocked(promptTok, complTok int) {
	if m == nil {
		return
	}
	if m.inferInputTokenHist == nil {
		m.inferInputTokenHist = newTokenHistogram(defaultTokenHistogramMax)
	}
	if m.inferOutputTokenHist == nil {
		m.inferOutputTokenHist = newTokenHistogram(defaultTokenHistogramMax)
	}
	m.inferInputTokenHist.observeLocked(promptTok)
	m.inferOutputTokenHist.observeLocked(complTok)
}
