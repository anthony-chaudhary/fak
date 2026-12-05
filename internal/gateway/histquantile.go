package gateway

import (
	"math"
	"sort"
)

type HistogramBucket struct {
	Bound float64
	Count float64
}

func sortHistogramBuckets(buckets []HistogramBucket) []HistogramBucket {
	out := make([]HistogramBucket, len(buckets))
	copy(out, buckets)
	sort.SliceStable(out, func(i, j int) bool {
		bi, bj := out[i].Bound, out[j].Bound
		if math.IsInf(bi, 1) {
			return false // +Inf sorts last
		}
		if math.IsInf(bj, 1) {
			return true
		}
		return bi < bj
	})
	return out
}

func histogramTotalCount(sorted []HistogramBucket) float64 {
	for i := len(sorted) - 1; i >= 0; i-- {
		if math.IsInf(sorted[i].Bound, 1) {
			return sorted[i].Count
		}
	}
	return sorted[len(sorted)-1].Count
}

func HistQuantile(buckets []HistogramBucket, q float64) (value float64, ok bool) {
	if len(buckets) == 0 {
		return 0, false
	}
	sorted := sortHistogramBuckets(buckets)
	if len(sorted) == 0 {
		return 0, false
	}
	total := histogramTotalCount(sorted)
	if total == 0 {
		return 0, false
	}
	return prometheusQuantile(q, sorted, total), true
}

func prometheusQuantile(quantile float64, sorted []HistogramBucket, totalCount float64) float64 {
	if totalCount == 0 {
		// Source returns None here; the caller guards via the ok return.
		return 0
	}

	// Target rank for the quantile.
	targetRank := quantile * totalCount

	// Find the bucket containing the target rank.
	prevBound := 0.0
	prevCount := 0.0

	for _, b := range sorted {
		if math.IsInf(b.Bound, 1) {
			return prevBound
		}

		currentBound := b.Bound

		if b.Count >= targetRank {
			// Target is in this bucket - interpolate.
			bucketCount := b.Count - prevCount
			if bucketCount == 0 {
				return prevBound
			}
			// Linear interpolation within bucket.
			bucketFraction := (targetRank - prevCount) / bucketCount
			return prevBound + (currentBound-prevBound)*bucketFraction
		}

		prevBound = currentBound
		prevCount = b.Count
	}

	// Fallback: return last finite bound.
	return prevBound
}
