package perfledger

import (
	"errors"
	"fmt"
)

// ReplayCapability describes whether a list-metric pipeline supports retaining
// raw per-record values alongside bounded-memory sketch aggregation.
type ReplayCapability struct {
	SupportsPerRecordReplay bool
}

// BoundedListMetricResult holds the finalized summary for a list-valued metric
// aggregated with bounded memory via a t-digest sketch and Welford statistics.
type BoundedListMetricResult struct {
	Count          int64
	Sum            float64
	Min            float64
	Max            float64
	Mean           float64
	StdDev         float64
	SampleStdDev   float64
	Percentiles    PercentileBand
	CentroidCount  int
	ReplayedValues []float64
}

// BoundedListMetricBatch aggregates per-record float64 slices across one or
// more worker shards using bounded-memory TDigest sketches and parallel Welford
// combination, retaining raw values only when SupportsPerRecordReplay is enabled.
type BoundedListMetricBatch struct {
	agg *ListMetricAggregator
	cap ReplayCapability
}

// NewBoundedListMetricBatch constructs a bounded-memory list-metric batch
// aggregator with the given t-digest compression (0 selects DefaultTDigestCompression)
// and replay capability.
func NewBoundedListMetricBatch(compression float64, cap ReplayCapability) (*BoundedListMetricBatch, error) {
	agg, err := NewListMetricAggregator(compression, cap.SupportsPerRecordReplay)
	if err != nil {
		return nil, err
	}
	return &BoundedListMetricBatch{
		agg: agg,
		cap: cap,
	}, nil
}

// AddRecord ingests one record's list of values into the bounded-memory sketch.
func (b *BoundedListMetricBatch) AddRecord(values []float64) error {
	if b == nil || b.agg == nil {
		return errors.New("perfledger: nil BoundedListMetricBatch")
	}
	return b.agg.ObserveList(values)
}

// Merge combines another worker's BoundedListMetricBatch into this batch using
// parallel Welford variance combination and t-digest centroid merging.
func (b *BoundedListMetricBatch) Merge(other *BoundedListMetricBatch) error {
	if b == nil || b.agg == nil {
		return errors.New("perfledger: nil BoundedListMetricBatch")
	}
	if other == nil || other.agg == nil {
		return errors.New("perfledger: cannot merge nil BoundedListMetricBatch")
	}
	if err := b.agg.digest.Merge(other.agg.digest); err != nil {
		return fmt.Errorf("perfledger: merge batch digest: %w", err)
	}
	if b.cap.SupportsPerRecordReplay {
		if vals := other.agg.ReplayedValues(); len(vals) > 0 {
			b.agg.replayed = append(b.agg.replayed, vals...)
		}
	}
	return nil
}

// Finalize computes exact count/sum/min/max, Welford mean/stddev, and t-digest
// percentiles, returning retained values only when SupportsPerRecordReplay is true.
func (b *BoundedListMetricBatch) Finalize() (BoundedListMetricResult, error) {
	if b == nil || b.agg == nil {
		return BoundedListMetricResult{}, errors.New("perfledger: nil BoundedListMetricBatch")
	}
	d := b.agg.digest
	if d.Count() == 0 {
		return BoundedListMetricResult{}, errors.New("perfledger: no samples in BoundedListMetricBatch")
	}
	band, err := d.PercentileBand()
	if err != nil {
		return BoundedListMetricResult{}, err
	}
	res := BoundedListMetricResult{
		Count:         d.Count(),
		Sum:           d.Sum(),
		Min:           d.Min(),
		Max:           d.Max(),
		Mean:          d.Mean(),
		StdDev:        d.StdDev(),
		SampleStdDev:  d.SampleStdDev(),
		Percentiles:   band,
		CentroidCount: d.CentroidCount(),
	}
	if b.cap.SupportsPerRecordReplay {
		res.ReplayedValues = b.agg.ReplayedValues()
	}
	return res, nil
}
