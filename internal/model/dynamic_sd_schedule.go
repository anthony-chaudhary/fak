package model

import (
	"errors"
	"sort"
)

type SDSchedulePoint struct {
	BatchSize int
	K         int
}

type DynamicSDSchedule struct {
	table        []int
	maxBatchSize int
}

var (
	// ErrEmptySchedule is returned when no (batch_size, K) points are supplied.
	ErrEmptySchedule = errors.New("model: dynamic SD schedule requires at least one point")
	// ErrNonPositiveMaxBatch is returned when maxBatchSize <= 0.
	ErrNonPositiveMaxBatch = errors.New("model: dynamic SD schedule max batch size must be positive")
	// ErrNegativeMaxK is returned when the configured K maximum is < 0.
	ErrNegativeMaxK = errors.New("model: dynamic SD schedule max K must be non-negative")
	// ErrNonPositiveBatch is returned when a point's batch size is <= 0.
	ErrNonPositiveBatch = errors.New("model: dynamic SD schedule batch size must be positive")
	ErrFirstBatchNotOne = errors.New("model: dynamic SD schedule must start at batch size 1")
	// ErrNegativeK is returned when a point's K is < 0.
	ErrNegativeK = errors.New("model: dynamic SD schedule K must be non-negative")
	// ErrKOutOfRange is returned when a point's K exceeds the configured maximum.
	ErrKOutOfRange = errors.New("model: dynamic SD schedule K exceeds the configured maximum")
	// ErrDuplicateBatchSize is returned when two points share a batch size.
	ErrDuplicateBatchSize = errors.New("model: dynamic SD schedule has a duplicate batch size")
	// ErrNonMonotonicK is returned when K increases as batch size increases.
	ErrNonMonotonicK = errors.New("model: dynamic SD schedule K must be non-increasing with batch size")
)

func NewDynamicSDSchedule(points []SDSchedulePoint, maxBatchSize, maxK int) (DynamicSDSchedule, error) {
	if maxBatchSize <= 0 {
		return DynamicSDSchedule{}, ErrNonPositiveMaxBatch
	}
	if maxK < 0 {
		return DynamicSDSchedule{}, ErrNegativeMaxK
	}
	if len(points) == 0 {
		return DynamicSDSchedule{}, ErrEmptySchedule
	}

	sorted := make([]SDSchedulePoint, len(points))
	copy(sorted, points)
	sort.Slice(sorted, func(i, j int) bool { return sorted[i].BatchSize < sorted[j].BatchSize })

	for i := 1; i < len(sorted); i++ {
		if sorted[i].BatchSize == sorted[i-1].BatchSize {
			return DynamicSDSchedule{}, ErrDuplicateBatchSize
		}
	}
	if sorted[0].BatchSize != 1 {
		return DynamicSDSchedule{}, ErrFirstBatchNotOne
	}

	prevK := 0
	for i, p := range sorted {
		if p.BatchSize <= 0 {
			return DynamicSDSchedule{}, ErrNonPositiveBatch
		}
		if p.K < 0 {
			return DynamicSDSchedule{}, ErrNegativeK
		}
		if p.K > maxK {
			return DynamicSDSchedule{}, ErrKOutOfRange
		}
		if i > 0 && p.K > prevK {
			return DynamicSDSchedule{}, ErrNonMonotonicK
		}
		prevK = p.K
	}

	table := make([]int, maxBatchSize+1) // index 0 unused
	next := 1
	lastK := 0
	for _, p := range sorted {
		if p.BatchSize > maxBatchSize {
			break // beyond the covered range; the tail below is already filled
		}
		for b := next; b < p.BatchSize; b++ {
			table[b] = lastK // carry forward the previous K across the gap
		}
		table[p.BatchSize] = p.K
		lastK = p.K
		next = p.BatchSize + 1
		if next > maxBatchSize {
			break
		}
	}
	for b := next; b <= maxBatchSize; b++ {
		table[b] = lastK // tail clamps to the last entry's K
	}

	return DynamicSDSchedule{table: table, maxBatchSize: maxBatchSize}, nil
}

func (s DynamicSDSchedule) K(batchSize int) (int, bool) {
	if len(s.table) == 0 {
		return 0, false
	}
	if batchSize < 1 {
		batchSize = 1
	}
	if batchSize > s.maxBatchSize {
		batchSize = s.maxBatchSize
	}
	return s.table[batchSize], true
}

func (s DynamicSDSchedule) EffectiveK(batchSize, adaptiveDepth, governorAllowance int) int {
	k, ok := s.K(batchSize)
	if !ok {
		if adaptiveDepth < governorAllowance {
			return adaptiveDepth
		}
		return governorAllowance
	}
	m := k
	if adaptiveDepth < m {
		m = adaptiveDepth
	}
	if governorAllowance < m {
		m = governorAllowance
	}
	return m
}
