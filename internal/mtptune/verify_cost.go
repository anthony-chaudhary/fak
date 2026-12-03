package mtptune

import (
	"errors"
	"fmt"
	"sort"
)

// ErrVerifyCostStale is returned when a measured verify-cost table no longer
// matches the active backend/kernel identity and must be re-derived.
var ErrVerifyCostStale = errors.New("mtptune: verify cost table stale for active kernel identity")

// KernelIdentity identifies a backend and kernel compilation/dispatch path.
// Any change to Backend, KernelPath, or KernelDigest invalidates previously
// derived verify-cost tables and depth selections.
type KernelIdentity struct {
	Backend      string `json:"backend"`
	KernelPath   string `json:"kernel_path"`
	KernelDigest string `json:"kernel_digest"`
}

// VerifyCostPoint records the measured verification step latency in
// milliseconds at verification width M (draft tokens + 1 target token).
type VerifyCostPoint struct {
	M      int     `json:"m"`
	CostMs float64 `json:"cost_ms"`
}

// VerifyCostTable stores measured verify cost(M) samples for a specific
// backend/kernel path so speculative depth selection reflects real hardware
// cliffs rather than a linear analytic term.
type VerifyCostTable struct {
	Kernel KernelIdentity    `json:"kernel"`
	Points []VerifyCostPoint `json:"points"`
}

// NewVerifyCostTable validates and normalizes a measured verify-cost table
// sorted by ascending width M.
func NewVerifyCostTable(kernel KernelIdentity, points []VerifyCostPoint) (*VerifyCostTable, error) {
	if kernel.Backend == "" || kernel.KernelPath == "" {
		return nil, errors.New("mtptune: kernel backend and path are required")
	}
	if len(points) == 0 {
		return nil, errors.New("mtptune: at least one verify cost point is required")
	}
	sorted := make([]VerifyCostPoint, len(points))
	copy(sorted, points)
	sort.Slice(sorted, func(i, j int) bool {
		return sorted[i].M < sorted[j].M
	})
	for i, pt := range sorted {
		if pt.M < 1 || pt.CostMs <= 0 {
			return nil, fmt.Errorf("mtptune: invalid verify cost point (%d, %v)", pt.M, pt.CostMs)
		}
		if i > 0 && sorted[i-1].M == pt.M {
			return nil, fmt.Errorf("mtptune: duplicate verify width M=%d", pt.M)
		}
	}
	return &VerifyCostTable{
		Kernel: kernel,
		Points: sorted,
	}, nil
}

// IsValidFor reports whether the table was measured for the given kernel identity.
func (t *VerifyCostTable) IsValidFor(id KernelIdentity) bool {
	if t == nil {
		return false
	}
	return t.Kernel == id
}

// LookupCostMs returns the measured (or piecewise-linearly interpolated)
// verification cost in milliseconds for width M. Returns false if M is outside
// the measured range [Points[0].M, Points[last].M].
func (t *VerifyCostTable) LookupCostMs(m int) (float64, bool) {
	if t == nil || len(t.Points) == 0 || m < t.Points[0].M || m > t.Points[len(t.Points)-1].M {
		return 0, false
	}
	for i, pt := range t.Points {
		if pt.M == m {
			return pt.CostMs, true
		}
		if pt.M > m {
			prev := t.Points[i-1]
			frac := float64(m-prev.M) / float64(pt.M-prev.M)
			return prev.CostMs + frac*(pt.CostMs-prev.CostMs), true
		}
	}
	return 0, false
}

// SelectOptimalDepth chooses the speculative draft depth K in [1..maxDepth]
// that maximizes expected accepted tokens per millisecond using the measured
// verify cost at width M = K + 1. Returns ErrVerifyCostStale if the kernel
// identity changed so callers re-derive the cost table and depth.
func SelectOptimalDepth(table *VerifyCostTable, active KernelIdentity, acceptProbs []float64, maxDepth int) (int, error) {
	if !table.IsValidFor(active) {
		return 0, ErrVerifyCostStale
	}
	if maxDepth < 1 {
		return 0, errors.New("mtptune: maxDepth must be >= 1")
	}
	if len(acceptProbs) < maxDepth {
		maxDepth = len(acceptProbs)
	}
	if maxDepth < 1 {
		return 0, errors.New("mtptune: acceptProbs must be non-empty")
	}

	bestK := 0
	bestThroughput := -1.0
	cumProb := 1.0
	expectedAccepted := 1.0 // 1 target token always verified

	for k := 1; k <= maxDepth; k++ {
		p := acceptProbs[k-1]
		if p < 0 {
			p = 0
		} else if p > 1 {
			p = 1
		}
		cumProb *= p
		expectedAccepted += cumProb

		costMs, ok := table.LookupCostMs(k + 1)
		if !ok || costMs <= 0 {
			continue
		}
		tps := expectedAccepted / costMs
		if tps > bestThroughput {
			bestThroughput = tps
			bestK = k
		}
	}
	if bestK == 0 {
		return 0, errors.New("mtptune: no measured verify cost covers depths 1..maxDepth")
	}
	return bestK, nil
}
