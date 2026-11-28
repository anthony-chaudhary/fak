// residency_class.go — tensor-class to residency tier mapping and admission
// rules for mixed-residency weight serving (#14094, GR-04).
//
// Provenance: design input from the ISTA-DASLab Qwen3.8-Flash-Next GSQ-RCO
// release (pinned revision ed59f92082b1e93c0e96d60a8b11aab089b52f09). Shard 2
// contains the per_layer_token_embd (PLE) table: 51.2B parameters, fixed
// IQ4_NL, 28.8 GB, sparse row lookup per token.
//
// Clean-room design contract: extends the ggufload classification vocabulary
// without modifying the shipped DeepSeek V4.1 Engram attachment path or
// implementing serving planner tiering (named follow-on).

package ggufload

import (
	"strings"
	"time"
)

// ResidencyTier defines where weights live during inference.
type ResidencyTier string

const (
	// ResidencyTierMatmulResident: memory resident in VRAM or pinned RAM;
	// evaluated every token across dense matrix multiplications.
	ResidencyTierMatmulResident ResidencyTier = "matmul_resident"

	// ResidencyTierLookupPageable: host mmap backed, fault-on-read; admitted
	// only for row-addressed sparse lookups where latency clears the NVMe floor budget.
	ResidencyTierLookupPageable ResidencyTier = "lookup_pageable"
)

// TensorClass categorizes the memory access semantics of a tensor.
type TensorClass string

const (
	// TensorClassMatmul: dense weights accessed every token/every layer.
	TensorClassMatmul TensorClass = "matmul"

	// TensorClassSparseLookup: row-addressed sparse lookup accessed per-token.
	TensorClassSparseLookup TensorClass = "sparse_lookup"
)

// TensorAccessPattern describes per-token memory access behavior.
type TensorAccessPattern string

const (
	// AccessPatternDenseMatmul: full tensor participates in math every forward step.
	AccessPatternDenseMatmul TensorAccessPattern = "dense_matmul"

	// AccessPatternSparseRowLookup: single-row or sparse-row indexed read per token.
	AccessPatternSparseRowLookup TensorAccessPattern = "sparse_row_lookup"
)

// DefaultPageableAlpha is the default share of inter-token interval allowed for
// an NVMe row-read fault (tentative: 25%).
const DefaultPageableAlpha = 0.25

// DefaultTargetTokensPerSec is the baseline target decode rate (tokens/s).
const DefaultTargetTokensPerSec = 30.0

// PageableBudget computes the allowed read latency budget (seconds) for
// pageable tensor access given a target decode throughput (tok/s) and tolerance alpha.
func PageableBudget(targetTokPerSec float64, alpha float64) float64 {
	if targetTokPerSec <= 0 || alpha <= 0 {
		return 0
	}
	return alpha * (1.0 / targetTokPerSec)
}

// IsPageableAdmitted verifies whether the measured p99 read latency (seconds)
// clears the budget for pageable residency.
func IsPageableAdmitted(measuredP99LatencySec float64, targetTokPerSec float64, alpha float64) bool {
	if measuredP99LatencySec <= 0 {
		return false
	}
	budget := PageableBudget(targetTokPerSec, alpha)
	return measuredP99LatencySec <= budget
}

// ClassifyTensor identifies the TensorClass and TensorAccessPattern based on tensor name.
func ClassifyTensor(name string) (TensorClass, TensorAccessPattern) {
	lower := strings.ToLower(name)
	// Sparse lookup candidates: per-layer token embeddings, word embeddings, engram tables.
	if strings.Contains(lower, "per_layer_token_embd") ||
		strings.Contains(lower, "token_embd") ||
		strings.Contains(lower, "engram") {
		return TensorClassSparseLookup, AccessPatternSparseRowLookup
	}
	// Dense matmul weights: attention, feed-forward, norms, heads.
	return TensorClassMatmul, AccessPatternDenseMatmul
}

// ClassifyTensorResidency maps a tensor to a ResidencyTier based on its name,
// shape, access pattern, and the host NVMe latency measurement.
func ClassifyTensorResidency(
	name string,
	measuredP99LatencySec float64,
	targetTokPerSec float64,
	alpha float64,
) ResidencyTier {
	class, access := ClassifyTensor(name)
	if class == TensorClassSparseLookup && access == AccessPatternSparseRowLookup {
		if IsPageableAdmitted(measuredP99LatencySec, targetTokPerSec, alpha) {
			return ResidencyTierLookupPageable
		}
	}
	return ResidencyTierMatmulResident
}

// LatencyFloorRecord stores the sealed NVMe measurement record for GR-04.
type LatencyFloorRecord struct {
	Timestamp     string  `json:"timestamp"`
	HostIdentity  string  `json:"host_identity"`
	Methodology   string  `json:"methodology"`
	RowSizeBytes  int     `json:"row_size_bytes"`
	Iterations    int     `json:"iterations"`
	LatencyP50Sec float64 `json:"latency_p50_sec"`
	LatencyP95Sec float64 `json:"latency_p95_sec"`
	LatencyP99Sec float64 `json:"latency_p99_sec"`
	TargetTokSec  float64 `json:"target_tok_sec"`
	BudgetAlpha   float64 `json:"budget_alpha"`
	BudgetSec     float64 `json:"budget_sec"`
	PageableAdmit bool    `json:"pageable_admitted"`
}

// FormatTimestamp returns an RFC3339 timestamp string for sealing records.
func FormatTimestamp(t time.Time) string {
	return t.UTC().Format(time.RFC3339)
}
