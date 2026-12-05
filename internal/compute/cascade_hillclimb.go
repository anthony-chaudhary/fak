package compute

import (
	"encoding/json"
	"fmt"
	"time"
)

type CascadeClimbConfig struct {
	ConcurrentAgents int     `json:"concurrent_agents"`
	PrefixTokens     int     `json:"prefix_tokens"`
	SuffixTokens     int     `json:"suffix_tokens"`
	NumHeads         int     `json:"num_heads"`
	NumKVHeads       int     `json:"num_kv_heads"`
	HeadDim          int     `json:"head_dim"`
	NumLayers        int     `json:"num_layers"`
	VRAMBudgetBytes  int64   `json:"vram_budget_bytes"`
	MaxAllowedDiff   float64 `json:"max_allowed_diff"`
}

type CascadeClimbCandidate struct {
	NSplits     int                 `json:"n_splits"`
	QueryTileBM int                 `json:"query_tile_bm"`
	PrefixQuant CascadePrefixFormat `json:"prefix_quant"`
	SuffixQuant CascadeSuffixFormat `json:"suffix_quant"`
}

type CascadeClimbMeasurement struct {
	PerSeqTokPerSec float64
	AggTokPerSec    float64
	MaxDiff         float64
	VRAMBytes       int64
}

type CascadeClimbStep struct {
	Step            int                   `json:"step"`
	Variable        string                `json:"variable"`
	Candidate       CascadeClimbCandidate `json:"candidate"`
	PerSeqTokPerSec float64               `json:"per_seq_tok_per_sec"`
	AggTokPerSec    float64               `json:"agg_tok_per_sec"`
	MaxDiff         float64               `json:"max_diff"`
	VRAMBytes       int64                 `json:"vram_bytes"`
	Kept            bool                  `json:"kept"`
	Reason          string                `json:"reason"`
}

type CascadeClimbReceipt struct {
	Schema         string                `json:"schema"`
	Config         CascadeClimbConfig    `json:"config"`
	Initial        CascadeClimbCandidate `json:"initial"`
	Best           CascadeClimbCandidate `json:"best"`
	InitialPerSeq  float64               `json:"initial_per_seq_tok_per_sec"`
	BestPerSeq     float64               `json:"best_per_seq_tok_per_sec"`
	Speedup        float64               `json:"speedup"`
	ParityPassed   bool                  `json:"parity_passed"`
	MonotonicKept  bool                  `json:"monotonic_kept"`
	Steps          []CascadeClimbStep    `json:"steps"`
	CompletedAtUTC string                `json:"completed_at_utc"`
}

func (r CascadeClimbReceipt) MarshalJSONPretty() ([]byte, error) {
	return json.MarshalIndent(r, "", "  ")
}

type CascadeClimbEvaluator func(cfg CascadeClimbConfig, cand CascadeClimbCandidate) (CascadeClimbMeasurement, error)

func RunCascadeHillClimb(cfg CascadeClimbConfig, eval CascadeClimbEvaluator) (CascadeClimbReceipt, error) {
	if eval == nil {
		return CascadeClimbReceipt{}, fmt.Errorf("cascade hill-climb: nil evaluator")
	}
	if cfg.VRAMBudgetBytes <= 0 {
		cfg.VRAMBudgetBytes = int64(16) << 30
	}
	if cfg.MaxAllowedDiff <= 0 {
		cfg.MaxAllowedDiff = 5e-2
	}

	initial := CascadeClimbCandidate{
		NSplits:     8,
		QueryTileBM: 16,
		PrefixQuant: CascadePrefixF16,
		SuffixQuant: CascadeSuffixFP8E4M3,
	}
	baseM, err := eval(cfg, initial)
	if err != nil {
		return CascadeClimbReceipt{}, fmt.Errorf("baseline eval: %w", err)
	}
	if baseM.MaxDiff > cfg.MaxAllowedDiff {
		return CascadeClimbReceipt{}, fmt.Errorf("baseline parity failed: maxDiff=%.4e > %.4e", baseM.MaxDiff, cfg.MaxAllowedDiff)
	}

	best := initial
	bestM := baseM
	var steps []CascadeClimbStep
	stepNum := 0
	monotonic := true

	tryCandidate := func(variable string, cand CascadeClimbCandidate) error {
		stepNum++
		m, evalErr := eval(cfg, cand)
		if evalErr != nil {
			steps = append(steps, CascadeClimbStep{
				Step: stepNum, Variable: variable, Candidate: cand, Kept: false, Reason: evalErr.Error(),
			})
			return nil
		}
		kept := false
		reason := "no_gain"
		if m.MaxDiff > cfg.MaxAllowedDiff {
			reason = fmt.Sprintf("parity_fail(%.3e)", m.MaxDiff)
		} else if m.VRAMBytes > cfg.VRAMBudgetBytes {
			reason = fmt.Sprintf("vram_exceeded(%d)", m.VRAMBytes)
		} else if m.PerSeqTokPerSec > bestM.PerSeqTokPerSec*1.01 {
			if m.PerSeqTokPerSec < bestM.PerSeqTokPerSec {
				monotonic = false
			}
			kept = true
			reason = "improved"
			best = cand
			bestM = m
		}
		steps = append(steps, CascadeClimbStep{
			Step:            stepNum,
			Variable:        variable,
			Candidate:       cand,
			PerSeqTokPerSec: m.PerSeqTokPerSec,
			AggTokPerSec:    m.AggTokPerSec,
			MaxDiff:         m.MaxDiff,
			VRAMBytes:       m.VRAMBytes,
			Kept:            kept,
			Reason:          reason,
		})
		return nil
	}

	for _, bm := range []int{32} {
		cand := best
		cand.QueryTileBM = bm
		if err := tryCandidate("query_tile_bm", cand); err != nil {
			return CascadeClimbReceipt{}, err
		}
	}
	for _, sp := range []int{16, 32} {
		cand := best
		cand.NSplits = sp
		if err := tryCandidate("n_splits", cand); err != nil {
			return CascadeClimbReceipt{}, err
		}
	}
	for _, pf := range []CascadePrefixFormat{CascadePrefixFP8E4M3, CascadePrefixNVFP4} {
		cand := best
		cand.PrefixQuant = pf
		if err := tryCandidate("prefix_quant", cand); err != nil {
			return CascadeClimbReceipt{}, err
		}
	}
	for _, sf := range []CascadeSuffixFormat{CascadeSuffixQ8_0} {
		cand := best
		cand.SuffixQuant = sf
		if err := tryCandidate("suffix_quant", cand); err != nil {
			return CascadeClimbReceipt{}, err
		}
	}

	speedup := 1.0
	if baseM.PerSeqTokPerSec > 0 {
		speedup = bestM.PerSeqTokPerSec / baseM.PerSeqTokPerSec
	}
	return CascadeClimbReceipt{
		Schema:         "fak.cascade.climb_receipt/1",
		Config:         cfg,
		Initial:        initial,
		Best:           best,
		InitialPerSeq:  baseM.PerSeqTokPerSec,
		BestPerSeq:     bestM.PerSeqTokPerSec,
		Speedup:        speedup,
		ParityPassed:   bestM.MaxDiff <= cfg.MaxAllowedDiff,
		MonotonicKept:  monotonic,
		Steps:          steps,
		CompletedAtUTC: time.Now().UTC().Format(time.RFC3339),
	}, nil
}
