package agent

import (
	"errors"
	"fmt"
)

// DefaultA1L2CacheBytes is a conservative 32 MiB L2 cache budget used when a
// caller does not specify a target device L2 size.
const DefaultA1L2CacheBytes int64 = 32 << 20

// A1ChunkConfig describes the token/expert activation dimensions and L2 cache
// budget for chunked expert-block streaming.
type A1ChunkConfig struct {
	TotalTokens     int
	NumExperts      int
	ActivePerToken  int
	IntermediateDim int
	BytesPerElem    int
	L2CacheBytes    int64
}

// A1ChunkPlan is the computed chunking schedule that keeps per-chunk
// activation intermediates within the L2 cache budget.
type A1ChunkPlan struct {
	ChunkTokens               int
	NumChunks                 int
	BytesPerTokenIntermediate int64
	IntermediateBytesPerChunk int64
	FitsL2                    bool
}

// PlanA1ExpertChunking computes the largest token chunk size whose intermediate
// activation footprint fits inside cfg.L2CacheBytes.
func PlanA1ExpertChunking(cfg A1ChunkConfig) (A1ChunkPlan, error) {
	if cfg.TotalTokens <= 0 {
		return A1ChunkPlan{}, fmt.Errorf("a1 chunking: TotalTokens must be > 0, got %d", cfg.TotalTokens)
	}
	if cfg.NumExperts <= 0 {
		return A1ChunkPlan{}, fmt.Errorf("a1 chunking: NumExperts must be > 0, got %d", cfg.NumExperts)
	}
	if cfg.IntermediateDim <= 0 {
		return A1ChunkPlan{}, fmt.Errorf("a1 chunking: IntermediateDim must be > 0, got %d", cfg.IntermediateDim)
	}
	active := cfg.ActivePerToken
	if active <= 0 {
		active = 1
	}
	if active > cfg.NumExperts {
		active = cfg.NumExperts
	}
	bpe := cfg.BytesPerElem
	if bpe <= 0 {
		bpe = 2 // default fp16/bf16
	}
	l2 := cfg.L2CacheBytes
	if l2 <= 0 {
		l2 = DefaultA1L2CacheBytes
	}

	// Gate + up intermediates per active expert slot for one token.
	perTokenBytes := int64(active) * int64(cfg.IntermediateDim) * int64(bpe) * 2
	maxChunk := int(l2 / perTokenBytes)
	fits := maxChunk >= 1
	if maxChunk < 1 {
		maxChunk = 1
	}
	if maxChunk > cfg.TotalTokens {
		maxChunk = cfg.TotalTokens
	}

	numChunks := (cfg.TotalTokens + maxChunk - 1) / maxChunk
	return A1ChunkPlan{
		ChunkTokens:               maxChunk,
		NumChunks:                 numChunks,
		BytesPerTokenIntermediate: perTokenBytes,
		IntermediateBytesPerChunk: int64(maxChunk) * perTokenBytes,
		FitsL2:                    fits,
	}, nil
}

// StreamA1ExpertChunks streams tokens in L2-sized chunks to fn, returning
// immediately if fn returns an error.
func StreamA1ExpertChunks(tokens [][]float32, cfg A1ChunkConfig, fn func(chunkIdx int, chunk [][]float32) error) error {
	if fn == nil {
		return errors.New("a1 chunking: callback must not be nil")
	}
	if len(tokens) == 0 {
		return nil
	}
	if cfg.TotalTokens <= 0 {
		cfg.TotalTokens = len(tokens)
	}
	plan, err := PlanA1ExpertChunking(cfg)
	if err != nil {
		return err
	}
	chunkIdx := 0
	for start := 0; start < len(tokens); start += plan.ChunkTokens {
		end := start + plan.ChunkTokens
		if end > len(tokens) {
			end = len(tokens)
		}
		if err := fn(chunkIdx, tokens[start:end]); err != nil {
			return err
		}
		chunkIdx++
	}
	return nil
}
