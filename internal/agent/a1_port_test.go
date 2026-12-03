package agent

import (
	"errors"
	"testing"
)

func TestA1PlanExpertChunkingKeepsIntermediatesL2Resident(t *testing.T) {
	// 16K tokens x 256 experts, top-8 active, 2048 intermediate dim, bf16 (2 bytes).
	cfg := A1ChunkConfig{
		TotalTokens:     16384,
		NumExperts:      256,
		ActivePerToken:  8,
		IntermediateDim: 2048,
		BytesPerElem:    2,
		L2CacheBytes:    32 << 20, // 32 MiB L2
	}
	plan, err := PlanA1ExpertChunking(cfg)
	if err != nil {
		t.Fatalf("PlanA1ExpertChunking: %v", err)
	}
	if !plan.FitsL2 {
		t.Fatalf("expected plan to fit L2, got FitsL2=false (perToken=%d)", plan.BytesPerTokenIntermediate)
	}
	if plan.IntermediateBytesPerChunk > cfg.L2CacheBytes {
		t.Fatalf("chunk intermediate %d exceeds L2 budget %d", plan.IntermediateBytesPerChunk, cfg.L2CacheBytes)
	}
	if plan.ChunkTokens >= cfg.TotalTokens {
		t.Fatalf("expected chunking < TotalTokens (%d), got %d", cfg.TotalTokens, plan.ChunkTokens)
	}
	if plan.NumChunks*plan.ChunkTokens < cfg.TotalTokens {
		t.Fatalf("NumChunks (%d) * ChunkTokens (%d) < TotalTokens (%d)", plan.NumChunks, plan.ChunkTokens, cfg.TotalTokens)
	}
}

func TestA1StreamExpertChunksVisitsAllTokensAndPropagatesError(t *testing.T) {
	tokens := make([][]float32, 100)
	for i := range tokens {
		tokens[i] = []float32{float32(i)}
	}
	cfg := A1ChunkConfig{
		TotalTokens:     len(tokens),
		NumExperts:      256,
		ActivePerToken:  8,
		IntermediateDim: 2048,
		BytesPerElem:    2,
		L2CacheBytes:    1 << 20, // 1 MiB -> forces multiple chunks
	}
	var seen int
	var prev float32 = -1
	err := StreamA1ExpertChunks(tokens, cfg, func(chunkIdx int, chunk [][]float32) error {
		if len(chunk) == 0 {
			t.Fatalf("chunk %d is empty", chunkIdx)
		}
		for _, tok := range chunk {
			if tok[0] != prev+1 {
				t.Fatalf("out of order token: got %v after %v", tok[0], prev)
			}
			prev = tok[0]
			seen++
		}
		return nil
	})
	if err != nil {
		t.Fatalf("StreamA1ExpertChunks: %v", err)
	}
	if seen != len(tokens) {
		t.Fatalf("seen %d tokens, want %d", seen, len(tokens))
	}

	sentinel := errors.New("stop")
	err = StreamA1ExpertChunks(tokens, cfg, func(chunkIdx int, chunk [][]float32) error {
		if chunkIdx == 1 {
			return sentinel
		}
		return nil
	})
	if !errors.Is(err, sentinel) {
		t.Fatalf("expected sentinel error, got %v", err)
	}
}

func TestA1PlanExpertChunkingRejectsInvalidConfig(t *testing.T) {
	if _, err := PlanA1ExpertChunking(A1ChunkConfig{TotalTokens: 0, NumExperts: 8, IntermediateDim: 64}); err == nil {
		t.Fatal("expected error for TotalTokens=0")
	}
	if _, err := PlanA1ExpertChunking(A1ChunkConfig{TotalTokens: 16, NumExperts: 0, IntermediateDim: 64}); err == nil {
		t.Fatal("expected error for NumExperts=0")
	}
	if _, err := PlanA1ExpertChunking(A1ChunkConfig{TotalTokens: 16, NumExperts: 8, IntermediateDim: 0}); err == nil {
		t.Fatal("expected error for IntermediateDim=0")
	}
}
