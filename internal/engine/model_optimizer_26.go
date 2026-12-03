package engine

import "fmt"

const defaultDecodeAttnMaxSplits = 16

// AttentionQuantFormat identifies the intermediate P-matrix quantization format.
type AttentionQuantFormat string

const (
	AttnQuantBF16  AttentionQuantFormat = "bf16"
	AttnQuantFP8   AttentionQuantFormat = "fp8"
	AttnQuantNVFP4 AttentionQuantFormat = "nvfp4"
)

// DecodeAttnSplitCombineSpec describes the shape and quantization parameters for a
// split-KV decode attention pass with optional combine reduction and P-matrix QDQ.
type DecodeAttnSplitCombineSpec struct {
	BatchSize    int
	NumHeads     int
	NumKVHeads   int
	HeadDim      int
	KVSeqLen     int
	NumSplits    int
	MaxSplits    int
	PQuantFormat AttentionQuantFormat
	EnablePQDQ   bool
}

// DecodeAttnSplitSlice defines one KV-sequence partition assigned to a split-KV worker.
type DecodeAttnSplitSlice struct {
	SplitIndex int
	KVStart    int
	KVEnd      int
	Tokens     int
}

// DecodeAttnSplitCombinePlan is the validated split-KV and combine execution plan.
type DecodeAttnSplitCombinePlan struct {
	BatchSize           int
	NumHeads            int
	NumKVHeads          int
	HeadDim             int
	KVSeqLen            int
	NumSplits           int
	Splits              []DecodeAttnSplitSlice
	RequiresCombinePass bool
	PartialOutBytes     int64
	PartialLSEBytes     int64
	PQuantFormat        AttentionQuantFormat
	EnablePQDQ          bool
}

// BuildDecodeAttnSplitCombinePlan validates spec and constructs a contiguous split-KV
// decode attention plan with partial buffer sizing and combine-pass requirements.
func BuildDecodeAttnSplitCombinePlan(spec DecodeAttnSplitCombineSpec) (DecodeAttnSplitCombinePlan, error) {
	if spec.BatchSize <= 0 || spec.NumHeads <= 0 || spec.NumKVHeads <= 0 || spec.HeadDim <= 0 || spec.KVSeqLen <= 0 {
		return DecodeAttnSplitCombinePlan{}, fmt.Errorf("engine: decode attention dimensions must be positive (batch=%d heads=%d kv_heads=%d head_dim=%d kv_len=%d)",
			spec.BatchSize, spec.NumHeads, spec.NumKVHeads, spec.HeadDim, spec.KVSeqLen)
	}
	if spec.NumHeads%spec.NumKVHeads != 0 {
		return DecodeAttnSplitCombinePlan{}, fmt.Errorf("engine: num_heads (%d) must be divisible by num_kv_heads (%d)", spec.NumHeads, spec.NumKVHeads)
	}
	if spec.NumSplits < 0 || spec.MaxSplits < 0 {
		return DecodeAttnSplitCombinePlan{}, fmt.Errorf("engine: split bounds must be non-negative (num_splits=%d max_splits=%d)", spec.NumSplits, spec.MaxSplits)
	}

	pFmt := spec.PQuantFormat
	if pFmt == "" {
		pFmt = AttnQuantBF16
	}
	switch pFmt {
	case AttnQuantBF16, AttnQuantFP8, AttnQuantNVFP4:
	default:
		return DecodeAttnSplitCombinePlan{}, fmt.Errorf("engine: unsupported P quant format %q", pFmt)
	}
	if spec.EnablePQDQ && pFmt == AttnQuantBF16 {
		return DecodeAttnSplitCombinePlan{}, fmt.Errorf("engine: EnablePQDQ requires fp8 or nvfp4 PQuantFormat, got %q", pFmt)
	}

	maxSplits := spec.MaxSplits
	if maxSplits == 0 {
		maxSplits = defaultDecodeAttnMaxSplits
	}

	numSplits := spec.NumSplits
	if numSplits == 0 {
		numSplits = min(spec.KVSeqLen, maxSplits)
	}
	if numSplits > spec.KVSeqLen {
		return DecodeAttnSplitCombinePlan{}, fmt.Errorf("engine: num_splits (%d) exceeds kv_seq_len (%d)", numSplits, spec.KVSeqLen)
	}
	if numSplits > maxSplits {
		return DecodeAttnSplitCombinePlan{}, fmt.Errorf("engine: num_splits (%d) exceeds max_splits (%d)", numSplits, maxSplits)
	}

	splits := make([]DecodeAttnSplitSlice, 0, numSplits)
	base := spec.KVSeqLen / numSplits
	rem := spec.KVSeqLen % numSplits
	cursor := 0
	for i := 0; i < numSplits; i++ {
		count := base
		if i < rem {
			count++
		}
		splits = append(splits, DecodeAttnSplitSlice{
			SplitIndex: i,
			KVStart:    cursor,
			KVEnd:      cursor + count,
			Tokens:     count,
		})
		cursor += count
	}

	headsPerBatch := int64(spec.BatchSize) * int64(spec.NumHeads) * int64(numSplits)
	return DecodeAttnSplitCombinePlan{
		BatchSize:           spec.BatchSize,
		NumHeads:            spec.NumHeads,
		NumKVHeads:          spec.NumKVHeads,
		HeadDim:             spec.HeadDim,
		KVSeqLen:            spec.KVSeqLen,
		NumSplits:           numSplits,
		Splits:              splits,
		RequiresCombinePass: numSplits > 1,
		PartialOutBytes:     headsPerBatch * int64(spec.HeadDim) * 4,
		PartialLSEBytes:     headsPerBatch * 4,
		PQuantFormat:        pFmt,
		EnablePQDQ:          spec.EnablePQDQ,
	}, nil
}
