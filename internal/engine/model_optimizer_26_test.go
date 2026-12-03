package engine

import "testing"

func TestDecodeAttnSplitCombinePlan_PartitionsAndCombine(t *testing.T) {
	plan, err := BuildDecodeAttnSplitCombinePlan(DecodeAttnSplitCombineSpec{
		BatchSize:    2,
		NumHeads:     32,
		NumKVHeads:   8,
		HeadDim:      128,
		KVSeqLen:     100,
		NumSplits:    6,
		MaxSplits:    8,
		PQuantFormat: AttnQuantFP8,
		EnablePQDQ:   true,
	})
	if err != nil {
		t.Fatalf("BuildDecodeAttnSplitCombinePlan failed: %v", err)
	}
	if !plan.RequiresCombinePass {
		t.Fatalf("expected RequiresCombinePass=true for NumSplits=6")
	}
	if len(plan.Splits) != 6 {
		t.Fatalf("expected 6 splits, got %d", len(plan.Splits))
	}

	covered := 0
	prevEnd := 0
	for i, s := range plan.Splits {
		if s.SplitIndex != i || s.KVStart != prevEnd || s.KVEnd-s.KVStart != s.Tokens || s.Tokens <= 0 {
			t.Fatalf("invalid split %d: %+v (prevEnd=%d)", i, s, prevEnd)
		}
		prevEnd = s.KVEnd
		covered += s.Tokens
	}
	if covered != 100 || prevEnd != 100 {
		t.Fatalf("expected full coverage of 100 tokens, got covered=%d prevEnd=%d", covered, prevEnd)
	}

	expectedOut := int64(2) * 32 * 6 * 128 * 4
	expectedLSE := int64(2) * 32 * 6 * 4
	if plan.PartialOutBytes != expectedOut || plan.PartialLSEBytes != expectedLSE {
		t.Fatalf("unexpected partial buffer sizes: out=%d (want %d) lse=%d (want %d)",
			plan.PartialOutBytes, expectedOut, plan.PartialLSEBytes, expectedLSE)
	}
}

func TestDecodeAttnSplitCombinePlan_SingleSplitSkipsCombine(t *testing.T) {
	plan, err := BuildDecodeAttnSplitCombinePlan(DecodeAttnSplitCombineSpec{
		BatchSize:  1,
		NumHeads:   8,
		NumKVHeads: 8,
		HeadDim:    64,
		KVSeqLen:   1,
	})
	if err != nil {
		t.Fatalf("BuildDecodeAttnSplitCombinePlan failed: %v", err)
	}
	if plan.NumSplits != 1 || plan.RequiresCombinePass {
		t.Fatalf("expected single split without combine pass, got %+v", plan)
	}
	if plan.PQuantFormat != AttnQuantBF16 || plan.EnablePQDQ {
		t.Fatalf("expected default bf16 without QDQ, got %+v", plan)
	}
}

func TestDecodeAttnSplitCombinePlan_RejectsInvalidSpecs(t *testing.T) {
	cases := []struct {
		name string
		spec DecodeAttnSplitCombineSpec
	}{
		{
			name: "zero_kv_len",
			spec: DecodeAttnSplitCombineSpec{BatchSize: 1, NumHeads: 8, NumKVHeads: 8, HeadDim: 64, KVSeqLen: 0},
		},
		{
			name: "gqa_indivisible",
			spec: DecodeAttnSplitCombineSpec{BatchSize: 1, NumHeads: 8, NumKVHeads: 3, HeadDim: 64, KVSeqLen: 32},
		},
		{
			name: "splits_exceed_kv",
			spec: DecodeAttnSplitCombineSpec{BatchSize: 1, NumHeads: 8, NumKVHeads: 8, HeadDim: 64, KVSeqLen: 4, NumSplits: 8},
		},
		{
			name: "qdq_with_bf16",
			spec: DecodeAttnSplitCombineSpec{BatchSize: 1, NumHeads: 8, NumKVHeads: 8, HeadDim: 64, KVSeqLen: 32, PQuantFormat: AttnQuantBF16, EnablePQDQ: true},
		},
		{
			name: "unknown_quant_format",
			spec: DecodeAttnSplitCombineSpec{BatchSize: 1, NumHeads: 8, NumKVHeads: 8, HeadDim: 64, KVSeqLen: 32, PQuantFormat: "int3"},
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if _, err := BuildDecodeAttnSplitCombinePlan(tc.spec); err == nil {
				t.Fatalf("expected error for case %s", tc.name)
			}
		})
	}
}
