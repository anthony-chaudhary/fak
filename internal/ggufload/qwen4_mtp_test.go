package ggufload

import (
	"context"
	"errors"
	"math"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/model"
)

func makeQwen4BaseConfig() model.Config {
	return model.Config{
		ModelType:              "qwen4exp",
		VocabSize:              248320,
		HiddenSize:             2560,
		NumLayers:              48,
		NumHeads:               24,
		NumKVHeads:             2,
		HeadDim:                256,
		NumExperts:             384,
		NumExpertsPerTok:       10,
		MoEIntermediateSize:    640,
		SharedIntermediateSize: 640,
		RopeTheta:              10000000,
		RMSNormEps:             1e-6,
		Qwen4Exp: &model.Qwen4ExpHParams{
			HCCount:         4,
			HCLowRank:       320,
			RopeSections:    []int{11, 11, 10, 0},
			SharedExpertFFN: 640,
		},
	}
}

func makeQwen4MTPFileQ80() *File {
	h := uint64(2560)
	nHead := uint64(24)
	nKV := uint64(2)
	headK := uint64(256)
	qDim := nHead * headK
	kvDim := nKV * headK
	nExp := uint64(384)
	ffExp := uint64(640)
	ffSh := uint64(640)

	meta := map[string]Value{
		"general.architecture":                       {Type: TypeString, Value: "qwen4exp"},
		"qwen4exp.block_count":                       {Type: TypeUint32, Value: uint32(1)},
		"qwen4exp.vocab_size":                        {Type: TypeUint32, Value: uint32(248320)},
		"qwen4exp.embedding_length":                  {Type: TypeUint32, Value: uint32(h)},
		"qwen4exp.attention.head_count":              {Type: TypeUint32, Value: uint32(nHead)},
		"qwen4exp.attention.head_count_kv":           {Type: TypeUint32, Value: uint32(nKV)},
		"qwen4exp.attention.key_length":              {Type: TypeUint32, Value: uint32(headK)},
		"qwen4exp.attention.layer_norm_rms_epsilon":  {Type: TypeFloat32, Value: float32(1e-6)},
		"qwen4exp.attention.recurrent_layers":        {Type: TypeArray, Value: []Value{{Type: TypeBool, Value: false}}},
		"qwen4exp.full_attention_interval":           {Type: TypeUint32, Value: uint32(1)},
		"qwen4exp.mtp.layer_types":                   {Type: TypeArray, Value: []Value{{Type: TypeString, Value: "full_attention"}}},
		"qwen4exp.expert_count":                      {Type: TypeUint32, Value: uint32(nExp)},
		"qwen4exp.expert_used_count":                 {Type: TypeUint32, Value: uint32(10)},
		"qwen4exp.expert_feed_forward_length":        {Type: TypeUint32, Value: uint32(ffExp)},
		"qwen4exp.expert_shared_feed_forward_length": {Type: TypeUint32, Value: uint32(ffSh)},
		"qwen4exp.rope.dimension_count":              {Type: TypeUint32, Value: uint32(64)},
		"qwen4exp.rope.freq_base":                    {Type: TypeFloat32, Value: float32(10000000)},
		"qwen4exp.rope.dimension_sections":           {Type: TypeArray, Value: []Value{{Type: TypeUint32, Value: uint32(11)}, {Type: TypeUint32, Value: uint32(11)}, {Type: TypeUint32, Value: uint32(10)}, {Type: TypeUint32, Value: uint32(0)}}},
	}

	tensors := []TensorInfo{
		{Name: "blk.0.nextn.eh_proj.weight", Dims: []uint64{2 * h, h}, Type: TensorQ8_0},
		{Name: "blk.0.nextn.enorm.weight", Dims: []uint64{h}, Type: TensorF32},
		{Name: "blk.0.nextn.hnorm.weight", Dims: []uint64{h}, Type: TensorF32},
		{Name: "blk.0.nextn.shared_head_norm.weight", Dims: []uint64{h}, Type: TensorF32},
		{Name: "blk.0.attn_norm.weight", Dims: []uint64{h}, Type: TensorF32},
		{Name: "blk.0.post_attention_norm.weight", Dims: []uint64{h}, Type: TensorF32},
		{Name: "blk.0.attn_q.weight", Dims: []uint64{h, 2 * qDim}, Type: TensorQ8_0},
		{Name: "blk.0.attn_k.weight", Dims: []uint64{h, kvDim}, Type: TensorQ8_0},
		{Name: "blk.0.attn_v.weight", Dims: []uint64{h, kvDim}, Type: TensorQ8_0},
		{Name: "blk.0.attn_output.weight", Dims: []uint64{qDim, h}, Type: TensorQ8_0},
		{Name: "blk.0.attn_q_norm.weight", Dims: []uint64{headK}, Type: TensorF32},
		{Name: "blk.0.attn_k_norm.weight", Dims: []uint64{headK}, Type: TensorF32},
		{Name: "blk.0.ffn_gate_inp.weight", Dims: []uint64{h, nExp}, Type: TensorF32},
		{Name: "blk.0.ffn_gate_exps.weight", Dims: []uint64{h, ffExp, nExp}, Type: TensorQ8_0},
		{Name: "blk.0.ffn_up_exps.weight", Dims: []uint64{h, ffExp, nExp}, Type: TensorQ8_0},
		{Name: "blk.0.ffn_down_exps.weight", Dims: []uint64{ffExp, h, nExp}, Type: TensorQ8_0},
		{Name: "blk.0.ffn_gate_shexp.weight", Dims: []uint64{h, ffSh}, Type: TensorQ8_0},
		{Name: "blk.0.ffn_up_shexp.weight", Dims: []uint64{h, ffSh}, Type: TensorQ8_0},
		{Name: "blk.0.ffn_down_shexp.weight", Dims: []uint64{ffSh, h}, Type: TensorQ8_0},
	}

	return &File{
		Version:  Version,
		Metadata: meta,
		Tensors:  tensors,
	}
}

func cloneQwen4MTPFile(src *File) *File {
	dst := *src
	dst.Metadata = make(map[string]Value, len(src.Metadata))
	for k, v := range src.Metadata {
		dst.Metadata[k] = v
	}
	dst.Tensors = make([]TensorInfo, len(src.Tensors))
	for i, ti := range src.Tensors {
		cp := ti
		cp.Dims = append([]uint64(nil), ti.Dims...)
		dst.Tensors[i] = cp
	}
	return &dst
}

func TestQwen4MTPSidecarLoadValidQ80Footprint(t *testing.T) {
	f := makeQwen4MTPFileQ80()
	base := makeQwen4BaseConfig()

	sidecar, err := LoadQwen4MTPSidecar(f, &base, WithQwen4MTPRequireQ8_0(true))
	if err != nil {
		t.Fatalf("LoadQwen4MTPSidecar failed: %v", err)
	}
	if sidecar.Architecture != "qwen4exp" {
		t.Fatalf("arch = %q, want qwen4exp", sidecar.Architecture)
	}
	if sidecar.LayerCount != 1 || sidecar.LayerType != "full_attention" {
		t.Fatalf("layer = %d %q, want 1 full_attention", sidecar.LayerCount, sidecar.LayerType)
	}
	if !sidecar.Inventory.HasMoEFFN || !sidecar.Inventory.HasGatedQ || sidecar.Inventory.HasFusedQKV {
		t.Fatalf("inventory flags = %+v", sidecar.Inventory)
	}
	if sidecar.Inventory.TotalBytes < Qwen4MTPDefaultMinFootprintBytes || sidecar.Inventory.TotalBytes > Qwen4MTPDefaultMaxFootprintBytes {
		t.Fatalf("total bytes = %d, outside [%d, %d]", sidecar.Inventory.TotalBytes, Qwen4MTPDefaultMinFootprintBytes, Qwen4MTPDefaultMaxFootprintBytes)
	}
	if sidecar.Inventory.QuantHistogram[TensorQ8_0] == 0 {
		t.Fatalf("expected Q8_0 tensors in histogram: %+v", sidecar.Inventory.QuantHistogram)
	}
	for _, role := range []string{"eh_proj", "enorm", "hnorm", "shared_head_norm", "attn_q", "attn_k", "attn_v", "attn_output", "attn_q_norm", "attn_k_norm", "attn_norm", "post_attention_norm", "ffn_gate_inp", "ffn_gate_exps", "ffn_up_exps", "ffn_down_exps", "ffn_gate_shexp", "ffn_up_shexp", "ffn_down_shexp"} {
		if _, ok := sidecar.Inventory.Roles[role]; !ok {
			t.Errorf("missing role %q in inventory", role)
		}
	}
}

func TestQwen4MTPSidecarLoadDenseAndFusedQKV(t *testing.T) {
	h := uint64(256)
	nHead := uint64(4)
	nKV := uint64(2)
	headK := uint64(64)
	qDim := nHead * headK
	kvDim := nKV * headK
	ff := uint64(512)
	vocab := uint64(1024)

	f := &File{
		Version: Version,
		Metadata: map[string]Value{
			"general.architecture":           {Type: TypeString, Value: "qwen4_mtp"},
			"qwen4_mtp.block_count":          {Type: TypeUint32, Value: uint32(1)},
			"qwen4_mtp.embedding_length":     {Type: TypeUint32, Value: uint32(h)},
			"qwen4_mtp.attention.head_count": {Type: TypeUint32, Value: uint32(nHead)},
			"qwen4_mtp.attention.head_count_kv": {
				Type: TypeUint32, Value: uint32(nKV),
			},
			"qwen4_mtp.attention.key_length": {Type: TypeUint32, Value: uint32(headK)},
			"qwen4_mtp.feed_forward_length":  {Type: TypeUint32, Value: uint32(ff)},
		},
		Tensors: []TensorInfo{
			{Name: "nextn.eh_proj.weight", Dims: []uint64{2 * h, h}, Type: TensorQ8_0},
			{Name: "nextn.enorm.weight", Dims: []uint64{h}, Type: TensorF32},
			{Name: "nextn.hnorm.weight", Dims: []uint64{h}, Type: TensorF32},
			{Name: "nextn.shared_head_norm.weight", Dims: []uint64{h}, Type: TensorF32},
			{Name: "nextn.shared_head.weight", Dims: []uint64{h, vocab}, Type: TensorQ8_0},
			{Name: "blk.0.attn_norm.weight", Dims: []uint64{h}, Type: TensorF32},
			{Name: "blk.0.ffn_norm.weight", Dims: []uint64{h}, Type: TensorF32},
			{Name: "blk.0.attn_qkv.weight", Dims: []uint64{h, 2*qDim + 2*kvDim}, Type: TensorQ8_0},
			{Name: "blk.0.attn_output.weight", Dims: []uint64{qDim, h}, Type: TensorQ8_0},
			{Name: "blk.0.attn_q_norm.weight", Dims: []uint64{headK}, Type: TensorF32},
			{Name: "blk.0.attn_k_norm.weight", Dims: []uint64{headK}, Type: TensorF32},
			{Name: "blk.0.ffn_gate.weight", Dims: []uint64{h, ff}, Type: TensorQ8_0},
			{Name: "blk.0.ffn_up.weight", Dims: []uint64{h, ff}, Type: TensorQ8_0},
			{Name: "blk.0.ffn_down.weight", Dims: []uint64{ff, h}, Type: TensorQ8_0},
		},
	}

	base := model.Config{
		ModelType:  "qwen4exp",
		VocabSize:  int(vocab),
		HiddenSize: int(h),
		NumHeads:   int(nHead),
		NumKVHeads: int(nKV),
		HeadDim:    int(headK),
	}

	sidecar, err := LoadQwen4MTPSidecar(f, &base, WithQwen4MTPSkipFootprintBudget())
	if err != nil {
		t.Fatalf("LoadQwen4MTPSidecar dense+fused failed: %v", err)
	}
	if !sidecar.Inventory.HasFusedQKV || !sidecar.Inventory.HasGatedQ || !sidecar.Inventory.HasDedicatedHead || sidecar.Inventory.HasMoEFFN {
		t.Fatalf("unexpected inventory flags: %+v", sidecar.Inventory)
	}
	if sidecar.VocabSize != int(vocab) {
		t.Fatalf("inferred vocab = %d, want %d", sidecar.VocabSize, vocab)
	}
}

func TestQwen4MTPSidecarZeroSilentFallbackRejections(t *testing.T) {
	base := makeQwen4BaseConfig()

	if _, err := LoadQwen4MTPSidecar(nil, &base); !errors.Is(err, ErrQwen4MTPInvalidInput) {
		t.Fatalf("nil file err = %v, want ErrQwen4MTPInvalidInput", err)
	}

	cases := []struct {
		name   string
		mutate func(f *File)
		opts   []Qwen4MTPLoadOption
		want   error
	}{
		{
			name: "missing architecture",
			mutate: func(f *File) {
				delete(f.Metadata, "general.architecture")
			},
			want: ErrQwen4MTPLineageMismatch,
		},
		{
			name: "wrong lineage qwen35",
			mutate: func(f *File) {
				f.Metadata["general.architecture"] = Value{Type: TypeString, Value: "qwen35moe"}
			},
			want: ErrQwen4MTPLineageMismatch,
		},
		{
			name: "wrong lineage llama",
			mutate: func(f *File) {
				f.Metadata["general.architecture"] = Value{Type: TypeString, Value: "llama"}
			},
			want: ErrQwen4MTPLineageMismatch,
		},
		{
			name: "zero layers",
			mutate: func(f *File) {
				f.Metadata["qwen4exp.block_count"] = Value{Type: TypeUint32, Value: uint32(0)}
			},
			want: ErrQwen4MTPLayerCount,
		},
		{
			name: "two layers",
			mutate: func(f *File) {
				f.Metadata["qwen4exp.block_count"] = Value{Type: TypeUint32, Value: uint32(2)}
			},
			want: ErrQwen4MTPLayerCount,
		},
		{
			name: "extra blk.1 tensor",
			mutate: func(f *File) {
				f.Tensors = append(f.Tensors, TensorInfo{Name: "blk.1.attn_norm.weight", Dims: []uint64{2560}, Type: TensorF32})
			},
			want: ErrQwen4MTPLayerCount,
		},
		{
			name: "recurrent layer flag true",
			mutate: func(f *File) {
				f.Metadata["qwen4exp.attention.recurrent_layers"] = Value{Type: TypeArray, Value: []Value{{Type: TypeBool, Value: true}}}
			},
			want: ErrQwen4MTPLayerType,
		},
		{
			name: "full_attention_interval not 1",
			mutate: func(f *File) {
				f.Metadata["qwen4exp.full_attention_interval"] = Value{Type: TypeUint32, Value: uint32(4)}
			},
			want: ErrQwen4MTPLayerType,
		},
		{
			name: "mtp.layer_types linear_attention",
			mutate: func(f *File) {
				f.Metadata["qwen4exp.mtp.layer_types"] = Value{Type: TypeArray, Value: []Value{{Type: TypeString, Value: "linear_attention"}}}
			},
			want: ErrQwen4MTPLayerType,
		},
		{
			name: "linear attention ssm tensor present",
			mutate: func(f *File) {
				f.Tensors = append(f.Tensors, TensorInfo{Name: "blk.0.ssm_a", Dims: []uint64{48}, Type: TensorF32})
			},
			want: ErrQwen4MTPLayerType,
		},
		{
			name: "missing eh_proj",
			mutate: func(f *File) {
				f.Tensors = removeTensorByName(f.Tensors, "blk.0.nextn.eh_proj.weight")
			},
			want: ErrQwen4MTPMissingTensor,
		},
		{
			name: "missing enorm",
			mutate: func(f *File) {
				f.Tensors = removeTensorByName(f.Tensors, "blk.0.nextn.enorm.weight")
			},
			want: ErrQwen4MTPMissingTensor,
		},
		{
			name: "missing hnorm",
			mutate: func(f *File) {
				f.Tensors = removeTensorByName(f.Tensors, "blk.0.nextn.hnorm.weight")
			},
			want: ErrQwen4MTPMissingTensor,
		},
		{
			name: "missing shared_head_norm",
			mutate: func(f *File) {
				f.Tensors = removeTensorByName(f.Tensors, "blk.0.nextn.shared_head_norm.weight")
			},
			want: ErrQwen4MTPMissingTensor,
		},
		{
			name: "missing attn_output",
			mutate: func(f *File) {
				f.Tensors = removeTensorByName(f.Tensors, "blk.0.attn_output.weight")
			},
			want: ErrQwen4MTPMissingTensor,
		},
		{
			name: "missing ffn_down_exps",
			mutate: func(f *File) {
				f.Tensors = removeTensorByName(f.Tensors, "blk.0.ffn_down_exps.weight")
			},
			want: ErrQwen4MTPMissingTensor,
		},
		{
			name: "unsupported projection quant Q2_0",
			mutate: func(f *File) {
				setTensorType(f.Tensors, "blk.0.nextn.eh_proj.weight", TensorQ2_0)
			},
			want: ErrQwen4MTPUnsupportedQuant,
		},
		{
			name: "unsupported projection quant MXFP4",
			mutate: func(f *File) {
				setTensorType(f.Tensors, "blk.0.attn_q.weight", TensorMXFP4)
			},
			want: ErrQwen4MTPUnsupportedQuant,
		},
		{
			name: "quantized norm rejected",
			mutate: func(f *File) {
				setTensorType(f.Tensors, "blk.0.nextn.enorm.weight", TensorQ8_0)
			},
			want: ErrQwen4MTPUnsupportedQuant,
		},
		{
			name: "require Q8_0 rejects Q4_K projection",
			mutate: func(f *File) {
				setTensorType(f.Tensors, "blk.0.nextn.eh_proj.weight", TensorQ4_K)
			},
			opts: []Qwen4MTPLoadOption{WithQwen4MTPRequireQ8_0(true)},
			want: ErrQwen4MTPUnsupportedQuant,
		},
		{
			name: "wrong eh_proj shape",
			mutate: func(f *File) {
				setTensorDims(f.Tensors, "blk.0.nextn.eh_proj.weight", []uint64{2560, 2560})
			},
			want: ErrQwen4MTPTensorShape,
		},
		{
			name: "wrong attn_q_norm shape",
			mutate: func(f *File) {
				setTensorDims(f.Tensors, "blk.0.attn_q_norm.weight", []uint64{128})
			},
			want: ErrQwen4MTPTensorShape,
		},
		{
			name:   "footprint below budget",
			mutate: func(f *File) {},
			opts: []Qwen4MTPLoadOption{WithQwen4MTPFootprintBudget(Qwen4MTPFootprintBudget{
				NominalBytes: 5_000_000_000,
				MinBytes:     4_000_000_000,
				MaxBytes:     6_000_000_000,
			})},
			want: ErrQwen4MTPFootprintBudget,
		},
		{
			name:   "footprint above budget",
			mutate: func(f *File) {},
			opts: []Qwen4MTPLoadOption{WithQwen4MTPFootprintBudget(Qwen4MTPFootprintBudget{
				NominalBytes: 500_000_000,
				MinBytes:     100_000_000,
				MaxBytes:     900_000_000,
			})},
			want: ErrQwen4MTPFootprintBudget,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			f := cloneQwen4MTPFile(makeQwen4MTPFileQ80())
			tc.mutate(f)
			_, err := LoadQwen4MTPSidecar(f, &base, tc.opts...)
			if !errors.Is(err, tc.want) {
				t.Fatalf("err = %v, want %v", err, tc.want)
			}
		})
	}
}

func TestQwen4MTPBaseConfigCompatibility(t *testing.T) {
	f := makeQwen4MTPFileQ80()
	sidecar, err := LoadQwen4MTPSidecar(f, nil)
	if err != nil {
		t.Fatalf("load without base: %v", err)
	}
	if err := sidecar.ValidateCompatibility(makeQwen4BaseConfig()); err != nil {
		t.Fatalf("matching base config rejected: %v", err)
	}

	cases := []struct {
		name   string
		mutate func(cfg *model.Config)
		want   error
	}{
		{
			name:   "wrong base lineage",
			mutate: func(c *model.Config) { c.ModelType = "qwen3_5_text" },
			want:   ErrQwen4MTPLineageMismatch,
		},
		{
			name:   "vocab mismatch",
			mutate: func(c *model.Config) { c.VocabSize = 151936 },
			want:   ErrQwen4MTPBaseIncompatible,
		},
		{
			name:   "hidden mismatch",
			mutate: func(c *model.Config) { c.HiddenSize = 4096 },
			want:   ErrQwen4MTPBaseIncompatible,
		},
		{
			name:   "num_heads mismatch",
			mutate: func(c *model.Config) { c.NumHeads = 32 },
			want:   ErrQwen4MTPBaseIncompatible,
		},
		{
			name:   "num_kv_heads mismatch",
			mutate: func(c *model.Config) { c.NumKVHeads = 4 },
			want:   ErrQwen4MTPBaseIncompatible,
		},
		{
			name:   "head_dim mismatch",
			mutate: func(c *model.Config) { c.HeadDim = 128 },
			want:   ErrQwen4MTPBaseIncompatible,
		},
		{
			name:   "rope_sections mismatch",
			mutate: func(c *model.Config) { c.Qwen4Exp.RopeSections = []int{8, 8, 8, 0} },
			want:   ErrQwen4MTPBaseIncompatible,
		},
		{
			name:   "rope_theta mismatch",
			mutate: func(c *model.Config) { c.RopeTheta = 1000000 },
			want:   ErrQwen4MTPBaseIncompatible,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			cfg := makeQwen4BaseConfig()
			tc.mutate(&cfg)
			err := sidecar.ValidateCompatibility(cfg)
			if !errors.Is(err, tc.want) {
				t.Fatalf("err = %v, want %v", err, tc.want)
			}
		})
	}
}

func oneHotLogits(vocab, winner int) []float32 {
	out := make([]float32, vocab)
	for i := range out {
		out[i] = -5.0
	}
	out[winner] = 5.0
	return out
}

func TestQwen4MTPVerifyGreedyAllMismatchPositionsFullAndZero(t *testing.T) {
	const vocab = 16
	const prefixLen = 10
	baseTarget := []int{3, 7, 11, 2, 14}
	logits := make([][]float32, len(baseTarget))
	for i, tok := range baseTarget {
		logits[i] = oneHotLogits(vocab, tok)
	}

	t.Run("full accept", func(t *testing.T) {
		draft := []int{3, 7, 11, 2}
		res, err := VerifyQwen4MTPGreedy(prefixLen, draft, logits)
		if err != nil {
			t.Fatalf("VerifyQwen4MTPGreedy: %v", err)
		}
		if !res.FullAccept || res.ZeroAccept || res.MismatchIndex != -1 {
			t.Fatalf("flags = %+v, want full accept", res)
		}
		if res.AcceptedCount != 4 || res.RollbackTokens != 0 || res.RollbackPosition != prefixLen+5 {
			t.Fatalf("counts/rollback = %+v", res)
		}
		if res.BonusToken != 14 || res.AcceptanceRate != 1.0 {
			t.Fatalf("bonus/rate = %+v", res)
		}
		if !equalInts(res.EmittedTokens, baseTarget) {
			t.Fatalf("emitted = %v, want %v", res.EmittedTokens, baseTarget)
		}
	})

	for mismatchPos := 0; mismatchPos < 4; mismatchPos++ {
		t.Run("mismatch", func(t *testing.T) {
			draft := []int{3, 7, 11, 2}
			draft[mismatchPos] = (draft[mismatchPos] + 1) % vocab
			res, err := VerifyQwen4MTPGreedy(prefixLen, draft, logits)
			if err != nil {
				t.Fatalf("mismatchPos=%d err: %v", mismatchPos, err)
			}
			if res.FullAccept || res.MismatchIndex != mismatchPos {
				t.Fatalf("mismatchPos=%d got %+v", mismatchPos, res)
			}
			if res.ZeroAccept != (mismatchPos == 0) {
				t.Fatalf("mismatchPos=%d ZeroAccept=%v", mismatchPos, res.ZeroAccept)
			}
			if res.AcceptedCount != mismatchPos || res.RollbackTokens != 4-mismatchPos || res.RollbackPosition != prefixLen+mismatchPos+1 {
				t.Fatalf("mismatchPos=%d counts=%+v", mismatchPos, res)
			}
			wantEmitted := baseTarget[:mismatchPos+1]
			if !equalInts(res.EmittedTokens, wantEmitted) {
				t.Fatalf("mismatchPos=%d emitted=%v, want %v", mismatchPos, res.EmittedTokens, wantEmitted)
			}
			wantRate := float64(mismatchPos) / 4.0
			if math.Abs(res.AcceptanceRate-wantRate) > 1e-12 {
				t.Fatalf("mismatchPos=%d rate=%v, want %v", mismatchPos, res.AcceptanceRate, wantRate)
			}
		})
	}

	t.Run("empty draft", func(t *testing.T) {
		res, err := VerifyQwen4MTPGreedy(prefixLen, nil, logits[:1])
		if err != nil {
			t.Fatalf("empty draft err: %v", err)
		}
		if !res.FullAccept || !res.ZeroAccept || res.BonusToken != 3 || !equalInts(res.EmittedTokens, []int{3}) {
			t.Fatalf("empty draft res = %+v", res)
		}
	})

	t.Run("deterministic tie breaking", func(t *testing.T) {
		tok, err := ArgmaxGreedy([]float32{1.0, 3.5, 3.5, 2.0})
		if err != nil || tok != 1 {
			t.Fatalf("tie break got (%d, %v), want (1, nil)", tok, err)
		}
	})

	t.Run("invalid inputs", func(t *testing.T) {
		if _, err := VerifyQwen4MTPGreedy(-1, []int{1}, logits[:2]); !errors.Is(err, ErrQwen4MTPInvalidInput) {
			t.Fatalf("negative prefix err = %v", err)
		}
		if _, err := VerifyQwen4MTPGreedy(0, []int{1, 2}, logits[:2]); !errors.Is(err, ErrQwen4MTPInvalidInput) {
			t.Fatalf("short logits err = %v", err)
		}
		if _, err := ArgmaxGreedy(nil); !errors.Is(err, ErrQwen4MTPInvalidInput) {
			t.Fatalf("empty logits err = %v", err)
		}
		nan := float32(math.NaN())
		if _, err := ArgmaxGreedy([]float32{nan, nan}); !errors.Is(err, ErrQwen4MTPInvalidInput) {
			t.Fatalf("all-NaN logits err = %v", err)
		}
	})
}

type deterministicBaseOracle struct {
	vocab         int
	eosAt         int
	eosToken      int
	lastRollback  int
	rollbackCount int
	evalCount     int
}

func (b *deterministicBaseOracle) logitsForPrefix(prefix []int) []float32 {
	if b.eosAt > 0 && len(prefix) == b.eosAt {
		return oneHotLogits(b.vocab, b.eosToken)
	}
	var h uint64 = 14695981039346656037
	for _, tok := range prefix {
		h ^= uint64(tok + 1)
		h *= 1099511628211
	}
	winner := int(h % uint64(b.vocab))
	if b.eosAt > 0 && winner == b.eosToken {
		winner = (winner + 1) % b.vocab
	}
	out := make([]float32, b.vocab)
	for i := range out {
		out[i] = float32(int((h+uint64(i))%7)-10) * 0.1
	}
	out[winner] = 9.0
	return out
}

func (b *deterministicBaseOracle) EvalLogits(_ context.Context, prefix []int, draft []int) ([][]float32, error) {
	b.evalCount++
	rows := make([][]float32, len(draft)+1)
	seq := append([]int(nil), prefix...)
	rows[0] = b.logitsForPrefix(seq)
	for i, d := range draft {
		seq = append(seq, d)
		rows[i+1] = b.logitsForPrefix(seq)
	}
	return rows, nil
}

func (b *deterministicBaseOracle) Rollback(pos int) error {
	b.lastRollback = pos
	b.rollbackCount++
	return nil
}

func (b *deterministicBaseOracle) unassistedGreedy(prompt []int, maxNew int, eos int, hasEOS bool) []int {
	seq := append([]int(nil), prompt...)
	gen := make([]int, 0, maxNew)
	for len(gen) < maxNew {
		tok, _ := ArgmaxGreedy(b.logitsForPrefix(seq))
		if hasEOS && tok == eos {
			break
		}
		gen = append(gen, tok)
		seq = append(seq, tok)
	}
	return gen
}

type scriptedQwen4MTPDrafter struct {
	oracle        *deterministicBaseOracle
	mode          string
	step          int
	lastRollback  int
	rollbackCount int
}

func (d *scriptedQwen4MTPDrafter) Draft(_ context.Context, prefix []int, k int) ([]int, error) {
	d.step++
	out := make([]int, k)
	seq := append([]int(nil), prefix...)
	mismatchAt := -1
	switch d.mode {
	case "oracle":
		mismatchAt = -1
	case "zero":
		mismatchAt = 0
	case "prefix1":
		mismatchAt = 1
	case "cycle":
		cycle := d.step % (k + 1)
		if cycle == k {
			mismatchAt = -1
		} else {
			mismatchAt = cycle
		}
	}
	for i := 0; i < k; i++ {
		tok, _ := ArgmaxGreedy(d.oracle.logitsForPrefix(seq))
		if mismatchAt == i {
			tok = (tok + 1) % d.oracle.vocab
		}
		out[i] = tok
		seq = append(seq, tok)
	}
	return out, nil
}

func (d *scriptedQwen4MTPDrafter) Rollback(pos int) error {
	d.lastRollback = pos
	d.rollbackCount++
	return nil
}

func TestQwen4MTPSessionLosslessGreedyEquivalence(t *testing.T) {
	baseCfg := makeQwen4BaseConfig()
	sidecar, err := LoadQwen4MTPSidecar(makeQwen4MTPFileQ80(), &baseCfg)
	if err != nil {
		t.Fatalf("load sidecar: %v", err)
	}

	prompt := []int{1, 7, 13}
	const maxNew = 32
	oracle := &deterministicBaseOracle{vocab: 64}
	want := oracle.unassistedGreedy(prompt, maxNew, 0, false)

	for _, mode := range []string{"oracle", "zero", "prefix1", "cycle"} {
		for _, depth := range []int{1, 2, 3, 4, 6} {
			t.Run(mode, func(t *testing.T) {
				base := &deterministicBaseOracle{vocab: 64}
				drafter := &scriptedQwen4MTPDrafter{oracle: base, mode: mode}
				sess, err := NewQwen4MTPSession(sidecar, base, drafter, prompt, depth)
				if err != nil {
					t.Fatalf("NewQwen4MTPSession: %v", err)
				}
				got, stats, err := sess.GenerateGreedy(context.Background(), maxNew, 0, false)
				if err != nil {
					t.Fatalf("GenerateGreedy: %v", err)
				}
				if !equalInts(got, want) {
					t.Fatalf("mode=%s depth=%d diverged from unassisted base greedy:\ngot  %v\nwant %v", mode, depth, got, want)
				}
				wantCommitted := append(append([]int(nil), prompt...), want...)
				if !equalInts(sess.CommittedTokens(), wantCommitted) {
					t.Fatalf("committed mismatch: got %v, want %v", sess.CommittedTokens(), wantCommitted)
				}
				if mode == "oracle" && stats.AcceptanceRate() != 1.0 {
					t.Fatalf("oracle acceptance rate = %v, want 1.0", stats.AcceptanceRate())
				}
				if mode == "zero" && stats.AcceptanceRate() != 0.0 {
					t.Fatalf("zero acceptance rate = %v, want 0.0", stats.AcceptanceRate())
				}
				if mode == "zero" && stats.TotalRollbacks != stats.Steps {
					t.Fatalf("zero rollbacks = %d, want %d", stats.TotalRollbacks, stats.Steps)
				}
				if stats.MeanTokensPerStep() < 1.0 {
					t.Fatalf("mean tokens per step = %v, want >= 1.0", stats.MeanTokensPerStep())
				}
			})
		}
	}
}

func TestQwen4MTPSessionEOSAndTruncationRollback(t *testing.T) {
	baseCfg := makeQwen4BaseConfig()
	sidecar, err := LoadQwen4MTPSidecar(makeQwen4MTPFileQ80(), &baseCfg)
	if err != nil {
		t.Fatalf("load sidecar: %v", err)
	}

	prompt := []int{2, 4, 6}
	const eosToken = 63
	base := &deterministicBaseOracle{vocab: 64, eosAt: len(prompt) + 5, eosToken: eosToken}
	want := base.unassistedGreedy(prompt, 20, eosToken, true)
	if len(want) != 5 {
		t.Fatalf("unassisted EOS length = %d, want 5", len(want))
	}

	drafter := &scriptedQwen4MTPDrafter{oracle: base, mode: "oracle"}
	sess, err := NewQwen4MTPSession(sidecar, base, drafter, prompt, 4)
	if err != nil {
		t.Fatalf("NewQwen4MTPSession: %v", err)
	}
	got, _, err := sess.GenerateGreedy(context.Background(), 20, eosToken, true)
	if err != nil {
		t.Fatalf("GenerateGreedy EOS: %v", err)
	}
	if !equalInts(got, want) {
		t.Fatalf("EOS generated = %v, want %v", got, want)
	}
	wantPos := len(prompt) + len(want)
	if len(sess.CommittedTokens()) != wantPos {
		t.Fatalf("committed len = %d, want %d", len(sess.CommittedTokens()), wantPos)
	}
	if base.lastRollback != wantPos || drafter.lastRollback != wantPos {
		t.Fatalf("rollback positions = (base=%d, drafter=%d), want %d", base.lastRollback, drafter.lastRollback, wantPos)
	}
}

func removeTensorByName(ts []TensorInfo, name string) []TensorInfo {
	out := make([]TensorInfo, 0, len(ts))
	for _, ti := range ts {
		if ti.Name != name {
			out = append(out, ti)
		}
	}
	return out
}

func setTensorType(ts []TensorInfo, name string, typ TensorType) {
	for i := range ts {
		if ts[i].Name == name {
			ts[i].Type = typ
		}
	}
}

func setTensorDims(ts []TensorInfo, name string, dims []uint64) {
	for i := range ts {
		if ts[i].Name == name {
			ts[i].Dims = dims
		}
	}
}
