package model

import (
	"encoding/binary"
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

type qwen4TestTensorSpec struct {
	DType string
	Shape []int
}

func writeQwen4TestSafetensorsShard(t *testing.T, path string, specs map[string]qwen4TestTensorSpec) uint64 {
	t.Helper()
	hdr := make(map[string]stEntry, len(specs))
	offset := 0
	for name, spec := range specs {
		elemBytes, ok := qwen4FP8DTypeBytes(spec.DType)
		if !ok {
			t.Fatalf("unsupported test dtype %s", spec.DType)
		}
		elems := 1
		for _, d := range spec.Shape {
			elems *= d
		}
		byteLen := elems * int(elemBytes)
		hdr[name] = stEntry{
			Dtype:       spec.DType,
			Shape:       spec.Shape,
			DataOffsets: []int{offset, offset + byteLen},
		}
		offset += byteLen
	}
	hdrBytes, err := json.Marshal(hdr)
	if err != nil {
		t.Fatalf("marshal safetensors header: %v", err)
	}
	buf := make([]byte, 8+len(hdrBytes)+offset)
	binary.LittleEndian.PutUint64(buf[:8], uint64(len(hdrBytes)))
	copy(buf[8:8+len(hdrBytes)], hdrBytes)
	if err := os.WriteFile(path, buf, 0o644); err != nil {
		t.Fatalf("write shard %s: %v", path, err)
	}
	return uint64(offset)
}

func writeQwen4TestIndex(t *testing.T, dir string, weightMap map[string]string) {
	t.Helper()
	payload := struct {
		WeightMap map[string]string `json:"weight_map"`
	}{WeightMap: weightMap}
	raw, err := json.Marshal(payload)
	if err != nil {
		t.Fatalf("marshal index: %v", err)
	}
	if err := os.WriteFile(filepath.Join(dir, "model.safetensors.index.json"), raw, 0o644); err != nil {
		t.Fatalf("write index: %v", err)
	}
}

func sampleQwen4FP8ConfigJSON(modelType string, blockSize []int) []byte {
	cfg := map[string]any{
		"model_type":                      modelType,
		"architectures":                   []string{"Qwen4MoeForCausalLM"},
		"hidden_size":                     2048,
		"num_hidden_layers":               48,
		"num_attention_heads":             16,
		"num_key_value_heads":             4,
		"head_dim":                        128,
		"intermediate_size":               6144,
		"moe_intermediate_size":           1024,
		"shared_expert_intermediate_size": 1024,
		"num_experts":                     256,
		"num_experts_per_tok":             8,
		"full_attention_interval":         4,
		"max_position_embeddings":         262144,
		"quantization_config": map[string]any{
			"quant_method":      "fp8",
			"fmt":               "e4m3",
			"activation_scheme": "dynamic",
			"weight_block_size": blockSize,
		},
	}
	b, _ := json.Marshal(cfg)
	return b
}

func TestQwen4FP8ConfigParsing(t *testing.T) {
	cfgBlock, err := ParseQwen4FP8Config(sampleQwen4FP8ConfigJSON("qwen4_moe_text", []int{128, 128}))
	if err != nil {
		t.Fatalf("ParseQwen4FP8Config block_128x128 failed: %v", err)
	}
	if !cfgBlock.IsQwen4FP8() {
		t.Fatalf("expected IsQwen4FP8() == true")
	}
	if cfgBlock.Quantization.ScaleGranularity != Qwen4FP8ScaleBlock128x128 {
		t.Fatalf("scale granularity = %q, want %q", cfgBlock.Quantization.ScaleGranularity, Qwen4FP8ScaleBlock128x128)
	}
	if cfgBlock.Quantization.WeightDType != Qwen4FP8DTypeE4M3 {
		t.Fatalf("weight dtype = %q, want %q", cfgBlock.Quantization.WeightDType, Qwen4FP8DTypeE4M3)
	}

	cfgPerTensor, err := ParseQwen4FP8Config(sampleQwen4FP8ConfigJSON("qwen4exp", nil))
	if err != nil {
		t.Fatalf("ParseQwen4FP8Config per_tensor failed: %v", err)
	}
	if cfgPerTensor.Quantization.ScaleGranularity != Qwen4FP8ScalePerTensor {
		t.Fatalf("scale granularity = %q, want %q", cfgPerTensor.Quantization.ScaleGranularity, Qwen4FP8ScalePerTensor)
	}

	envelopeRaw := []byte(`{
		"model_type": "qwen4_exp",
		"architectures": ["Qwen4ExpForConditionalGeneration"],
		"quantization_config": {"quant_method": "fp8", "fmt": "e4m3fn", "weight_block_size": [128, 128]},
		"text_config": {
			"model_type": "qwen4_exp_text",
			"hidden_size": 2048,
			"num_hidden_layers": 48,
			"num_attention_heads": 16,
			"num_key_value_heads": 4
		}
	}`)
	cfgEnv, err := ParseQwen4FP8Config(envelopeRaw)
	if err != nil {
		t.Fatalf("ParseQwen4FP8Config envelope failed: %v", err)
	}
	if cfgEnv.HeadDim != 128 || cfgEnv.Quantization.ScaleGranularity != Qwen4FP8ScaleBlock128x128 {
		t.Fatalf("unexpected envelope config: %+v", cfgEnv)
	}

	badCases := []struct {
		name string
		raw  []byte
	}{
		{"wrong_model_type", sampleQwen4FP8ConfigJSON("llama", []int{128, 128})},
		{"bad_block_size", sampleQwen4FP8ConfigJSON("qwen4_moe_text", []int{64, 64})},
		{"non_fp8_quant", []byte(`{"model_type":"qwen4_moe_text","hidden_size":2048,"num_hidden_layers":48,"num_attention_heads":16,"num_key_value_heads":4,"quantization_config":{"quant_method":"awq"}}`)},
		{"e5m2_rejected", []byte(`{"model_type":"qwen4_moe_text","hidden_size":2048,"num_hidden_layers":48,"num_attention_heads":16,"num_key_value_heads":4,"quantization_config":{"quant_method":"fp8","fmt":"e5m2"}}`)},
	}
	for _, tc := range badCases {
		if _, err := ParseQwen4FP8Config(tc.raw); err == nil {
			t.Errorf("%s: expected error, got nil", tc.name)
		}
	}
}

func TestQwen4FP8ManifestShardedAndScalePairing(t *testing.T) {
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "config.json"), sampleQwen4FP8ConfigJSON("qwen4_moe_text", []int{128, 128}), 0o644); err != nil {
		t.Fatal(err)
	}

	shard1 := "model-00001-of-00002.safetensors"
	shard2 := "model-00002-of-00002.safetensors"

	b1 := writeQwen4TestSafetensorsShard(t, filepath.Join(dir, shard1), map[string]qwen4TestTensorSpec{
		"model.layers.0.self_attn.q_proj.weight":           {DType: "F8_E4M3", Shape: []int{256, 256}},
		"model.layers.0.self_attn.q_proj.weight_scale_inv": {DType: "F32", Shape: []int{2, 2}},
		"model.layers.0.input_layernorm.weight":            {DType: "BF16", Shape: []int{256}},
	})
	b2 := writeQwen4TestSafetensorsShard(t, filepath.Join(dir, shard2), map[string]qwen4TestTensorSpec{
		"model.layers.0.mlp.experts.gate_up_proj.weight":           {DType: "F8_E4M3", Shape: []int{4, 256, 128}},
		"model.layers.0.mlp.experts.gate_up_proj.weight_scale_inv": {DType: "F32", Shape: []int{4, 2, 1}},
	})

	writeQwen4TestIndex(t, dir, map[string]string{
		"model.layers.0.self_attn.q_proj.weight":                   shard1,
		"model.layers.0.self_attn.q_proj.weight_scale_inv":         shard1,
		"model.layers.0.input_layernorm.weight":                    shard1,
		"model.layers.0.mlp.experts.gate_up_proj.weight":           shard2,
		"model.layers.0.mlp.experts.gate_up_proj.weight_scale_inv": shard2,
	})

	m, err := LoadQwen4FP8Manifest(dir, nil)
	if err != nil {
		t.Fatalf("LoadQwen4FP8Manifest failed: %v", err)
	}
	if err := m.Validate(); err != nil {
		t.Fatalf("manifest Validate failed: %v", err)
	}
	if len(m.Shards) != 2 {
		t.Fatalf("shards = %d, want 2", len(m.Shards))
	}
	if len(m.FP8Pairs) != 2 {
		t.Fatalf("FP8Pairs = %d, want 2", len(m.FP8Pairs))
	}
	if m.TotalWeightBytes != b1+b2 {
		t.Fatalf("TotalWeightBytes = %d, want %d", m.TotalWeightBytes, b1+b2)
	}
	wantFP8 := uint64(256*256 + 4*256*128)
	if m.FP8WeightBytes != wantFP8 {
		t.Fatalf("FP8WeightBytes = %d, want %d", m.FP8WeightBytes, wantFP8)
	}
}

func TestQwen4FP8ManifestRejectsScaleGapsAndIndexDrift(t *testing.T) {
	dirMissingScale := t.TempDir()
	writeQwen4TestSafetensorsShard(t, filepath.Join(dirMissingScale, "model.safetensors"), map[string]qwen4TestTensorSpec{
		"model.layers.0.self_attn.q_proj.weight": {DType: "F8_E4M3", Shape: []int{256, 256}},
	})
	mMissing, err := LoadQwen4FP8Manifest(dirMissingScale, sampleQwen4FP8ConfigJSON("qwen4_moe_text", []int{128, 128}))
	if err != nil {
		t.Fatalf("LoadQwen4FP8Manifest missing scale unexpected load err: %v", err)
	}
	if len(mMissing.ScaleGaps) != 1 {
		t.Fatalf("ScaleGaps = %d, want 1", len(mMissing.ScaleGaps))
	}
	if err := mMissing.Validate(); err == nil || !strings.Contains(err.Error(), "scale gap") {
		t.Fatalf("expected scale gap error, got %v", err)
	}

	dirBadScaleShape := t.TempDir()
	writeQwen4TestSafetensorsShard(t, filepath.Join(dirBadScaleShape, "model.safetensors"), map[string]qwen4TestTensorSpec{
		"model.layers.0.self_attn.q_proj.weight":           {DType: "F8_E4M3", Shape: []int{256, 256}},
		"model.layers.0.self_attn.q_proj.weight_scale_inv": {DType: "F32", Shape: []int{1, 1}},
	})
	mBadShape, err := LoadQwen4FP8Manifest(dirBadScaleShape, sampleQwen4FP8ConfigJSON("qwen4_moe_text", []int{128, 128}))
	if err != nil {
		t.Fatalf("LoadQwen4FP8Manifest bad scale shape unexpected load err: %v", err)
	}
	if err := mBadShape.Validate(); err == nil || !strings.Contains(err.Error(), "want [2 2]") {
		t.Fatalf("expected scale shape mismatch error, got %v", err)
	}

	dirIndexDrift := t.TempDir()
	writeQwen4TestSafetensorsShard(t, filepath.Join(dirIndexDrift, "shard0.safetensors"), map[string]qwen4TestTensorSpec{
		"model.layers.0.self_attn.q_proj.weight":           {DType: "F8_E4M3", Shape: []int{128, 128}},
		"model.layers.0.self_attn.q_proj.weight_scale_inv": {DType: "F32", Shape: []int{1, 1}},
	})
	writeQwen4TestIndex(t, dirIndexDrift, map[string]string{
		"model.layers.0.self_attn.q_proj.weight":           "shard0.safetensors",
		"model.layers.0.self_attn.q_proj.weight_scale_inv": "shard0.safetensors",
		"model.layers.1.self_attn.q_proj.weight":           "shard0.safetensors",
	})
	mDrift, err := LoadQwen4FP8Manifest(dirIndexDrift, sampleQwen4FP8ConfigJSON("qwen4_moe_text", []int{128, 128}))
	if err != nil {
		t.Fatalf("LoadQwen4FP8Manifest drift unexpected load err: %v", err)
	}
	if len(mDrift.Missing) != 1 {
		t.Fatalf("Missing = %v, want 1 entry", mDrift.Missing)
	}
	if err := mDrift.Validate(); err == nil || !strings.Contains(err.Error(), "missing") {
		t.Fatalf("expected missing tensor error, got %v", err)
	}
}

func TestQwen4FP8ResidencyG4FitAndOOMRefusal(t *testing.T) {
	cfg, err := ParseQwen4FP8Config(sampleQwen4FP8ConfigJSON("qwen4_moe_text", []int{128, 128}))
	if err != nil {
		t.Fatal(err)
	}
	kvBytes := EstimateQwen4FP8KVCacheBytes(cfg, 32768, 2)
	wsBytes := EstimateQwen4FP8PrefillWorkspaceBytes(cfg, 4096)

	plan, err := PlanQwen4FP8Residency(Qwen4FP8ResidencyRequest{
		VRAMBytes:             Qwen4FP8G4VRAMBytes,
		WeightBytes:           Qwen4FP8ExpectedWeightBytes,
		KVCacheBytes:          kvBytes,
		PrefillWorkspaceBytes: wsBytes,
		DriverReserveBytes:    Qwen4FP8DefaultDriverReserveBytes,
		AllowCPUOffload:       false,
	})
	if err != nil {
		t.Fatalf("expected 56.03 GiB Qwen4-FP8 to fit on 96 GiB G4, got err: %v", err)
	}
	if !plan.Fit || !plan.GPUOnly || plan.CPUOffloadBytes != 0 {
		t.Fatalf("unexpected residency plan: %+v", plan)
	}
	if plan.HeadroomBytes <= 0 {
		t.Fatalf("expected positive headroom on 96 GiB G4, got %d", plan.HeadroomBytes)
	}

	oomPlan, oomErr := PlanQwen4FP8Residency(Qwen4FP8ResidencyRequest{
		VRAMBytes:             48 << 30,
		WeightBytes:           Qwen4FP8ExpectedWeightBytes,
		KVCacheBytes:          kvBytes,
		PrefillWorkspaceBytes: wsBytes,
		DriverReserveBytes:    Qwen4FP8DefaultDriverReserveBytes,
		AllowCPUOffload:       false,
	})
	if oomErr == nil {
		t.Fatalf("expected OOM refusal on 48 GiB GPU")
	}
	var vramErr *Qwen4FP8InsufficientVRAMError
	if !errors.As(oomErr, &vramErr) {
		t.Fatalf("expected *Qwen4FP8InsufficientVRAMError, got %T: %v", oomErr, oomErr)
	}
	if !vramErr.OffloadRefused || vramErr.DeficitBytes == 0 {
		t.Fatalf("unexpected vramErr: %+v", vramErr)
	}
	if oomPlan.Fit || !oomPlan.GPUOnly || oomPlan.CPUOffloadBytes != 0 || oomPlan.HeadroomBytes >= 0 {
		t.Fatalf("unexpected OOM plan: %+v", oomPlan)
	}

	_, offloadErr := PlanQwen4FP8Residency(Qwen4FP8ResidencyRequest{
		VRAMBytes:             Qwen4FP8G4VRAMBytes,
		WeightBytes:           Qwen4FP8ExpectedWeightBytes,
		KVCacheBytes:          kvBytes,
		PrefillWorkspaceBytes: wsBytes,
		DriverReserveBytes:    Qwen4FP8DefaultDriverReserveBytes,
		AllowCPUOffload:       true,
	})
	if offloadErr == nil || !strings.Contains(offloadErr.Error(), "cpu offload is forbidden") {
		t.Fatalf("expected explicit refusal when AllowCPUOffload=true, got %v", offloadErr)
	}
}

func TestQwen4FP8PrefillArmAlignmentAndZeroFallback(t *testing.T) {
	validBlockPair := Qwen4FP8TensorPair{
		WeightName:       "model.layers.0.self_attn.q_proj.weight",
		ScaleName:        "model.layers.0.self_attn.q_proj.weight_scale_inv",
		WeightShard:      "shard0.safetensors",
		ScaleShard:       "shard0.safetensors",
		WeightDType:      Qwen4FP8DTypeE4M3,
		ScaleDType:       "F32",
		WeightShape:      []int{2048, 2048},
		ScaleShape:       []int{16, 16},
		ScaleGranularity: Qwen4FP8ScaleBlock128x128,
		OutFeatures:      2048,
		InFeatures:       2048,
	}
	desc, err := BuildQwen4FP8PrefillDescriptor(validBlockPair, 512, 120)
	if err != nil {
		t.Fatalf("BuildQwen4FP8PrefillDescriptor failed: %v", err)
	}
	if desc.ArmMode != Qwen4FP8ArmTensorCoreSM89 || desc.MMAM != 16 || desc.MMAN != 8 || desc.MMAK != 32 || desc.ScaleStrideK != 16 {
		t.Fatalf("unexpected descriptor: %+v", desc)
	}

	validPerTensor := Qwen4FP8TensorPair{
		WeightName:       "model.layers.0.self_attn.o_proj.weight",
		ScaleName:        "model.layers.0.self_attn.o_proj.weight_scale_inv",
		WeightDType:      Qwen4FP8DTypeE4M3,
		ScaleDType:       "F32",
		WeightShape:      []int{64, 96},
		ScaleShape:       []int{1},
		ScaleGranularity: Qwen4FP8ScalePerTensor,
		OutFeatures:      64,
		InFeatures:       96,
	}
	ptDesc, err := BuildQwen4FP8PrefillDescriptor(validPerTensor, 256, 89)
	if err != nil {
		t.Fatalf("BuildQwen4FP8PrefillDescriptor per_tensor failed: %v", err)
	}
	if ptDesc.BlockN != 0 || ptDesc.BlockK != 0 || ptDesc.ScaleStrideK != 1 {
		t.Fatalf("unexpected per_tensor descriptor: %+v", ptDesc)
	}

	if _, err := BuildQwen4FP8PrefillDescriptor(validBlockPair, 512, 80); err == nil {
		t.Errorf("expected sm_80 refusal (zero silent fallback)")
	}

	badN := validPerTensor
	badN.OutFeatures = 72
	badN.WeightShape = []int{72, 96}
	if _, err := BuildQwen4FP8PrefillDescriptor(badN, 256, 89); err == nil {
		t.Errorf("expected N alignment refusal for N=72")
	}

	badK := validPerTensor
	badK.InFeatures = 48
	badK.WeightShape = []int{64, 48}
	if _, err := BuildQwen4FP8PrefillDescriptor(badK, 256, 89); err == nil {
		t.Errorf("expected K alignment refusal for K=48 (not multiple of 32)")
	}

	badBlockAlign := validBlockPair
	badBlockAlign.OutFeatures = 192
	badBlockAlign.InFeatures = 192
	badBlockAlign.WeightShape = []int{192, 192}
	badBlockAlign.ScaleShape = []int{2, 2}
	if _, err := BuildQwen4FP8PrefillDescriptor(badBlockAlign, 256, 89); err == nil {
		t.Errorf("expected block_128x128 alignment refusal for 192x192")
	}

	badDType := validBlockPair
	badDType.WeightDType = "BF16"
	if _, err := BuildQwen4FP8PrefillDescriptor(badDType, 256, 89); err == nil {
		t.Errorf("expected weight dtype refusal for BF16")
	}

	dir := t.TempDir()
	writeQwen4TestSafetensorsShard(t, filepath.Join(dir, "model.safetensors"), map[string]qwen4TestTensorSpec{
		"model.layers.0.self_attn.q_proj.weight":           {DType: "F8_E4M3", Shape: []int{256, 256}},
		"model.layers.0.self_attn.q_proj.weight_scale_inv": {DType: "F32", Shape: []int{2, 2}},
	})
	m, err := LoadQwen4FP8Manifest(dir, sampleQwen4FP8ConfigJSON("qwen4_moe_text", []int{128, 128}))
	if err != nil {
		t.Fatal(err)
	}
	fitPlan, err := PlanQwen4FP8ResidencyFromManifest(m, Qwen4FP8G4VRAMBytes, 4096, 512, 2)
	if err != nil {
		t.Fatal(err)
	}
	descs, err := BuildQwen4FP8PrefillArm(m, 512, 120, fitPlan)
	if err != nil || len(descs) != 1 {
		t.Fatalf("BuildQwen4FP8PrefillArm failed: len=%d err=%v", len(descs), err)
	}
	unfitPlan := fitPlan
	unfitPlan.Fit = false
	if _, err := BuildQwen4FP8PrefillArm(m, 512, 120, unfitPlan); err == nil {
		t.Errorf("expected BuildQwen4FP8PrefillArm refusal when residency.Fit == false")
	}
}

func TestQwen4FP8CUDAHeaderContract(t *testing.T) {
	headerPath := filepath.Join("..", "compute", "cuda", "qwen4_fp8_prefill.cuh")
	raw, err := os.ReadFile(headerPath)
	if err != nil {
		t.Fatalf("read %s: %v", headerPath, err)
	}
	src := string(raw)
	required := []string{
		"#pragma once",
		"__nv_fp8_e4m3",
		"typedef uint8_t qwen4_fp8_e4m3_t;",
		"#define QWEN4_FP8_BLOCK_N 128",
		"#define QWEN4_FP8_BLOCK_K 128",
		"#define QWEN4_FP8_MMA_M 16",
		"#define QWEN4_FP8_MMA_N 8",
		"#define QWEN4_FP8_MMA_K 32",
		"__CUDA_ARCH__ >= 890",
		"mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32",
		"struct Qwen4FP8PrefillDesc",
		"qwen4_fp8_prefill_gemm_kernel",
		"qwen4_fp8_prefill_launch",
	}
	for _, needle := range required {
		if !strings.Contains(src, needle) {
			t.Errorf("qwen4_fp8_prefill.cuh missing required contract token %q", needle)
		}
	}
	if strings.Contains(src, "//") || strings.Contains(src, "/*") {
		t.Errorf("qwen4_fp8_prefill.cuh must contain zero inline comments")
	}
}
