package model

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"unsafe"
)

func isQuantWeight(name string) bool {
	switch {
	case strings.HasSuffix(name, ".self_attn.q_proj.weight"),
		strings.HasSuffix(name, ".self_attn.k_proj.weight"),
		strings.HasSuffix(name, ".self_attn.v_proj.weight"),
		strings.HasSuffix(name, ".self_attn.o_proj.weight"),
		strings.HasSuffix(name, ".self_attn.q_a_proj.weight"),
		strings.HasSuffix(name, ".self_attn.q_b_proj.weight"),
		strings.HasSuffix(name, ".self_attn.kv_a_proj_with_mqa.weight"),
		strings.HasSuffix(name, ".self_attn.kv_b_proj.weight"),
		strings.HasSuffix(name, ".self_attn.indexer.wq_b.weight"),
		strings.HasSuffix(name, ".self_attn.indexer.wk.weight"),
		strings.HasSuffix(name, ".self_attn.indexer.weights_proj.weight"),
		strings.HasSuffix(name, ".linear_attn.in_proj_qkv.weight"),
		strings.HasSuffix(name, ".linear_attn.in_proj_z.weight"),
		strings.HasSuffix(name, ".linear_attn.in_proj_a.weight"),
		strings.HasSuffix(name, ".linear_attn.in_proj_b.weight"),
		strings.HasSuffix(name, ".linear_attn.out_proj.weight"),
		strings.HasSuffix(name, ".mlp.gate.weight"),
		strings.HasSuffix(name, ".mlp.gate_proj.weight"),
		strings.HasSuffix(name, ".mlp.up_proj.weight"),
		strings.HasSuffix(name, ".mlp.down_proj.weight"),
		strings.Contains(name, ".mlp.experts.") && strings.HasSuffix(name, ".gate_proj.weight"),
		strings.Contains(name, ".mlp.experts.") && strings.HasSuffix(name, ".up_proj.weight"),
		strings.Contains(name, ".mlp.experts.") && strings.HasSuffix(name, ".down_proj.weight"),
		strings.Contains(name, ".ffn.experts.") && strings.HasSuffix(name, ".w1.weight"),
		strings.Contains(name, ".ffn.experts.") && strings.HasSuffix(name, ".w3.weight"),
		strings.Contains(name, ".ffn.experts.") && strings.HasSuffix(name, ".w2.weight"),
		strings.Contains(name, ".mlp.shared_experts.") && strings.HasSuffix(name, ".gate_proj.weight"),
		strings.Contains(name, ".mlp.shared_experts.") && strings.HasSuffix(name, ".up_proj.weight"),
		strings.Contains(name, ".mlp.shared_experts.") && strings.HasSuffix(name, ".down_proj.weight"),
		strings.HasSuffix(name, ".attn.wq_a.weight"),
		strings.HasSuffix(name, ".attn.wq_b.weight"),
		strings.HasSuffix(name, ".attn.wkv.weight"),
		strings.HasSuffix(name, ".attn.wo_a.weight"),
		strings.HasSuffix(name, ".attn.wo_b.weight"),
		strings.HasSuffix(name, ".ffn.shared_experts.w1.weight"),
		strings.HasSuffix(name, ".ffn.shared_experts.w3.weight"),
		strings.HasSuffix(name, ".ffn.shared_experts.w2.weight"),
		strings.HasSuffix(name, ".mhc.mixes.weight"),
		strings.HasSuffix(name, ".mhc.ffn_mixes.weight"),
		strings.HasSuffix(name, ".engram_kv.weight"):
		return true
	}
	return name == "lm_head.weight"
}

func f32View(b []byte) []float32 {
	if len(b) == 0 {
		return nil
	}
	return unsafe.Slice((*float32)(unsafe.Pointer(&b[0])), len(b)/4)
}

type safetensorsFileOpener func(path string) (*safetensorsFile, error)

func LoadSafetensorsQuant(path string, cfg Config, opts ...LoadOption) (*Model, error) {
	return loadSafetensorsQuantFile(path, cfg, openSafetensorsFile, opts...)
}

func admitQuantLoad(cfg Config, opts []LoadOption) (loadOptions, error) {
	if err := refuseDeepSeekV41Native(cfg); err != nil {
		return loadOptions{}, err
	}
	if cfg.IsDeepSeekV4() {
		if err := AdmitDeepSeekV4Config(cfg); err != nil {
			return loadOptions{}, err
		}
	}
	if _, err := compressedTensorsLMHeadEnabled(cfg); err != nil {
		return loadOptions{}, err
	}
	return resolveLoadOptions(opts), nil
}

func loadSafetensorsQuantFile(path string, cfg Config, open safetensorsFileOpener, opts ...LoadOption) (*Model, error) {
	lo, err := admitQuantLoad(cfg, opts)
	if err != nil {
		return nil, err
	}
	sf, err := open(path)
	if err != nil {
		return nil, err
	}
	defer sf.Close()
	tied := safetensorsTiedHeader(sf.hdr)
	m := &Model{Cfg: cfg, manifest: map[string]tensorMeta{}, q8w: map[string]*q8Tensor{}}
	var raw []byte
	off := 0
	if err := quantizeFileInto(sf, m, tied, &raw, &off, lo); err != nil {
		return nil, err
	}
	m.raw = raw
	if len(m.q8w) == 0 {
		return nil, fmt.Errorf("safetensors: no quantizable weights found (wrong tensor names?)")
	}
	m.initQ8CacheIfComplete()
	return m, nil
}

func LoadSafetensorsQuantConfigDir(dir string, opts ...LoadOption) (*Model, error) {
	configPath := filepath.Join(dir, "config.json")
	raw, err := os.ReadFile(configPath)
	if err != nil {
		return nil, fmt.Errorf("safetensors: read config %s: %w", configPath, err)
	}
	var cfg Config
	if err := json.Unmarshal(raw, &cfg); err != nil {
		return nil, fmt.Errorf("safetensors: parse config %s: %w", configPath, err)
	}
	if cfg.ModelType == "" || cfg.HiddenSize <= 0 || cfg.NumLayers <= 0 {
		return nil, fmt.Errorf("safetensors: config %s is missing model_type/hidden_size/num_hidden_layers", configPath)
	}
	if cfg.IsQwen35Hybrid() {
		var envelope struct {
			Quantization struct {
				Method          string `json:"quant_method"`
				Format          string `json:"fmt"`
				Activation      string `json:"activation_scheme"`
				WeightBlockSize []int  `json:"weight_block_size"`
			} `json:"quantization_config"`
		}
		if err := json.Unmarshal(raw, &envelope); err != nil {
			return nil, fmt.Errorf("safetensors: parse Qwen3.6 quantization config %s: %w", configPath, err)
		}
		q := envelope.Quantization
		if q.Method != "fp8" || q.Format != "e4m3" || q.Activation != "dynamic" || len(q.WeightBlockSize) != 2 || q.WeightBlockSize[0] != fp8BlockDim || q.WeightBlockSize[1] != fp8BlockDim {
			return nil, fmt.Errorf("safetensors: unsupported Qwen3.6 quantization geometry method=%q fmt=%q activation=%q weight_block_size=%v; want fp8/e4m3/dynamic/%dx%d", q.Method, q.Format, q.Activation, q.WeightBlockSize, fp8BlockDim, fp8BlockDim)
		}
	}
	return LoadSafetensorsQuantDir(dir, cfg, opts...)
}

func LoadSafetensorsQuantDir(dir string, cfg Config, opts ...LoadOption) (*Model, error) {
	return loadSafetensorsQuantDir(dir, cfg, openSafetensorsFile, opts...)
}

func loadSafetensorsQuantDir(dir string, cfg Config, open safetensorsFileOpener, opts ...LoadOption) (*Model, error) {
	// The gate runs before the index is even touched, let alone the model allocated.
	lo, err := admitQuantLoad(cfg, opts)
	if err != nil {
		return nil, err
	}
	idxPath := filepath.Join(dir, "model.safetensors.index.json")
	if _, err := os.Stat(idxPath); err != nil {
		return loadSafetensorsQuantFile(filepath.Join(dir, "model.safetensors"), cfg, open, opts...)
	}
	shards, weightMap, err := safetensorsIndexShards(idxPath)
	if err != nil {
		return nil, err
	}
	// tied is a whole-model property: the embedding is the LM head iff no shard carries lm_head.
	tied := true
	if _, ok := weightMap["lm_head.weight"]; ok {
		tied = false
	}

	m := &Model{Cfg: cfg, manifest: map[string]tensorMeta{}, q8w: map[string]*q8Tensor{}}
	if cfg.IsDeepSeekV4() {
		m.sourceDir = dir
	}
	var raw []byte
	off := 0
	seenTensors := make(map[string]string, len(weightMap))
	for _, sh := range shards {
		sf, err := open(filepath.Join(dir, sh))
		if err != nil {
			return nil, fmt.Errorf("shard %s: %w", sh, err)
		}
		err = func() error {
			defer sf.Close()
			for name := range sf.hdr {
				if name == "__metadata__" {
					continue
				}
				wantShard, indexed := weightMap[name]
				if !indexed {
					return fmt.Errorf("safetensors: shard %s contains unindexed tensor %s", sh, name)
				}
				if wantShard != sh {
					return fmt.Errorf("safetensors: tensor %s is in shard %s, index declares %s", name, sh, wantShard)
				}
				if prev, duplicate := seenTensors[name]; duplicate {
					return fmt.Errorf("safetensors: tensor %s appears in both %s and %s", name, prev, sh)
				}
				seenTensors[name] = sh
			}
			return quantizeFileInto(sf, m, tied, &raw, &off, lo)
		}()
		if err != nil {
			return nil, fmt.Errorf("shard %s: %w", sh, err)
		}
	}
	for name, sh := range weightMap {
		if _, ok := seenTensors[name]; !ok {
			return nil, fmt.Errorf("safetensors: index declares tensor %s in %s but it is absent", name, sh)
		}
	}
	m.raw = raw
	if len(m.q8w) == 0 {
		return nil, fmt.Errorf("safetensors: no quantizable weights found across %d shards", len(shards))
	}
	m.initQ8CacheIfComplete()
	return m, nil
}

type QuantBuilder struct {
	m         *Model
	rawChunks [][]byte
	off       int
	tied      bool
	built     bool
	started   bool
	retainMTP *bool
	refusal   error
}

func NewQuantBuilder(cfg Config, tied bool) *QuantBuilder {
	b := &QuantBuilder{
		m:    &Model{Cfg: cfg, manifest: map[string]tensorMeta{}, q8w: map[string]*q8Tensor{}},
		tied: tied,
	}
	b.refusal = refuseDeepSeekV41Native(cfg)
	return b
}

// refuseV41 returns the sticky V4.1 refusal recorded at construction, if any.
func (b *QuantBuilder) refuseV41() error {
	return b.refusal
}

func (b *QuantBuilder) SetMTPRetention(retain bool) error {
	if b == nil || b.m == nil {
		return fmt.Errorf("model: nil QuantBuilder")
	}
	if err := b.refuseV41(); err != nil {
		return err
	}
	if b.built || b.started || b.retainMTP != nil {
		return fmt.Errorf("model: QuantBuilder MTP retention must be configured once before tensor input")
	}
	b.retainMTP = &retain
	return nil
}

func (b *QuantBuilder) mtpRetention() bool {
	if b.retainMTP != nil {
		return *b.retainMTP
	}
	return RetainMTP
}

func (b *QuantBuilder) AddF32Tensor(name string, shape []int, data []float32) error {
	if err := b.refuseV41(); err != nil {
		return err
	}
	if b.built {
		return fmt.Errorf("model: QuantBuilder already built")
	}
	resolved := v41SourceTensorName(b.m.Cfg, name)
	if b.m.Cfg.IsDeepSeekV41() && strings.HasPrefix(resolved, "model.layers.") && (strings.HasSuffix(resolved, ".engram_kv.weight") || strings.HasSuffix(resolved, ".engram_q_norm.weight") || strings.HasSuffix(resolved, ".engram_k_norm.weight") || strings.HasSuffix(resolved, ".engram_folded_gate.weight")) && b.m.hasResidentWeight(resolved) {
		return fmt.Errorf("model: duplicate tensor %s", resolved)
	}
	b.started = true
	elems, err := tensorShapeElems(name, shape)
	if err != nil {
		return err
	}
	if elems != len(data) {
		return fmt.Errorf("model: tensor %s has %d values, shape wants %d", name, len(data), elems)
	}
	var raw []byte
	err = quantizeDecodedFloatTensorIntoWithRetention(name, shape, data, nil, b.m, b.tied, &raw, &b.off, b.mtpRetention())
	if len(raw) > 0 {
		b.rawChunks = append(b.rawChunks, raw)
	}
	return err
}

// SetQ2KEmbedding attaches a packed Q2_K embedding table to the model being built.
func (b *QuantBuilder) SetQ2KEmbedding(embed *Q2KEmbedding) error {
	if err := b.refuseV41(); err != nil {
		return err
	}
	if b.built {
		return fmt.Errorf("model: QuantBuilder already built")
	}
	b.started = true
	if b.m.Q2KEmbedding != nil {
		return fmt.Errorf("model: Q2KEmbedding already set")
	}
	b.m.Q2KEmbedding = embed
	return nil
}

func (b *QuantBuilder) Build() (*Model, error) {
	if err := b.refuseV41(); err != nil {
		return nil, err
	}
	if b.built {
		return nil, fmt.Errorf("model: QuantBuilder already built")
	}
	b.built = true
	if len(b.m.q8w) == 0 && len(b.m.q4kw) == 0 && len(b.m.kqw) == 0 && len(b.m.q2w) == 0 && b.m.Q2KEmbedding == nil {
		b.rawChunks = nil
		return nil, fmt.Errorf("model: no quantizable weights found")
	}
	if b.off > 0 {
		b.m.raw = make([]byte, b.off)
		off := 0
		for _, raw := range b.rawChunks {
			off += copy(b.m.raw[off:], raw)
		}
	}
	b.rawChunks = nil
	b.m.initQ8CacheIfComplete()
	return b.m, nil
}

func safetensorsTied(buf []byte) (bool, error) {
	hdr, _, err := parseSafetensorsHeader(buf)
	if err != nil {
		return false, err
	}
	return safetensorsTiedHeader(hdr), nil
}

func quantizeBlobInto(buf []byte, m *Model, tied bool, raw *[]byte, off *int) error {
	hdr, dataBase, err := parseSafetensorsHeader(buf)
	if err != nil {
		return err
	}
	tensorBytes := func(e stEntry) ([]byte, error) {
		return safetensorsBufferBytes(buf, dataBase, e)
	}
	return quantizeNamedTensorsInto(safetensorsTensorNames(hdr), hdr, tensorBytes, nil, m, tied, raw, off)
}

func quantizeFileInto(sf *safetensorsFile, m *Model, tied bool, raw *[]byte, off *int, lo loadOptions) error {
	keepLayer := func(name string) bool {
		if m.Cfg.IsDeepSeekV4() {
			if class, ok := classifyV4Tensor(name); ok && class == V4ClassRoutedExpert {
				return false
			}
		}
		return lo.window.keepsLayer(tensorLayerForWindow(name))
	}
	return quantizeNamedTensorsInto(safetensorsTensorNames(sf.hdr), sf.hdr, sf.tensorBytes, keepLayer, m, tied, raw, off)
}

func quantizeNamedTensorsInto(names []string, hdr map[string]json.RawMessage, tensorBytes func(stEntry) ([]byte, error), keepLayer func(name string) bool, m *Model, tied bool, raw *[]byte, off *int) error {
	compressedHead, err := compressedTensorsLMHeadEnabled(m.Cfg)
	if err != nil {
		return err
	}
	if compressedHead && tied {
		return fmt.Errorf("safetensors: compressed-tensors requires an explicit untied lm_head.weight")
	}
	consumed := map[string]bool{}
	for _, name := range names {
		if consumed[name] {
			continue
		}
		if isDeepSeekV4FlashProfile(m.Cfg) && strings.HasPrefix(name, "mtp.") {
			if RetainMTP {
				return fmt.Errorf("safetensors: DeepSeek V4 Flash RetainMTP is unsupported for DSpark tensor %s", name)
			}
			consumed[name] = true
			continue
		}
		if isDeepSeekV4FlashProfile(m.Cfg) && isDeepSeekV4FlashLazyHashTable(name) {
			consumed[name] = true
			continue
		}
		if keepLayer != nil && !keepLayer(name) {
			consumed[name] = true
			continue
		}
		if compressedHead && strings.HasPrefix(name, "lm_head.") {
			if name != "lm_head.weight" {
				return fmt.Errorf("safetensors: unsupported compressed-tensors head companion %s", name)
			}
			if err := quantizeCompressedTensorsLMHead(hdr, tensorBytes, m); err != nil {
				return err
			}
			consumed["lm_head.weight_scale"] = true
			continue
		}
		handled, err := quantizeV4DenseFP8TensorInto(name, hdr, tensorBytes, m, consumed)
		if err != nil {
			return err
		}
		if handled {
			continue
		}
		handled, err = quantizeMXFP4TensorInto(name, hdr, tensorBytes, m, tied, raw, off, consumed)
		if err != nil {
			return err
		}
		if handled {
			continue
		}
		handled, err = quantizeFP8BlockScaleTensorInto(name, hdr, tensorBytes, m, tied, raw, off, consumed)
		if err != nil {
			return err
		}
		if handled {
			continue
		}
		var e stEntry
		if err := json.Unmarshal(hdr[name], &e); err != nil {
			return fmt.Errorf("safetensors: entry %s: %w", name, err)
		}
		if skipSafetensorsTensor(name, e) {
			continue
		}
		src, err := tensorBytes(e)
		if err != nil {
			return fmt.Errorf("safetensors: tensor %s: %w", name, err)
		}
		if err := quantizeTensorInto(name, e, src, m, tied, raw, off); err != nil {
			return err
		}
	}
	return nil
}

func isDeepSeekV4FlashLazyHashTable(name string) bool {
	switch name {
	case "layers.0.ffn.gate.tid2eid", "layers.1.ffn.gate.tid2eid", "layers.2.ffn.gate.tid2eid":
		return true
	default:
		return false
	}
}

func quantizeFP8BlockScaleTensorInto(
	name string,
	hdr map[string]json.RawMessage,
	tensorBytes func(stEntry) ([]byte, error),
	m *Model,
	tied bool,
	raw *[]byte,
	off *int,
	consumed map[string]bool,
) (bool, error) {
	if !strings.HasSuffix(name, ".weight") {
		return false, nil
	}
	var weightEntry stEntry
	if err := json.Unmarshal(hdr[name], &weightEntry); err != nil {
		return true, fmt.Errorf("safetensors: entry %s: %w", name, err)
	}
	if weightEntry.Dtype != "F8_E4M3" {
		return false, nil
	}
	scaleName := name + "_scale_inv"
	scaleRaw, ok := hdr[scaleName]
	if !ok {
		return true, fmt.Errorf("safetensors: FP8 tensor %s is missing companion %s", name, scaleName)
	}
	var scaleEntry stEntry
	if err := json.Unmarshal(scaleRaw, &scaleEntry); err != nil {
		return true, fmt.Errorf("safetensors: entry %s: %w", scaleName, err)
	}
	weightBytes, err := tensorBytes(weightEntry)
	if err != nil {
		return true, fmt.Errorf("safetensors: tensor %s: %w", name, err)
	}
	scaleBytes, err := tensorBytes(scaleEntry)
	if err != nil {
		return true, fmt.Errorf("safetensors: tensor %s: %w", scaleName, err)
	}
	scaleF32, err := decodeSafetensorF32(scaleName, scaleEntry, scaleBytes)
	if err != nil {
		return true, err
	}
	if canonical, direct := fp8DirectQ8Name(m.Cfg, name, weightEntry.Shape); direct {
		qt, err := quantizeFP8BlockScaleQ8(name, weightEntry.Shape, weightBytes, scaleF32)
		if err != nil {
			return true, err
		}
		m.q8w[canonical] = qt
		consumed[name] = true
		consumed[scaleName] = true
		return true, nil
	}
	fb, shape, err := decodeFP8BlockScaleTensor(name, weightEntry.Shape, weightBytes, scaleF32)
	if err != nil {
		return true, err
	}
	if err := quantizeDecodedTensorInto(name, shape, fb, m, tied, raw, off); err != nil {
		return true, err
	}
	consumed[name] = true
	consumed[scaleName] = true
	return true, nil
}

func quantizeMXFP4TensorInto(
	name string,
	hdr map[string]json.RawMessage,
	tensorBytes func(stEntry) ([]byte, error),
	m *Model,
	tied bool,
	raw *[]byte,
	off *int,
	consumed map[string]bool,
) (bool, error) {
	if !strings.HasSuffix(name, "_blocks") {
		return false, nil
	}
	base := strings.TrimSuffix(name, "_blocks")
	scaleName := base + "_scales"
	scaleRaw, ok := hdr[scaleName]
	if !ok {
		return false, nil
	}
	var blockEntry, scaleEntry stEntry
	if err := json.Unmarshal(hdr[name], &blockEntry); err != nil {
		return true, fmt.Errorf("safetensors: entry %s: %w", name, err)
	}
	if err := json.Unmarshal(scaleRaw, &scaleEntry); err != nil {
		return true, fmt.Errorf("safetensors: entry %s: %w", scaleName, err)
	}
	blocks, err := tensorBytes(blockEntry)
	if err != nil {
		return true, fmt.Errorf("safetensors: tensor %s: %w", name, err)
	}
	scales, err := tensorBytes(scaleEntry)
	if err != nil {
		return true, fmt.Errorf("safetensors: tensor %s: %w", scaleName, err)
	}
	f32, shape, err := decodeMXFP4Blocks(base, blockEntry, scaleEntry, blocks, scales)
	if err != nil {
		return true, err
	}
	consumed[name] = true
	consumed[scaleName] = true
	return true, quantizeDecodedTensorInto(base, shape, f32, m, tied, raw, off)
}

func quantizeTensorInto(name string, e stEntry, src []byte, m *Model, tied bool, raw *[]byte, off *int) error {
	fb, err := decodeSafetensorF32(name, e, src)
	if err != nil {
		return err
	}
	return quantizeDecodedTensorInto(name, e.Shape, fb, m, tied, raw, off)
}

func quantizeDecodedTensorInto(name string, shape []int, fb []byte, m *Model, tied bool, raw *[]byte, off *int) error {
	return quantizeDecodedFloatTensorInto(name, shape, f32View(fb), fb, m, tied, raw, off)
}

func quantizeDecodedFloatTensorInto(name string, shape []int, f32 []float32, fb []byte, m *Model, tied bool, raw *[]byte, off *int) error {
	return quantizeDecodedFloatTensorIntoWithRetention(name, shape, f32, fb, m, tied, raw, off, RetainMTP)
}

func quantizeDecodedFloatTensorIntoWithRetention(name string, shape []int, f32 []float32, fb []byte, m *Model, tied bool, raw *[]byte, off *int, retainMTP bool) error {
	var keep bool
	name, keep = quantSourceTensorNameWithRetention(m.Cfg, name, retainMTP)
	if !keep {
		return nil
	}

	if handled, err := quantizeFusedProjectionTensorInto(name, shape, f32, m); handled || err != nil {
		return err
	}
	if handled, err := quantizeSourceMoETensorInto(name, shape, f32, m, raw, off); handled || err != nil {
		return err
	}

	if isQuantWeight(name) && len(shape) == 2 {
		m.q8w[name] = quantizeQ8(f32, shape[0], shape[1])
		return nil // f32 dropped — the memory win
	}

	if fb != nil {
		m.manifest[name] = tensorMeta{Dtype: "f32", Shape: append([]int(nil), shape...), Offset: *off, Nbytes: len(fb)}
		*raw = append(*raw, fb...)
		*off += len(fb)
	} else {
		appendQuantF32Tensor(m, raw, off, name, shape, f32)
	}
	if tied && name == "model.embed_tokens.weight" && len(shape) == 2 {
		m.q8w[name] = quantizeQ8(f32, shape[0], shape[1])
	}
	return nil
}

func quantSourceTensorName(cfg Config, name string) (string, bool) {
	return quantSourceTensorNameWithRetention(cfg, name, RetainMTP)
}

func v41SourceTensorName(cfg Config, name string) string {
	if !cfg.IsDeepSeekV41() || !strings.HasPrefix(name, "model.engram.") {
		return name
	}
	rest := strings.TrimPrefix(name, "model.engram.")
	layerText, leaf, ok := strings.Cut(rest, ".")
	if !ok {
		return name
	}
	layer, err := strconv.Atoi(layerText)
	if err != nil || layer < 0 {
		return name
	}
	switch leaf {
	case "engram_kv.weight", "engram_q_norm.weight", "engram_k_norm.weight",
		"engram_folded_gate.weight":
		return layerName(layer, leaf)
	}
	return name
}

func quantSourceTensorNameWithRetention(cfg Config, name string, retainMTP bool) (string, bool) {
	name = v41SourceTensorName(cfg, name)
	if cfg.isGLM() || cfg.isMiniMax() {
		if strings.HasPrefix(name, "model.visual.") {
			return "", false
		}
		if strings.HasPrefix(name, "mtp.") && !retainMTP {
			return "", false
		}
	}
	if !cfg.IsQwen35Hybrid() {
		return name, true
	}
	const lm = "model.language_model."
	switch {
	case strings.HasPrefix(name, lm):
		name = "model." + name[len(lm):]
	case strings.HasPrefix(name, "model.visual."):
		return "", false
	case strings.HasPrefix(name, "mtp.") && !retainMTP:
		return "", false
	}
	layer, suffix, ok := parseLayerTensorSuffix(name)
	if !ok || !cfg.isLinearAttnLayer(layer) {
		return name, true
	}
	switch suffix {
	case suffixQKVProj:
		return layerPrefix(layer) + "linear_attn.in_proj_qkv.weight", true
	case "self_attn.q_gate_proj.weight":
		return layerPrefix(layer) + "linear_attn.in_proj_z.weight", true
	default:
		return name, true
	}
}

func quantizeFusedProjectionTensorInto(name string, shape []int, data []float32, m *Model) (bool, error) {
	layer, suffix, ok := parseLayerTensorSuffix(name)
	if !ok || layer < 0 || layer >= m.Cfg.NumLayers {
		return false, nil
	}
	cfg := m.Cfg
	H, I := cfg.HiddenSize, cfg.IntermediateSize
	qRows, kRows, vRows := cfg.NumHeads*cfg.HeadDim, cfg.NumKVHeads*cfg.HeadDim, cfg.NumKVHeads*cfg.HeadDim
	switch suffix {
	case suffixQKVProj:
		if err := requireSafetensorShape(name, shape, []int{qRows + kRows + vRows, H}); err != nil {
			return true, err
		}
		prefix := layerPrefix(layer)
		parts := []struct {
			name string
			rows int
			off  int
		}{
			{prefix + suffixQProj, qRows, 0},
			{prefix + suffixKProj, kRows, qRows},
			{prefix + suffixVProj, vRows, qRows + kRows},
		}
		if anyQ8Present(m, parts[0].name, parts[1].name, parts[2].name) {
			return true, fmt.Errorf("safetensors: cannot split %s: one or more q/k/v components already exist", name)
		}
		for _, part := range parts {
			m.q8w[part.name] = quantizeQ8(data[part.off*H:(part.off+part.rows)*H], part.rows, H)
		}
		return true, nil
	case suffixGateUpProj:
		if err := requireSafetensorShape(name, shape, []int{2 * I, H}); err != nil {
			return true, err
		}
		prefix := layerPrefix(layer)
		gateName, upName := prefix+suffixGateProj, prefix+suffixUpProj
		if anyQ8Present(m, gateName, upName) {
			return true, fmt.Errorf("safetensors: cannot split %s: gate/up component already exists", name)
		}
		m.q8w[gateName] = quantizeQ8(data[:I*H], I, H)
		m.q8w[upName] = quantizeQ8(data[I*H:2*I*H], I, H)
		return true, nil
	default:
		return false, nil
	}
}

func quantizeSourceMoETensorInto(name string, shape []int, data []float32, m *Model, raw *[]byte, off *int) (bool, error) {
	layer, suffix, ok := parseLayerTensorSuffix(name)
	if !ok || layer < 0 || layer >= m.Cfg.NumLayers || m.Cfg.NumExperts <= 0 {
		return false, nil
	}
	if handled, err := quantizeGPTOSSSourceMoETensor(name, layer, suffix, shape, data, m, raw, off); handled || err != nil {
		return handled, err
	}
	if handled, err := quantizeMixtralBlockSparseMoETensor(name, layer, suffix, shape, data, m); handled || err != nil {
		return handled, err
	}
	return false, nil
}

func quantizeGPTOSSSourceMoETensor(name string, layer int, suffix string, shape []int, data []float32, m *Model, raw *[]byte, off *int) (bool, error) {
	cfg := m.Cfg
	E, I, H := cfg.NumExperts, cfg.IntermediateSize, cfg.HiddenSize
	switch suffix {
	case "mlp.router.weight":
		return true, quantizeAliasedQ8(name, routerName(layer), shape, []int{E, H}, data, m)
	case "mlp.router.bias":
		return true, appendAliasedF32(name, routerBiasName(layer), shape, []int{E}, data, m, raw, off)
	case "mlp.experts.gate_up_proj", "mlp.experts.gate_up_proj.weight":
		if err := requireSafetensorShape(name, shape, []int{E, H, 2 * I}); err != nil {
			return true, err
		}
		for e := 0; e < E; e++ {
			gateName := expertName(layer, e, "gate_proj.weight")
			upName := expertName(layer, e, "up_proj.weight")
			if anyQ8Present(m, gateName, upName) {
				return true, fmt.Errorf("safetensors: cannot materialize %s: expert %d gate/up component already exists", name, e)
			}
			gate, up := gptossGateUpExpert(e, I, H, func(k int) float32 { return data[k] })
			m.q8w[gateName] = quantizeQ8(gate, I, H)
			m.q8w[upName] = quantizeQ8(up, I, H)
		}
		return true, nil
	case "mlp.experts.down_proj", "mlp.experts.down_proj.weight":
		if err := requireSafetensorShape(name, shape, []int{E, I, H}); err != nil {
			return true, err
		}
		for e := 0; e < E; e++ {
			downName := expertName(layer, e, "down_proj.weight")
			if anyQ8Present(m, downName) {
				return true, fmt.Errorf("safetensors: cannot materialize %s: expert %d down component already exists", name, e)
			}
			down := make([]float32, H*I)
			for h := 0; h < H; h++ {
				for i := 0; i < I; i++ {
					down[h*I+i] = data[(e*I+i)*H+h]
				}
			}
			m.q8w[downName] = quantizeQ8(down, H, I)
		}
		return true, nil
	case "mlp.experts.gate_up_proj_bias", "mlp.experts.gate_up_proj.bias":
		if err := requireSafetensorShape(name, shape, []int{E, 2 * I}); err != nil {
			return true, err
		}
		for e := 0; e < E; e++ {
			gateName := expertName(layer, e, "gate_proj.bias")
			upName := expertName(layer, e, "up_proj.bias")
			if anyF32Present(m, gateName, upName) {
				return true, fmt.Errorf("safetensors: cannot materialize %s: expert %d gate/up bias already exists", name, e)
			}
			gate := make([]float32, I)
			up := make([]float32, I)
			for i := 0; i < I; i++ {
				src := e*2*I + 2*i
				gate[i] = data[src]
				up[i] = data[src+1]
			}
			appendQuantF32Tensor(m, raw, off, gateName, []int{I}, gate)
			appendQuantF32Tensor(m, raw, off, upName, []int{I}, up)
		}
		return true, nil
	case "mlp.experts.down_proj_bias", "mlp.experts.down_proj.bias":
		if err := requireSafetensorShape(name, shape, []int{E, H}); err != nil {
			return true, err
		}
		for e := 0; e < E; e++ {
			downName := expertName(layer, e, "down_proj.bias")
			if anyF32Present(m, downName) {
				return true, fmt.Errorf("safetensors: cannot materialize %s: expert %d down bias already exists", name, e)
			}
			down := make([]float32, H)
			copy(down, data[e*H:(e+1)*H])
			appendQuantF32Tensor(m, raw, off, downName, []int{H}, down)
		}
		return true, nil
	default:
		return false, nil
	}
}

func quantizeMixtralBlockSparseMoETensor(name string, layer int, suffix string, shape []int, data []float32, m *Model) (bool, error) {
	cfg := m.Cfg
	E, I, H := cfg.NumExperts, cfg.IntermediateSize, cfg.HiddenSize
	if suffix == "block_sparse_moe.gate.weight" {
		return true, quantizeAliasedQ8(name, routerName(layer), shape, []int{E, H}, data, m)
	}
	rest, ok := strings.CutPrefix(suffix, "block_sparse_moe.experts.")
	if !ok {
		return false, nil
	}
	expertText, weightSuffix, ok := strings.Cut(rest, ".")
	if !ok {
		return false, nil
	}
	expert, err := strconv.Atoi(expertText)
	if err != nil || expert < 0 || expert >= E {
		return false, nil
	}
	switch weightSuffix {
	case "w1.weight":
		return true, quantizeAliasedQ8(name, expertName(layer, expert, "gate_proj.weight"), shape, []int{I, H}, data, m)
	case "w2.weight":
		return true, quantizeAliasedQ8(name, expertName(layer, expert, "down_proj.weight"), shape, []int{H, I}, data, m)
	case "w3.weight":
		return true, quantizeAliasedQ8(name, expertName(layer, expert, "up_proj.weight"), shape, []int{I, H}, data, m)
	default:
		return false, nil
	}
}

func parseLayerTensorSuffix(name string) (int, string, bool) {
	rest, ok := strings.CutPrefix(name, "model.layers.")
	if !ok {
		return 0, "", false
	}
	layerText, suffix, ok := strings.Cut(rest, ".")
	if !ok {
		return 0, "", false
	}
	layer, err := strconv.Atoi(layerText)
	if err != nil {
		return 0, "", false
	}
	return layer, suffix, true
}

func quantizeAliasedQ8(source, canonical string, got, want []int, data []float32, m *Model) error {
	if _, exists := m.q8w[canonical]; exists {
		return nil
	}
	if err := requireSafetensorShape(source, got, want); err != nil {
		return err
	}
	m.q8w[canonical] = quantizeQ8(data, want[0], want[1])
	return nil
}

func appendAliasedF32(source, canonical string, got, want []int, data []float32, m *Model, raw *[]byte, off *int) error {
	if _, exists := m.manifest[canonical]; exists {
		return nil
	}
	if err := requireSafetensorShape(source, got, want); err != nil {
		return err
	}
	appendQuantF32Tensor(m, raw, off, canonical, want, data)
	return nil
}

func appendQuantF32Tensor(m *Model, raw *[]byte, off *int, name string, shape []int, data []float32) {
	appendF32Tensor(m.manifest, raw, name, shape, data)
	// raw can be one builder chunk; off remains the offset in the final arena.
	meta := m.manifest[name]
	meta.Offset = *off
	m.manifest[name] = meta
	*off += meta.Nbytes
}

func anyQ8Present(m *Model, names ...string) bool {
	for _, name := range names {
		if _, ok := m.q8w[name]; ok {
			return true
		}
	}
	return false
}

func anyF32Present(m *Model, names ...string) bool {
	for _, name := range names {
		if _, ok := m.manifest[name]; ok {
			return true
		}
	}
	return false
}

func requireSafetensorShape(name string, got, want []int) error {
	if !sameShape(got, want) {
		return fmt.Errorf("safetensors: tensor %s has shape %v, want %v", name, got, want)
	}
	return nil
}
