package model

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strings"
)

const (
	Qwen4FP8ModelTypeMoEText = "qwen4_moe_text"
	Qwen4FP8ModelTypeExp     = "qwen4exp"
	Qwen4FP8ModelTypeExpText = "qwen4_exp_text"

	Qwen4FP8DTypeE4M3   = "F8_E4M3"
	Qwen4FP8ScaleSuffix = "_scale_inv"

	Qwen4FP8G4VRAMBytes               uint64 = 96 << 30
	Qwen4FP8ExpectedWeightBytes       uint64 = 60161754726
	Qwen4FP8DefaultDriverReserveBytes uint64 = 2 << 30

	Qwen4FP8MinSMArch     = 89
	Qwen4FP8BlockScaleDim = 128
	Qwen4FP8MMAAlignN     = 16
	Qwen4FP8MMAAlignK     = 32
	Qwen4FP8MMAShapeM     = 16
	Qwen4FP8MMAShapeN     = 8
	Qwen4FP8MMAShapeK     = 32
	Qwen4FP8TileM         = 64
	Qwen4FP8TileN         = 64
	Qwen4FP8TileK         = 32
)

type Qwen4FP8ScaleGranularity string

const (
	Qwen4FP8ScaleBlock128x128 Qwen4FP8ScaleGranularity = "block_128x128"
	Qwen4FP8ScalePerTensor    Qwen4FP8ScaleGranularity = "per_tensor"
)

type Qwen4FP8PrefillArmMode string

const (
	Qwen4FP8ArmTensorCoreSM89 Qwen4FP8PrefillArmMode = "cuda_fp8_e4m3_mma_m16n8k32"
)

type Qwen4FP8QuantConfig struct {
	QuantMethod         string                   `json:"quant_method"`
	Format              string                   `json:"fmt,omitempty"`
	WeightDType         string                   `json:"weight_dtype,omitempty"`
	ActivationScheme    string                   `json:"activation_scheme,omitempty"`
	WeightBlockSize     []int                    `json:"weight_block_size,omitempty"`
	ModulesToNotConvert []string                 `json:"modules_to_not_convert,omitempty"`
	ScaleGranularity    Qwen4FP8ScaleGranularity `json:"-"`
}

type Qwen4FP8Config struct {
	ModelType                    string              `json:"model_type"`
	Architectures                []string            `json:"architectures,omitempty"`
	HiddenSize                   int                 `json:"hidden_size"`
	NumHiddenLayers              int                 `json:"num_hidden_layers"`
	NumAttentionHeads            int                 `json:"num_attention_heads"`
	NumKeyValueHeads             int                 `json:"num_key_value_heads"`
	HeadDim                      int                 `json:"head_dim"`
	IntermediateSize             int                 `json:"intermediate_size"`
	MoEIntermediateSize          int                 `json:"moe_intermediate_size,omitempty"`
	SharedExpertIntermediateSize int                 `json:"shared_expert_intermediate_size,omitempty"`
	NumExperts                   int                 `json:"num_experts,omitempty"`
	NumLocalExperts              int                 `json:"num_local_experts,omitempty"`
	NumExpertsPerTok             int                 `json:"num_experts_per_tok,omitempty"`
	VocabSize                    int                 `json:"vocab_size,omitempty"`
	MaxPositionEmbeddings        int                 `json:"max_position_embeddings,omitempty"`
	FullAttentionInterval        int                 `json:"full_attention_interval,omitempty"`
	LayerTypes                   []string            `json:"layer_types,omitempty"`
	Quantization                 Qwen4FP8QuantConfig `json:"quantization_config"`
}

type qwen4FP8Envelope struct {
	ModelType     string               `json:"model_type"`
	Architectures []string             `json:"architectures,omitempty"`
	TextConfig    *Qwen4FP8Config      `json:"text_config,omitempty"`
	Quantization  *Qwen4FP8QuantConfig `json:"quantization_config,omitempty"`
}

func ParseQwen4FP8Config(data []byte) (Qwen4FP8Config, error) {
	if len(data) == 0 {
		return Qwen4FP8Config{}, fmt.Errorf("qwen4 fp8 config: empty input")
	}
	var env qwen4FP8Envelope
	if err := json.Unmarshal(data, &env); err != nil {
		return Qwen4FP8Config{}, fmt.Errorf("qwen4 fp8 config: %w", err)
	}
	var cfg Qwen4FP8Config
	if env.TextConfig != nil {
		cfg = *env.TextConfig
		if len(cfg.Architectures) == 0 {
			cfg.Architectures = env.Architectures
		}
		if cfg.Quantization.QuantMethod == "" && env.Quantization != nil {
			cfg.Quantization = *env.Quantization
		}
	} else {
		if err := json.Unmarshal(data, &cfg); err != nil {
			return Qwen4FP8Config{}, fmt.Errorf("qwen4 fp8 config: %w", err)
		}
	}
	if cfg.NumExperts == 0 && cfg.NumLocalExperts > 0 {
		cfg.NumExperts = cfg.NumLocalExperts
	}
	if cfg.HeadDim == 0 && cfg.HiddenSize > 0 && cfg.NumAttentionHeads > 0 && cfg.HiddenSize%cfg.NumAttentionHeads == 0 {
		cfg.HeadDim = cfg.HiddenSize / cfg.NumAttentionHeads
	}
	if err := cfg.normalizeAndValidate(); err != nil {
		return Qwen4FP8Config{}, err
	}
	return cfg, nil
}

func LoadQwen4FP8Config(path string) (Qwen4FP8Config, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return Qwen4FP8Config{}, fmt.Errorf("qwen4 fp8 config: read %s: %w", path, err)
	}
	return ParseQwen4FP8Config(raw)
}

func (c Qwen4FP8Config) IsQwen4FP8() bool {
	switch c.ModelType {
	case Qwen4FP8ModelTypeMoEText, Qwen4FP8ModelTypeExp, Qwen4FP8ModelTypeExpText:
		return true
	default:
		return false
	}
}

func (c *Qwen4FP8Config) normalizeAndValidate() error {
	if !c.IsQwen4FP8() {
		return fmt.Errorf("qwen4 fp8 config: unsupported model_type %q (want %q, %q, or %q)", c.ModelType, Qwen4FP8ModelTypeMoEText, Qwen4FP8ModelTypeExp, Qwen4FP8ModelTypeExpText)
	}
	if c.HiddenSize <= 0 || c.NumHiddenLayers <= 0 || c.NumAttentionHeads <= 0 || c.NumKeyValueHeads <= 0 || c.HeadDim <= 0 {
		return fmt.Errorf("qwen4 fp8 config: invalid core dimensions hidden=%d layers=%d heads=%d kv_heads=%d head_dim=%d",
			c.HiddenSize, c.NumHiddenLayers, c.NumAttentionHeads, c.NumKeyValueHeads, c.HeadDim)
	}
	method := strings.ToLower(strings.TrimSpace(c.Quantization.QuantMethod))
	if method != "fp8" && method != "fp8_e4m3" {
		return fmt.Errorf("qwen4 fp8 config: unsupported quantization_config.quant_method %q (want fp8)", c.Quantization.QuantMethod)
	}
	c.Quantization.QuantMethod = "fp8"

	fmtName := strings.ToLower(strings.TrimSpace(c.Quantization.Format))
	if fmtName == "" {
		fmtName = strings.ToLower(strings.TrimSpace(c.Quantization.WeightDType))
	}
	if fmtName == "" {
		fmtName = "e4m3"
	}
	switch fmtName {
	case "e4m3", "e4m3fn", "f8_e4m3", "fp8_e4m3":
		c.Quantization.Format = "e4m3"
		c.Quantization.WeightDType = Qwen4FP8DTypeE4M3
	default:
		return fmt.Errorf("qwen4 fp8 config: unsupported FP8 format %q (want e4m3/e4m3fn/F8_E4M3)", fmtName)
	}

	actScheme := strings.ToLower(strings.TrimSpace(c.Quantization.ActivationScheme))
	if actScheme == "" {
		actScheme = "dynamic"
	}
	if actScheme != "dynamic" && actScheme != "static" {
		return fmt.Errorf("qwen4 fp8 config: unsupported activation_scheme %q", c.Quantization.ActivationScheme)
	}
	c.Quantization.ActivationScheme = actScheme

	switch len(c.Quantization.WeightBlockSize) {
	case 0:
		c.Quantization.ScaleGranularity = Qwen4FP8ScalePerTensor
	case 2:
		if c.Quantization.WeightBlockSize[0] != Qwen4FP8BlockScaleDim || c.Quantization.WeightBlockSize[1] != Qwen4FP8BlockScaleDim {
			return fmt.Errorf("qwen4 fp8 config: unsupported weight_block_size %v (want [128 128] or empty for per-tensor)", c.Quantization.WeightBlockSize)
		}
		c.Quantization.ScaleGranularity = Qwen4FP8ScaleBlock128x128
	default:
		return fmt.Errorf("qwen4 fp8 config: invalid weight_block_size %v", c.Quantization.WeightBlockSize)
	}
	return nil
}

func (c Qwen4FP8Config) Validate() error {
	copyCfg := c
	return copyCfg.normalizeAndValidate()
}

type Qwen4FP8TensorEntry struct {
	Name        string
	Shard       string
	DType       string
	Shape       []int
	ByteSize    uint64
	DataOffsets []int
}

type Qwen4FP8ScaleGap struct {
	Weight      string
	ScaleName   string
	WeightDType string
	ScaleDType  string
	Reason      string
}

type Qwen4FP8TensorPair struct {
	WeightName       string
	ScaleName        string
	WeightShard      string
	ScaleShard       string
	WeightDType      string
	ScaleDType       string
	WeightShape      []int
	ScaleShape       []int
	WeightBytes      uint64
	ScaleBytes       uint64
	ScaleGranularity Qwen4FP8ScaleGranularity
	NumExperts       int
	OutFeatures      int
	InFeatures       int
}

type Qwen4FP8Manifest struct {
	Config            Qwen4FP8Config
	Shards            []string
	WeightMap         map[string]string
	Tensors           map[string]Qwen4FP8TensorEntry
	FP8Pairs          []Qwen4FP8TensorPair
	Missing           []string
	Orphans           []string
	DuplicateTensors  []string
	ScaleGaps         []Qwen4FP8ScaleGap
	AlignmentErrors   map[string]string
	TotalWeightBytes  uint64
	FP8WeightBytes    uint64
	NonFP8WeightBytes uint64
}

func qwen4FP8DTypeBytes(dtype string) (uint64, bool) {
	switch dtype {
	case "F8_E4M3", "F8_E5M2", "F8_E8M0", "U8", "I8", "BOOL":
		return 1, true
	case "F16", "BF16", "I16", "U16":
		return 2, true
	case "F32", "I32", "U32":
		return 4, true
	case "F64", "I64", "U64":
		return 8, true
	default:
		return 0, false
	}
}

func isQwen4FP8ScaleDType(dtype string) bool {
	return dtype == "F32" || dtype == "BF16" || dtype == "F16"
}

func qwen4FP8TensorBytes(name string, e stEntry) (uint64, error) {
	elemBytes, ok := qwen4FP8DTypeBytes(e.Dtype)
	if !ok {
		return 0, fmt.Errorf("qwen4 fp8 manifest: tensor %s has unsupported dtype %q", name, e.Dtype)
	}
	elems := 1
	if len(e.Shape) > 0 {
		p, ok := checkedShapeProduct(e.Shape...)
		if !ok {
			return 0, fmt.Errorf("qwen4 fp8 manifest: tensor %s shape %v invalid or overflows", name, e.Shape)
		}
		elems = p
	}
	expected := uint64(elems) * elemBytes
	if len(e.DataOffsets) == 2 {
		if e.DataOffsets[0] < 0 || e.DataOffsets[1] < e.DataOffsets[0] {
			return 0, fmt.Errorf("qwen4 fp8 manifest: tensor %s has invalid data_offsets %v", name, e.DataOffsets)
		}
		span := uint64(e.DataOffsets[1] - e.DataOffsets[0])
		if span != expected {
			return 0, fmt.Errorf("qwen4 fp8 manifest: tensor %s byte span %d != expected %d for dtype %s shape %v",
				name, span, expected, e.Dtype, e.Shape)
		}
		return span, nil
	}
	return expected, nil
}

func LoadQwen4FP8Manifest(dir string, configOverride []byte) (*Qwen4FP8Manifest, error) {
	rawCfg := configOverride
	if len(rawCfg) == 0 {
		cfgPath := filepath.Join(dir, "config.json")
		b, err := os.ReadFile(cfgPath)
		if err != nil {
			return nil, fmt.Errorf("qwen4 fp8 manifest: read %s: %w", cfgPath, err)
		}
		rawCfg = b
	}
	cfg, err := ParseQwen4FP8Config(rawCfg)
	if err != nil {
		return nil, err
	}

	idxPath := filepath.Join(dir, "model.safetensors.index.json")
	var (
		shards    []string
		weightMap map[string]string
	)
	if _, statErr := os.Stat(idxPath); statErr == nil {
		shards, weightMap, err = safetensorsIndexShards(idxPath)
		if err != nil {
			return nil, fmt.Errorf("qwen4 fp8 manifest: %w", err)
		}
	} else {
		single := filepath.Join(dir, "model.safetensors")
		if _, err := os.Stat(single); err != nil {
			return nil, fmt.Errorf("qwen4 fp8 manifest: %s has neither model.safetensors.index.json nor model.safetensors", dir)
		}
		shards = []string{"model.safetensors"}
	}

	m := &Qwen4FP8Manifest{
		Config:          cfg,
		Shards:          shards,
		WeightMap:       weightMap,
		Tensors:         make(map[string]Qwen4FP8TensorEntry),
		AlignmentErrors: make(map[string]string),
	}

	byShard := make(map[string]map[string]bool, len(shards))
	for _, shard := range shards {
		sf, err := openSafetensorsFile(filepath.Join(dir, shard))
		if err != nil {
			return nil, fmt.Errorf("qwen4 fp8 manifest: open shard %s: %w", shard, err)
		}
		hdr := sf.hdr
		_ = sf.Close()
		shardSet := make(map[string]bool, len(hdr))
		for name, rawMsg := range hdr {
			var e stEntry
			if err := json.Unmarshal(rawMsg, &e); err != nil {
				return nil, fmt.Errorf("qwen4 fp8 manifest: parse entry %s in %s: %w", name, shard, err)
			}
			byteSize, err := qwen4FP8TensorBytes(name, e)
			if err != nil {
				return nil, err
			}
			shardSet[name] = true
			if _, dup := m.Tensors[name]; dup {
				m.DuplicateTensors = append(m.DuplicateTensors, name)
				continue
			}
			shapeCopy := append([]int(nil), e.Shape...)
			offsetsCopy := append([]int(nil), e.DataOffsets...)
			m.Tensors[name] = Qwen4FP8TensorEntry{
				Name:        name,
				Shard:       shard,
				DType:       e.Dtype,
				Shape:       shapeCopy,
				ByteSize:    byteSize,
				DataOffsets: offsetsCopy,
			}
			m.TotalWeightBytes += byteSize
			if e.Dtype == Qwen4FP8DTypeE4M3 {
				m.FP8WeightBytes += byteSize
			} else {
				m.NonFP8WeightBytes += byteSize
			}
		}
		byShard[shard] = shardSet
	}

	sort.Strings(m.DuplicateTensors)
	if weightMap != nil {
		for name, shard := range weightMap {
			if !byShard[shard][name] {
				m.Missing = append(m.Missing, name)
			}
		}
		sort.Strings(m.Missing)
		for name := range m.Tensors {
			if _, ok := weightMap[name]; !ok {
				m.Orphans = append(m.Orphans, name)
			}
		}
		sort.Strings(m.Orphans)
	}

	names := make([]string, 0, len(m.Tensors))
	for name := range m.Tensors {
		names = append(names, name)
	}
	sort.Strings(names)

	for _, name := range names {
		entry := m.Tensors[name]
		if entry.DType != Qwen4FP8DTypeE4M3 {
			continue
		}
		if !strings.HasSuffix(name, ".weight") {
			m.ScaleGaps = append(m.ScaleGaps, Qwen4FP8ScaleGap{
				Weight:      name,
				WeightDType: entry.DType,
				Reason:      "FP8 E4M3 tensor does not end with .weight",
			})
			continue
		}
		scaleName := name + Qwen4FP8ScaleSuffix
		scaleEntry, ok := m.Tensors[scaleName]
		if !ok {
			m.ScaleGaps = append(m.ScaleGaps, Qwen4FP8ScaleGap{
				Weight:      name,
				ScaleName:   scaleName,
				WeightDType: entry.DType,
				Reason:      "missing paired scale_inv tensor",
			})
			continue
		}
		if !isQwen4FP8ScaleDType(scaleEntry.DType) {
			m.ScaleGaps = append(m.ScaleGaps, Qwen4FP8ScaleGap{
				Weight:      name,
				ScaleName:   scaleName,
				WeightDType: entry.DType,
				ScaleDType:  scaleEntry.DType,
				Reason:      "unsupported scale_inv dtype",
			})
			continue
		}
		pair, err := buildQwen4FP8Pair(entry, scaleEntry, cfg.Quantization.ScaleGranularity)
		if err != nil {
			m.AlignmentErrors[name] = err.Error()
			continue
		}
		m.FP8Pairs = append(m.FP8Pairs, pair)
	}

	return m, nil
}

func buildQwen4FP8Pair(w, s Qwen4FP8TensorEntry, gran Qwen4FP8ScaleGranularity) (Qwen4FP8TensorPair, error) {
	var numExperts, outDim, inDim int
	switch len(w.Shape) {
	case 2:
		outDim, inDim = w.Shape[0], w.Shape[1]
	case 3:
		numExperts, outDim, inDim = w.Shape[0], w.Shape[1], w.Shape[2]
		if numExperts <= 0 {
			return Qwen4FP8TensorPair{}, fmt.Errorf("qwen4 fp8 %s: invalid expert dim %d", w.Name, numExperts)
		}
	default:
		return Qwen4FP8TensorPair{}, fmt.Errorf("qwen4 fp8 %s: unsupported rank %d shape %v (want rank 2 or 3)", w.Name, len(w.Shape), w.Shape)
	}
	if outDim <= 0 || inDim <= 0 {
		return Qwen4FP8TensorPair{}, fmt.Errorf("qwen4 fp8 %s: non-positive dimensions N=%d K=%d", w.Name, outDim, inDim)
	}
	if err := validateQwen4FP8Alignment(w.Name, outDim, inDim, gran); err != nil {
		return Qwen4FP8TensorPair{}, err
	}
	if err := validateQwen4FP8ScaleShape(w.Name, s.Name, numExperts, outDim, inDim, s.Shape, gran); err != nil {
		return Qwen4FP8TensorPair{}, err
	}
	return Qwen4FP8TensorPair{
		WeightName:       w.Name,
		ScaleName:        s.Name,
		WeightShard:      w.Shard,
		ScaleShard:       s.Shard,
		WeightDType:      w.DType,
		ScaleDType:       s.DType,
		WeightShape:      append([]int(nil), w.Shape...),
		ScaleShape:       append([]int(nil), s.Shape...),
		WeightBytes:      w.ByteSize,
		ScaleBytes:       s.ByteSize,
		ScaleGranularity: gran,
		NumExperts:       numExperts,
		OutFeatures:      outDim,
		InFeatures:       inDim,
	}, nil
}

func validateQwen4FP8Alignment(name string, outDim, inDim int, gran Qwen4FP8ScaleGranularity) error {
	if outDim%Qwen4FP8MMAAlignN != 0 {
		return fmt.Errorf("qwen4 fp8 %s: N=%d not divisible by Tensor-Core alignment %d", name, outDim, Qwen4FP8MMAAlignN)
	}
	if inDim%Qwen4FP8MMAAlignK != 0 {
		return fmt.Errorf("qwen4 fp8 %s: K=%d not divisible by Tensor-Core MMA alignment %d", name, inDim, Qwen4FP8MMAAlignK)
	}
	if gran == Qwen4FP8ScaleBlock128x128 {
		if outDim%Qwen4FP8BlockScaleDim != 0 || inDim%Qwen4FP8BlockScaleDim != 0 {
			return fmt.Errorf("qwen4 fp8 %s: block_128x128 requires N=%d and K=%d to be multiples of %d", name, outDim, inDim, Qwen4FP8BlockScaleDim)
		}
	}
	return nil
}

func validateQwen4FP8ScaleShape(weightName, scaleName string, numExperts, outDim, inDim int, scaleShape []int, gran Qwen4FP8ScaleGranularity) error {
	switch gran {
	case Qwen4FP8ScaleBlock128x128:
		sN := (outDim + Qwen4FP8BlockScaleDim - 1) / Qwen4FP8BlockScaleDim
		sK := (inDim + Qwen4FP8BlockScaleDim - 1) / Qwen4FP8BlockScaleDim
		var want []int
		if numExperts > 0 {
			want = []int{numExperts, sN, sK}
		} else {
			want = []int{sN, sK}
		}
		if !sameShape(scaleShape, want) {
			return fmt.Errorf("qwen4 fp8 %s: scale %s shape %v, want %v for block_128x128", weightName, scaleName, scaleShape, want)
		}
		return nil
	case Qwen4FP8ScalePerTensor:
		if numExperts > 0 {
			if sameShape(scaleShape, []int{numExperts}) || sameShape(scaleShape, []int{numExperts, 1, 1}) || sameShape(scaleShape, []int{1}) || len(scaleShape) == 0 {
				return nil
			}
			return fmt.Errorf("qwen4 fp8 %s: per-tensor scale %s shape %v invalid for %d experts", weightName, scaleName, scaleShape, numExperts)
		}
		if len(scaleShape) == 0 || sameShape(scaleShape, []int{1}) || sameShape(scaleShape, []int{1, 1}) {
			return nil
		}
		return fmt.Errorf("qwen4 fp8 %s: per-tensor scale %s shape %v, want scalar/[1]/[1,1]", weightName, scaleName, scaleShape)
	default:
		return fmt.Errorf("qwen4 fp8 %s: unsupported scale granularity %q", weightName, gran)
	}
}

func (m *Qwen4FP8Manifest) Validate() error {
	if m == nil {
		return fmt.Errorf("qwen4 fp8 manifest: nil manifest")
	}
	if err := m.Config.Validate(); err != nil {
		return err
	}
	if len(m.DuplicateTensors) > 0 {
		return fmt.Errorf("qwen4 fp8 manifest: duplicate tensors across shards: %v", m.DuplicateTensors)
	}
	if len(m.Missing) > 0 {
		return fmt.Errorf("qwen4 fp8 manifest: missing %d indexed tensors (first: %s)", len(m.Missing), m.Missing[0])
	}
	if len(m.Orphans) > 0 {
		return fmt.Errorf("qwen4 fp8 manifest: found %d orphan header tensors (first: %s)", len(m.Orphans), m.Orphans[0])
	}
	if len(m.ScaleGaps) > 0 {
		g := m.ScaleGaps[0]
		return fmt.Errorf("qwen4 fp8 manifest: scale gap for %s (%s): %s", g.Weight, g.ScaleName, g.Reason)
	}
	if len(m.AlignmentErrors) > 0 {
		keys := make([]string, 0, len(m.AlignmentErrors))
		for k := range m.AlignmentErrors {
			keys = append(keys, k)
		}
		sort.Strings(keys)
		return fmt.Errorf("%s", m.AlignmentErrors[keys[0]])
	}
	if len(m.FP8Pairs) == 0 {
		return fmt.Errorf("qwen4 fp8 manifest: no valid F8_E4M3 weight+scale_inv pairs found")
	}
	return nil
}

type Qwen4FP8ResidencyRequest struct {
	VRAMBytes             uint64
	WeightBytes           uint64
	KVCacheBytes          uint64
	PrefillWorkspaceBytes uint64
	DriverReserveBytes    uint64
	AllowCPUOffload       bool
}

type Qwen4FP8ResidencyPlan struct {
	Fit                   bool
	GPUOnly               bool
	CPUOffloadBytes       uint64
	VRAMBytes             uint64
	WeightBytes           uint64
	KVCacheBytes          uint64
	PrefillWorkspaceBytes uint64
	DriverReserveBytes    uint64
	TotalRequiredBytes    uint64
	HeadroomBytes         int64
}

type Qwen4FP8InsufficientVRAMError struct {
	RequiredBytes  uint64
	AvailableBytes uint64
	DeficitBytes   uint64
	OffloadRefused bool
}

func (e *Qwen4FP8InsufficientVRAMError) Error() string {
	return fmt.Sprintf(
		"qwen4 fp8 residency: insufficient VRAM for 100%% GPU residency (required=%d bytes, available=%d bytes, deficit=%d bytes; cpu offload refused=%t)",
		e.RequiredBytes, e.AvailableBytes, e.DeficitBytes, e.OffloadRefused,
	)
}

func addUint64Checked(vals ...uint64) (uint64, bool) {
	var sum uint64
	for _, v := range vals {
		if v > math.MaxUint64-sum {
			return 0, false
		}
		sum += v
	}
	return sum, true
}

func PlanQwen4FP8Residency(req Qwen4FP8ResidencyRequest) (Qwen4FP8ResidencyPlan, error) {
	if req.AllowCPUOffload {
		return Qwen4FP8ResidencyPlan{
			Fit:     false,
			GPUOnly: true,
		}, fmt.Errorf("qwen4 fp8 residency: cpu offload is forbidden; Qwen4 FP8 prefill arm requires 100%% GPU residency with zero silent offload fallback")
	}
	if req.VRAMBytes == 0 {
		return Qwen4FP8ResidencyPlan{}, fmt.Errorf("qwen4 fp8 residency: VRAMBytes must be positive")
	}
	if req.WeightBytes == 0 {
		return Qwen4FP8ResidencyPlan{}, fmt.Errorf("qwen4 fp8 residency: WeightBytes must be positive")
	}
	total, ok := addUint64Checked(req.WeightBytes, req.KVCacheBytes, req.PrefillWorkspaceBytes, req.DriverReserveBytes)
	if !ok {
		return Qwen4FP8ResidencyPlan{}, fmt.Errorf("qwen4 fp8 residency: memory budget overflows uint64")
	}
	plan := Qwen4FP8ResidencyPlan{
		GPUOnly:               true,
		CPUOffloadBytes:       0,
		VRAMBytes:             req.VRAMBytes,
		WeightBytes:           req.WeightBytes,
		KVCacheBytes:          req.KVCacheBytes,
		PrefillWorkspaceBytes: req.PrefillWorkspaceBytes,
		DriverReserveBytes:    req.DriverReserveBytes,
		TotalRequiredBytes:    total,
	}
	if total > req.VRAMBytes {
		deficit := total - req.VRAMBytes
		plan.Fit = false
		if deficit <= math.MaxInt64 {
			plan.HeadroomBytes = -int64(deficit)
		} else {
			plan.HeadroomBytes = math.MinInt64
		}
		return plan, &Qwen4FP8InsufficientVRAMError{
			RequiredBytes:  total,
			AvailableBytes: req.VRAMBytes,
			DeficitBytes:   deficit,
			OffloadRefused: true,
		}
	}
	headroom := req.VRAMBytes - total
	plan.Fit = true
	if headroom <= math.MaxInt64 {
		plan.HeadroomBytes = int64(headroom)
	} else {
		plan.HeadroomBytes = math.MaxInt64
	}
	return plan, nil
}

func EstimateQwen4FP8KVCacheBytes(cfg Qwen4FP8Config, contextTokens int, kvElemBytes int) uint64 {
	if contextTokens <= 0 || kvElemBytes <= 0 || cfg.NumKeyValueHeads <= 0 || cfg.HeadDim <= 0 || cfg.NumHiddenLayers <= 0 {
		return 0
	}
	kvLayers := cfg.NumHiddenLayers
	if len(cfg.LayerTypes) == cfg.NumHiddenLayers {
		full := 0
		for _, lt := range cfg.LayerTypes {
			if lt == "full_attention" {
				full++
			}
		}
		if full > 0 {
			kvLayers = full
		}
	} else if cfg.FullAttentionInterval > 1 {
		kvLayers = cfg.NumHiddenLayers / cfg.FullAttentionInterval
		if kvLayers == 0 {
			kvLayers = 1
		}
	}
	return uint64(kvLayers) * 2 * uint64(contextTokens) * uint64(cfg.NumKeyValueHeads) * uint64(cfg.HeadDim) * uint64(kvElemBytes)
}

func EstimateQwen4FP8PrefillWorkspaceBytes(cfg Qwen4FP8Config, maxPrefillTokens int) uint64 {
	if maxPrefillTokens <= 0 || cfg.HiddenSize <= 0 {
		return 0
	}
	actFP8 := uint64(maxPrefillTokens) * uint64(cfg.HiddenSize)
	outF32 := uint64(maxPrefillTokens) * uint64(cfg.HiddenSize) * 4
	interDim := cfg.IntermediateSize
	if cfg.MoEIntermediateSize > interDim {
		interDim = cfg.MoEIntermediateSize
	}
	if cfg.SharedExpertIntermediateSize > interDim {
		interDim = cfg.SharedExpertIntermediateSize
	}
	if interDim == 0 {
		interDim = cfg.HiddenSize * 4
	}
	ffnBuf := uint64(maxPrefillTokens) * uint64(interDim) * 4 * 2
	const cublasWorkspace uint64 = 64 << 20
	return actFP8 + outF32 + ffnBuf + cublasWorkspace
}

func PlanQwen4FP8ResidencyFromManifest(m *Qwen4FP8Manifest, vramBytes uint64, contextTokens int, maxPrefillTokens int, kvElemBytes int) (Qwen4FP8ResidencyPlan, error) {
	if m == nil {
		return Qwen4FP8ResidencyPlan{}, fmt.Errorf("qwen4 fp8 residency: nil manifest")
	}
	if err := m.Validate(); err != nil {
		return Qwen4FP8ResidencyPlan{}, err
	}
	return PlanQwen4FP8Residency(Qwen4FP8ResidencyRequest{
		VRAMBytes:             vramBytes,
		WeightBytes:           m.TotalWeightBytes,
		KVCacheBytes:          EstimateQwen4FP8KVCacheBytes(m.Config, contextTokens, kvElemBytes),
		PrefillWorkspaceBytes: EstimateQwen4FP8PrefillWorkspaceBytes(m.Config, maxPrefillTokens),
		DriverReserveBytes:    Qwen4FP8DefaultDriverReserveBytes,
		AllowCPUOffload:       false,
	})
}

type Qwen4FP8PrefillGemmDesc struct {
	Name             string
	ScaleName        string
	WeightShard      string
	ScaleShard       string
	M                int
	N                int
	K                int
	NumExperts       int
	WeightDType      string
	ScaleDType       string
	ScaleGranularity Qwen4FP8ScaleGranularity
	BlockN           int
	BlockK           int
	ScaleStrideK     int
	MMAM             int
	MMAN             int
	MMAK             int
	TileM            int
	TileN            int
	TileK            int
	ArmMode          Qwen4FP8PrefillArmMode
}

func BuildQwen4FP8PrefillDescriptor(pair Qwen4FP8TensorPair, promptTokens int, smArch int) (Qwen4FP8PrefillGemmDesc, error) {
	if smArch < Qwen4FP8MinSMArch {
		return Qwen4FP8PrefillGemmDesc{}, fmt.Errorf("qwen4 fp8 prefill arm: sm_%d unsupported (require sm_%d+ for FP8 E4M3 Tensor-Core MMA; zero silent fallback)", smArch, Qwen4FP8MinSMArch)
	}
	if promptTokens <= 0 {
		return Qwen4FP8PrefillGemmDesc{}, fmt.Errorf("qwen4 fp8 prefill arm: promptTokens=%d must be positive", promptTokens)
	}
	if pair.WeightDType != Qwen4FP8DTypeE4M3 {
		return Qwen4FP8PrefillGemmDesc{}, fmt.Errorf("qwen4 fp8 prefill arm: %s weight dtype %q, want %s", pair.WeightName, pair.WeightDType, Qwen4FP8DTypeE4M3)
	}
	if !strings.HasSuffix(pair.ScaleName, Qwen4FP8ScaleSuffix) {
		return Qwen4FP8PrefillGemmDesc{}, fmt.Errorf("qwen4 fp8 prefill arm: %s invalid scale tensor name %q", pair.WeightName, pair.ScaleName)
	}
	if !isQwen4FP8ScaleDType(pair.ScaleDType) {
		return Qwen4FP8PrefillGemmDesc{}, fmt.Errorf("qwen4 fp8 prefill arm: %s unsupported scale dtype %q", pair.WeightName, pair.ScaleDType)
	}
	if pair.OutFeatures <= 0 || pair.InFeatures <= 0 {
		return Qwen4FP8PrefillGemmDesc{}, fmt.Errorf("qwen4 fp8 prefill arm: %s invalid matrix dims N=%d K=%d", pair.WeightName, pair.OutFeatures, pair.InFeatures)
	}
	if err := validateQwen4FP8Alignment(pair.WeightName, pair.OutFeatures, pair.InFeatures, pair.ScaleGranularity); err != nil {
		return Qwen4FP8PrefillGemmDesc{}, err
	}
	if err := validateQwen4FP8ScaleShape(pair.WeightName, pair.ScaleName, pair.NumExperts, pair.OutFeatures, pair.InFeatures, pair.ScaleShape, pair.ScaleGranularity); err != nil {
		return Qwen4FP8PrefillGemmDesc{}, err
	}
	blockN := 0
	blockK := 0
	scaleStrideK := 1
	if pair.ScaleGranularity == Qwen4FP8ScaleBlock128x128 {
		blockN = Qwen4FP8BlockScaleDim
		blockK = Qwen4FP8BlockScaleDim
		scaleStrideK = (pair.InFeatures + Qwen4FP8BlockScaleDim - 1) / Qwen4FP8BlockScaleDim
	}
	return Qwen4FP8PrefillGemmDesc{
		Name:             pair.WeightName,
		ScaleName:        pair.ScaleName,
		WeightShard:      pair.WeightShard,
		ScaleShard:       pair.ScaleShard,
		M:                promptTokens,
		N:                pair.OutFeatures,
		K:                pair.InFeatures,
		NumExperts:       pair.NumExperts,
		WeightDType:      pair.WeightDType,
		ScaleDType:       pair.ScaleDType,
		ScaleGranularity: pair.ScaleGranularity,
		BlockN:           blockN,
		BlockK:           blockK,
		ScaleStrideK:     scaleStrideK,
		MMAM:             Qwen4FP8MMAShapeM,
		MMAN:             Qwen4FP8MMAShapeN,
		MMAK:             Qwen4FP8MMAShapeK,
		TileM:            Qwen4FP8TileM,
		TileN:            Qwen4FP8TileN,
		TileK:            Qwen4FP8TileK,
		ArmMode:          Qwen4FP8ArmTensorCoreSM89,
	}, nil
}

func BuildQwen4FP8PrefillArm(m *Qwen4FP8Manifest, promptTokens int, smArch int, residency Qwen4FP8ResidencyPlan) ([]Qwen4FP8PrefillGemmDesc, error) {
	if !residency.Fit || !residency.GPUOnly || residency.CPUOffloadBytes != 0 {
		return nil, fmt.Errorf("qwen4 fp8 prefill arm: residency plan refused (fit=%t gpu_only=%t cpu_offload=%d)",
			residency.Fit, residency.GPUOnly, residency.CPUOffloadBytes)
	}
	if err := m.Validate(); err != nil {
		return nil, err
	}
	descs := make([]Qwen4FP8PrefillGemmDesc, 0, len(m.FP8Pairs))
	for _, pair := range m.FP8Pairs {
		d, err := BuildQwen4FP8PrefillDescriptor(pair, promptTokens, smArch)
		if err != nil {
			return nil, err
		}
		descs = append(descs, d)
	}
	return descs, nil
}
