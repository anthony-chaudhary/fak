package ggufload

import (
	"context"
	"errors"
	"fmt"
	"math"
	"sort"
	"strconv"
	"strings"

	"github.com/anthony-chaudhary/fak/internal/model"
)

const (
	Qwen4MTPDefaultArtifact          = "mtp-Qwen4-35B-A3B-Q8_0.gguf"
	Qwen4MTPRequiredLayerCount       = 1
	Qwen4MTPRequiredLayerType        = "full_attention"
	Qwen4MTPNominalFootprintBytes    = int64(2_010_000_000)
	Qwen4MTPDefaultMinFootprintBytes = int64(1_500_000_000)
	Qwen4MTPDefaultMaxFootprintBytes = int64(2_500_000_000)
)

type Qwen4MTPErrorKind string

const (
	Qwen4MTPErrLineageMismatch  Qwen4MTPErrorKind = "lineage_mismatch"
	Qwen4MTPErrLayerCount       Qwen4MTPErrorKind = "layer_count"
	Qwen4MTPErrLayerType        Qwen4MTPErrorKind = "layer_type"
	Qwen4MTPErrMissingTensor    Qwen4MTPErrorKind = "missing_tensor"
	Qwen4MTPErrUnsupportedQuant Qwen4MTPErrorKind = "unsupported_quant"
	Qwen4MTPErrTensorShape      Qwen4MTPErrorKind = "tensor_shape"
	Qwen4MTPErrBaseIncompatible Qwen4MTPErrorKind = "base_incompatible"
	Qwen4MTPErrFootprintBudget  Qwen4MTPErrorKind = "footprint_budget"
	Qwen4MTPErrInvalidInput     Qwen4MTPErrorKind = "invalid_input"
)

var (
	ErrQwen4MTPLineageMismatch  = errors.New("gguf: qwen4 mtp lineage mismatch")
	ErrQwen4MTPLayerCount       = errors.New("gguf: qwen4 mtp invalid layer count")
	ErrQwen4MTPLayerType        = errors.New("gguf: qwen4 mtp invalid layer type")
	ErrQwen4MTPMissingTensor    = errors.New("gguf: qwen4 mtp missing required tensor")
	ErrQwen4MTPUnsupportedQuant = errors.New("gguf: qwen4 mtp unsupported quant type")
	ErrQwen4MTPTensorShape      = errors.New("gguf: qwen4 mtp invalid tensor shape")
	ErrQwen4MTPBaseIncompatible = errors.New("gguf: qwen4 mtp incompatible base config")
	ErrQwen4MTPFootprintBudget  = errors.New("gguf: qwen4 mtp footprint out of budget")
	ErrQwen4MTPInvalidInput     = errors.New("gguf: qwen4 mtp invalid input")
)

type Qwen4MTPError struct {
	Kind     Qwen4MTPErrorKind
	Field    string
	Tensor   string
	Want     string
	Got      string
	Detail   string
	Sentinel error
}

func (e *Qwen4MTPError) Error() string {
	if e == nil {
		return "<nil>"
	}
	where := e.Field
	if e.Tensor != "" {
		where = "tensor " + e.Tensor
	}
	if where == "" {
		where = "sidecar"
	}
	if e.Detail != "" {
		return fmt.Sprintf("gguf: qwen4 mtp %s (%s): %s", e.Kind, where, e.Detail)
	}
	return fmt.Sprintf("gguf: qwen4 mtp %s (%s): got %s, want %s", e.Kind, where, e.Got, e.Want)
}

func (e *Qwen4MTPError) Unwrap() error {
	if e == nil {
		return nil
	}
	return e.Sentinel
}

func qwen4MTPErr(kind Qwen4MTPErrorKind, sentinel error, field, tensor, want, got string) *Qwen4MTPError {
	return &Qwen4MTPError{
		Kind:     kind,
		Field:    field,
		Tensor:   tensor,
		Want:     want,
		Got:      got,
		Sentinel: sentinel,
	}
}

type Qwen4MTPFootprintBudget struct {
	NominalBytes int64
	MinBytes     int64
	MaxBytes     int64
}

func DefaultQwen4MTPFootprintBudget() Qwen4MTPFootprintBudget {
	return Qwen4MTPFootprintBudget{
		NominalBytes: Qwen4MTPNominalFootprintBytes,
		MinBytes:     Qwen4MTPDefaultMinFootprintBytes,
		MaxBytes:     Qwen4MTPDefaultMaxFootprintBytes,
	}
}

type Qwen4MTPLoadOptions struct {
	EnforceFootprintBudget bool
	FootprintBudget        Qwen4MTPFootprintBudget
	RequireQ8_0            bool
	AllowedProjectionTypes map[TensorType]bool
	AllowedNormTypes       map[TensorType]bool
}

type Qwen4MTPLoadOption func(*Qwen4MTPLoadOptions)

func DefaultQwen4MTPLoadOptions() Qwen4MTPLoadOptions {
	return Qwen4MTPLoadOptions{
		EnforceFootprintBudget: true,
		FootprintBudget:        DefaultQwen4MTPFootprintBudget(),
		AllowedProjectionTypes: map[TensorType]bool{
			TensorQ8_0: true,
			TensorQ6_K: true,
			TensorQ5_K: true,
			TensorQ4_K: true,
			TensorF16:  true,
			TensorBF16: true,
			TensorF32:  true,
		},
		AllowedNormTypes: map[TensorType]bool{
			TensorF32:  true,
			TensorF16:  true,
			TensorBF16: true,
		},
	}
}

func WithQwen4MTPFootprintBudget(budget Qwen4MTPFootprintBudget) Qwen4MTPLoadOption {
	return func(o *Qwen4MTPLoadOptions) {
		o.EnforceFootprintBudget = true
		o.FootprintBudget = budget
	}
}

func WithQwen4MTPSkipFootprintBudget() Qwen4MTPLoadOption {
	return func(o *Qwen4MTPLoadOptions) {
		o.EnforceFootprintBudget = false
	}
}

func WithQwen4MTPRequireQ8_0(require bool) Qwen4MTPLoadOption {
	return func(o *Qwen4MTPLoadOptions) {
		o.RequireQ8_0 = require
	}
}

func WithQwen4MTPAllowedProjectionTypes(types ...TensorType) Qwen4MTPLoadOption {
	return func(o *Qwen4MTPLoadOptions) {
		m := make(map[TensorType]bool, len(types))
		for _, t := range types {
			m[t] = true
		}
		o.AllowedProjectionTypes = m
	}
}

type Qwen4MTPTensorInventory struct {
	Roles            map[string]TensorInfo
	TensorBytes      map[string]int64
	TotalBytes       int64
	TensorCount      int
	QuantHistogram   map[TensorType]int
	HasFusedQKV      bool
	HasMoEFFN        bool
	HasDedicatedHead bool
	HasGatedQ        bool
}

type Qwen4MTPSidecar struct {
	Architecture           string
	LayerCount             int
	LayerType              string
	VocabSize              int
	HiddenSize             int
	NumHeads               int
	NumKVHeads             int
	HeadDim                int
	IntermediateSize       int
	NumExperts             int
	NumExpertsPerTok       int
	MoEIntermediateSize    int
	SharedIntermediateSize int
	RopeDim                int
	RopeTheta              float64
	RopeSections           []int
	RMSNormEps             float64
	Inventory              Qwen4MTPTensorInventory
}

func isQwen4MTPArch(arch string) bool {
	switch strings.ToLower(strings.TrimSpace(arch)) {
	case "qwen4exp", "qwen4", "qwen4moe", "qwen4_mtp", "qwen4exp_mtp":
		return true
	default:
		return false
	}
}

func isQwen4BaseModelType(modelType string) bool {
	switch strings.ToLower(strings.TrimSpace(modelType)) {
	case "qwen4exp", "qwen4_exp", "qwen4_exp_text", "qwen4", "qwen4moe":
		return true
	default:
		return false
	}
}

func qwen4MTPBlockIndex(name string) (int, bool) {
	if !strings.HasPrefix(name, "blk.") {
		return 0, false
	}
	rest := name[len("blk."):]
	dot := strings.IndexByte(rest, '.')
	if dot <= 0 {
		return 0, false
	}
	n, err := strconv.Atoi(rest[:dot])
	if err != nil {
		return 0, false
	}
	return n, true
}

func qwen4MTPIsLinearAttentionTensor(name string) bool {
	if strings.HasPrefix(name, "blk.0.ssm_") {
		return true
	}
	return name == "blk.0.attn_gate.weight"
}

func LoadQwen4MTPSidecar(f *File, base *model.Config, opts ...Qwen4MTPLoadOption) (*Qwen4MTPSidecar, error) {
	if f == nil {
		return nil, qwen4MTPErr(Qwen4MTPErrInvalidInput, ErrQwen4MTPInvalidInput, "file", "", "non-nil GGUF file", "nil")
	}
	cfg := DefaultQwen4MTPLoadOptions()
	for _, opt := range opts {
		if opt != nil {
			opt(&cfg)
		}
	}

	arch, ok := f.String("general.architecture")
	if !ok || strings.TrimSpace(arch) == "" {
		return nil, qwen4MTPErr(Qwen4MTPErrLineageMismatch, ErrQwen4MTPLineageMismatch, "general.architecture", "", "qwen4exp/qwen4/qwen4moe/qwen4_mtp", "<missing>")
	}
	if !isQwen4MTPArch(arch) {
		return nil, qwen4MTPErr(Qwen4MTPErrLineageMismatch, ErrQwen4MTPLineageMismatch, "general.architecture", "", "qwen4exp/qwen4/qwen4moe/qwen4_mtp", arch)
	}
	p := arch + "."

	blockCount, ok := f.Uint64(p + "block_count")
	if !ok || blockCount != Qwen4MTPRequiredLayerCount {
		got := "<missing>"
		if ok {
			got = strconv.FormatUint(blockCount, 10)
		}
		return nil, qwen4MTPErr(Qwen4MTPErrLayerCount, ErrQwen4MTPLayerCount, p+"block_count", "", "1", got)
	}

	if rec, ok := f.BoolArray(p + "attention.recurrent_layers"); ok {
		if len(rec) != Qwen4MTPRequiredLayerCount || rec[0] {
			return nil, qwen4MTPErr(Qwen4MTPErrLayerType, ErrQwen4MTPLayerType, p+"attention.recurrent_layers", "", "[false] (1 full_attention layer)", fmt.Sprint(rec))
		}
	}
	if interval, ok := f.Uint64(p + "full_attention_interval"); ok {
		if interval != 1 {
			return nil, qwen4MTPErr(Qwen4MTPErrLayerType, ErrQwen4MTPLayerType, p+"full_attention_interval", "", "1", strconv.FormatUint(interval, 10))
		}
	}
	for _, key := range []string{p + "mtp.layer_types", p + "layer_types"} {
		if lts, ok := f.StringArray(key); ok {
			if len(lts) != Qwen4MTPRequiredLayerCount || lts[0] != Qwen4MTPRequiredLayerType {
				return nil, qwen4MTPErr(Qwen4MTPErrLayerType, ErrQwen4MTPLayerType, key, "", "[full_attention]", fmt.Sprint(lts))
			}
		}
	}

	reqPosInt := func(key string) (int, error) {
		v, ok := f.Uint64(p + key)
		if !ok || v == 0 || v > math.MaxInt32 {
			got := "<missing>"
			if ok {
				got = strconv.FormatUint(v, 10)
			}
			return 0, qwen4MTPErr(Qwen4MTPErrInvalidInput, ErrQwen4MTPInvalidInput, p+key, "", "positive int32", got)
		}
		return int(v), nil
	}

	hidden, err := reqPosInt("embedding_length")
	if err != nil {
		return nil, err
	}
	nHeads, err := reqPosInt("attention.head_count")
	if err != nil {
		return nil, err
	}
	nKVHeads, err := reqPosInt("attention.head_count_kv")
	if err != nil {
		return nil, err
	}
	headDim := 0
	if v, ok := f.Uint64(p + "attention.key_length"); ok && v > 0 && v <= math.MaxInt32 {
		headDim = int(v)
	} else if hidden%nHeads == 0 {
		headDim = hidden / nHeads
	} else {
		return nil, qwen4MTPErr(Qwen4MTPErrInvalidInput, ErrQwen4MTPInvalidInput, p+"attention.key_length", "", "positive head_dim", "<missing>")
	}

	vocabSize := 0
	if v, ok := f.Uint64(p + "vocab_size"); ok && v > 0 && v <= math.MaxInt32 {
		vocabSize = int(v)
	} else if toks, ok := f.StringArray("tokenizer.ggml.tokens"); ok && len(toks) > 0 {
		vocabSize = len(toks)
	}

	interSize := 0
	if v, ok := f.Uint64(p + "feed_forward_length"); ok && v > 0 && v <= math.MaxInt32 {
		interSize = int(v)
	}
	nExperts := 0
	if v, ok := f.Uint64(p + "expert_count"); ok && v > 0 && v <= math.MaxInt32 {
		nExperts = int(v)
	}
	nExpertsUsed := 0
	if v, ok := f.Uint64(p + "expert_used_count"); ok && v > 0 && v <= math.MaxInt32 {
		nExpertsUsed = int(v)
	}
	moeInter := 0
	if v, ok := f.Uint64(p + "expert_feed_forward_length"); ok && v > 0 && v <= math.MaxInt32 {
		moeInter = int(v)
	}
	sharedInter := 0
	if v, ok := f.Uint64(p + "expert_shared_feed_forward_length"); ok && v > 0 && v <= math.MaxInt32 {
		sharedInter = int(v)
	}
	ropeDim := 0
	if v, ok := f.Uint64(p + "rope.dimension_count"); ok && v > 0 && v <= math.MaxInt32 {
		ropeDim = int(v)
	}
	ropeTheta := 0.0
	if v, ok := f.Float64(p + "rope.freq_base"); ok && v > 0 {
		ropeTheta = v
	}
	var ropeSections []int
	if rs, ok := f.IntArray(p + "rope.dimension_sections"); ok {
		if len(rs) < 3 {
			return nil, qwen4MTPErr(Qwen4MTPErrInvalidInput, ErrQwen4MTPInvalidInput, p+"rope.dimension_sections", "", "at least 3 entries", fmt.Sprint(rs))
		}
		ropeSections = append([]int(nil), rs...)
	}
	rmsEps := 0.0
	if v, ok := f.Float64(p + "attention.layer_norm_rms_epsilon"); ok && v > 0 {
		rmsEps = v
	}

	sidecar := &Qwen4MTPSidecar{
		Architecture:           arch,
		LayerCount:             Qwen4MTPRequiredLayerCount,
		LayerType:              Qwen4MTPRequiredLayerType,
		VocabSize:              vocabSize,
		HiddenSize:             hidden,
		NumHeads:               nHeads,
		NumKVHeads:             nKVHeads,
		HeadDim:                headDim,
		IntermediateSize:       interSize,
		NumExperts:             nExperts,
		NumExpertsPerTok:       nExpertsUsed,
		MoEIntermediateSize:    moeInter,
		SharedIntermediateSize: sharedInter,
		RopeDim:                ropeDim,
		RopeTheta:              ropeTheta,
		RopeSections:           ropeSections,
		RMSNormEps:             rmsEps,
	}

	inv, err := validateQwen4MTPTensors(f, sidecar, cfg)
	if err != nil {
		return nil, err
	}
	sidecar.Inventory = inv

	if cfg.EnforceFootprintBudget {
		if err := sidecar.ValidateFootprint(cfg.FootprintBudget); err != nil {
			return nil, err
		}
	}
	if base != nil {
		if err := sidecar.ValidateCompatibility(*base); err != nil {
			return nil, err
		}
	}
	return sidecar, nil
}

func validateQwen4MTPTensors(f *File, s *Qwen4MTPSidecar, opts Qwen4MTPLoadOptions) (Qwen4MTPTensorInventory, error) {
	inv := Qwen4MTPTensorInventory{
		Roles:          make(map[string]TensorInfo, 24),
		TensorBytes:    make(map[string]int64, len(f.Tensors)),
		TensorCount:    len(f.Tensors),
		QuantHistogram: make(map[TensorType]int),
	}
	if len(f.Tensors) == 0 {
		return inv, qwen4MTPErr(Qwen4MTPErrMissingTensor, ErrQwen4MTPMissingTensor, "tensors", "", "1-layer MTP tensor inventory", "0 tensors")
	}

	byName := make(map[string]TensorInfo, len(f.Tensors))
	for _, t := range f.Tensors {
		if blk, ok := qwen4MTPBlockIndex(t.Name); ok && blk != 0 {
			return inv, qwen4MTPErr(Qwen4MTPErrLayerCount, ErrQwen4MTPLayerCount, "tensors", t.Name, "blk.0.* only (1 layer)", fmt.Sprintf("blk.%d.*", blk))
		}
		if qwen4MTPIsLinearAttentionTensor(t.Name) {
			return inv, qwen4MTPErr(Qwen4MTPErrLayerType, ErrQwen4MTPLayerType, "tensors", t.Name, "full_attention tensors only", t.Name)
		}
		nBytes := t.OnDiskBytes()
		if nBytes <= 0 {
			return inv, qwen4MTPErr(Qwen4MTPErrUnsupportedQuant, ErrQwen4MTPUnsupportedQuant, "tensor_bytes", t.Name, "positive on-disk byte size for supported tensor type", fmt.Sprintf("%s (%d bytes)", t.Type.String(), nBytes))
		}
		if inv.TotalBytes > math.MaxInt64-nBytes {
			return inv, qwen4MTPErr(Qwen4MTPErrFootprintBudget, ErrQwen4MTPFootprintBudget, "total_bytes", t.Name, "non-overflowing int64 byte count", "overflow")
		}
		inv.TotalBytes += nBytes
		inv.TensorBytes[t.Name] = nBytes
		inv.QuantHistogram[t.Type]++
		byName[t.Name] = t
	}

	checkQuant := func(t TensorInfo, allowed map[TensorType]bool, requireQ8 bool) error {
		if requireQ8 && t.Type != TensorQ8_0 {
			return qwen4MTPErr(Qwen4MTPErrUnsupportedQuant, ErrQwen4MTPUnsupportedQuant, "quant", t.Name, TensorQ8_0.String(), t.Type.String())
		}
		if !allowed[t.Type] {
			return qwen4MTPErr(Qwen4MTPErrUnsupportedQuant, ErrQwen4MTPUnsupportedQuant, "quant", t.Name, formatAllowedTensorTypes(allowed), t.Type.String())
		}
		return nil
	}

	checkDims := func(t TensorInfo, want ...uint64) error {
		if len(t.Dims) != len(want) {
			return qwen4MTPErr(Qwen4MTPErrTensorShape, ErrQwen4MTPTensorShape, "dims", t.Name, fmt.Sprint(want), fmt.Sprint(t.Dims))
		}
		for i := range want {
			if t.Dims[i] != want[i] {
				return qwen4MTPErr(Qwen4MTPErrTensorShape, ErrQwen4MTPTensorShape, "dims", t.Name, fmt.Sprint(want), fmt.Sprint(t.Dims))
			}
		}
		return nil
	}

	findFirst := func(role string, candidates ...string) (TensorInfo, error) {
		for _, name := range candidates {
			if t, ok := byName[name]; ok {
				inv.Roles[role] = t
				return t, nil
			}
		}
		return TensorInfo{}, qwen4MTPErr(Qwen4MTPErrMissingTensor, ErrQwen4MTPMissingTensor, role, candidates[0], strings.Join(candidates, " or "), "<missing>")
	}

	h := uint64(s.HiddenSize)
	nHead := uint64(s.NumHeads)
	nKV := uint64(s.NumKVHeads)
	headK := uint64(s.HeadDim)
	qDim := nHead * headK
	kvDim := nKV * headK

	ehProj, err := findFirst("eh_proj", "blk.0.nextn.eh_proj.weight", "nextn.eh_proj.weight")
	if err != nil {
		return inv, err
	}
	if err := checkQuant(ehProj, opts.AllowedProjectionTypes, opts.RequireQ8_0); err != nil {
		return inv, err
	}
	if err := checkDims(ehProj, 2*h, h); err != nil {
		return inv, err
	}

	enorm, err := findFirst("enorm", "blk.0.nextn.enorm.weight", "nextn.enorm.weight")
	if err != nil {
		return inv, err
	}
	if err := checkQuant(enorm, opts.AllowedNormTypes, false); err != nil {
		return inv, err
	}
	if err := checkDims(enorm, h); err != nil {
		return inv, err
	}

	hnorm, err := findFirst("hnorm", "blk.0.nextn.hnorm.weight", "nextn.hnorm.weight")
	if err != nil {
		return inv, err
	}
	if err := checkQuant(hnorm, opts.AllowedNormTypes, false); err != nil {
		return inv, err
	}
	if err := checkDims(hnorm, h); err != nil {
		return inv, err
	}

	sharedHeadNorm, err := findFirst("shared_head_norm", "blk.0.nextn.shared_head_norm.weight", "nextn.shared_head_norm.weight", "output_norm.weight")
	if err != nil {
		return inv, err
	}
	if err := checkQuant(sharedHeadNorm, opts.AllowedNormTypes, false); err != nil {
		return inv, err
	}
	if err := checkDims(sharedHeadNorm, h); err != nil {
		return inv, err
	}

	for _, name := range []string{"blk.0.nextn.shared_head.weight", "nextn.shared_head.weight", "output.weight"} {
		if t, ok := byName[name]; ok {
			if err := checkQuant(t, opts.AllowedProjectionTypes, opts.RequireQ8_0); err != nil {
				return inv, err
			}
			if len(t.Dims) != 2 || t.Dims[0] != h || t.Dims[1] == 0 {
				return inv, qwen4MTPErr(Qwen4MTPErrTensorShape, ErrQwen4MTPTensorShape, "dims", t.Name, fmt.Sprintf("[%d, vocab]", h), fmt.Sprint(t.Dims))
			}
			if s.VocabSize > 0 && t.Dims[1] != uint64(s.VocabSize) {
				return inv, qwen4MTPErr(Qwen4MTPErrTensorShape, ErrQwen4MTPTensorShape, "dims", t.Name, fmt.Sprintf("[%d, %d]", h, s.VocabSize), fmt.Sprint(t.Dims))
			}
			if s.VocabSize == 0 && t.Dims[1] <= math.MaxInt32 {
				s.VocabSize = int(t.Dims[1])
			}
			inv.Roles["shared_head"] = t
			inv.HasDedicatedHead = true
			break
		}
	}

	if qkv, ok := byName["blk.0.attn_qkv.weight"]; ok {
		inv.HasFusedQKV = true
		inv.Roles["attn_qkv"] = qkv
		if err := checkQuant(qkv, opts.AllowedProjectionTypes, opts.RequireQ8_0); err != nil {
			return inv, err
		}
		gatedCols := 2*qDim + 2*kvDim
		ungatedCols := qDim + 2*kvDim
		if len(qkv.Dims) == 2 && qkv.Dims[0] == h && qkv.Dims[1] == gatedCols {
			inv.HasGatedQ = true
		} else if len(qkv.Dims) != 2 || qkv.Dims[0] != h || qkv.Dims[1] != ungatedCols {
			return inv, qwen4MTPErr(Qwen4MTPErrTensorShape, ErrQwen4MTPTensorShape, "dims", qkv.Name, fmt.Sprintf("[%d, %d] or [%d, %d]", h, ungatedCols, h, gatedCols), fmt.Sprint(qkv.Dims))
		}
	} else {
		qT, err := findFirst("attn_q", "blk.0.attn_q.weight")
		if err != nil {
			return inv, err
		}
		if err := checkQuant(qT, opts.AllowedProjectionTypes, opts.RequireQ8_0); err != nil {
			return inv, err
		}
		if len(qT.Dims) == 2 && qT.Dims[0] == h && qT.Dims[1] == 2*qDim {
			inv.HasGatedQ = true
		} else if len(qT.Dims) != 2 || qT.Dims[0] != h || qT.Dims[1] != qDim {
			return inv, qwen4MTPErr(Qwen4MTPErrTensorShape, ErrQwen4MTPTensorShape, "dims", qT.Name, fmt.Sprintf("[%d, %d] or [%d, %d]", h, qDim, h, 2*qDim), fmt.Sprint(qT.Dims))
		}

		kT, err := findFirst("attn_k", "blk.0.attn_k.weight")
		if err != nil {
			return inv, err
		}
		if err := checkQuant(kT, opts.AllowedProjectionTypes, opts.RequireQ8_0); err != nil {
			return inv, err
		}
		if err := checkDims(kT, h, kvDim); err != nil {
			return inv, err
		}

		vT, err := findFirst("attn_v", "blk.0.attn_v.weight")
		if err != nil {
			return inv, err
		}
		if err := checkQuant(vT, opts.AllowedProjectionTypes, opts.RequireQ8_0); err != nil {
			return inv, err
		}
		if err := checkDims(vT, h, kvDim); err != nil {
			return inv, err
		}
	}

	attnOut, err := findFirst("attn_output", "blk.0.attn_output.weight")
	if err != nil {
		return inv, err
	}
	if err := checkQuant(attnOut, opts.AllowedProjectionTypes, opts.RequireQ8_0); err != nil {
		return inv, err
	}
	if err := checkDims(attnOut, qDim, h); err != nil {
		return inv, err
	}

	qNorm, err := findFirst("attn_q_norm", "blk.0.attn_q_norm.weight")
	if err != nil {
		return inv, err
	}
	if err := checkQuant(qNorm, opts.AllowedNormTypes, false); err != nil {
		return inv, err
	}
	if err := checkDims(qNorm, headK); err != nil {
		return inv, err
	}

	kNorm, err := findFirst("attn_k_norm", "blk.0.attn_k_norm.weight")
	if err != nil {
		return inv, err
	}
	if err := checkQuant(kNorm, opts.AllowedNormTypes, false); err != nil {
		return inv, err
	}
	if err := checkDims(kNorm, headK); err != nil {
		return inv, err
	}

	attnNorm, err := findFirst("attn_norm", "blk.0.attn_norm.weight", "blk.0.hc_attn_norm.weight")
	if err != nil {
		return inv, err
	}
	if err := checkQuant(attnNorm, opts.AllowedNormTypes, false); err != nil {
		return inv, err
	}
	if attnNorm.Name == "blk.0.attn_norm.weight" {
		if err := checkDims(attnNorm, h); err != nil {
			return inv, err
		}
	} else if len(attnNorm.Dims) != 1 || attnNorm.Dims[0] == 0 || attnNorm.Dims[0]%h != 0 {
		return inv, qwen4MTPErr(Qwen4MTPErrTensorShape, ErrQwen4MTPTensorShape, "dims", attnNorm.Name, fmt.Sprintf("[k*%d]", h), fmt.Sprint(attnNorm.Dims))
	}

	postAttnNorm, err := findFirst("post_attention_norm", "blk.0.post_attention_norm.weight", "blk.0.ffn_norm.weight", "blk.0.hc_ffn_norm.weight")
	if err != nil {
		return inv, err
	}
	if err := checkQuant(postAttnNorm, opts.AllowedNormTypes, false); err != nil {
		return inv, err
	}
	if postAttnNorm.Name != "blk.0.hc_ffn_norm.weight" {
		if err := checkDims(postAttnNorm, h); err != nil {
			return inv, err
		}
	} else if len(postAttnNorm.Dims) != 1 || postAttnNorm.Dims[0] == 0 || postAttnNorm.Dims[0]%h != 0 {
		return inv, qwen4MTPErr(Qwen4MTPErrTensorShape, ErrQwen4MTPTensorShape, "dims", postAttnNorm.Name, fmt.Sprintf("[k*%d]", h), fmt.Sprint(postAttnNorm.Dims))
	}

	_, hasMoEGate := byName["blk.0.ffn_gate_inp.weight"]
	if hasMoEGate || s.NumExperts > 0 {
		inv.HasMoEFFN = true
		gateInp, err := findFirst("ffn_gate_inp", "blk.0.ffn_gate_inp.weight")
		if err != nil {
			return inv, err
		}
		if !opts.AllowedProjectionTypes[gateInp.Type] && !opts.AllowedNormTypes[gateInp.Type] {
			return inv, qwen4MTPErr(Qwen4MTPErrUnsupportedQuant, ErrQwen4MTPUnsupportedQuant, "quant", gateInp.Name, "supported projection or norm quant", gateInp.Type.String())
		}
		if len(gateInp.Dims) != 2 || gateInp.Dims[0] != h || gateInp.Dims[1] == 0 {
			return inv, qwen4MTPErr(Qwen4MTPErrTensorShape, ErrQwen4MTPTensorShape, "dims", gateInp.Name, fmt.Sprintf("[%d, num_experts]", h), fmt.Sprint(gateInp.Dims))
		}
		nExp := gateInp.Dims[1]
		if s.NumExperts > 0 && uint64(s.NumExperts) != nExp {
			return inv, qwen4MTPErr(Qwen4MTPErrTensorShape, ErrQwen4MTPTensorShape, "dims", gateInp.Name, fmt.Sprintf("[%d, %d]", h, s.NumExperts), fmt.Sprint(gateInp.Dims))
		}
		if s.NumExperts == 0 && nExp <= math.MaxInt32 {
			s.NumExperts = int(nExp)
		}

		downExps, err := findFirst("ffn_down_exps", "blk.0.ffn_down_exps.weight")
		if err != nil {
			return inv, err
		}
		if err := checkQuant(downExps, opts.AllowedProjectionTypes, opts.RequireQ8_0); err != nil {
			return inv, err
		}
		if len(downExps.Dims) != 3 || downExps.Dims[1] != h || downExps.Dims[2] != nExp || downExps.Dims[0] == 0 {
			return inv, qwen4MTPErr(Qwen4MTPErrTensorShape, ErrQwen4MTPTensorShape, "dims", downExps.Name, fmt.Sprintf("[moe_intermediate, %d, %d]", h, nExp), fmt.Sprint(downExps.Dims))
		}
		ffExp := downExps.Dims[0]
		if s.MoEIntermediateSize > 0 && uint64(s.MoEIntermediateSize) != ffExp {
			return inv, qwen4MTPErr(Qwen4MTPErrTensorShape, ErrQwen4MTPTensorShape, "dims", downExps.Name, fmt.Sprintf("[%d, %d, %d]", s.MoEIntermediateSize, h, nExp), fmt.Sprint(downExps.Dims))
		}
		if s.MoEIntermediateSize == 0 && ffExp <= math.MaxInt32 {
			s.MoEIntermediateSize = int(ffExp)
		}

		if gu, ok := byName["blk.0.ffn_gate_up_exps.weight"]; ok {
			inv.Roles["ffn_gate_up_exps"] = gu
			if err := checkQuant(gu, opts.AllowedProjectionTypes, opts.RequireQ8_0); err != nil {
				return inv, err
			}
			if err := checkDims(gu, h, 2*ffExp, nExp); err != nil {
				return inv, err
			}
		} else {
			gExps, err := findFirst("ffn_gate_exps", "blk.0.ffn_gate_exps.weight")
			if err != nil {
				return inv, err
			}
			if err := checkQuant(gExps, opts.AllowedProjectionTypes, opts.RequireQ8_0); err != nil {
				return inv, err
			}
			if err := checkDims(gExps, h, ffExp, nExp); err != nil {
				return inv, err
			}
			uExps, err := findFirst("ffn_up_exps", "blk.0.ffn_up_exps.weight")
			if err != nil {
				return inv, err
			}
			if err := checkQuant(uExps, opts.AllowedProjectionTypes, opts.RequireQ8_0); err != nil {
				return inv, err
			}
			if err := checkDims(uExps, h, ffExp, nExp); err != nil {
				return inv, err
			}
		}

		_, hasShGate := byName["blk.0.ffn_gate_shexp.weight"]
		_, hasShUp := byName["blk.0.ffn_up_shexp.weight"]
		_, hasShDown := byName["blk.0.ffn_down_shexp.weight"]
		if hasShGate || hasShUp || hasShDown {
			shGate, err := findFirst("ffn_gate_shexp", "blk.0.ffn_gate_shexp.weight")
			if err != nil {
				return inv, err
			}
			shUp, err := findFirst("ffn_up_shexp", "blk.0.ffn_up_shexp.weight")
			if err != nil {
				return inv, err
			}
			shDown, err := findFirst("ffn_down_shexp", "blk.0.ffn_down_shexp.weight")
			if err != nil {
				return inv, err
			}
			for _, st := range []TensorInfo{shGate, shUp, shDown} {
				if err := checkQuant(st, opts.AllowedProjectionTypes, opts.RequireQ8_0); err != nil {
					return inv, err
				}
			}
			if len(shGate.Dims) != 2 || shGate.Dims[0] != h || shGate.Dims[1] == 0 {
				return inv, qwen4MTPErr(Qwen4MTPErrTensorShape, ErrQwen4MTPTensorShape, "dims", shGate.Name, fmt.Sprintf("[%d, shared_intermediate]", h), fmt.Sprint(shGate.Dims))
			}
			ffSh := shGate.Dims[1]
			if s.SharedIntermediateSize > 0 && uint64(s.SharedIntermediateSize) != ffSh {
				return inv, qwen4MTPErr(Qwen4MTPErrTensorShape, ErrQwen4MTPTensorShape, "dims", shGate.Name, fmt.Sprintf("[%d, %d]", h, s.SharedIntermediateSize), fmt.Sprint(shGate.Dims))
			}
			if s.SharedIntermediateSize == 0 && ffSh <= math.MaxInt32 {
				s.SharedIntermediateSize = int(ffSh)
			}
			if err := checkDims(shUp, h, ffSh); err != nil {
				return inv, err
			}
			if err := checkDims(shDown, ffSh, h); err != nil {
				return inv, err
			}
		}
	} else {
		gateT, err := findFirst("ffn_gate", "blk.0.ffn_gate.weight")
		if err != nil {
			return inv, err
		}
		upT, err := findFirst("ffn_up", "blk.0.ffn_up.weight")
		if err != nil {
			return inv, err
		}
		downT, err := findFirst("ffn_down", "blk.0.ffn_down.weight")
		if err != nil {
			return inv, err
		}
		for _, dt := range []TensorInfo{gateT, upT, downT} {
			if err := checkQuant(dt, opts.AllowedProjectionTypes, opts.RequireQ8_0); err != nil {
				return inv, err
			}
		}
		if len(gateT.Dims) != 2 || gateT.Dims[0] != h || gateT.Dims[1] == 0 {
			return inv, qwen4MTPErr(Qwen4MTPErrTensorShape, ErrQwen4MTPTensorShape, "dims", gateT.Name, fmt.Sprintf("[%d, intermediate]", h), fmt.Sprint(gateT.Dims))
		}
		ff := gateT.Dims[1]
		if s.IntermediateSize > 0 && uint64(s.IntermediateSize) != ff {
			return inv, qwen4MTPErr(Qwen4MTPErrTensorShape, ErrQwen4MTPTensorShape, "dims", gateT.Name, fmt.Sprintf("[%d, %d]", h, s.IntermediateSize), fmt.Sprint(gateT.Dims))
		}
		if s.IntermediateSize == 0 && ff <= math.MaxInt32 {
			s.IntermediateSize = int(ff)
		}
		if err := checkDims(upT, h, ff); err != nil {
			return inv, err
		}
		if err := checkDims(downT, ff, h); err != nil {
			return inv, err
		}
	}

	return inv, nil
}

func formatAllowedTensorTypes(allowed map[TensorType]bool) string {
	names := make([]string, 0, len(allowed))
	for t, ok := range allowed {
		if ok {
			names = append(names, t.String())
		}
	}
	sort.Strings(names)
	return strings.Join(names, "/")
}

func (s *Qwen4MTPSidecar) ValidateFootprint(budget Qwen4MTPFootprintBudget) error {
	if s == nil {
		return qwen4MTPErr(Qwen4MTPErrInvalidInput, ErrQwen4MTPInvalidInput, "sidecar", "", "non-nil sidecar", "nil")
	}
	if budget.MinBytes < 0 || budget.MaxBytes <= 0 || budget.MinBytes > budget.MaxBytes {
		return qwen4MTPErr(Qwen4MTPErrInvalidInput, ErrQwen4MTPInvalidInput, "footprint_budget", "", "0 <= min <= max", fmt.Sprintf("[%d, %d]", budget.MinBytes, budget.MaxBytes))
	}
	if s.Inventory.TotalBytes < budget.MinBytes || s.Inventory.TotalBytes > budget.MaxBytes {
		return qwen4MTPErr(
			Qwen4MTPErrFootprintBudget,
			ErrQwen4MTPFootprintBudget,
			"total_bytes",
			"",
			fmt.Sprintf("[%d, %d] (nominal %d)", budget.MinBytes, budget.MaxBytes, budget.NominalBytes),
			strconv.FormatInt(s.Inventory.TotalBytes, 10),
		)
	}
	return nil
}

func (s *Qwen4MTPSidecar) ValidateCompatibility(base model.Config) error {
	return ValidateQwen4MTPBaseCompatibility(s, base)
}

func ValidateQwen4MTPBaseCompatibility(s *Qwen4MTPSidecar, base model.Config) error {
	if s == nil {
		return qwen4MTPErr(Qwen4MTPErrInvalidInput, ErrQwen4MTPInvalidInput, "sidecar", "", "non-nil sidecar", "nil")
	}
	if !isQwen4BaseModelType(base.ModelType) {
		return qwen4MTPErr(Qwen4MTPErrLineageMismatch, ErrQwen4MTPLineageMismatch, "base.model_type", "", "qwen4exp/qwen4_exp/qwen4_exp_text/qwen4/qwen4moe", base.ModelType)
	}
	if base.HiddenSize <= 0 || s.HiddenSize != base.HiddenSize {
		return qwen4MTPErr(Qwen4MTPErrBaseIncompatible, ErrQwen4MTPBaseIncompatible, "hidden_size", "", strconv.Itoa(base.HiddenSize), strconv.Itoa(s.HiddenSize))
	}
	if s.VocabSize > 0 && base.VocabSize > 0 && s.VocabSize != base.VocabSize {
		return qwen4MTPErr(Qwen4MTPErrBaseIncompatible, ErrQwen4MTPBaseIncompatible, "vocab_size", "", strconv.Itoa(base.VocabSize), strconv.Itoa(s.VocabSize))
	}
	if base.NumHeads <= 0 || s.NumHeads != base.NumHeads {
		return qwen4MTPErr(Qwen4MTPErrBaseIncompatible, ErrQwen4MTPBaseIncompatible, "attention.head_count", "", strconv.Itoa(base.NumHeads), strconv.Itoa(s.NumHeads))
	}
	if base.NumKVHeads <= 0 || s.NumKVHeads != base.NumKVHeads {
		return qwen4MTPErr(Qwen4MTPErrBaseIncompatible, ErrQwen4MTPBaseIncompatible, "attention.head_count_kv", "", strconv.Itoa(base.NumKVHeads), strconv.Itoa(s.NumKVHeads))
	}
	baseHeadDim := base.HeadDim
	if baseHeadDim == 0 && base.NumHeads > 0 {
		baseHeadDim = base.HiddenSize / base.NumHeads
	}
	if baseHeadDim <= 0 || s.HeadDim != baseHeadDim {
		return qwen4MTPErr(Qwen4MTPErrBaseIncompatible, ErrQwen4MTPBaseIncompatible, "head_dim", "", strconv.Itoa(baseHeadDim), strconv.Itoa(s.HeadDim))
	}
	baseRopeSections := qwen4BaseRopeSections(base)
	if len(s.RopeSections) > 0 && len(baseRopeSections) > 0 {
		if !qwen4RopeSectionsEqual(s.RopeSections, baseRopeSections) {
			return qwen4MTPErr(Qwen4MTPErrBaseIncompatible, ErrQwen4MTPBaseIncompatible, "rope.dimension_sections", "", fmt.Sprint(baseRopeSections), fmt.Sprint(s.RopeSections))
		}
	}
	if s.RopeTheta > 0 && base.RopeTheta > 0 && math.Abs(s.RopeTheta-base.RopeTheta) > 1e-3 {
		return qwen4MTPErr(Qwen4MTPErrBaseIncompatible, ErrQwen4MTPBaseIncompatible, "rope.freq_base", "", fmt.Sprintf("%.1f", base.RopeTheta), fmt.Sprintf("%.1f", s.RopeTheta))
	}
	return nil
}

func qwen4BaseRopeSections(base model.Config) []int {
	if base.Qwen4Exp != nil && len(base.Qwen4Exp.RopeSections) > 0 {
		return base.Qwen4Exp.RopeSections
	}
	return nil
}

func qwen4RopeSectionsEqual(a, b []int) bool {
	maxLen := len(a)
	if len(b) > maxLen {
		maxLen = len(b)
	}
	for i := 0; i < maxLen; i++ {
		va, vb := 0, 0
		if i < len(a) {
			va = a[i]
		}
		if i < len(b) {
			vb = b[i]
		}
		if va != vb {
			return false
		}
	}
	return true
}

func ArgmaxGreedy(logits []float32) (int, error) {
	if len(logits) == 0 {
		return -1, qwen4MTPErr(Qwen4MTPErrInvalidInput, ErrQwen4MTPInvalidInput, "logits", "", "non-empty logit slice", "empty")
	}
	bestIdx := -1
	bestVal := float32(math.Inf(-1))
	for i, v := range logits {
		if math.IsNaN(float64(v)) {
			continue
		}
		if bestIdx == -1 || v > bestVal {
			bestIdx = i
			bestVal = v
		}
	}
	if bestIdx == -1 {
		return -1, qwen4MTPErr(Qwen4MTPErrInvalidInput, ErrQwen4MTPInvalidInput, "logits", "", "at least one non-NaN logit", "all-NaN")
	}
	return bestIdx, nil
}

type Qwen4MTPGreedyVerifyResult struct {
	DraftTokens      []int
	AcceptedTokens   []int
	BonusToken       int
	EmittedTokens    []int
	AcceptedCount    int
	DraftCount       int
	MismatchIndex    int
	RollbackPosition int
	RollbackTokens   int
	FullAccept       bool
	ZeroAccept       bool
	AcceptanceRate   float64
}

func VerifyQwen4MTPGreedy(prefixLen int, draft []int, baseLogits [][]float32) (Qwen4MTPGreedyVerifyResult, error) {
	if prefixLen < 0 {
		return Qwen4MTPGreedyVerifyResult{}, qwen4MTPErr(Qwen4MTPErrInvalidInput, ErrQwen4MTPInvalidInput, "prefix_len", "", ">= 0", strconv.Itoa(prefixLen))
	}
	k := len(draft)
	if len(baseLogits) != k+1 {
		return Qwen4MTPGreedyVerifyResult{}, qwen4MTPErr(Qwen4MTPErrInvalidInput, ErrQwen4MTPInvalidInput, "base_logits", "", strconv.Itoa(k+1), strconv.Itoa(len(baseLogits)))
	}

	baseTokens := make([]int, k+1)
	for i := 0; i <= k; i++ {
		tok, err := ArgmaxGreedy(baseLogits[i])
		if err != nil {
			return Qwen4MTPGreedyVerifyResult{}, err
		}
		baseTokens[i] = tok
	}

	accepted := make([]int, 0, k)
	mismatchIdx := -1
	bonus := baseTokens[k]
	for i := 0; i < k; i++ {
		if draft[i] == baseTokens[i] {
			accepted = append(accepted, draft[i])
		} else {
			mismatchIdx = i
			bonus = baseTokens[i]
			break
		}
	}

	emitted := make([]int, 0, len(accepted)+1)
	emitted = append(emitted, accepted...)
	emitted = append(emitted, bonus)

	rate := 0.0
	if k > 0 {
		rate = float64(len(accepted)) / float64(k)
	}

	return Qwen4MTPGreedyVerifyResult{
		DraftTokens:      append([]int(nil), draft...),
		AcceptedTokens:   accepted,
		BonusToken:       bonus,
		EmittedTokens:    emitted,
		AcceptedCount:    len(accepted),
		DraftCount:       k,
		MismatchIndex:    mismatchIdx,
		RollbackPosition: prefixLen + len(accepted) + 1,
		RollbackTokens:   k - len(accepted),
		FullAccept:       mismatchIdx == -1,
		ZeroAccept:       len(accepted) == 0,
		AcceptanceRate:   rate,
	}, nil
}

type Qwen4MTPDrafter interface {
	Draft(ctx context.Context, prefix []int, k int) ([]int, error)
	Rollback(pos int) error
}

type Qwen4MTPBaseEvaluator interface {
	EvalLogits(ctx context.Context, prefix []int, draft []int) ([][]float32, error)
	Rollback(pos int) error
}

type Qwen4MTPSessionStats struct {
	Steps           int
	TotalDrafted    int
	TotalAccepted   int
	TotalBonus      int
	TotalEmitted    int
	FullAcceptSteps int
	ZeroAcceptSteps int
	TotalRollbacks  int
}

func (st Qwen4MTPSessionStats) AcceptanceRate() float64 {
	if st.TotalDrafted == 0 {
		return 0
	}
	return float64(st.TotalAccepted) / float64(st.TotalDrafted)
}

func (st Qwen4MTPSessionStats) MeanTokensPerStep() float64 {
	if st.Steps == 0 {
		return 0
	}
	return float64(st.TotalEmitted) / float64(st.Steps)
}

type Qwen4MTPSession struct {
	sidecar    *Qwen4MTPSidecar
	base       Qwen4MTPBaseEvaluator
	drafter    Qwen4MTPDrafter
	draftDepth int
	committed  []int
	stats      Qwen4MTPSessionStats
}

func NewQwen4MTPSession(sidecar *Qwen4MTPSidecar, base Qwen4MTPBaseEvaluator, drafter Qwen4MTPDrafter, prompt []int, draftDepth int) (*Qwen4MTPSession, error) {
	if sidecar == nil {
		return nil, qwen4MTPErr(Qwen4MTPErrInvalidInput, ErrQwen4MTPInvalidInput, "sidecar", "", "non-nil validated sidecar", "nil")
	}
	if sidecar.LayerCount != Qwen4MTPRequiredLayerCount || sidecar.LayerType != Qwen4MTPRequiredLayerType {
		return nil, qwen4MTPErr(Qwen4MTPErrLayerCount, ErrQwen4MTPLayerCount, "sidecar", "", "1 full_attention layer", fmt.Sprintf("%d %s", sidecar.LayerCount, sidecar.LayerType))
	}
	if base == nil {
		return nil, qwen4MTPErr(Qwen4MTPErrInvalidInput, ErrQwen4MTPInvalidInput, "base", "", "non-nil base evaluator", "nil")
	}
	if drafter == nil {
		return nil, qwen4MTPErr(Qwen4MTPErrInvalidInput, ErrQwen4MTPInvalidInput, "drafter", "", "non-nil drafter", "nil")
	}
	if draftDepth <= 0 {
		return nil, qwen4MTPErr(Qwen4MTPErrInvalidInput, ErrQwen4MTPInvalidInput, "draft_depth", "", "> 0", strconv.Itoa(draftDepth))
	}
	if len(prompt) == 0 {
		return nil, qwen4MTPErr(Qwen4MTPErrInvalidInput, ErrQwen4MTPInvalidInput, "prompt", "", "non-empty prompt", "empty")
	}
	return &Qwen4MTPSession{
		sidecar:    sidecar,
		base:       base,
		drafter:    drafter,
		draftDepth: draftDepth,
		committed:  append([]int(nil), prompt...),
	}, nil
}

func (s *Qwen4MTPSession) VerifyGreedy(draft []int, baseLogits [][]float32) (Qwen4MTPGreedyVerifyResult, error) {
	if s == nil {
		return Qwen4MTPGreedyVerifyResult{}, qwen4MTPErr(Qwen4MTPErrInvalidInput, ErrQwen4MTPInvalidInput, "session", "", "non-nil session", "nil")
	}
	return VerifyQwen4MTPGreedy(len(s.committed), draft, baseLogits)
}

func (s *Qwen4MTPSession) Step(ctx context.Context) (Qwen4MTPGreedyVerifyResult, error) {
	if s == nil {
		return Qwen4MTPGreedyVerifyResult{}, qwen4MTPErr(Qwen4MTPErrInvalidInput, ErrQwen4MTPInvalidInput, "session", "", "non-nil session", "nil")
	}
	if err := ctx.Err(); err != nil {
		return Qwen4MTPGreedyVerifyResult{}, err
	}
	prefix := append([]int(nil), s.committed...)
	draft, err := s.drafter.Draft(ctx, prefix, s.draftDepth)
	if err != nil {
		return Qwen4MTPGreedyVerifyResult{}, err
	}
	if len(draft) > s.draftDepth {
		draft = draft[:s.draftDepth]
	}
	logits, err := s.base.EvalLogits(ctx, prefix, draft)
	if err != nil {
		return Qwen4MTPGreedyVerifyResult{}, err
	}
	res, err := VerifyQwen4MTPGreedy(len(prefix), draft, logits)
	if err != nil {
		return Qwen4MTPGreedyVerifyResult{}, err
	}
	s.committed = append(s.committed, res.EmittedTokens...)
	if res.RollbackTokens > 0 {
		if err := s.base.Rollback(res.RollbackPosition); err != nil {
			return res, err
		}
		if err := s.drafter.Rollback(res.RollbackPosition); err != nil {
			return res, err
		}
		s.stats.TotalRollbacks++
	}
	s.stats.Steps++
	s.stats.TotalDrafted += res.DraftCount
	s.stats.TotalAccepted += res.AcceptedCount
	s.stats.TotalBonus++
	s.stats.TotalEmitted += len(res.EmittedTokens)
	if res.FullAccept {
		s.stats.FullAcceptSteps++
	}
	if res.ZeroAccept {
		s.stats.ZeroAcceptSteps++
	}
	return res, nil
}

func (s *Qwen4MTPSession) GenerateGreedy(ctx context.Context, maxNewTokens int, eosToken int, hasEOS bool) ([]int, Qwen4MTPSessionStats, error) {
	if s == nil {
		return nil, Qwen4MTPSessionStats{}, qwen4MTPErr(Qwen4MTPErrInvalidInput, ErrQwen4MTPInvalidInput, "session", "", "non-nil session", "nil")
	}
	if maxNewTokens < 0 {
		return nil, s.stats, qwen4MTPErr(Qwen4MTPErrInvalidInput, ErrQwen4MTPInvalidInput, "max_new_tokens", "", ">= 0", strconv.Itoa(maxNewTokens))
	}
	generated := make([]int, 0, maxNewTokens)
	for len(generated) < maxNewTokens {
		res, err := s.Step(ctx)
		if err != nil {
			return generated, s.stats, err
		}
		stopped := false
		for i, tok := range res.EmittedTokens {
			if hasEOS && tok == eosToken {
				excess := len(res.EmittedTokens) - i
				if excess > 0 {
					s.committed = s.committed[:len(s.committed)-excess]
					if err := s.base.Rollback(len(s.committed)); err != nil {
						return generated, s.stats, err
					}
					if err := s.drafter.Rollback(len(s.committed)); err != nil {
						return generated, s.stats, err
					}
				}
				stopped = true
				break
			}
			generated = append(generated, tok)
			if len(generated) == maxNewTokens {
				excess := len(res.EmittedTokens) - (i + 1)
				if excess > 0 {
					s.committed = s.committed[:len(s.committed)-excess]
					if err := s.base.Rollback(len(s.committed)); err != nil {
						return generated, s.stats, err
					}
					if err := s.drafter.Rollback(len(s.committed)); err != nil {
						return generated, s.stats, err
					}
				}
				stopped = true
				break
			}
		}
		if stopped {
			break
		}
	}
	return generated, s.stats, nil
}

func (s *Qwen4MTPSession) CommittedTokens() []int {
	if s == nil {
		return nil
	}
	return append([]int(nil), s.committed...)
}

func (s *Qwen4MTPSession) Stats() Qwen4MTPSessionStats {
	if s == nil {
		return Qwen4MTPSessionStats{}
	}
	return s.stats
}
