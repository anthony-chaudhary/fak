package ggufload

import (
	"fmt"
	"math"
	"strings"

	"github.com/anthony-chaudhary/fak/internal/compute"
	"github.com/anthony-chaudhary/fak/internal/model"
)

func (s *WeightSource) lazyDenseQ4KTensorWork(info TensorInfo, canon string, tickBytes int64) tensorWork {
	tw := tensorWork{tickBytes: tickBytes}
	shape, err := modelShapeFromGGUFDims(info.Name, info.Dims)
	if err != nil {
		tw.err = err
		return tw
	}
	r, size, err := s.tensorReader(info)
	if err != nil {
		tw.err = err
		return tw
	}
	n, err := tensorPayloadBytes(info)
	if err != nil || n > uint64(math.MaxInt) {
		if err == nil {
			err = fmt.Errorf("gguf: tensor %s payload is too large", info.Name)
		}
		tw.err = err
		return tw
	}
	r = s.mappedQ4KReader(info, r, size, int(n))
	tw.pending = []pendingTensor{{lazyQ4K: true, name: canon, shape: shape, sourceInfo: info, lazyReader: r}}
	tw.acctType, tw.acctBytes, tw.acctTensors, tw.acctResident = info.Type.String(), tensorOnDiskBytes(info), 1, true
	return tw
}

func (s *WeightSource) lazyKQuantTensorWork(info TensorInfo, canon string, tickBytes int64) tensorWork {
	tw := tensorWork{tickBytes: tickBytes}
	shape, err := modelShapeFromGGUFDims(info.Name, info.Dims)
	if err != nil {
		tw.err = err
		return tw
	}
	r, size, err := s.tensorReader(info)
	if err != nil {
		tw.err = err
		return tw
	}
	n, err := tensorPayloadBytes(info)
	if err != nil || n > uint64(math.MaxInt) {
		if err == nil {
			err = fmt.Errorf("gguf: tensor %s payload is too large", info.Name)
		}
		tw.err = err
		return tw
	}
	r = s.mappedQ4KReader(info, r, size, int(n))
	tw.pending = []pendingTensor{{lazyKQuant: true, name: canon, shape: shape, sourceInfo: info, lazyReader: r}}
	tw.acctType, tw.acctBytes, tw.acctTensors, tw.acctResident = info.Type.String(), tensorOnDiskBytes(info), 1, true
	return tw
}

func lazyDenseKQuantBoundedEligible(cfg model.Config, t TensorType, canon string) bool {
	switch t {
	case TensorQ2_K, TensorQ3_K, TensorQ5_K, TensorQ6_K:
	default:
		return false
	}
	if _, _, ok := residentExpertBlockGeometry(t); !ok {
		return false
	}
	return model.ResidentKQuantEligible(cfg, canon)
}

func denseKQuantRetained(o q4kLoadOptions, t TensorType) bool {
	return o.residentDenseKQuant ||
		(o.residentDenseQ2K && t == TensorQ2_K) ||
		(o.residentDenseQ6K && t == TensorQ6_K) ||
		(o.residentDenseQ5K && t == TensorQ5_K) ||
		(o.residentDenseQ3K && t == TensorQ3_K) ||
		o.residentDenseIQ[t] ||
		o.residentDenseIQPack[t]
}

func applyLazyKQuantByType(builder *model.QuantBuilder, name string, shape []int, t TensorType, src model.LazyQ4KRange) error {
	switch t {
	case TensorQ2_K:
		return builder.AddLazyKQuantQ2K(name, shape, src)
	case TensorQ3_K:
		return builder.AddLazyKQuantQ3K(name, shape, src)
	case TensorQ5_K:
		return builder.AddLazyKQuantQ5K(name, shape, src)
	case TensorQ6_K:
		return builder.AddLazyKQuantQ6K(name, shape, src)
	}
	return fmt.Errorf("gguf: no lazy k-quant store for admitted dense type %s", t)
}

func applyQ4KTensorWork(tw tensorWork, p *LoadProfiler, cfg model.Config, builder *model.QuantBuilder, kvbHalf map[int]glmKVBHalf, w3Requested bool) error {
	p.Tick(tw.tickBytes)
	p.recordLoadPath(tw.acctType, tw.acctExpert, tw.acctResident, tw.acctBytes, tw.acctTensors, tw.pending)
	for _, pt := range tw.pending {
		switch {
		case pt.canonicalMTPQ4K:
			if err := builder.AddCanonicalMTPQ4K(pt.name, pt.shape, pt.raw); err != nil {
				return err
			}
		case pt.canonicalMTPFCQ8:
			if err := builder.AddCanonicalMTPFCQ8(pt.name, pt.shape, pt.raw); err != nil {
				return err
			}
		case pt.canonicalMTPFCQ6K:
			if err := builder.AddCanonicalMTPFCQ6K(pt.name, pt.shape, pt.raw); err != nil {
				return err
			}
		case pt.tiledOutProj:
			if err := builder.AddQwen35TiledOutProj(pt.name, pt.shape, pt.raw, pt.residentType.String()); err != nil {
				return err
			}
		case pt.canonicalRows && pt.deviceQKRows:
			if err := builder.AddCanonicalRowNormalizedDeviceQK(pt.name, pt.shape, pt.raw, pt.residentType.String()); err != nil {
				return err
			}
		case pt.canonicalRows:
			add := builder.AddCanonicalRowNormalizedQ4K
			switch pt.residentType {
			case TensorQ6_K:
				add = builder.AddCanonicalRowNormalizedQ6K
			case TensorQ5_K:
				add = builder.AddCanonicalRowNormalizedQ5K
			}
			if err := add(pt.name, pt.shape, pt.raw); err != nil {
				return err
			}
		case pt.q2kEmbed:
			var embed *model.Q2KEmbedding
			var err error
			if pt.residentType == TensorPQ2_0 {
				embed, err = model.NewPQ2Embedding(pt.raw, pt.shape[0], pt.shape[1])
			} else {
				embed, err = model.NewQ2KEmbeddingOwned(pt.raw, pt.shape[0], pt.shape[1])
			}
			if err != nil {
				return err
			}
			if err := builder.SetQ2KEmbedding(embed); err != nil {
				return err
			}
		case pt.tiedQ6KEmbed:
			if err := builder.SetTiedQ6KEmbedding(pt.shape, pt.raw); err != nil {
				return err
			}
		case pt.q4kEmbed:
			embed, err := model.NewQ4KEmbedding(pt.raw, pt.shape[0], pt.shape[1])
			if err != nil {
				return err
			}
			if err := builder.SetQ2KEmbedding(embed); err != nil {
				return err
			}
		case pt.lazyQ4K:
			n, err := tensorPayloadBytes(pt.sourceInfo)
			if err != nil {
				return err
			}
			src := model.LazyQ4KRange{Reader: pt.lazyReader, Offset: pt.sourceInfo.FileOffset, Bytes: int(n)}
			if mapped, ok := pt.lazyReader.(*mappedQ4KReaderAt); ok {
				src.MappedSpan = mapped.span
				src.MappedOffset = mapped.offset
			}
			if err := builder.AddLazyQ4K(pt.name, pt.shape, src); err != nil {
				return err
			}
		case pt.lazyKQuant:
			n, err := tensorPayloadBytes(pt.sourceInfo)
			if err != nil {
				return err
			}
			src := model.LazyQ4KRange{Reader: pt.lazyReader, Offset: pt.sourceInfo.FileOffset, Bytes: int(n)}
			if mapped, ok := pt.lazyReader.(*mappedQ4KReaderAt); ok {
				src.MappedSpan = mapped.span
				src.MappedOffset = mapped.offset
			}
			if err := applyLazyKQuantByType(builder, pt.name, pt.shape, pt.sourceInfo.Type, src); err != nil {
				return err
			}
		case pt.isKVBHalf:
			merged, ready, err := bufferGLMKVBHalf(kvbHalf, pt.layer, pt.half, pt.shape, pt.f32)
			if err != nil {
				return err
			}
			if ready {
				md, err := normalizeCanonicalTensorData(merged.Name, merged.Data, cfg)
				if err != nil {
					return err
				}
				if err := builder.AddF32Tensor(merged.Name, merged.Shape, md); err != nil {
					return err
				}
			}
		case pt.resident:
			switch pt.residentType {
			case TensorQ3_K:
				if err := builder.AddResidentQ3K(pt.name, pt.shape, pt.raw); err != nil {
					return err
				}
			case TensorIQ3_S:
				if err := builder.AddResidentIQ3S(pt.name, pt.shape, pt.raw); err != nil {
					return err
				}
			case TensorQ6_K:
				if err := builder.AddResidentQ6K(pt.name, pt.shape, pt.raw); err != nil {
					return err
				}
			case TensorQ5_K:
				if err := builder.AddResidentQ5K(pt.name, pt.shape, pt.raw); err != nil {
					return err
				}
			case TensorIQ3_XXS:
				add := builder.AddResidentIQ3XXS
				if w3Requested && model.ResidentW3MLPEligible(cfg, pt.name) {
					add = builder.AddResidentW3MLPIQ3XXS
				}
				if err := add(pt.name, pt.shape, pt.raw); err != nil {
					return err
				}
			case TensorIQ2_XXS:
				if err := builder.AddResidentIQ2XXS(pt.name, pt.shape, pt.raw); err != nil {
					return err
				}
			case TensorIQ2_XS:
				if err := builder.AddResidentIQ2XS(pt.name, pt.shape, pt.raw); err != nil {
					return err
				}
			case TensorIQ1_S:
				if err := builder.AddResidentIQ1S(pt.name, pt.shape, pt.raw); err != nil {
					return err
				}
			case TensorIQ2_S:
				if err := builder.AddResidentIQ2S(pt.name, pt.shape, pt.raw); err != nil {
					return err
				}
			case TensorIQ1_M:
				if err := builder.AddResidentIQ1M(pt.name, pt.shape, pt.raw); err != nil {
					return err
				}
			case TensorIQ4_XS:
				if err := builder.AddResidentIQ4XS(pt.name, pt.shape, pt.raw); err != nil {
					return err
				}
			case TensorQ8_0:
				if err := builder.AddResidentQ8_0(pt.name, pt.shape, pt.raw); err != nil {
					return err
				}
			case TensorQ2_0, TensorPQ2_0:
				if err := builder.AddResidentQ2(pt.name, pt.shape, pt.raw); err != nil {
					return err
				}
			case TensorQ4_0:
				if err := builder.AddResidentQ4_0(pt.name, pt.shape, pt.raw); err != nil {
					return err
				}
			case TensorIQ4_NL:
				if err := builder.AddResidentIQ4NL(pt.name, pt.shape, pt.raw); err != nil {
					return err
				}
			case TensorQ2_K:
				if err := builder.AddResidentQ2K(pt.name, pt.shape, pt.raw); err != nil {
					return err
				}
			default:
				if err := builder.AddResidentQ4K(pt.name, pt.shape, pt.raw); err != nil {
					return err
				}
			}
		default:
			if err := builder.AddF32Tensor(pt.name, pt.shape, pt.f32); err != nil {
				return err
			}
		}
	}
	return nil
}

var qwen35MTPResidentTypes = map[string]TensorType{
	"mtp.fc.weight":                        TensorQ8_0,
	"mtp.layers.0.self_attn.q_proj.weight": TensorQ4_K,
	"mtp.layers.0.self_attn.k_proj.weight": TensorQ4_K,
	"mtp.layers.0.self_attn.v_proj.weight": TensorQ6_K,
	"mtp.layers.0.self_attn.o_proj.weight": TensorQ4_K,
	"mtp.layers.0.mlp.gate_proj.weight":    TensorQ4_K,
	"mtp.layers.0.mlp.up_proj.weight":      TensorQ4_K,
	"mtp.layers.0.mlp.down_proj.weight":    TensorQ6_K,
}

func qwen35MTPAllowedType(canon string, got TensorType) (want TensorType, matrix bool, ok bool) {
	want, matrix = qwen35MTPResidentTypes[canon]
	if !matrix {
		return 0, false, false
	}
	if got == want {
		return want, true, true
	}
	switch canon {
	case "mtp.fc.weight":
		ok = got == TensorQ6_K
	case "mtp.layers.0.self_attn.q_proj.weight",
		"mtp.layers.0.self_attn.o_proj.weight":
		ok = got == TensorQ6_K
	case "mtp.layers.0.self_attn.k_proj.weight",
		"mtp.layers.0.self_attn.v_proj.weight":
		ok = got == TensorQ8_0
	case "mtp.layers.0.mlp.gate_proj.weight",
		"mtp.layers.0.mlp.up_proj.weight":
		ok = got == TensorQ6_K || got == TensorQ2_K
	case "mtp.layers.0.mlp.down_proj.weight":
		ok = got == TensorQ2_K
	}
	return want, true, ok
}

func reorderQwen35MTPRows(name string, raw []byte, shape []int, cfg model.Config, blockBytes int) ([]byte, error) {
	if len(shape) != 2 || shape[1] <= 0 || shape[1]%qkK != 0 {
		return nil, fmt.Errorf("gguf: Qwen MTP tensor %s cannot reorder K-quant shape %v", name, shape)
	}
	rowBytes := shape[1] / qkK * blockBytes
	if shape[0] > math.MaxInt/rowBytes || len(raw) != shape[0]*rowBytes {
		return nil, fmt.Errorf("gguf: Qwen MTP tensor %s has %d K-quant bytes for shape %v", name, len(raw), shape)
	}
	dst := make([]byte, len(raw))
	copyRow := func(dstRow, srcRow int) {
		copy(dst[dstRow*rowBytes:(dstRow+1)*rowBytes], raw[srcRow*rowBytes:(srcRow+1)*rowBytes])
	}
	half := cfg.HeadDim / 2
	if cfg.HeadDim <= 0 || cfg.HeadDim%2 != 0 {
		return nil, fmt.Errorf("gguf: Qwen MTP tensor %s has invalid head_dim %d", name, cfg.HeadDim)
	}
	switch name {
	case "mtp.layers.0.self_attn.q_proj.weight":
		if shape[0] != cfg.NumHeads*2*cfg.HeadDim {
			return nil, fmt.Errorf("gguf: Qwen MTP tensor %s has shape %v incompatible with gated q heads", name, shape)
		}
		for h := 0; h < cfg.NumHeads; h++ {
			head := h * 2 * cfg.HeadDim
			for j := 0; j < half; j++ {
				for p := 0; p < 2; p++ {
					copyRow(head+p*half+j, head+j*2+p)
				}
			}
			for row := cfg.HeadDim; row < 2*cfg.HeadDim; row++ {
				copyRow(head+row, head+row)
			}
		}
	case "mtp.layers.0.self_attn.k_proj.weight":
		if shape[0] != cfg.NumKVHeads*cfg.HeadDim {
			return nil, fmt.Errorf("gguf: Qwen MTP tensor %s has shape %v incompatible with k heads", name, shape)
		}
		for h := 0; h < cfg.NumKVHeads; h++ {
			for j := 0; j < half; j++ {
				for p := 0; p < 2; p++ {
					copyRow((h*2+p)*half+j, (h*half+j)*2+p)
				}
			}
		}
	default:
		return nil, fmt.Errorf("gguf: Qwen MTP tensor %s is not a reorderable q/k projection", name)
	}
	return dst, nil
}

func (s *WeightSource) computeQwen35MTPQ4KTensorWork(info TensorInfo, canon string, cfg model.Config, innerWorkers int, tickBytes int64, retainMTP bool) tensorWork {
	tw := tensorWork{tickBytes: tickBytes, mtpMaterialized: canon}
	if !retainMTP {
		tw.err = fmt.Errorf("gguf: Qwen MTP tensor %s reached resident materialization without MTP retention", info.Name)
		return tw
	}
	shape, raw, ok := s.shapeAndBytesOrFail(info, &tw)
	if !ok {
		return tw
	}
	if err := validateQwen35MTPShape(canon, shape, cfg); err != nil {
		tw.err = err
		return tw
	}
	wantType, matrix, typeOK := qwen35MTPAllowedType(canon, info.Type)
	if matrix {
		if !typeOK {
			tw.err = fmt.Errorf("gguf: Qwen MTP tensor %s has type %s, want %s", canon, info.Type, wantType)
			return tw
		}
		if info.Type == TensorQ8_0 && canon != "mtp.fc.weight" {
			data, err := dequantF32Limited(info, raw, innerWorkers)
			if err != nil {
				tw.err = err
				return tw
			}
			data, err = normalizeCanonicalTensorData(canon, data, cfg)
			if err != nil {
				tw.err = err
				return tw
			}
			tw.pending = []pendingTensor{{name: canon, shape: shape, f32: data}}
			tw.acctType, tw.acctBytes, tw.acctTensors = info.Type.String(), tensorOnDiskBytes(info), 1
			return tw
		}
		reorderedQK := false
		if strings.HasSuffix(canon, ".q_proj.weight") || strings.HasSuffix(canon, ".k_proj.weight") {
			blockBytes := blockQ4KBytes
			if info.Type == TensorQ6_K {
				blockBytes = blockQ6KBytes
			}
			var err error
			raw, err = reorderQwen35MTPRows(canon, raw, shape, cfg, blockBytes)
			if err != nil {
				tw.err = err
				return tw
			}
			reorderedQK = true
		}
		tw.pending = []pendingTensor{{
			resident:          true,
			residentType:      info.Type,
			canonicalMTPQ4K:   reorderedQK && info.Type == TensorQ4_K,
			canonicalMTPFCQ8:  canon == "mtp.fc.weight" && info.Type == TensorQ8_0,
			canonicalMTPFCQ6K: canon == "mtp.fc.weight" && info.Type == TensorQ6_K,
			name:              canon,
			shape:             shape,
			raw:               raw,
		}}
		tw.acctType, tw.acctBytes, tw.acctTensors, tw.acctResident = info.Type.String(), tensorOnDiskBytes(info), 1, true
		return tw
	}
	if info.Type != TensorF32 {
		tw.err = fmt.Errorf("gguf: Qwen MTP tensor %s has type %s, want F32", canon, info.Type)
		return tw
	}
	data, err := dequantF32Limited(info, raw, innerWorkers)
	if err != nil {
		tw.err = err
		return tw
	}
	data, err = normalizeCanonicalTensorData(canon, data, cfg)
	if err != nil {
		tw.err = err
		return tw
	}
	tw.pending = []pendingTensor{{name: canon, shape: shape, f32: data}}
	tw.acctType, tw.acctBytes, tw.acctTensors = info.Type.String(), tensorOnDiskBytes(info), 1
	return tw
}

func (s *WeightSource) computeQ4KTensorWork(info TensorInfo, cfg model.Config, w3Requested bool, streamed map[string]bool, loadOpts q4kLoadOptions, innerWorkers int) tensorWork {
	tw := tensorWork{tickBytes: tensorOnDiskBytes(info)}
	if cfg.IsDeepSeekV41() && deepSeek41EngramAuxTensor(info.Name) {
		return tw
	}
	if w3Requested && info.Type == TensorIQ3_XXS &&
		archShipsMTPOrVisionSidecar(cfg.ModelType) && glmMoeDsaMTPOrVisionTensor(info.Name) {
		tw.err = fmt.Errorf("gguf: FAK_W3_MLP refuses IQ3_XXS tensor %s outside dense MLP W3 band", info.Name)
		return tw
	}
	if canon, handled := qwen35MTPMaterializationNameWithRetention(info.Name, cfg, loadOpts.retainMTP); handled {
		if canon == "" {
			return tw
		}
		return s.computeQwen35MTPQ4KTensorWork(info, canon, cfg, innerWorkers, tw.tickBytes, loadOpts.retainMTP)
	}
	if archShipsMTPOrVisionSidecar(cfg.ModelType) && glmMoeDsaMTPOrVisionTensor(info.Name) {
		return tw
	}
	if archIsDeepSeek41(cfg.ModelType) && deepseek41EngramTableTensor(info.Name) {
		return tw
	}
	if archUsesMLAMoELayout(cfg.ModelType) {
		if layer, half, ok := glmMoeDsaSplitKVB(info.Name); ok {
			shape, data, err := s.dequantGGUFShapeF32Limited(info, innerWorkers)
			if err != nil {
				tw.err = err
				return tw
			}
			tw.pending = []pendingTensor{{isKVBHalf: true, layer: layer, half: half, shape: shape, f32: append([]float32(nil), data...)}}
			return tw
		}
	}
	if archUsesGGUFBatchedMoEExperts(cfg.ModelType) {
		if layer, proj, ok := glmMoeDsaBatchedExpert(info.Name); ok {
			if streamed[info.Name] {
				return tw
			}
			return s.computeBatchedMoEExpertWork(info, layer, proj, cfg, loadOpts, innerWorkers, tw)
		}
	}
	canon, ok := CanonicalTensorNameArch(info.Name, cfg.ModelType)
	if !ok {
		tw.err = fmt.Errorf("gguf: no canonical mapping for tensor %s", info.Name)
		return tw
	}
	return s.computeDenseQ4KTensorWork(info, canon, cfg, w3Requested, loadOpts, innerWorkers, tw)
}

func (s *WeightSource) computeBatchedMoEExpertWork(info TensorInfo, layer int, proj string, cfg model.Config, loadOpts q4kLoadOptions, innerWorkers int, tw tensorWork) tensorWork {
	if loadOpts.expertShardSet && archIsDeepSeek41(cfg.ModelType) &&
		(info.Type == TensorQ2_K || info.Type == TensorQ3_K) {
		return s.computeOwnedExpertRange(info, cfg, loadOpts.expertShard)
	}
	shape, raw, okShape := s.shapeAndBytesOrFail(info, &tw)
	if !okShape {
		return tw
	}
	tw.acctType, tw.acctExpert, tw.acctBytes = info.Type.String(), true, tensorOnDiskBytes(info)
	if blockWeights, blockBytes, residentable := residentExpertBlockGeometry(info.Type); residentable {
		kqExperts, aligned, err := splitGLMMoeDsaExpertsRawQuant(cfg.ModelType, layer, proj, shape, raw, blockWeights, blockBytes)
		if err != nil {
			tw.err = err
			return tw
		}
		if aligned && model.ResidentKQuantEligible(cfg, kqExperts[0].Name) {
			kept := loadOpts.keptExperts(len(kqExperts))
			tw.pending = make([]pendingTensor, 0, kept)
			for i, ex := range kqExperts {
				if !loadOpts.keepExpert(i) {
					continue
				}
				tw.pending = append(tw.pending, pendingTensor{resident: true, residentType: info.Type, name: ex.Name, shape: ex.Shape, raw: ex.Raw})
			}
			tw.acctResident, tw.acctTensors = true, kept
			if loadOpts.expertShardSet {
				if b, err := scaleExpertBandBytes(uint64(tw.acctBytes), kept, len(kqExperts)); err == nil {
					tw.acctBytes = int64(b)
				}
			}
			return tw
		}
	}
	data, err := dequantF32Limited(info, raw, innerWorkers)
	if err != nil {
		tw.err = err
		return tw
	}
	experts, err := splitGLMMoeDsaExperts(cfg.ModelType, layer, proj, shape, data)
	if err != nil {
		tw.err = err
		return tw
	}
	kept := loadOpts.keptExperts(len(experts))
	tw.pending = make([]pendingTensor, 0, kept)
	for i, ex := range experts {
		if !loadOpts.keepExpert(i) {
			continue
		}
		tw.pending = append(tw.pending, pendingTensor{resident: false, name: ex.Name, shape: ex.Shape, f32: ex.Data})
	}
	tw.acctResident, tw.acctTensors = false, kept
	if loadOpts.expertShardSet {
		if b, err := scaleExpertBandBytes(uint64(tw.acctBytes), kept, len(experts)); err == nil {
			tw.acctBytes = int64(b)
		}
	}
	return tw
}

func (s *WeightSource) computeDenseQ4KTensorWork(info TensorInfo, canon string, cfg model.Config, w3Requested bool, loadOpts q4kLoadOptions, innerWorkers int, tw tensorWork) tensorWork {
	if (loadOpts.residentQ2KEmbedding || loadOpts.residentPQ2Embedding) && info.Name == "token_embd.weight" {
		shape, raw, ok := s.shapeAndBytesOrFail(info, &tw)
		if !ok {
			return tw
		}
		tw.acctType, tw.acctExpert, tw.acctBytes, tw.acctTensors, tw.acctResident = info.Type.String(), false, tensorOnDiskBytes(info), 1, true
		tw.pending = []pendingTensor{{q2kEmbed: true, residentType: info.Type, name: canon, shape: shape, raw: raw}}
		return tw
	}
	if loadOpts.residentTiedQ6KEmbedding && info.Name == "token_embd.weight" {
		shape, raw, ok := s.shapeAndBytesOrFail(info, &tw)
		if !ok {
			return tw
		}
		tw.acctType, tw.acctExpert, tw.acctBytes, tw.acctTensors, tw.acctResident = info.Type.String(), false, tensorOnDiskBytes(info), 1, true
		tw.pending = []pendingTensor{{tiedQ6KEmbed: true, name: canon, shape: shape, raw: raw}}
		return tw
	}
	if loadOpts.residentQ4KEmbedding && info.Name == "token_embd.weight" {
		shape, raw, ok := s.shapeAndBytesOrFail(info, &tw)
		if !ok {
			return tw
		}
		tw.acctType, tw.acctExpert, tw.acctBytes, tw.acctTensors, tw.acctResident = info.Type.String(), false, tensorOnDiskBytes(info), 1, true
		tw.pending = []pendingTensor{{q4kEmbed: true, name: canon, shape: shape, raw: raw}}
		return tw
	}
	if loadOpts.streamedDenseQ4K && !loadOpts.streamedDensePins(canon) &&
		info.Type == TensorQ4_K && model.ResidentQ4KEligible(cfg, canon) {
		return s.lazyDenseQ4KTensorWork(info, canon, tw.tickBytes)
	}
	if loadOpts.streamedDenseQ4K && !loadOpts.streamedDensePins(canon) && info.Type != TensorQ4_K &&
		denseKQuantRetained(loadOpts, info.Type) && lazyDenseKQuantBoundedEligible(cfg, info.Type, canon) {
		return s.lazyKQuantTensorWork(info, canon, tw.tickBytes)
	}
	shape, raw, ok := s.shapeAndBytesOrFail(info, &tw)
	if !ok {
		return tw
	}
	tw.acctType, tw.acctExpert, tw.acctBytes, tw.acctTensors = info.Type.String(), false, tensorOnDiskBytes(info), 1
	w3Eligible := info.Type == TensorIQ3_XXS && model.ResidentW3MLPEligible(cfg, canon)
	switch {
	case w3Eligible && w3Requested:
		tw.pending = []pendingTensor{{resident: true, residentType: info.Type, name: canon, shape: shape, raw: raw}}
		tw.acctResident = true
		return tw
	case info.Type == TensorIQ3_XXS && w3Requested:
		tw.err = fmt.Errorf("gguf: FAK_W3_MLP refuses IQ3_XXS tensor %s outside dense MLP W3 band", canon)
		return tw
	}
	if info.Type == TensorPQ2_0 && prismPQ2ResidentEligible(cfg, canon, loadOpts.prismGDNVGrouped) {
		normalized, err := normalizePrismPQ2Rows(canon, shape, raw, cfg)
		if err != nil {
			tw.err = err
			return tw
		}
		tw.pending = []pendingTensor{{resident: true, residentType: info.Type, name: canon, shape: shape, raw: normalized}}
		tw.acctResident = true
		return tw
	}
	if info.Type == TensorQ4_K && model.ResidentQ4KEligible(cfg, canon) {
		tw.pending = []pendingTensor{{resident: true, residentType: info.Type, name: canon, shape: shape, raw: raw}}
		tw.acctResident = true
		return tw
	}
	if qwen35TiledOutProjResident(cfg, canon, info.Type, shape, loadOpts) {
		tw.pending = []pendingTensor{{resident: true, tiledOutProj: true, residentType: info.Type, name: canon, shape: shape, raw: raw}}
		tw.acctResident = true
		return tw
	}
	if qwen35NativeRowResident(cfg, canon, info.Type, shape, loadOpts) {
		normalized, err := normalizeQwen35NativeRows(canon, shape, raw, cfg)
		if err != nil {
			tw.err = err
			return tw
		}
		deviceQK := qwen35DeviceQKNativeRow(cfg, canon, info.Type, shape, loadOpts)
		tw.pending = []pendingTensor{{resident: true, canonicalRows: true, deviceQKRows: deviceQK, residentType: info.Type, name: canon, shape: shape, raw: normalized}}
		tw.acctResident = true
		return tw
	}
	retainDenseKQuant := denseKQuantRetained(loadOpts, info.Type)
	if _, _, residentable := residentExpertBlockGeometry(info.Type); retainDenseKQuant && residentable &&
		info.Type != TensorQ4_K && !archUsesMLAMoELayout(cfg.ModelType) &&
		model.ResidentKQuantEligible(cfg, canon) {
		tw.pending = []pendingTensor{{resident: true, residentType: info.Type, name: canon, shape: shape, raw: raw}}
		tw.acctResident = true
		return tw
	}
	data, err := dequantF32Limited(info, raw, innerWorkers)
	if err != nil {
		tw.err = err
		return tw
	}
	if !(loadOpts.prismGDNVGrouped && strings.HasSuffix(canon, ".linear_attn.out_proj.weight")) {
		data, err = normalizeCanonicalTensorData(canon, data, cfg)
	}
	if err != nil {
		tw.err = err
		return tw
	}
	tw.pending = []pendingTensor{{resident: false, name: canon, shape: shape, f32: data}}
	return tw
}

var nativeIQComputeDtypes = []struct {
	t  TensorType
	dt compute.Dtype
}{
	{TensorIQ4_XS, compute.IQ4_XS},
	{TensorIQ3_XXS, compute.IQ3_XXS},
	{TensorIQ2_S, compute.IQ2_S},
	{TensorIQ3_S, compute.IQ3_S},
	{TensorIQ2_XXS, compute.IQ2_XXS},
	{TensorIQ2_XS, compute.IQ2_XS},
	{TensorIQ1_S, compute.IQ1_S},
}

// NativeIQResidentTypes returns the i-quant tensor types whose compute raw dtype the backend admits as a device weight.
func NativeIQResidentTypes(supports func(compute.Dtype) bool) []TensorType {
	var out []TensorType
	for _, e := range nativeIQComputeDtypes {
		if supports != nil && supports(e.dt) {
			out = append(out, e.t)
		}
	}
	return out
}
