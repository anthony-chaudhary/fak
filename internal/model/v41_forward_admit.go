package model

import (
	"errors"
	"fmt"
	"math"
	"sync/atomic"
	"unsafe"
)

func v41KVLoraRankReduced(cfg Config) int { return cfg.HeadDim }

func v41NumericalProfileAdmitted(cfg Config) error {
	if cfg.DeepSeekV41 == nil || cfg.DeepSeekV41.NumericalProfile == nil {
		return nil
	}
	return v41StageErr(v41StageAttention, -1,
		fmt.Errorf("%w: %w: explicit numerical semantics %q are not qualified",
			ErrV41ForwardStage, ErrV41NumericalProfile, cfg.DeepSeekV41.NumericalProfile.Semantics))
}

func v41ForwardGeometry(cfg Config) (bool, error) {
	if err := v41NumericalProfileAdmitted(cfg); err != nil {
		return false, err
	}
	m := cfg.DeepSeekV41
	if m == nil || m.Attention.HeadDim == 0 {
		return cfg.HeadDim == v41KVLoraRank, nil
	}
	attn := m.Attention
	if attn.HeadDim != cfg.HeadDim {
		reducedFixture := cfg.HeadDim != v41KVLoraRank && cfg.NumLayers < attn.NumLayers
		if !reducedFixture {
			return false, v41StageErr(v41StageAttention, -1,
				fmt.Errorf("%w: published V4.1 attention envelope declares head_dim=%d but config has %d and the decoder stack is not a narrowed fixture (layers %d vs %d)",
					ErrV41ForwardStage, attn.HeadDim, cfg.HeadDim, cfg.NumLayers, attn.NumLayers))
		}
		return cfg.HeadDim == v41KVLoraRank, nil
	}
	type axis struct {
		name      string
		got, want int
	}
	for _, a := range []axis{
		{"head_dim", cfg.HeadDim, v41KVLoraRank},
		{"num_hidden_layers", cfg.NumLayers, attn.NumLayers},
		{"hidden_size", cfg.HiddenSize, attn.HiddenSize},
		{"num_attention_heads", cfg.NumHeads, attn.NumHeads},
		{"num_key_value_heads", cfg.NumKVHeads, attn.NumKVHeads},
	} {
		if a.got != a.want {
			return false, v41StageErr(v41StageAttention, -1,
				fmt.Errorf("%w: published V4.1 attention envelope declares %s=%d but config has %d", ErrV41ForwardStage, a.name, a.want, a.got))
		}
	}
	return true, nil
}

func v41ForwardKVLatentRank(cfg Config) (int, error) {
	full, err := v41ForwardGeometry(cfg)
	if err != nil {
		return 0, err
	}
	if full {
		return v41KVLoraRank, nil
	}
	return v41KVLoraRankReduced(cfg), nil
}

// v41MHCMixWidth is the mHC coefficient-vector width for hc=4: (2+hc)*hc.
const v41MHCMixWidth = 24

func v41RouterConfigFullGeometry(cfg Config) (v41RouterConfig, error) {
	rc, err := v41RouterConfigFromConfig(cfg)
	if err != nil {
		return v41RouterConfig{}, v41StageErr(v41StageMoE, -1,
			fmt.Errorf("%w: published router envelope rejected: %w", ErrV41ForwardStage, err))
	}
	return rc, nil
}

func (m *Model) v41EngramForwardAdmitted() error {
	d41 := m.Cfg.DeepSeekV41
	if d41 == nil {
		return nil
	}
	for _, layer := range d41.EngramLayerIDs {
		if layer < 0 || layer >= m.Cfg.NumLayers {
			continue
		}
		stage := m.v41EngramStageFor()
		if stage == nil || stage.cacheIndex(layer) < 0 {
			return v41StageErr(v41StageEngram, layer,
				fmt.Errorf("%w: layer %d declares Engram but no packed-row source is wired", ErrV41NativeUnsupported, layer))
		}
		_, _, normCells, err := m.v41EngramProjectionDimensions(layer, stage)
		if err != nil {
			return err
		}
		unfolded := m.has(layerName(layer, "engram_q_norm.weight")) || m.has(layerName(layer, "engram_k_norm.weight"))
		folded := m.has(layerName(layer, v41EngramFoldedGateLeaf))
		switch {
		case folded && unfolded:
			return v41StageErr(v41StageEngram, layer, fmt.Errorf(
				"%w: Engram gate coefficients are ambiguous at layer %d: %s coexists with the unfolded q/k norms; exactly one form is admitted",
				ErrV41NativeUnsupported, layer, layerName(layer, v41EngramFoldedGateLeaf)))
		case folded:
			if err := m.v41AdmitCells(layerName(layer, v41EngramFoldedGateLeaf), v41StageEngram, layer, normCells); err != nil {
				return err
			}
		default:
			if err := m.v41AdmitCells(layerName(layer, "engram_q_norm.weight"), v41StageEngram, layer, normCells); err != nil {
				return err
			}
			if err := m.v41AdmitCells(layerName(layer, "engram_k_norm.weight"), v41StageEngram, layer, normCells); err != nil {
				return err
			}
		}
	}
	return nil
}

func (m *Model) v41CompressIndexForwardAdmitted() error {
	d41 := m.Cfg.DeepSeekV41
	if d41 == nil {
		for layer, ratio := range m.Cfg.CompressRatios {
			if layer >= m.Cfg.NumLayers {
				break
			}
			if ratio == 1 {
				return v41StageErr(v41StageCompress, layer,
					fmt.Errorf("%w: layer %d declares ratio-one compression but carries no V4.1 schedule metadata to source it", ErrV41ForwardStage, layer))
			}
		}
		return nil
	}
	cfg := m.Cfg
	if len(d41.CompressRatios) < cfg.NumLayers {
		return v41StageErr(v41StageCompress, len(d41.CompressRatios),
			fmt.Errorf("%w: compression schedule declares %d ratios but the model has %d layers", ErrV41ForwardStage, len(d41.CompressRatios), cfg.NumLayers))
	}
	H := cfg.HiddenSize
	roles := v41AttentionRoles(cfg)
	for layer := 0; layer < cfg.NumLayers; layer++ {
		ratio := d41.CompressRatios[layer]
		switch {
		case ratio < 0:
			return v41StageErr(v41StageCompress, layer,
				fmt.Errorf("%w: layer %d declares malformed compressor ratio %d", ErrV41ForwardStage, layer, ratio))
		case ratio > 0:
			if roles[layer] == V41AttentionRoleReader {
				continue // readers consume the source cache and own no compressor tensors
			}
			if err := m.v41AdmitCompressorProducer(layer, ratio); err != nil {
				return err
			}
		}
	}
	if err := v41ReaderSourceRatioAdmitted(cfg); err != nil {
		return err
	}
	indexHeads := cfg.IndexNHeads
	indexDim := cfg.IndexHeadDim
	for _, layer := range d41.IndexSourceLayerIDs {
		if layer < 0 || layer >= cfg.NumLayers {
			continue
		}
		if d41.CompressRatios[layer] == 0 {
			continue // window-only layers do not execute a declared indexer
		}
		if indexHeads <= 0 || indexDim <= 0 {
			return v41StageErr(v41StageIndexer, layer,
				fmt.Errorf("%w: layer %d declares a lightning-indexer source but the indexer geometry (nHeads=%d headDim=%d) is not declared", ErrV41ForwardStage, layer, indexHeads, indexDim))
		}
		if rd := cfg.QKRopeHeadDim; rd <= 0 || rd%2 != 0 || rd > indexDim {
			return v41StageErr(v41StageIndexer, layer,
				fmt.Errorf("%w: index rotary width %d must be positive, even and <= index head width %d", ErrV41ForwardStage, rd, indexDim))
		}
		wq := indexHeads * indexDim
		if err := m.v41AdmitShape(layerName(layer, "indexer.wq_b.weight"), v41StageIndexer, layer, wq, cfg.QLoraRank); err != nil {
			return err
		}
		plan, err := v41AttentionPlanFor(cfg, layer, roles)
		if err != nil {
			return err
		}
		if plan.Role == V41AttentionRoleReader {
			if !indexSourceAt(d41, plan.KVSourceLayer) {
				return v41StageErr(v41StageIndexer, layer,
					fmt.Errorf("%w: index-only layer %d requires keys owned by KV source %d", ErrV41ForwardStage, layer, plan.KVSourceLayer))
			}
		} else {
			if err := m.v41AdmitShape(layerName(layer, "indexer.wk.weight"), v41StageIndexer, layer, indexDim, v41CompressorWidth(cfg)); err != nil {
				return err
			}
			if err := m.v41AdmitShape(layerName(layer, "indexer.k_norm.weight"), v41StageIndexer, layer, indexDim); err != nil {
				return err
			}
		}
		if err := m.v41AdmitShape(layerName(layer, "indexer.weights_proj.weight"), v41StageIndexer, layer, indexHeads, H); err != nil {
			return err
		}
	}
	return nil
}

func v41CompressorWidth(cfg Config) int { return cfg.HeadDim }

func (m *Model) v41CompressedRows(l int, ratio int, kvRows [][]float32, inputs [][]float32) ([][]float32, error) {
	return m.v41CompressedRowsWithProjection(l, ratio, kvRows, inputs, nil)
}

func (m *Model) v41CompressedRowsWithProjection(l int, ratio int, kvRows [][]float32, inputs [][]float32, project v41DenseProjectionFunc) ([][]float32, error) {
	return m.v41CompressedRowsWithOperations(l, ratio, kvRows, inputs, project, nil)
}

func (m *Model) v41CompressedRowsWithOperations(l int, ratio int, kvRows [][]float32, inputs [][]float32, project v41DenseProjectionFunc, normalize v41CompressorNormFunc) ([][]float32, error) {
	return m.v41CompressedRowsWithDeviceOps(l, ratio, kvRows, inputs, project, normalize, nil)
}

func (m *Model) v41CompressedRowsWithDeviceOps(l int, ratio int, kvRows [][]float32, inputs [][]float32, project v41DenseProjectionFunc, normalize v41CompressorNormFunc, gatedPool v41CompressorPoolFunc) ([][]float32, error) {
	return m.v41CompressedRowsWithDeviceOpsObserved(l, ratio, kvRows, inputs, project, normalize, gatedPool, nil)
}

func (m *Model) v41CompressedRowsWithDeviceOpsObserved(l int, ratio int, kvRows [][]float32, inputs [][]float32, project v41DenseProjectionFunc, normalize v41CompressorNormFunc, gatedPool v41CompressorPoolFunc, observe func(string)) ([][]float32, error) {
	if ratio <= 0 {
		return kvRows, nil
	}
	cfg := m.Cfg
	width := v41CompressorWidth(cfg)
	H := cfg.HiddenSize
	normWeight := m.tensor(layerName(l, "attn.compressor.norm.weight"))
	eps := float32(cfg.RMSNormEps)
	pool, err := NewV41CompressorPool(ratio, width)
	if err != nil {
		return nil, v41StageErr(v41StageCompress, l, err)
	}
	if normalize != nil {
		pool.normalize = func(pooled, gain []float32, eps float32) ([]float32, error) {
			return normalize(l, pooled, gain, eps)
		}
	}
	pool.bindGatedPool(l, gatedPool)
	var out [][]float32
	for pos := range inputs {
		var in []float32
		if pos < len(inputs) {
			in = inputs[pos]
		}
		kv, err := m.v41ProjMatRowsWithProjection(l, "attn.compressor.wkv.weight", in, width, H, project)
		if err != nil {
			return nil, err
		}
		var score []float32
		if ratio > 1 {
			score, err = m.v41ProjMatRowsWithProjection(l, "attn.compressor.wgate.weight", in, width, H, project)
			if err != nil {
				return nil, err
			}
		}
		pooled, emitted, err := pool.pushNormalizedObserved(pos, kv, score, normWeight, eps, observe)
		if err != nil {
			return nil, v41StageErr(v41StageCompress, l, err)
		}
		if emitted {
			out = append(out, pooled)
		}
	}
	return out, nil
}

// v41KVSourceForwardAdmitted fails closed when the config declares a shared-KV
// source layer that lies WITHIN the model's decoder stack but whose shared state
// the reduced assembly cannot actually publish. As of #12896 the assembly DOES
// execute the shared KV/index schedule (v41_attention.go): a declared source
// pools its projected KV input through the CED/CSA2 compressor and publishes the
// rows, and a later reader resolves them. A source is therefore admitted only
// when it declares a compressed regime (ratio >= 1, so the compressor runs) and
// carries the compressor tensors it reads; a ratio-zero source has no compressed
// stream to publish, so it is refused rather than silently running a per-layer
// KV cache where the official model reuses a source layer's state.
// Declarations that only touch out-of-range layers stay admitted, which keeps the
// reduced oracle fixture runnable: it derives from the published 40-layer config
// but narrows NumLayers to 1, so every kv source ({2,8,14,20}) is unreachable.
func (m *Model) v41KVSourceForwardAdmitted() error {
	d41 := m.Cfg.DeepSeekV41
	if d41 == nil {
		return nil
	}
	cfg := m.Cfg
	for _, layer := range d41.KVSourceLayerIDs {
		if layer < 0 || layer >= cfg.NumLayers {
			continue
		}
		if !v41AttentionRatioImplemented(v41CompressRatioAt(cfg, layer)) {
			return v41StageErr(v41StageCompress, layer,
				fmt.Errorf("%w: layer %d declares a shared-KV source but its compress ratio %d is not an implemented variant", ErrV41ForwardStage, layer, v41CompressRatioAt(cfg, layer)))
		}
		if v41CompressRatioAt(cfg, layer) <= 0 {
			return v41StageErr(v41StageAttention, layer,
				fmt.Errorf("%w: layer %d declares a shared-KV source but has no compressed regime to publish", ErrV41ForwardStage, layer))
		}
		if err := m.v41AdmitCompressorProducer(layer, v41CompressRatioAt(cfg, layer)); err != nil {
			return err
		}
	}
	return nil
}

func v41ReaderSourceRatioAdmitted(cfg Config) error {
	roles := v41AttentionRoles(cfg)
	for layer := 0; layer < cfg.NumLayers; layer++ {
		if roles[layer] != V41AttentionRoleReader {
			continue
		}
		plan, err := v41AttentionPlanFor(cfg, layer, roles)
		if err != nil {
			return err
		}
		if source := v41CompressRatioAt(cfg, plan.KVSourceLayer); source != plan.Ratio {
			return v41StageErr(v41StageCompress, layer,
				fmt.Errorf("%w: layer %d compresses at ratio %d but reads KV source %d compressed at %d", ErrV41ForwardStage, layer, plan.Ratio, plan.KVSourceLayer, source))
		}
	}
	return nil
}

func (m *Model) v41AdmitCompressorProducer(layer, ratio int) error {
	H, width := m.Cfg.HiddenSize, v41CompressorWidth(m.Cfg)
	if err := m.v41AdmitShape(layerName(layer, "attn.compressor.wkv.weight"), v41StageCompress, layer, width, H); err != nil {
		return err
	}
	if ratio > 1 {
		if err := m.v41AdmitShape(layerName(layer, "attn.compressor.wgate.weight"), v41StageCompress, layer, width, H); err != nil {
			return err
		}
	}
	return m.v41AdmitShape(layerName(layer, "attn.compressor.norm.weight"), v41StageCompress, layer, width)
}

func v41CandidateSourceForwardAdmitted(cfg Config) error {
	_, err := v41CandidatePoolRows(cfg)
	return err
}

func v41CandidatePoolRows(cfg Config) (int, error) {
	m := cfg.DeepSeekV41
	if m == nil {
		return 0, nil
	}
	layer := m.CandidateSourceLayerID
	if layer < 0 || layer >= cfg.NumLayers {
		return 0, nil
	}
	rows, ok := checkedMulInt(m.CandidateTopKBlocks, m.CandidateBlockSize)
	if m.CandidateTopKBlocks <= 0 || m.CandidateBlockSize <= 0 || !ok {
		return 0, v41StageErr(v41StageIndexer, layer,
			fmt.Errorf("%w: layer %d declares a candidate source with malformed pool topk_blocks=%d block_size=%d", ErrV41ForwardStage, layer, m.CandidateTopKBlocks, m.CandidateBlockSize))
	}
	return rows, nil
}

func v41CandidatePoolCovers(cfg Config, positions int) error {
	bound, err := v41CandidatePoolRows(cfg)
	if err != nil || bound == 0 {
		return err
	}
	layer := cfg.DeepSeekV41.CandidateSourceLayerID
	rows := positions / maxInt(v41CompressRatioAt(cfg, layer), 1)
	if rows > bound {
		return v41StageErr(v41StageIndexer, layer,
			fmt.Errorf("%w: %d positions give candidate source %d %d compressed rows, past the %d its candidate pool selects in full", ErrV41ForwardStage, positions, layer, rows, bound))
	}
	return nil
}

func v41HCMultForwardAdmitted(cfg Config) error {
	m := cfg.DeepSeekV41
	if m == nil {
		return nil
	}
	if m.HCMult != 4 {
		return v41StageErr(v41StageMHC, -1,
			fmt.Errorf("%w: config declares mHC multiplicity %d but the reduced forward only executes the four-stream hc_mult=4 geometry", ErrV41ForwardStage, m.HCMult))
	}
	return nil
}

func v41RopeForwardAdmitted(cfg Config) error {
	for layer := 0; layer < cfg.NumLayers; layer++ {
		theta := v41RopeThetaForLayer(cfg, layer)
		if theta > 0 && !math.IsNaN(theta) && !math.IsInf(theta, 0) {
			continue
		}
		key := "rope_theta"
		if v41CompressRatioAt(cfg, layer) > 0 {
			key = "compress_rope_theta"
		}
		return v41StageErr(v41StageAttention, layer,
			fmt.Errorf("%w: layer %d requires finite positive %s, got %g", ErrV41ForwardStage, layer, key, theta))
	}
	return nil
}

func (m *Model) v41ForwardAdmitted() error {
	if m == nil {
		return v41StageErr(v41StageEmbedding, -1, fmt.Errorf("%w: nil model", ErrV41NativeUnsupported))
	}
	if !m.Cfg.IsDeepSeekV41() {
		return v41StageErr(v41StageEmbedding, -1,
			fmt.Errorf("%w: config is not DeepSeek V4.1", ErrV41ForwardStage))
	}
	if err := v41NumericalProfileAdmitted(m.Cfg); err != nil {
		return err
	}
	if len(m.manifest) == 0 {
		return v41StageErr(v41StageEmbedding, -1,
			fmt.Errorf("%w: reduced weights absent", ErrV41NativeUnsupported))
	}
	cfg := m.Cfg
	ep, owners, err := m.v41EPPlan()
	if err != nil {
		return err
	}
	expertLo, expertHi := 0, cfg.NumExperts
	if ep != nil {
		band := owners.Shards[m.epRank]
		expertLo, expertHi = band.Lo, band.Hi
	}
	if _, err := v41ForwardGeometry(cfg); err != nil {
		return err
	}
	if err := v41RopeForwardAdmitted(cfg); err != nil {
		return err
	}
	kvLatentRank, err := v41ForwardKVLatentRank(cfg)
	if err != nil {
		return err
	}
	if err := m.v41AdmitShape("model.embed_tokens.weight", v41StageEmbedding, -1, cfg.VocabSize, cfg.HiddenSize); err != nil {
		return err
	}
	if err := m.v41AdmitShape("model.norm.weight", v41StageFinalNorm, -1, cfg.HiddenSize); err != nil {
		return err
	}
	if !m.hasWeight("lm_head.weight") && !m.hasWeight("model.embed_tokens.weight") {
		return v41StageErr(v41StageHead, -1,
			fmt.Errorf("%w: no lm_head.weight and no tied embedding", ErrV41ForwardStage))
	}
	if err := m.v41AdmitShape(m.headName(), v41StageHead, -1, cfg.VocabSize, cfg.HiddenSize); err != nil {
		return err
	}
	if _, err := v41RouterConfigFullGeometry(cfg); err != nil {
		return err
	}
	if err := m.v41EngramForwardAdmitted(); err != nil {
		return err
	}
	if err := m.v41CompressIndexForwardAdmitted(); err != nil {
		return err
	}
	if err := m.v41KVSourceForwardAdmitted(); err != nil {
		return err
	}
	if err := v41CandidateSourceForwardAdmitted(cfg); err != nil {
		return err
	}
	if err := v41HCMultForwardAdmitted(cfg); err != nil {
		return err
	}
	if err := v41AttentionGeometryForwardAdmitted(cfg); err != nil {
		return err
	}
	H, hd, nH := cfg.HiddenSize, cfg.HeadDim, cfg.NumHeads
	qHeadDim := nH * hd
	oDim := cfg.OLoraRank * cfg.OGroups
	I := cfg.MoEIntermediateSize
	full, err := v41ForwardGeometry(cfg)
	if err != nil {
		return err
	}
	expertKey := m.v41ExpertAdmitKeyNow(expertLo, expertHi)
	last := (*v41ExpertAdmitKey)(atomic.LoadPointer(&m.v41ExpertsAdmitted))
	expertsAdmitted := last != nil && *last == expertKey
	for l := 0; l < cfg.NumLayers; l++ {
		if err := m.v41AdmitShape(m.v41LeafName(l, v41LeafAttnNorm), v41StageLayer, l, H); err != nil {
			return err
		}
		if err := m.v41AdmitShape(m.v41LeafName(l, v41LeafFFNNorm), v41StageLayer, l, H); err != nil {
			return err
		}
		if err := m.v41AdmitMHC(l); err != nil {
			return err
		}
		if err := m.v41AdmitShape(m.v41LeafName(l, v41LeafWQA), v41StageAttention, l, cfg.QLoraRank, H); err != nil {
			return err
		}
		if err := m.v41AdmitShape(m.v41LeafName(l, v41LeafWQB), v41StageAttention, l, qHeadDim, cfg.QLoraRank); err != nil {
			return err
		}
		if full {
			if err := m.v41AdmitShape(m.v41LeafName(l, v41LeafWQANorm), v41StageAttention, l, cfg.QLoraRank); err != nil {
				return err
			}
			if err := m.v41AdmitShape(m.v41LeafName(l, v41LeafKVNorm), v41StageAttention, l, kvLatentRank); err != nil {
				return err
			}
		}
		if err := m.v41AdmitShape(m.v41LeafName(l, v41LeafWKV), v41StageAttention, l, kvLatentRank, H); err != nil {
			return err
		}
		if err := m.v41AdmitGroupedWoA(l); err != nil {
			return err
		}
		if err := m.v41AdmitShape(m.v41LeafName(l, v41LeafWOB), v41StageAttention, l, H, oDim); err != nil {
			return err
		}
		if err := m.v41AdmitShape(m.v41LeafName(l, v41LeafAttnSink), v41StageAttention, l, nH); err != nil {
			return err
		}
		if err := m.v41AdmitShape(m.v41LeafName(l, v41LeafGate), v41StageMoE, l, cfg.NumExperts, H); err != nil {
			return err
		}
		if err := m.v41AdmitShape(m.v41LeafName(l, v41LeafGateBias), v41StageMoE, l, cfg.NumExperts); err != nil {
			return err
		}
		if err := m.v41AdmitShape(m.v41LeafName(l, v41LeafSharedW1), v41StageMoE, l, I, H); err != nil {
			return err
		}
		if err := m.v41AdmitShape(m.v41LeafName(l, v41LeafSharedW3), v41StageMoE, l, I, H); err != nil {
			return err
		}
		if err := m.v41AdmitShape(m.v41LeafName(l, v41LeafSharedW2), v41StageMoE, l, H, I); err != nil {
			return err
		}
		for e := expertLo; e < expertHi && !expertsAdmitted; e++ {
			stem := "ffn.experts." + itoa(e)
			if err := m.v41AdmitShape(layerName(l, stem+".w1.weight"), v41StageMoE, l, I, H); err != nil {
				return err
			}
			if err := m.v41AdmitShape(layerName(l, stem+".w3.weight"), v41StageMoE, l, I, H); err != nil {
				return err
			}
			if err := m.v41AdmitShape(layerName(l, stem+".w2.weight"), v41StageMoE, l, H, I); err != nil {
				return err
			}
		}
	}
	_ = hd
	if !expertsAdmitted {
		admitted := expertKey
		atomic.StorePointer(&m.v41ExpertsAdmitted, unsafe.Pointer(&admitted))
	}
	return nil
}

type v41ExpertAdmitKey struct {
	layers, hidden, inter, lo, hi             int
	manifest, q8w, q4w, q4kw, kqw, q2w, gptqw int
	expertCheckpoint                          *ExpertCheckpointTier
}

func (m *Model) v41ExpertAdmitKeyNow(lo, hi int) v41ExpertAdmitKey {
	return v41ExpertAdmitKey{
		layers: m.Cfg.NumLayers, hidden: m.Cfg.HiddenSize, inter: m.Cfg.MoEIntermediateSize, lo: lo, hi: hi,
		manifest: len(m.manifest), q8w: len(m.q8w), q4w: len(m.q4w), q4kw: len(m.q4kw),
		kqw: len(m.kqw), q2w: len(m.q2w), gptqw: len(m.gptqw), expertCheckpoint: m.expertCheckpoint,
	}
}

func (m *Model) v41AdmitMHC(l int) error {
	full, err := v41ForwardGeometry(m.Cfg)
	if err != nil {
		return err
	}
	if err := m.v41AdmitMHCNamed(l, "mhc.mixes.weight", "mhc.base", "mhc.scale", full); err != nil {
		return err
	}
	if full {
		return m.v41AdmitMHCNamed(l, "mhc.ffn_mixes.weight", "mhc.ffn_base", "mhc.ffn_scale", true)
	}
	return nil
}

// errV41MHCMixMissing distinguishes an absent mix from rejected geometry.
var errV41MHCMixMissing = errors.New("missing mHC mix tensor")

// v41MissingMHCMixError retains the missing name without parsing error text.
type v41MissingMHCMixError struct {
	Name string
}

func (e *v41MissingMHCMixError) Error() string { return "missing tensor " + e.Name }
func (e *v41MissingMHCMixError) Unwrap() error { return errV41MHCMixMissing }

func (m *Model) v41AdmitMHCNamed(l int, leaf, base, scale string, requireFlat bool) error {
	name := m.v41MHCName(l, leaf)
	_, manifestPresent := m.manifest[name]
	_, _, residentPresent := m.residentShape(name)
	if !manifestPresent && !residentPresent {
		return v41StageErr(v41StageMHC, l,
			fmt.Errorf("%w: %w", ErrV41ForwardStage, &v41MissingMHCMixError{Name: name}))
	}
	flat, _, ok := m.v41MHCWeightLayoutNamed(l, leaf)
	if !ok || (requireFlat && !flat) {
		return v41StageErr(v41StageMHC, l, fmt.Errorf("%w: tensor %s has no admitted mHC geometry (require flattened=%t)", ErrV41ForwardStage, name, requireFlat))
	}
	if err := m.v41AdmitShape(m.v41MHCName(l, base), v41StageMHC, l, v41MHCMixWidth); err != nil {
		return err
	}
	return m.v41AdmitShape(m.v41MHCName(l, scale), v41StageMHC, l, 3)
}

func (m *Model) v41AdmitGroupedWoA(l int) error {
	name := m.v41LeafName(l, v41LeafWOA)
	cfg := m.Cfg
	out, in, ok := m.residentShape(name)
	if !ok {
		return v41StageErr(v41StageAttention, l, fmt.Errorf("%w: missing tensor %s", ErrV41ForwardStage, name))
	}
	flatRows, flatCols := cfg.OLoraRank, cfg.NumHeads*cfg.HeadDim
	groupedRows := cfg.OGroups * cfg.OLoraRank
	groupedHeadsPerGroup := 0
	if cfg.OGroups > 0 && cfg.NumHeads%cfg.OGroups == 0 {
		groupedHeadsPerGroup = cfg.NumHeads / cfg.OGroups
	}
	groupedCols := groupedHeadsPerGroup * cfg.HeadDim
	switch {
	case out == flatRows && in == flatCols:
		return nil
	case groupedHeadsPerGroup > 0 && out == groupedRows && in == groupedCols:
		return nil
	default:
		return v41StageErr(v41StageAttention, l,
			fmt.Errorf("%w: tensor %s shape [%d %d], want [%d %d] (flat) or [%d %d] (grouped)",
				ErrV41ForwardStage, name, out, in, flatRows, flatCols, groupedRows, groupedCols))
	}
}

func (m *Model) v41AdmitShape(name string, stage v41ForwardStage, layer int, want ...int) error {
	if len(want) == 2 {
		out, in, ok := m.residentShape(name)
		if name == "model.embed_tokens.weight" {
			out, in, ok = m.v41HeadWeightShape(name)
		}
		if !ok {
			if m.expertCheckpoint.Has(name) {
				return nil
			}
			return v41StageErr(stage, layer, fmt.Errorf("%w: missing tensor %s", ErrV41ForwardStage, name))
		}
		if out != want[0] || in != want[1] {
			return v41StageErr(stage, layer,
				fmt.Errorf("%w: tensor %s shape [%d %d], want %v", ErrV41ForwardStage, name, out, in, append([]int(nil), want...)))
		}
		return nil
	}
	meta, ok := m.manifest[name]
	if !ok {
		return v41StageErr(stage, layer, fmt.Errorf("%w: missing tensor %s", ErrV41ForwardStage, name))
	}
	if len(meta.Shape) != len(want) {
		return v41StageErr(stage, layer,
			fmt.Errorf("%w: tensor %s rank %d, want %d", ErrV41ForwardStage, name, len(meta.Shape), len(want)))
	}
	for i := range want {
		if meta.Shape[i] != want[i] {
			return v41StageErr(stage, layer,
				fmt.Errorf("%w: tensor %s shape %v, want %v", ErrV41ForwardStage, name, meta.Shape, append([]int(nil), want...)))
		}
	}
	return nil
}

func (m *Model) v41AdmitCells(name string, stage v41ForwardStage, layer, cells int) error {
	meta, ok := m.manifest[name]
	if !ok {
		return v41StageErr(stage, layer, fmt.Errorf("%w: missing tensor %s", ErrV41ForwardStage, name))
	}
	got, sized := 1, len(meta.Shape) == 1 || len(meta.Shape) == 2
	for _, d := range meta.Shape {
		if got, ok = checkedMulInt(got, d); !ok || d <= 0 {
			sized = false
		}
	}
	if !sized || got != cells {
		return v41StageErr(stage, layer,
			fmt.Errorf("%w: tensor %s shape %v, want %d cells", ErrV41ForwardStage, name, meta.Shape, cells))
	}
	return nil
}

func v41OwnsCompressedRows(plan V41AttentionPlan) bool {
	return plan.Ratio > 0 && plan.Role != V41AttentionRoleReader
}

func (m *Model) v41CompressedReaderRows(plan V41AttentionPlan, registry *V41AttentionState, positions int) ([][]float32, [][]float32, error) {
	return m.v41CompressedReaderPublications(plan, registry, positions, true)
}

func (m *Model) v41CompressedReaderStepRows(plan V41AttentionPlan, registry *V41AttentionState, positions int) ([][]float32, [][]float32, error) {
	return m.v41CompressedReaderPublications(plan, registry, positions, false)
}

func (m *Model) v41CompressedReaderPublications(plan V41AttentionPlan, registry *V41AttentionState, positions int, copyPayload bool) ([][]float32, [][]float32, error) {
	if registry == nil || plan.KVSourceLayer < 0 || positions < 0 {
		return nil, nil, v41StageErr(v41StageAttention, plan.Layer,
			fmt.Errorf("%w: layer %d has no shared KV source state", ErrV41ForwardStage, plan.Layer))
	}
	groups := positions / plan.kvGroupSize(m.Cfg)
	rows, ok := registry.kvSourceRows(plan.KVSourceLayer, copyPayload)
	if len(rows) != groups || (groups > 0 && !ok) {
		return nil, nil, v41StageErr(v41StageAttention, plan.Layer,
			fmt.Errorf("%w: layer %d requires %d completed rows from KV source %d, got %d", ErrV41ForwardStage, plan.Layer, groups, plan.KVSourceLayer, len(rows)))
	}
	var keys [][]float32
	if indexSourceAt(m.Cfg.DeepSeekV41, plan.Layer) {
		keys, ok = registry.indexKeys(plan.KVSourceLayer, copyPayload)
		if len(keys) != groups || (groups > 0 && !ok) {
			return nil, nil, v41StageErr(v41StageIndexer, plan.Layer,
				fmt.Errorf("%w: index-only layer %d requires %d keys from KV source %d, got %d", ErrV41ForwardStage, plan.Layer, groups, plan.KVSourceLayer, len(keys)))
		}
	}
	return rows, keys, nil
}
