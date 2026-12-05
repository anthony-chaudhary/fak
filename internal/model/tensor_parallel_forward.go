package model

import (
	"fmt"
	"os"

	"github.com/anthony-chaudhary/fak/internal/model/ffn"
)

type TPConfig struct {
	AttnRanks               int
	FFNRanks                int
	VocabRanks              int
	SequenceRanks           int
	Coll                    Collective
	SharedAttentionGeometry bool
}

func clampRanks(r, dim int) int {
	if r < 1 {
		return 1
	}
	if r > dim {
		return dim
	}
	return r
}

func (m *Model) sharedAttentionGeometry(capacity int) SharedAttentionShape {
	cfg := m.Cfg
	return SharedAttentionShape{
		QueryHeads: cfg.NumHeads,
		KVHeads:    cfg.NumKVHeads,
		HeadDim:    cfg.HeadDim,
		RotaryDim:  cfg.rotaryDim(),
		Capacity:   capacity,
	}
}

func (m *Model) forwardTPSupported() error {
	cfg := m.Cfg
	switch {
	case cfg.usesMLAMoELayout():
		return fmt.Errorf("model: ForwardTP does not yet shard the MLA+MoE layout (glm_moe_dsa / deepseek2 share a latent KV across heads — head-parallel TP is a separate sub-lever)")
	case cfg.IsMoE():
		return fmt.Errorf("model: ForwardTP does not yet shard MoE FFN (expert-parallel is a separate sub-lever)")
	case cfg.DenseMLP:
		return fmt.Errorf("model: ForwardTP shards dense SwiGLU FFN only (the DenseMLP activation-MLP is a later lever)")
	case cfg.BlockTopology == ParallelResidual:
		return fmt.Errorf("model: ForwardTP does not yet support the ParallelResidual topology (shared-norm two-branch residual is a later lever)")
	}
	for l := 0; l < cfg.NumLayers; l++ {
		if cfg.isLinearAttnLayer(l) {
			return fmt.Errorf("model: ForwardTP does not shard linear-attention layer %d (the GDN recurrence is a later lever)", l)
		}
	}
	return nil
}

var (
	tpAttnRequiredF32 = []string{"self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight"}
	tpFFNRequiredF32  = []string{"mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight"}
)

func (m *Model) requireTPResidentF32(l int, lever string, names ...string) error {
	for _, name := range names {
		if qualified := layerName(l, name); !m.has(qualified) {
			return fmt.Errorf("model: ForwardTP requires f32-resident %s (%s)", qualified, lever)
		}
	}
	return nil
}

func (m *Model) tpAttnBandPreProj(l int, xn [][]float32, rp rope, band attnHeadBand) ([][]float32, error) {
	cfg := m.Cfg
	H, hd := cfg.HiddenSize, cfg.HeadDim
	grp := cfg.GroupSize()
	seq := len(xn)
	attnCap := float32(cfg.AttnSoftcap)
	p := func(s string) string { return layerName(l, s) }

	if err := m.requireTPResidentF32(l, "quant-aware TP sharding is a later lever", tpAttnRequiredF32...); err != nil {
		return nil, err
	}
	qW := m.tensor(p("self_attn.q_proj.weight"))
	kW := m.tensor(p("self_attn.k_proj.weight"))
	vW := m.tensor(p("self_attn.v_proj.weight"))

	gated := cfg.AttnOutputGate
	bandNQ := band.QHi - band.QLo
	bandNKV := band.KVHi - band.KVLo

	// per-position q,k,v for the band, after projection (+ bias, + qk-norm, + RoPE).
	q := make([][]float32, seq) // [seq][bandNQ*hd]
	k := make([][]float32, seq) // [seq][bandNKV*hd]
	v := make([][]float32, seq)
	var gates [][]float32
	if gated {
		gates = make([][]float32, seq)
	}
	for t := 0; t < seq; t++ {
		x := xn[t]
		if gated {
			qf := matRows(shardWeightRows(qW, H, band.QLo*2*hd, band.QHi*2*hd), x, bandNQ*2*hd, H)
			q[t], gates[t] = splitPackedQueryGate(qf, bandNQ, hd)
		} else {
			q[t] = matRows(shardWeightRows(qW, H, band.QLo*hd, band.QHi*hd), x, bandNQ*hd, H)
		}
		k[t] = matRows(shardWeightRows(kW, H, band.KVLo*hd, band.KVHi*hd), x, bandNKV*hd, H)
		v[t] = matRows(shardWeightRows(vW, H, band.KVLo*hd, band.KVHi*hd), x, bandNKV*hd, H)
		m.tpApplyProjBiasBand(l, q[t], k[t], v[t], band, hd)
		m.tpApplyQKNormBand(l, q[t], k[t], bandNQ, bandNKV)
		if !cfg.Alibi {
			ropeRowQKInto(q[t], k[t], rp.cos[t], rp.sin[t], hd, bandNQ, bandNKV)
		}
	}

	W := cfg.windowForLayer(l)
	scale := cfg.attnScale()
	attnOut := make([][]float32, seq) // [seq][bandNQ*hd]
	for t := 0; t < seq; t++ {
		attnOut[t] = make([]float32, bandNQ*hd)
		lo := 0
		if W >= 0 {
			if lo = t - W + 1; lo < 0 {
				lo = 0
			}
		}
		for hl := 0; hl < bandNQ; hl++ {
			gh := band.QLo + hl           // global query head
			localKV := gh/grp - band.KVLo // local kv-head index within this band
			qh := q[t][hl*hd : (hl+1)*hd]
			scores := make([]float32, t+1-lo)
			for j := lo; j <= t; j++ {
				kh := k[j][localKV*hd : (localKV+1)*hd]
				scores[j-lo] = dot(qh, kh)*scale + cfg.alibiScoreBias(gh, j, seq)
			}
			softcapInPlace(scores, attnCap)
			m.softmaxAttentionScores(l, gh, scores)
			o := attnOut[t][hl*hd : (hl+1)*hd]
			for j := lo; j <= t; j++ {
				vh := v[j][localKV*hd : (localKV+1)*hd]
				w := scores[j-lo]
				saxpy(o, vh, w)
			}
		}
		if gated {
			gt := gates[t]
			for i := 0; i < bandNQ*hd; i++ {
				attnOut[t][i] *= sigmoidf(gt[i])
			}
		}
	}
	return attnOut, nil
}

func (m *Model) tpApplyProjBiasBand(l int, q, k, v []float32, band attnHeadBand, hd int) {
	p := func(s string) string { return layerName(l, s) }
	addBand := func(y []float32, name string, headLo int) {
		if !m.has(name) {
			return
		}
		b := m.tensor(name)
		off := headLo * hd
		for i := range y {
			y[i] += b[off+i]
		}
	}
	addBand(q, p("self_attn.q_proj.bias"), band.QLo)
	addBand(k, p("self_attn.k_proj.bias"), band.KVLo)
	addBand(v, p("self_attn.v_proj.bias"), band.KVLo)
}

func (m *Model) tpApplyQKNormBand(l int, q, k []float32, bandNQ, bandNKV int) {
	cfg := m.Cfg
	if !cfg.QKNorm {
		return
	}
	p := func(s string) string { return layerName(l, s) }
	eps := cfg.qkNormEps()
	applyQKNormCfg(q, m.tensor(p("self_attn.q_norm.weight")), bandNQ, cfg.HeadDim, eps, cfg)
	applyQKNormCfg(k, m.tensor(p("self_attn.k_norm.weight")), bandNKV, cfg.HeadDim, eps, cfg)
}

func (m *Model) tpAttnLayerPartials(l int, xn [][]float32, rp rope, plan TPPlan) ([][][]float32, error) {
	if err := plan.Validate(); err != nil {
		return nil, err
	}
	cfg := m.Cfg
	H, hd := cfg.HiddenSize, cfg.HeadDim
	nH, nKV := cfg.NumHeads, cfg.NumKVHeads
	grp := cfg.GroupSize()
	if plan.Dim != nKV {
		return nil, fmt.Errorf("model: tpAttnLayer plan.Dim = %d, want nKV = %d (shard whole KV-head groups)", plan.Dim, nKV)
	}
	oName := layerName(l, "self_attn.o_proj.weight")
	if !m.has(oName) {
		return nil, fmt.Errorf("model: ForwardTP requires f32-resident %s (quant-aware TP sharding is a later lever)", oName)
	}
	oW := m.tensor(oName) // [hidden, nH*hd]
	qHeadDim := nH * hd
	seq := len(xn)
	rankPartials := make([][][]float32, len(plan.Shards))
	for r, s := range plan.Shards {
		band := attnBandForShard(s, grp)
		attnOut, err := m.tpAttnBandPreProj(l, xn, rp, band)
		if err != nil {
			return nil, err
		}
		oCols := shardWeightColumns(oW, H, qHeadDim, band.QLo*hd, band.QHi*hd)
		bandW := (band.QHi - band.QLo) * hd
		part := make([][]float32, seq)
		for t := 0; t < seq; t++ {
			part[t] = matRows(oCols, attnOut[t], H, bandW)
		}
		rankPartials[r] = part
	}
	return rankPartials, nil
}

func (m *Model) tpAttnLayer(l int, xn [][]float32, rp rope, plan TPPlan, coll Collective) ([][]float32, error) {
	parts, err := m.tpAttnLayerPartials(l, xn, rp, plan)
	if err != nil {
		return nil, err
	}
	if coll == nil {
		coll = LocalCollective{}
	}
	return m.tpReduceWithBias(parts, coll, layerName(l, "self_attn.o_proj.bias"))
}

func (m *Model) tpAttnLayerReference(l int, xn [][]float32, rp rope, plan TPPlan) ([][]float32, error) {
	parts, err := m.tpAttnLayerPartials(l, xn, rp, plan)
	if err != nil {
		return nil, err
	}
	return m.tpReduceRefWithBias(parts, layerName(l, "self_attn.o_proj.bias")), nil
}

func (m *Model) tpFFNLayerPartials(l int, xn [][]float32, plan TPPlan) ([][][]float32, error) {
	if err := plan.Validate(); err != nil {
		return nil, err
	}
	cfg := m.Cfg
	H, I := cfg.HiddenSize, cfg.IntermediateSize
	if plan.Dim != I {
		return nil, fmt.Errorf("model: tpFFNLayer plan.Dim = %d, want intermediate = %d", plan.Dim, I)
	}
	p := func(s string) string { return layerName(l, s) }
	if err := m.requireTPResidentF32(l, "dense SwiGLU TP only; quant/MoE TP are later levers", tpFFNRequiredF32...); err != nil {
		return nil, err
	}
	gateW := m.tensor(p("mlp.gate_proj.weight")) // [I,H]
	upW := m.tensor(p("mlp.up_proj.weight"))     // [I,H]
	downW := m.tensor(p("mlp.down_proj.weight")) // [H,I]
	gBias := m.tensorOptional(p("mlp.gate_proj.bias"))
	uBias := m.tensorOptional(p("mlp.up_proj.bias"))
	seq := len(xn)
	rankPartials := make([][][]float32, len(plan.Shards))
	for r, s := range plan.Shards {
		lo, w := s.Lo, s.Width()
		gSlice := shardWeightRows(gateW, H, s.Lo, s.Hi)
		uSlice := shardWeightRows(upW, H, s.Lo, s.Hi)
		downSlice := shardWeightColumns(downW, H, I, s.Lo, s.Hi)
		part := make([][]float32, seq)
		for t := 0; t < seq; t++ {
			g := matRows(gSlice, xn[t], w, H)
			u := matRows(uSlice, xn[t], w, H)
			if gBias != nil {
				for i := 0; i < w; i++ {
					g[i] += gBias[lo+i]
				}
			}
			if uBias != nil {
				for i := 0; i < w; i++ {
					u[i] += uBias[lo+i]
				}
			}
			if err := ffn.ApplyInPlace(g, u, func(v float32) float32 { return act(v, cfg) }); err != nil {
				panic(err)
			}
			part[t] = matRows(downSlice, g, H, w)
		}
		rankPartials[r] = part
	}
	return rankPartials, nil
}

func (m *Model) tpFFNLayer(l int, xn [][]float32, plan TPPlan, coll Collective) ([][]float32, error) {
	parts, err := m.tpFFNLayerPartials(l, xn, plan)
	if err != nil {
		return nil, err
	}
	if coll == nil {
		coll = LocalCollective{}
	}
	return m.tpReduceWithBias(parts, coll, layerName(l, "mlp.down_proj.bias"))
}

func (m *Model) tpFFNLayerReference(l int, xn [][]float32, plan TPPlan) ([][]float32, error) {
	parts, err := m.tpFFNLayerPartials(l, xn, plan)
	if err != nil {
		return nil, err
	}
	return m.tpReduceRefWithBias(parts, layerName(l, "mlp.down_proj.bias")), nil
}

func (m *Model) tpReduceWithBias(parts [][][]float32, coll Collective, biasName string) ([][]float32, error) {
	if len(parts) == 0 {
		return nil, fmt.Errorf("model: tp reduce got no rank partials")
	}
	seq := len(parts[0])
	out := make([][]float32, seq)
	for t := 0; t < seq; t++ {
		col := make([][]float32, len(parts))
		for r := range parts {
			col[r] = parts[r][t]
		}
		reduced, err := coll.AllReduceSum(col)
		if err != nil {
			return nil, fmt.Errorf("model: tp AllReduce at position %d: %w", t, err)
		}
		m.addBiasIfPresent(reduced, biasName)
		out[t] = reduced
	}
	return out, nil
}

func (m *Model) tpReduceRefWithBias(parts [][][]float32, biasName string) [][]float32 {
	seq := len(parts[0])
	out := make([][]float32, seq)
	for t := 0; t < seq; t++ {
		col := make([][]float32, len(parts))
		for r := range parts {
			col[r] = parts[r][t]
		}
		reduced := sumPartialsRankOrder(col)
		m.addBiasIfPresent(reduced, biasName)
		out[t] = reduced
	}
	return out
}

func zeroRows(seq, width int) [][]float32 {
	out := make([][]float32, seq)
	for t := range out {
		out[t] = make([]float32, width)
	}
	return out
}

func guardedSublayer(subErr *error, seq, width int, run func([][]float32) ([][]float32, error)) func([][]float32) [][]float32 {
	return func(xn [][]float32) [][]float32 {
		if *subErr != nil {
			return zeroRows(seq, width)
		}
		out, err := run(xn)
		if err != nil {
			*subErr = err
			return zeroRows(seq, width)
		}
		return out
	}
}

func (m *Model) ForwardTP(ids []int, tp TPConfig) (*Activations, error) {
	if err := m.forwardTPSupported(); err != nil {
		return nil, err
	}
	cfg := m.Cfg
	H := cfg.HiddenSize
	eps := float32(cfg.RMSNormEps)
	seq := len(ids)
	coll := tp.Coll
	if coll == nil {
		coll = LocalCollective{}
	}
	if tp.SharedAttentionGeometry || os.Getenv("FAK_MODEL_SHARED_ATTN_GEOM") == "1" {
		if err := m.sharedAttentionGeometry(seq).Validate(); err != nil {
			return nil, err
		}
	}
	attnPlan, err := NewTPPlan(cfg.NumKVHeads, clampRanks(tp.AttnRanks, cfg.NumKVHeads))
	if err != nil {
		return nil, fmt.Errorf("model: ForwardTP attention plan: %w", err)
	}
	ffnPlan, err := NewTPPlan(cfg.IntermediateSize, clampRanks(tp.FFNRanks, cfg.IntermediateSize))
	if err != nil {
		return nil, fmt.Errorf("model: ForwardTP ffn plan: %w", err)
	}
	vocabRanks := clampRanks(tp.VocabRanks, cfg.VocabSize)
	var vocabPlan TPPlan
	if vocabRanks > 1 {
		vp, err := tpVocabPlan(cfg, vocabRanks)
		if err != nil {
			return nil, fmt.Errorf("model: ForwardTP vocab plan: %w", err)
		}
		if err := m.requireTPVocabResidentF32(); err != nil {
			return nil, err
		}
		if err := m.requireTPHeadResidentF32(); err != nil {
			return nil, err
		}
		for _, id := range ids {
			if id < 0 || id >= cfg.VocabSize {
				return nil, fmt.Errorf("model: ForwardTP token id %d outside [0,%d) (the vocab-parallel lookup refuses out-of-range ids instead of zero-filling them)", id, cfg.VocabSize)
			}
		}
		vocabPlan = vp
	}
	vocabParallel := len(vocabPlan.Shards) > 0

	var x [][]float32
	if vocabParallel {
		x, err = m.tpEmbedLayer(ids, vocabPlan, coll)
		if err != nil {
			return nil, fmt.Errorf("model: ForwardTP vocab-parallel embedding: %w", err)
		}
	} else {
		x = m.embedBand(ids)
	}
	act := &Activations{Seq: seq, Hidden: [][]float32{flatten(x)}}

	spRanks := clampRanks(tp.SequenceRanks, seq)
	spArmed := spRanks > 1
	var spPlan TPPlan
	if spArmed {
		if err := spTopologySupported(cfg.BlockTopology); err != nil {
			return nil, err
		}
		sp, err := NewTPPlan(seq, spRanks)
		if err != nil {
			return nil, fmt.Errorf("model: ForwardTP sequence plan: %w", err)
		}
		spPlan = sp
	}

	var xFinal [][]float32
	if spArmed {
		xFinal, err = m.forwardTPSP(x, spPlan, attnPlan, ffnPlan, coll, act)
		if err != nil {
			return nil, err
		}
	} else {
		var subErr error
		for l := 0; l < cfg.NumLayers; l++ {
			rp := newRopeForLayer(cfg, l, seq)
			attnSub := guardedSublayer(&subErr, seq, H, func(xn [][]float32) ([][]float32, error) {
				return m.tpAttnLayer(l, xn, rp, attnPlan, coll)
			})
			mlpSub := guardedSublayer(&subErr, seq, H, func(xn [][]float32) ([][]float32, error) {
				return m.tpFFNLayer(l, xn, ffnPlan, coll)
			})
			composeSeqSublayer(cfg.BlockTopology, x, m.attentionNorms(l), eps, cfg, attnSub)
			composeSeqSublayer(cfg.BlockTopology, x, m.mlpNorms(l), eps, cfg, mlpSub)
			if subErr != nil {
				return nil, subErr
			}
			act.Hidden = append(act.Hidden, flatten(x))
		}
		xFinal = x
	}

	if vocabParallel {
		logits, err := m.tpHeadLogits(xFinal, vocabPlan, coll)
		if err != nil {
			return nil, fmt.Errorf("model: ForwardTP vocab-parallel head: %w", err)
		}
		act.Logits = logits
	} else {
		m.fillSeqLogits(act, xFinal)
	}
	return act, nil
}
