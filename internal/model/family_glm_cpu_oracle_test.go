package model

import (
	"encoding/binary"
	"math"
	"sort"
	"strconv"
	"strings"
	"testing"
)

var glmOracleIDs = []int{3, 17, 5, 23, 31, 2, 19, 11, 27}

type glmOracleSpec struct {
	layers                 int
	hidden                 int
	inter                  int
	vocab                  int
	heads                  int
	qLora                  int
	kvLora                 int
	qkNope                 int
	qkRope                 int
	vHead                  int
	idxHeads               int
	idxDim                 int
	topK                   int
	indexerTypes           []string
	ropeDenom              int
	theta                  float64
	outerEps               float32
	innerEps               float32
	attnScaleDenom         int
	idxScaleDenom          int
	weightDenom            int
	mlaRopeInterleaved     bool
	indexerRopeInterleaved bool
	attentionBias          bool
}

func glmOracleSpecFor(attentionBias bool) glmOracleSpec {
	return glmOracleSpec{
		layers:                 3,
		hidden:                 32,
		inter:                  40,
		vocab:                  37,
		heads:                  2,
		qLora:                  12,
		kvLora:                 8,
		qkNope:                 6,
		qkRope:                 4,
		vHead:                  14,
		idxHeads:               3,
		idxDim:                 8,
		topK:                   3,
		indexerTypes:           []string{"full", "shared", "full"},
		ropeDenom:              4, // qk_rope_head_dim (head_dim is 12 — deliberately different)
		theta:                  10000,
		outerEps:               1e-5,
		innerEps:               1e-6,
		attnScaleDenom:         10, // qk_nope_head_dim + qk_rope_head_dim
		idxScaleDenom:          8,  // index_head_dim
		weightDenom:            3,  // index_n_heads
		mlaRopeInterleaved:     true,
		indexerRopeInterleaved: false,
		attentionBias:          attentionBias,
	}
}

func (s glmOracleSpec) indexerKind(l int) string {
	if l < 0 || l >= len(s.indexerTypes) {
		return "full"
	}
	return s.indexerTypes[l]
}

func glmOracleCfg(attentionBias bool) Config {
	_ = attentionBias // the bias lineage changes the tensor roster, not the config axes
	return Config{
		HiddenSize:        32,
		NumLayers:         3,
		NumHeads:          2,
		NumKVHeads:        2,
		HeadDim:           12,
		IntermediateSize:  40,
		VocabSize:         37,
		ModelType:         "glm_moe_dsa",
		Architectures:     []string{"Glm5MoeDsaForCausalLM"},
		RMSNormEps:        1e-5,
		RopeTheta:         10000,
		QLoraRank:         12,
		KVLoraRank:        8,
		QKNopeHeadDim:     6,
		QKRopeHeadDim:     4,
		VHeadDim:          14,
		IndexNHeads:       3,
		IndexHeadDim:      8,
		IndexTopK:         3,
		IndexerTypes:      []string{"full", "shared", "full"},
		TieWordEmbeddings: false, // untied lm_head so the head is a distinct weight role
	}
}

func glmOracleFill(name string, next func() float32) float32 {
	switch {
	case strings.HasSuffix(name, ".bias"):
		return 0.1 + 0.25*next()
	case isCPUOracleNormWeight(name):
		return 1 + 0.25*next()
	}
	return synthMatmulFill(name, next)
}

func newGLMOracleModel(t *testing.T, attentionBias bool) *Model {
	t.Helper()
	cfg := glmOracleCfg(attentionBias)
	if err := cfg.deriveConfigAxes(configJSONHints{}); err != nil {
		t.Fatalf("deriveConfigAxes: %v", err)
	}
	nH := cfg.NumHeads
	H, I, V := cfg.HiddenSize, cfg.IntermediateSize, cfg.VocabSize
	qLora, kvLora := cfg.QLoraRank, cfg.KVLoraRank
	qkNope, qkRope, vHead := cfg.QKNopeHeadDim, cfg.QKRopeHeadDim, cfg.VHeadDim
	idxH, idxD := cfg.IndexNHeads, cfg.IndexHeadDim

	type ts = synthTensor
	tensors := []ts{{"model.embed_tokens.weight", []int{V, H}}}
	for l := 0; l < cfg.NumLayers; l++ {
		p := layerPrefix(l)
		tensors = append(tensors,
			ts{p + "input_layernorm.weight", []int{H}},
			ts{p + "self_attn.q_a_proj.weight", []int{qLora, H}},
			ts{p + "self_attn.q_a_layernorm.weight", []int{qLora}},
			ts{p + "self_attn.q_b_proj.weight", []int{nH * (qkNope + qkRope), qLora}},
			ts{p + "self_attn.kv_a_proj_with_mqa.weight", []int{kvLora + qkRope, H}},
			ts{p + "self_attn.kv_a_layernorm.weight", []int{kvLora}},
			ts{p + "self_attn.kv_b_proj.weight", []int{nH * (qkNope + vHead), kvLora}},
			ts{p + "self_attn.o_proj.weight", []int{H, nH * vHead}},
		)
		if attentionBias {
			tensors = append(tensors,
				ts{p + "self_attn.q_a_proj.bias", []int{qLora}},
				ts{p + "self_attn.kv_a_proj_with_mqa.bias", []int{kvLora + qkRope}},
				ts{p + "self_attn.o_proj.bias", []int{H}},
			)
		}
		if glmDsaIndexerKindForFixture(cfg, l) == "full" {
			tensors = append(tensors,
				ts{p + "self_attn.indexer.wq_b.weight", []int{idxH * idxD, qLora}},
				ts{p + "self_attn.indexer.wk.weight", []int{idxD, H}},
				ts{p + "self_attn.indexer.k_norm.weight", []int{idxD}},
				ts{p + "self_attn.indexer.k_norm.bias", []int{idxD}},
				ts{p + "self_attn.indexer.weights_proj.weight", []int{idxH, H}},
			)
		}
		tensors = append(tensors,
			ts{p + "post_attention_layernorm.weight", []int{H}},
			ts{p + "mlp.gate_proj.weight", []int{I, H}},
			ts{p + "mlp.up_proj.weight", []int{I, H}},
			ts{p + "mlp.down_proj.weight", []int{H, I}},
		)
	}
	tensors = append(tensors,
		ts{"model.norm.weight", []int{H}},
		ts{"lm_head.weight", []int{V, H}},
	)

	man, raw := synthBuildRaw(tensors, glmOracleFill)
	m, err := newModel(cfg, man, raw)
	if err != nil {
		t.Fatalf("newModel(glm_moe_dsa fixture): %v", err)
	}
	for name := range m.manifest {
		if strings.Contains(name, "mtp") || strings.Contains(name, "nextn") {
			t.Fatalf("fixture manifest carries an MTP tensor %q — it would change the path under test", name)
		}
	}
	return m
}

func glmDsaIndexerKindForFixture(cfg Config, l int) string {
	if l < 0 || l >= len(cfg.IndexerTypes) {
		return "full"
	}
	return cfg.IndexerTypes[l]
}

func glmOracleLayerNorm(x, w, b []float32, eps float32) []float32 {
	n := float32(len(x))
	var mean float32
	for _, v := range x {
		mean += v
	}
	mean /= n
	var ss float32
	for _, v := range x {
		d := v - mean
		ss += d * d
	}
	inv := float32(1.0 / math.Sqrt(float64(ss/n+eps)))
	out := make([]float32, len(x))
	for i, v := range x {
		out[i] = (v-mean)*inv*w[i] + b[i]
	}
	return out
}

func glmOracleInvFreq(j, denom int, theta float64) float64 {
	return 1.0 / math.Pow(theta, float64(2*j)/float64(denom))
}

func glmOracleInterleavedRope(x []float32, pos, denom int, theta float64) []float32 {
	half := len(x) / 2
	out := make([]float32, len(x))
	for j := 0; j < half; j++ {
		angle := float64(pos) * glmOracleInvFreq(j, denom, theta)
		c, s := float32(math.Cos(angle)), float32(math.Sin(angle))
		a, b := x[2*j], x[2*j+1]
		out[j] = a*c - b*s
		out[j+half] = b*c + a*s
	}
	return out
}

func glmOracleHalfRope(x []float32, pos, denom int, theta float64) {
	half := len(x) / 2
	for j := 0; j < half; j++ {
		angle := float64(pos) * glmOracleInvFreq(j, denom, theta)
		c, s := float32(math.Cos(angle)), float32(math.Sin(angle))
		a, b := x[j], x[j+half]
		x[j] = a*c - b*s
		x[j+half] = b*c + a*s
	}
}

func glmOracleRopeInto(x []float32, pos, denom int, theta float64, interleaved bool) []float32 {
	if interleaved {
		return glmOracleInterleavedRope(x, pos, denom, theta)
	}
	out := append([]float32(nil), x...)
	glmOracleHalfRope(out, pos, denom, theta)
	return out
}

func glmOracleDot32(a, b []float32) float32 {
	var s float32
	for i := range a {
		s += a[i] * b[i]
	}
	return s
}

func glmOracleDot64(a, b []float32) float64 {
	var s float64
	for i := range a {
		s += float64(a[i]) * float64(b[i])
	}
	return s
}

func glmOracleAddBias(y, b []float32) {
	if b == nil {
		return
	}
	for i := range y {
		y[i] += b[i]
	}
}

func glmOracleTopK(scores []float64, k int) ([]int, float64) {
	idx := make([]int, len(scores))
	for i := range idx {
		idx[i] = i
	}
	sort.SliceStable(idx, func(a, b int) bool {
		if scores[idx[a]] == scores[idx[b]] {
			return idx[a] < idx[b]
		}
		return scores[idx[a]] > scores[idx[b]]
	})
	n := k
	if n > len(idx) {
		n = len(idx)
	}
	margin := math.Inf(1)
	if n < len(idx) {
		margin = scores[idx[n-1]] - scores[idx[n]]
	}
	sel := append([]int(nil), idx[:n]...)
	sort.Ints(sel)
	return sel, margin
}

type glmOracleTrace struct {
	logits     [][]float32
	sel        [][][]int
	xn         [][][]float32
	dropped    int
	maxDropped int
	margin     float64
	maxScore   float64
}

func glmOracleReference(t *testing.T, m *Model, ids []int, sp glmOracleSpec) glmOracleTrace {
	t.Helper()
	tensor := func(name string) []float32 { return cpuOracleTensor(t, m, name) }

	seq := len(ids)
	H, I, V := sp.hidden, sp.inter, sp.vocab
	nH := sp.heads
	qkNope, qkRope, vHead := sp.qkNope, sp.qkRope, sp.vHead
	qkHead := qkNope + qkRope
	qLora, kvLora := sp.qLora, sp.kvLora
	idxH, idxD := sp.idxHeads, sp.idxDim

	attnScale := float32(1.0 / math.Sqrt(float64(sp.attnScaleDenom)))
	idxScale := 1.0 / math.Sqrt(float64(sp.idxScaleDenom))
	wScale := float32(1.0 / math.Sqrt(float64(sp.weightDenom)))

	embed := tensor("model.embed_tokens.weight")
	x := make([][]float32, seq)
	for p, id := range ids {
		x[p] = append([]float32(nil), embed[id*H:(id+1)*H]...)
	}

	tr := glmOracleTrace{
		sel:    make([][][]int, sp.layers),
		xn:     make([][][]float32, sp.layers),
		margin: math.Inf(1),
	}
	var shared [][]int

	for l := 0; l < sp.layers; l++ {
		lp := "model.layers." + strconv.Itoa(l) + "."
		ap := lp + "self_attn."

		inW := tensor(lp + "input_layernorm.weight")
		xn := make([][]float32, seq)
		for p := 0; p < seq; p++ {
			xn[p] = cpuOracleRMSNorm(x[p], inW, sp.outerEps)
		}
		tr.xn[l] = xn

		wqa := tensor(ap + "q_a_proj.weight")
		qaNorm := tensor(ap + "q_a_layernorm.weight")
		var qaBias []float32
		if sp.attentionBias {
			qaBias = tensor(ap + "q_a_proj.bias")
		}
		qLat := make([][]float32, seq)
		for p := 0; p < seq; p++ {
			r := cpuOracleMatVec(wqa, xn[p], qLora, H)
			glmOracleAddBias(r, qaBias)
			qLat[p] = cpuOracleRMSNorm(r, qaNorm, sp.innerEps)
		}

		var sel [][]int
		switch sp.indexerKind(l) {
		case "shared":
			if shared == nil {
				t.Fatalf("layer %d is a shared-indexer layer with no preceding full layer", l)
			}
			sel = make([][]int, seq)
			for p := range shared {
				sel[p] = append([]int(nil), shared[p]...)
			}
		case "full":
			wqb := tensor(ap + "indexer.wq_b.weight")
			wk := tensor(ap + "indexer.wk.weight")
			knW := tensor(ap + "indexer.k_norm.weight")
			knB := tensor(ap + "indexer.k_norm.bias")
			wproj := tensor(ap + "indexer.weights_proj.weight")

			iq := make([][][]float32, seq)
			ik := make([][]float32, seq)
			iw := make([][]float32, seq)
			for p := 0; p < seq; p++ {
				full := cpuOracleMatVec(wqb, qLat[p], idxH*idxD, qLora)
				iq[p] = make([][]float32, idxH)
				for h := 0; h < idxH; h++ {
					head := append([]float32(nil), full[h*idxD:(h+1)*idxD]...)
					copy(head[:qkRope], glmOracleRopeInto(head[:qkRope], p, sp.ropeDenom, sp.theta, sp.indexerRopeInterleaved))
					iq[p][h] = head
				}
				k := glmOracleLayerNorm(cpuOracleMatVec(wk, xn[p], idxD, H), knW, knB, sp.innerEps)
				copy(k[:qkRope], glmOracleRopeInto(k[:qkRope], p, sp.ropeDenom, sp.theta, sp.indexerRopeInterleaved))
				ik[p] = k
				w := cpuOracleMatVec(wproj, xn[p], idxH, H)
				for i := range w {
					w[i] *= wScale
				}
				iw[p] = w
			}

			sel = make([][]int, seq)
			for p := 0; p < seq; p++ {
				scores := make([]float64, p+1)
				for kp := 0; kp <= p; kp++ {
					var s float64
					for h := 0; h < idxH; h++ {
						d := glmOracleDot64(iq[p][h], ik[kp]) * idxScale
						if d < 0 {
							d = 0 // relu
						}
						s += float64(iw[p][h]) * d
					}
					scores[kp] = s
					if a := math.Abs(s); a > tr.maxScore {
						tr.maxScore = a
					}
				}
				var margin float64
				sel[p], margin = glmOracleTopK(scores, sp.topK)
				if margin < tr.margin {
					tr.margin = margin
				}
			}
			shared = sel
		default:
			t.Fatalf("layer %d has unknown indexer type %q", l, sp.indexerKind(l))
		}
		tr.sel[l] = sel
		for p := 0; p < seq; p++ {
			d := (p + 1) - len(sel[p])
			tr.dropped += d
			if d > tr.maxDropped {
				tr.maxDropped = d
			}
		}

		wqb2 := tensor(ap + "q_b_proj.weight")
		wkva := tensor(ap + "kv_a_proj_with_mqa.weight")
		kvaNorm := tensor(ap + "kv_a_layernorm.weight")
		wkvb := tensor(ap + "kv_b_proj.weight")
		wo := tensor(ap + "o_proj.weight")
		var kvaBias, oBias []float32
		if sp.attentionBias {
			kvaBias = tensor(ap + "kv_a_proj_with_mqa.bias")
			oBias = tensor(ap + "o_proj.bias")
		}

		q := make([][]float32, seq)  // [seq][nH*qkHead]
		kk := make([][]float32, seq) // [seq][nH*qkHead]
		vv := make([][]float32, seq) // [seq][nH*vHead]
		for p := 0; p < seq; p++ {
			qf := cpuOracleMatVec(wqb2, qLat[p], nH*qkHead, qLora)
			c := cpuOracleMatVec(wkva, xn[p], kvLora+qkRope, H)
			glmOracleAddBias(c, kvaBias)
			lat := cpuOracleRMSNorm(c[:kvLora], kvaNorm, sp.innerEps)
			kRot := glmOracleRopeInto(c[kvLora:], p, sp.ropeDenom, sp.theta, sp.mlaRopeInterleaved)
			kvf := cpuOracleMatVec(wkvb, lat, nH*(qkNope+vHead), kvLora)

			q[p] = make([]float32, nH*qkHead)
			kk[p] = make([]float32, nH*qkHead)
			vv[p] = make([]float32, nH*vHead)
			for h := 0; h < nH; h++ {
				qs := qf[h*qkHead : (h+1)*qkHead]
				copy(q[p][h*qkHead:], qs[:qkNope])
				copy(q[p][h*qkHead+qkNope:], glmOracleRopeInto(qs[qkNope:], p, sp.ropeDenom, sp.theta, sp.mlaRopeInterleaved))
				ks := kvf[h*(qkNope+vHead) : (h+1)*(qkNope+vHead)]
				copy(kk[p][h*qkHead:], ks[:qkNope])
				copy(kk[p][h*qkHead+qkNope:], kRot)
				copy(vv[p][h*vHead:], ks[qkNope:])
			}
		}

		attn := make([][]float32, seq)
		for p := 0; p < seq; p++ {
			cat := make([]float32, nH*vHead)
			for h := 0; h < nH; h++ {
				sc := make([]float32, len(sel[p]))
				for i, kp := range sel[p] {
					sc[i] = glmOracleDot32(q[p][h*qkHead:(h+1)*qkHead], kk[kp][h*qkHead:(h+1)*qkHead]) * attnScale
				}
				cpuOracleSoftmax(sc)
				for i, kp := range sel[p] {
					w := sc[i]
					for d := 0; d < vHead; d++ {
						cat[h*vHead+d] += w * vv[kp][h*vHead+d]
					}
				}
			}
			o := cpuOracleMatVec(wo, cat, H, nH*vHead)
			glmOracleAddBias(o, oBias)
			attn[p] = o
		}
		for p := 0; p < seq; p++ {
			for i := 0; i < H; i++ {
				x[p][i] += attn[p][i]
			}
		}

		pw := tensor(lp + "post_attention_layernorm.weight")
		wg := tensor(lp + "mlp.gate_proj.weight")
		wu := tensor(lp + "mlp.up_proj.weight")
		wd := tensor(lp + "mlp.down_proj.weight")
		for p := 0; p < seq; p++ {
			h2 := cpuOracleRMSNorm(x[p], pw, sp.outerEps)
			g := cpuOracleMatVec(wg, h2, I, H)
			u := cpuOracleMatVec(wu, h2, I, H)
			act := make([]float32, I)
			for i := 0; i < I; i++ {
				act[i] = cpuOracleSilu(g[i]) * u[i]
			}
			d := cpuOracleMatVec(wd, act, H, I)
			for i := 0; i < H; i++ {
				x[p][i] += d[i]
			}
		}
	}

	nw := tensor("model.norm.weight")
	head := tensor("lm_head.weight")
	tr.logits = make([][]float32, seq)
	for p := 0; p < seq; p++ {
		xf := cpuOracleRMSNorm(x[p], nw, sp.outerEps)
		tr.logits[p] = cpuOracleMatVec(head, xf, V, H)
	}
	return tr
}

func glmOracleAssertAxes(t *testing.T, cfg Config, sp glmOracleSpec) {
	t.Helper()
	if !cfg.isGLM() || !cfg.isGLMMoeDsa() || !cfg.usesMLAMoELayout() {
		t.Fatalf("fixture does not classify as GLM-MoE-DSA: isGLM=%v isGLMMoeDsa=%v usesMLAMoELayout=%v",
			cfg.isGLM(), cfg.isGLMMoeDsa(), cfg.usesMLAMoELayout())
	}
	if cfg.BlockTopology != PreNorm {
		t.Fatalf("glm derived topology = %v, want PreNorm (the reference hardcodes x += body(norm(x)))", cfg.BlockTopology)
	}
	for _, c := range []struct {
		name string
		got  int
		want int
	}{
		{"num_hidden_layers", cfg.NumLayers, sp.layers},
		{"hidden_size", cfg.HiddenSize, sp.hidden},
		{"intermediate_size", cfg.IntermediateSize, sp.inter},
		{"vocab_size", cfg.VocabSize, sp.vocab},
		{"num_attention_heads", cfg.NumHeads, sp.heads},
		{"q_lora_rank", cfg.QLoraRank, sp.qLora},
		{"kv_lora_rank", cfg.KVLoraRank, sp.kvLora},
		{"qk_nope_head_dim", cfg.QKNopeHeadDim, sp.qkNope},
		{"qk_rope_head_dim", cfg.QKRopeHeadDim, sp.qkRope},
		{"v_head_dim", cfg.VHeadDim, sp.vHead},
		{"index_n_heads", cfg.IndexNHeads, sp.idxHeads},
		{"index_head_dim", cfg.IndexHeadDim, sp.idxDim},
		{"index_topk", cfg.IndexTopK, sp.topK},
	} {
		if c.got != c.want {
			t.Fatalf("derived %s = %d, want %d (the reference hardcodes the published value)", c.name, c.got, c.want)
		}
	}
	if len(cfg.IndexerTypes) != len(sp.indexerTypes) {
		t.Fatalf("derived indexer_types length = %d, want %d", len(cfg.IndexerTypes), len(sp.indexerTypes))
	}
	for i := range sp.indexerTypes {
		if cfg.IndexerTypes[i] != sp.indexerTypes[i] {
			t.Fatalf("derived indexer_types[%d] = %q, want %q", i, cfg.IndexerTypes[i], sp.indexerTypes[i])
		}
	}
	if cfg.HeadDim == sp.ropeDenom {
		t.Fatalf("fixture head_dim == qk_rope_head_dim (%d): the inv_freq denominator axis is unobservable", cfg.HeadDim)
	}
	if cfg.HeadDim == sp.attnScaleDenom {
		t.Fatalf("fixture head_dim == qk_head_dim (%d): the attention-scale axis is unobservable", cfg.HeadDim)
	}
	if sp.vHead == sp.qkNope || sp.vHead == sp.attnScaleDenom {
		t.Fatalf("fixture v_head_dim (%d) collides with a q/k width: a kv_b_proj split conflation would cancel", sp.vHead)
	}
	if sp.idxDim == sp.attnScaleDenom || sp.idxDim == sp.vHead {
		t.Fatalf("fixture index_head_dim (%d) collides with an attention width: an indexer/attention conflation would cancel", sp.idxDim)
	}
	if sp.indexerKind(0) != "full" {
		t.Fatal("fixture layer 0 must be a full-indexer layer")
	}
	sharedSeen := false
	for l := 0; l < sp.layers; l++ {
		if sp.indexerKind(l) == "shared" {
			sharedSeen = true
		}
	}
	if !sharedSeen {
		t.Fatal("fixture has no shared-indexer layer: the IndexShare axis is unwitnessed")
	}
}

func glmOracleSelectionWitness(t *testing.T, m *Model, sp glmOracleSpec, tr glmOracleTrace, seq int) {
	t.Helper()
	H := sp.hidden
	for l := 0; l < sp.layers; l++ {
		if sp.indexerKind(l) != "full" {
			continue
		}
		flat := make([]float32, 0, seq*H)
		for _, row := range tr.xn[l] {
			flat = append(flat, row...)
		}
		got, ok := glmDsaTopKIndicesNormed(m, l, flat, seq)
		if !ok {
			t.Fatalf("layer %d: production glmDsaTopKIndicesNormed refused the fixture", l)
		}
		if len(got) != seq {
			t.Fatalf("layer %d: production returned %d selection rows, want %d", l, len(got), seq)
		}
		for p := 0; p < seq; p++ {
			asc := append([]int(nil), got[p]...)
			sort.Ints(asc)
			want := tr.sel[l][p]
			if len(asc) != len(want) {
				t.Fatalf("layer %d pos %d: production selected %d keys %v, reference selected %d keys %v",
					l, p, len(asc), asc, len(want), want)
			}
			for i := range asc {
				if asc[i] != want[i] {
					t.Fatalf("layer %d pos %d: production selected %v, reference selected %v", l, p, asc, want)
				}
			}
		}
	}
}

func runGLMDsaOracle(t *testing.T, attentionBias bool) {
	t.Helper()
	m := newGLMOracleModel(t, attentionBias)
	sp := glmOracleSpecFor(attentionBias)
	glmOracleAssertAxes(t, m.Cfg, sp)

	ids := glmOracleIDs
	if len(ids) <= sp.topK {
		t.Fatalf("prompt length %d <= index_topk %d: the sparse path would never prune and this oracle would be vacuous", len(ids), sp.topK)
	}
	tr := glmOracleReference(t, m, ids, sp)

	if tr.dropped == 0 {
		t.Fatalf("the DSA indexer pruned nothing (index_topk=%d, prompt=%d) — this oracle is vacuous for SparseAttn", sp.topK, len(ids))
	}
	if want := len(ids) - 1 - sp.topK; tr.maxDropped < want {
		t.Fatalf("largest per-query prune = %d keys, want >= %d (position %d has a %d-key causal prefix and keeps %d)",
			tr.maxDropped, want, len(ids)-1, len(ids), sp.topK)
	}
	if !(tr.margin > 1e-9) {
		t.Fatalf("top-k boundary margin = %.3e (max |score| %.3e): the selection is precision-fragile in this fixture", tr.margin, tr.maxScore)
	}
	t.Logf("DSA sparsity: %d causal keys pruned across the stack, max %d per query; top-k margin %.3e (max |score| %.3e)",
		tr.dropped, tr.maxDropped, tr.margin, tr.maxScore)

	glmOracleSelectionWitness(t, m, sp, tr, len(ids))

	act := m.Forward(ids)
	for p := range ids {
		if d := cpuOracleMaxAbsDiff(act.Logits[p], tr.logits[p]); d > cpuOracleTol {
			t.Errorf("Forward logits pos %d: max|delta| vs reference = %.3e (tol %.0e)", p, d, cpuOracleTol)
		}
	}

	s := m.NewSession()
	pf := s.Prefill(ids)
	if d := cpuOracleMaxAbsDiff(pf, tr.logits[len(ids)-1]); d > cpuOracleTol {
		t.Errorf("Prefill last logits: max|delta| vs reference = %.3e (tol %.0e)", d, cpuOracleTol)
	}
	next := 13
	st := s.Step(next)
	ext := glmOracleReference(t, m, append(append([]int(nil), ids...), next), sp)
	if d := cpuOracleMaxAbsDiff(st, ext.logits[len(ids)]); d > cpuOracleTol {
		t.Errorf("Step logits: max|delta| vs reference = %.3e (tol %.0e)", d, cpuOracleTol)
	}
}

func TestGLMDsaCPUNumericOracle(t *testing.T) {
	runGLMDsaOracle(t, false)
}

func TestGLMDsaCPUNumericOracleAttentionBias(t *testing.T) {
	runGLMDsaOracle(t, true)
}

func TestGLMDsaCPUNumericOracleSparsityIsLoadBearing(t *testing.T) {
	m := newGLMOracleModel(t, false)
	sp := glmOracleSpecFor(false)
	ids := glmOracleIDs

	dense := sp
	dense.topK = len(ids) // no pruning at any position
	denseTr := glmOracleReference(t, m, ids, dense)
	if denseTr.dropped != 0 {
		t.Fatalf("the dense control still pruned %d keys — it is not a dense control", denseTr.dropped)
	}

	act := m.Forward(ids)
	var worst float64
	for p := range ids {
		if d := cpuOracleMaxAbsDiff(act.Logits[p], denseTr.logits[p]); d > worst {
			worst = d
		}
	}
	if worst <= cpuOracleTol {
		t.Fatalf("production matches a DENSE-causal reference within %.3e (tol %.0e): the DSA sparse selection is not load-bearing in this fixture",
			worst, cpuOracleTol)
	}
	t.Logf("dense-control divergence: max|delta| = %.3e (sparsity is load-bearing)", worst)
}

func TestGLMDsaCPUNumericOracleIsSensitive(t *testing.T) {
	for _, tc := range []struct {
		name   string
		tensor string
		delta  float32
		elem   int
	}{
		{"embed_tokens", "model.embed_tokens.weight", 0.5, glmOracleIDs[0] * 32},
		{"input_layernorm", "model.layers.0.input_layernorm.weight", 0.5, 0},
		{"q_a_proj", "model.layers.0.self_attn.q_a_proj.weight", 0.5, 0},
		{"q_a_layernorm", "model.layers.0.self_attn.q_a_layernorm.weight", 0.5, 0},
		{"q_b_proj", "model.layers.0.self_attn.q_b_proj.weight", 0.5, 0},
		{"kv_a_proj_with_mqa", "model.layers.0.self_attn.kv_a_proj_with_mqa.weight", 0.5, 0},
		{"kv_a_layernorm", "model.layers.0.self_attn.kv_a_layernorm.weight", 0.5, 0},
		{"kv_b_proj", "model.layers.0.self_attn.kv_b_proj.weight", 0.5, 0},
		{"o_proj", "model.layers.0.self_attn.o_proj.weight", 0.5, 0},
		{"indexer_wq_b", "model.layers.0.self_attn.indexer.wq_b.weight", 5, 0},
		{"indexer_wk", "model.layers.0.self_attn.indexer.wk.weight", 5, 0},
		{"indexer_k_norm_weight", "model.layers.0.self_attn.indexer.k_norm.weight", 5, 0},
		{"indexer_k_norm_bias", "model.layers.0.self_attn.indexer.k_norm.bias", 5, 0},
		{"indexer_weights_proj", "model.layers.0.self_attn.indexer.weights_proj.weight", 5, 0},
		{"indexer_layer2_wq_b", "model.layers.2.self_attn.indexer.wq_b.weight", 5, 0},
		{"post_attention_layernorm", "model.layers.0.post_attention_layernorm.weight", 0.5, 0},
		{"mlp_gate_proj", "model.layers.0.mlp.gate_proj.weight", 0.5, 0},
		{"mlp_up_proj", "model.layers.0.mlp.up_proj.weight", 0.5, 0},
		{"mlp_down_proj", "model.layers.0.mlp.down_proj.weight", 0.5, 0},
		{"final_norm", "model.norm.weight", 0.5, 0},
		{"lm_head", "lm_head.weight", 0.5, 0},
	} {
		t.Run(tc.name, func(t *testing.T) {
			m := newGLMOracleModel(t, false)
			sp := glmOracleSpecFor(false)
			ids := glmOracleIDs
			ref := glmOracleReference(t, m, ids, sp)

			meta, ok := m.manifest[tc.tensor]
			if !ok {
				t.Fatalf("fixture tensor %q missing", tc.tensor)
			}
			at := meta.Offset + 4*tc.elem
			orig := math.Float32frombits(binary.LittleEndian.Uint32(m.raw[at:]))
			binary.LittleEndian.PutUint32(m.raw[at:], math.Float32bits(orig+tc.delta))

			act := m.Forward(ids)
			var worst float64
			for p := range ids {
				if d := cpuOracleMaxAbsDiff(act.Logits[p], ref.logits[p]); d > worst {
					worst = d
				}
			}
			if worst <= cpuOracleTol {
				t.Fatalf("perturbed fixture still within tolerance (max|delta|=%.3e) — the oracle is vacuous for this role", worst)
			}
		})
	}
}

func glmOracleAssertAxisLive(t *testing.T, m *Model, base [][]float32, mutated glmOracleSpec, label string) {
	t.Helper()
	got := glmOracleReference(t, m, glmOracleIDs, mutated)
	var worst float64
	for p := range base {
		if d := cpuOracleMaxAbsDiff(got.logits[p], base[p]); d > worst {
			worst = d
		}
	}
	if worst <= cpuOracleTol {
		t.Errorf("axis %q: mutating it moved the reference by only %.3e (<= tol %.0e) — this fixture does not witness it",
			label, worst, cpuOracleTol)
	}
}

func TestGLMDsaCPUNumericOracleAxesAreLive(t *testing.T) {
	m := newGLMOracleModel(t, false)
	sp := glmOracleSpecFor(false)
	base := glmOracleReference(t, m, glmOracleIDs, sp).logits

	wrongDenom := sp
	wrongDenom.ropeDenom = 12
	glmOracleAssertAxisLive(t, m, base, wrongDenom, "inv_freq denominator = qk_rope_head_dim (not head_dim)")

	wrongMLARope := sp
	wrongMLARope.mlaRopeInterleaved = false
	glmOracleAssertAxisLive(t, m, base, wrongMLARope, "MLA q_pe/k_pe use the INTERLEAVED rope")

	wrongIdxRope := sp
	wrongIdxRope.indexerRopeInterleaved = true
	glmOracleAssertAxisLive(t, m, base, wrongIdxRope, "indexer rope prefix uses plain rotate_half")

	noSparsity := sp
	noSparsity.topK = len(glmOracleIDs)
	glmOracleAssertAxisLive(t, m, base, noSparsity, "index_topk sparsity")

	wrongShare := sp
	wrongShare.indexerTypes = []string{"full", "shared", "shared"}
	glmOracleAssertAxisLive(t, m, base, wrongShare, "indexer_types band placement (layer 2 is full, not shared)")

	wrongScale := sp
	wrongScale.attnScaleDenom = 12
	glmOracleAssertAxisLive(t, m, base, wrongScale, "MLA softmax scale = (qk_nope+qk_rope)**-0.5")

	wrongTheta := sp
	wrongTheta.theta = 1e6
	glmOracleAssertAxisLive(t, m, base, wrongTheta, "rope_theta")

	tr := glmOracleReference(t, m, glmOracleIDs, sp)
	if !glmOracleSelEqual(tr.sel[0], tr.sel[1]) {
		t.Error("layer 1 (shared) did not reuse layer 0's selection — IndexShare is not wired")
	}
	if glmOracleSelEqual(tr.sel[0], tr.sel[2]) {
		t.Error("layer 2 (full) produced the SAME selection as layer 0 — shared and full are indistinguishable, so the IndexShare axis is unobservable in this fixture")
	}
}

func glmOracleSelEqual(a, b [][]int) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if len(a[i]) != len(b[i]) {
			return false
		}
		for j := range a[i] {
			if a[i][j] != b[i][j] {
				return false
			}
		}
	}
	return true
}
