package model

import (
	"encoding/binary"
	"encoding/json"
	"math"
	"testing"
)

type deepseekOracleSpec struct {
	qkNope, qkRope, vHead int
	qLora, kvLora         int
	theta                 float64

	scaleDim  int     // softmax_scale = scaleDim**-0.5; HF: q_head_dim = qkNope+qkRope
	ropeDenom int     // inv_freq[j] = theta^(-2j/ropeDenom); HF: qk_rope_head_dim
	innerEps  float32 // the MLA latent norms' eps; HF: DeepseekV2RMSNorm's 1e-6 default

	normQLatent  bool // HF true: q_a_layernorm between q_a_proj and q_b_proj
	normKVLatent bool // HF true: kv_a_layernorm BEFORE kv_b_proj, on the latent only
	ropeOnK      bool // HF true: k_pe is rotated too, not just q_pe
	ropeSliceAll bool // HF false: rotary touches the _pe slice ONLY, never _nope
	rotateHalf   bool // HF false: DeepSeek de-interleaves first, Llama does not
	kPEFirst     bool // HF false: the key head is [k_nope | k_pe], not [k_pe | k_nope]
	vFirst       bool // HF false: kv_b output splits as [k_nope | value], not [value | k_nope]
}

func deepseekOracleSpecFor(cfg Config) deepseekOracleSpec {
	return deepseekOracleSpec{
		qkNope: cfg.QKNopeHeadDim,
		qkRope: cfg.QKRopeHeadDim,
		vHead:  cfg.VHeadDim,
		qLora:  cfg.QLoraRank,
		kvLora: cfg.KVLoraRank,
		theta:  cfg.RopeTheta,

		scaleDim:  cfg.QKNopeHeadDim + cfg.QKRopeHeadDim, // HF: q_head_dim
		ropeDenom: cfg.QKRopeHeadDim,                     // HF: DeepseekV2RotaryEmbedding(dim=qk_rope_head_dim)
		innerEps:  1e-6,                                  // HF: DeepseekV2RMSNorm's default eps

		normQLatent:  true,
		normKVLatent: true,
		ropeOnK:      true,
		ropeSliceAll: false,
		rotateHalf:   false,
		kPEFirst:     false,
		vFirst:       false,
	}
}

func deepseekOracleCosSin(j, pos int, spec deepseekOracleSpec) (float32, float32) {
	angle := float64(pos) / math.Pow(spec.theta, float64(2*j)/float64(spec.ropeDenom))
	return float32(math.Cos(angle)), float32(math.Sin(angle))
}

func deepseekOracleRopePE(x []float32, pos int, spec deepseekOracleSpec) []float32 {
	half := len(x) / 2
	out := make([]float32, len(x))
	for j := 0; j < half; j++ {
		c, s := deepseekOracleCosSin(j, pos, spec)
		a, b := x[2*j], x[2*j+1]
		if spec.rotateHalf {
			a, b = x[j], x[j+half]
		}
		out[j] = a*c - b*s
		out[j+half] = b*c + a*s
	}
	return out
}

func deepseekOracleCfg() Config {
	return Config{
		HiddenSize:       24,
		NumLayers:        3,
		NumHeads:         3,
		NumKVHeads:       3,
		HeadDim:          20, // q_head_dim = qk_nope 12 + qk_rope 8
		IntermediateSize: 40,
		VocabSize:        53,
		ModelType:        "deepseek2",
		Architectures:    []string{"DeepseekV2ForCausalLM"},
		HiddenAct:        "silu",
		RMSNormEps:       1e-4,
		RopeTheta:        10000,
		EOSTokenID:       -1,

		QLoraRank:     16,
		KVLoraRank:    12,
		QKNopeHeadDim: 12,
		QKRopeHeadDim: 8,
		VHeadDim:      10,
		IndexNHeads:   0, // DeepSeek is GLM-MLA MINUS the DSA lightning indexer

		TieWordEmbeddings: false,
	}
}

func deepseekOracleTensors(cfg Config) []synthTensor {
	nH := cfg.NumHeads
	qkNope, qkRope, vHead := cfg.QKNopeHeadDim, cfg.QKRopeHeadDim, cfg.VHeadDim
	qkHead := qkNope + qkRope
	H, I, V := cfg.HiddenSize, cfg.IntermediateSize, cfg.VocabSize
	type ts = synthTensor
	out := []ts{
		{"model.embed_tokens.weight", []int{V, H}},
		{"lm_head.weight", []int{V, H}},
	}
	for l := 0; l < cfg.NumLayers; l++ {
		p := layerPrefix(l)
		ap := p + "self_attn."
		out = append(out,
			ts{p + "input_layernorm.weight", []int{H}},
			ts{ap + "q_a_proj.weight", []int{cfg.QLoraRank, H}},
			ts{ap + "q_a_layernorm.weight", []int{cfg.QLoraRank}},
			ts{ap + "q_b_proj.weight", []int{nH * qkHead, cfg.QLoraRank}},
			ts{ap + "kv_a_proj_with_mqa.weight", []int{cfg.KVLoraRank + qkRope, H}},
			ts{ap + "kv_a_layernorm.weight", []int{cfg.KVLoraRank}},
			ts{ap + "kv_b_proj.weight", []int{nH * (qkNope + vHead), cfg.KVLoraRank}},
			ts{ap + "o_proj.weight", []int{H, nH * vHead}},
			ts{p + "post_attention_layernorm.weight", []int{H}},
			ts{p + "mlp.gate_proj.weight", []int{I, H}},
			ts{p + "mlp.up_proj.weight", []int{I, H}},
			ts{p + "mlp.down_proj.weight", []int{H, I}},
		)
	}
	return append(out, ts{"model.norm.weight", []int{H}})
}

func newDeepSeekOracleModel(t *testing.T) (*Model, []byte) {
	t.Helper()
	cfg := deepseekOracleCfg()
	if err := cfg.deriveConfigAxes(configJSONHints{}); err != nil {
		t.Fatalf("deriveConfigAxes: %v", err)
	}
	man, raw := synthBuildRaw(deepseekOracleTensors(cfg), func(name string, next func() float32) float32 {
		if isCPUOracleNormWeight(name) {
			return 1 + 0.25*next() // distinct NON-UNIT gains, well-conditioned
		}
		return synthMatmulFill(name, next)
	})
	hf := append([]byte(nil), raw...)
	m, err := newHFCheckpointModel(cfg, man, raw)
	if err != nil {
		t.Fatalf("newHFCheckpointModel(deepseek fixture): %v", err)
	}
	return m, hf
}

func deepseekReference(t *testing.T, m *Model, hf []byte, ids []int, spec deepseekOracleSpec) [][]float32 {
	t.Helper()
	cfg := m.Cfg
	H, I, V := cfg.HiddenSize, cfg.IntermediateSize, cfg.VocabSize
	nH := cfg.NumHeads
	qkNope, qkRope, vHead := spec.qkNope, spec.qkRope, spec.vHead
	qkHead := qkNope + qkRope
	kvHead := qkNope + vHead
	qLora, kvLora := spec.qLora, spec.kvLora
	eps := float32(cfg.RMSNormEps) // the decoder-layer norms
	seq := len(ids)

	tensor := func(name string) []float32 {
		t.Helper()
		meta, ok := m.manifest[name]
		if !ok {
			t.Fatalf("fixture tensor %q missing from manifest", name)
		}
		n := meta.Nbytes / 4
		out := make([]float32, n)
		for i := 0; i < n; i++ {
			out[i] = math.Float32frombits(binary.LittleEndian.Uint32(hf[meta.Offset+i*4:]))
		}
		return out
	}

	embed := tensor("model.embed_tokens.weight")
	x := make([][]float32, seq)
	for tt, id := range ids {
		x[tt] = append([]float32(nil), embed[id*H:(id+1)*H]...)
	}

	for l := 0; l < cfg.NumLayers; l++ {
		p := layerPrefix(l)
		ap := p + "self_attn."
		inNorm := tensor(p + "input_layernorm.weight")
		wQA := tensor(ap + "q_a_proj.weight")
		qANorm := tensor(ap + "q_a_layernorm.weight")
		wQB := tensor(ap + "q_b_proj.weight")
		wKVA := tensor(ap + "kv_a_proj_with_mqa.weight")
		kvANorm := tensor(ap + "kv_a_layernorm.weight")
		wKVB := tensor(ap + "kv_b_proj.weight")
		wO := tensor(ap + "o_proj.weight")
		postNorm := tensor(p + "post_attention_layernorm.weight")
		wg := tensor(p + "mlp.gate_proj.weight")
		wu := tensor(p + "mlp.up_proj.weight")
		wd := tensor(p + "mlp.down_proj.weight")

		q := make([][]float32, seq)
		k := make([][]float32, seq)
		v := make([][]float32, seq)
		for tt := 0; tt < seq; tt++ {
			xn := cpuOracleRMSNorm(x[tt], inNorm, eps)

			qLatent := cpuOracleMatVec(wQA, xn, qLora, H)
			if spec.normQLatent {
				qLatent = cpuOracleRMSNorm(qLatent, qANorm, spec.innerEps)
			}
			qFull := cpuOracleMatVec(wQB, qLatent, nH*qkHead, qLora)

			ckv := cpuOracleMatVec(wKVA, xn, kvLora+qkRope, H)
			latent := append([]float32(nil), ckv[:kvLora]...)
			kPE := append([]float32(nil), ckv[kvLora:]...)
			if spec.normKVLatent {
				latent = cpuOracleRMSNorm(latent, kvANorm, spec.innerEps)
			}
			kv := cpuOracleMatVec(wKVB, latent, nH*kvHead, kvLora)

			kPERot := append([]float32(nil), kPE...)
			if spec.ropeOnK {
				kPERot = deepseekOracleRopePE(kPE, tt, spec)
			}

			q[tt] = make([]float32, nH*qkHead)
			k[tt] = make([]float32, nH*qkHead)
			v[tt] = make([]float32, nH*vHead)
			for h := 0; h < nH; h++ {
				qSrc := qFull[h*qkHead : (h+1)*qkHead]
				qDst := q[tt][h*qkHead : (h+1)*qkHead]
				kvSrc := kv[h*kvHead : (h+1)*kvHead]
				kDst := k[tt][h*qkHead : (h+1)*qkHead]

				kNope, vh := kvSrc[:qkNope], kvSrc[qkNope:]
				if spec.vFirst {
					vh, kNope = kvSrc[:vHead], kvSrc[vHead:]
				}

				switch {
				case spec.ropeSliceAll:
					copy(qDst, deepseekOracleRopePE(qSrc, tt, spec))
					full := make([]float32, qkHead)
					copy(full[:qkNope], kNope)
					copy(full[qkNope:], kPE)
					copy(kDst, deepseekOracleRopePE(full, tt, spec))
				case spec.kPEFirst:
					copy(qDst[:qkNope], qSrc[:qkNope])
					copy(qDst[qkNope:], deepseekOracleRopePE(qSrc[qkNope:], tt, spec))
					copy(kDst[:qkRope], kPERot)
					copy(kDst[qkRope:], kNope)
				default:
					copy(qDst[:qkNope], qSrc[:qkNope])
					copy(qDst[qkNope:], deepseekOracleRopePE(qSrc[qkNope:], tt, spec))
					copy(kDst[:qkNope], kNope)
					copy(kDst[qkNope:], kPERot)
				}
				copy(v[tt][h*vHead:(h+1)*vHead], vh)
			}
		}

		scale := float32(1.0 / math.Sqrt(float64(spec.scaleDim)))
		attnOut := make([][]float32, seq)
		for tt := 0; tt < seq; tt++ {
			concat := make([]float32, nH*vHead)
			for h := 0; h < nH; h++ {
				qh := q[tt][h*qkHead : (h+1)*qkHead]
				scores := make([]float32, tt+1)
				for j := 0; j <= tt; j++ {
					kh := k[j][h*qkHead : (h+1)*qkHead]
					var s float32
					for d := 0; d < qkHead; d++ {
						s += qh[d] * kh[d]
					}
					scores[j] = s * scale
				}
				cpuOracleSoftmax(scores)
				oh := concat[h*vHead : (h+1)*vHead]
				for j := 0; j <= tt; j++ {
					vh := v[j][h*vHead : (h+1)*vHead]
					for d := 0; d < vHead; d++ {
						oh[d] += scores[j] * vh[d]
					}
				}
			}
			attnOut[tt] = cpuOracleMatVec(wO, concat, H, nH*vHead)
		}
		for tt := 0; tt < seq; tt++ {
			for i := 0; i < H; i++ {
				x[tt][i] += attnOut[tt][i]
			}
		}

		for tt := 0; tt < seq; tt++ {
			xn := cpuOracleRMSNorm(x[tt], postNorm, eps)
			gate := cpuOracleMatVec(wg, xn, I, H)
			up := cpuOracleMatVec(wu, xn, I, H)
			for i := 0; i < I; i++ {
				gate[i] = cpuOracleSilu(gate[i]) * up[i]
			}
			down := cpuOracleMatVec(wd, gate, H, I)
			for i := 0; i < H; i++ {
				x[tt][i] += down[i]
			}
		}
	}

	norm := tensor("model.norm.weight")
	head := tensor("lm_head.weight") // untied on V2/V3
	logits := make([][]float32, seq)
	for tt := 0; tt < seq; tt++ {
		logits[tt] = cpuOracleMatVec(head, cpuOracleRMSNorm(x[tt], norm, eps), V, H)
	}
	return logits
}

var deepseekOracleIDs = []int{3, 17, 5, 23, 41, 2, 19}

func deepseekOracleAssertDerivedAxes(t *testing.T, cfg Config) {
	t.Helper()
	if !cfg.usesMLAMoELayout() {
		t.Fatal("deepseek2 derived usesMLAMoELayout() = false — the MLA forward would not run")
	}
	if cfg.isGLMMoeDsa() {
		t.Fatal("deepseek2 derived isGLMMoeDsa() = true — it must NOT take the DSA lightning-indexer branch")
	}
	if cfg.BlockTopology != PreNorm {
		t.Fatalf("deepseek2 derived topology = %v, want PreNorm (DeepseekV2DecoderLayer is the Llama sandwich)", cfg.BlockTopology)
	}
	if cfg.LayerNorm {
		t.Fatal("deepseek2 derived LayerNorm = true, want false (DeepseekV2RMSNorm has no mean subtraction)")
	}
	if cfg.DenseMLP {
		t.Fatal("deepseek2 derived DenseMLP = true, want false (DeepseekV2MLP is SwiGLU gate/up/down)")
	}
	if cfg.IsMoE() {
		t.Fatal("dense-MLA fixture derived IsMoE() = true — this fixture builds no expert tensors")
	}
	if got := cfg.invFreqDenom(); got != cfg.QKRopeHeadDim {
		t.Fatalf("deepseek2 invFreqDenom() = %d, want qk_rope_head_dim = %d", got, cfg.QKRopeHeadDim)
	}
	if got := cfg.ropeAttentionFactor(); got != 1 {
		t.Fatalf("deepseek2 ropeAttentionFactor() = %v, want 1 (no rope_scaling on this fixture)", got)
	}
	if cfg.HeadDim < cfg.QKRopeHeadDim {
		t.Fatalf("derived head_dim %d < qk_rope_head_dim %d: the rotary table cannot cover the pe slice",
			cfg.HeadDim, cfg.QKRopeHeadDim)
	}
}

func TestDeepSeekCPUNumericOracle(t *testing.T) {
	m, hf := newDeepSeekOracleModel(t)
	deepseekOracleAssertDerivedAxes(t, m.Cfg)

	ids := deepseekOracleIDs
	spec := deepseekOracleSpecFor(m.Cfg)
	ref := deepseekReference(t, m, hf, ids, spec)

	act := m.Forward(ids)
	for tt := range ids {
		if d := cpuOracleMaxAbsDiff(act.Logits[tt], ref[tt]); d > cpuOracleTol {
			t.Errorf("Forward logits pos %d: max|delta| vs reference = %.3e (tol %.0e)", tt, d, cpuOracleTol)
		}
	}

	s := m.NewSession()
	pf := s.Prefill(ids)
	if d := cpuOracleMaxAbsDiff(pf, ref[len(ids)-1]); d > cpuOracleTol {
		t.Errorf("Prefill last logits: max|delta| vs reference = %.3e (tol %.0e)", d, cpuOracleTol)
	}
	next := 11
	st := s.Step(next)
	extRef := deepseekReference(t, m, hf, append(append([]int(nil), ids...), next), spec)
	if d := cpuOracleMaxAbsDiff(st, extRef[len(ids)]); d > cpuOracleTol {
		t.Errorf("Step logits: max|delta| vs reference = %.3e (tol %.0e)", d, cpuOracleTol)
	}
}

func deepseekOracleAssertAxisLive(t *testing.T, m *Model, hf []byte, base [][]float32, wrong deepseekOracleSpec, axis string) {
	t.Helper()
	alt := deepseekReference(t, m, hf, deepseekOracleIDs, wrong)
	var worst float64
	for tt := range deepseekOracleIDs {
		if d := cpuOracleMaxAbsDiff(base[tt], alt[tt]); d > worst {
			worst = d
		}
	}
	if worst <= cpuOracleTol {
		t.Errorf("axis %q is inert in this fixture (max|delta| = %.3e <= tol %.0e): the oracle would stay green with that axis wrong",
			axis, worst, cpuOracleTol)
	}
}

func TestDeepSeekCPUNumericOracleAxesAreLive(t *testing.T) {
	m, hf := newDeepSeekOracleModel(t)
	spec := deepseekOracleSpecFor(m.Cfg)
	base := deepseekReference(t, m, hf, deepseekOracleIDs, spec)

	nopeOnly := spec
	nopeOnly.scaleDim = spec.qkNope
	deepseekOracleAssertAxisLive(t, m, hf, base, nopeOnly, "softmax_scale over qk_nope_head_dim only")

	ropeOnly := spec
	ropeOnly.scaleDim = spec.qkRope
	deepseekOracleAssertAxisLive(t, m, hf, base, ropeOnly, "softmax_scale over qk_rope_head_dim only")

	vScale := spec
	vScale.scaleDim = spec.vHead
	deepseekOracleAssertAxisLive(t, m, hf, base, vScale, "softmax_scale over v_head_dim")

	allRope := spec
	allRope.ropeSliceAll = true
	deepseekOracleAssertAxisLive(t, m, hf, base, allRope, "rotary confined to the _pe slice")

	noKRope := spec
	noKRope.ropeOnK = false
	deepseekOracleAssertAxisLive(t, m, hf, base, noKRope, "k_pe is rotated, not just q_pe")

	half := spec
	half.rotateHalf = true
	deepseekOracleAssertAxisLive(t, m, hf, base, half, "DeepSeek de-interleaving rotary vs Llama rotate_half")

	denom := spec
	denom.ropeDenom = spec.qkNope + spec.qkRope
	deepseekOracleAssertAxisLive(t, m, hf, base, denom, "inv_freq denominator qk_rope_head_dim vs q_head_dim")

	noQNorm := spec
	noQNorm.normQLatent = false
	deepseekOracleAssertAxisLive(t, m, hf, base, noQNorm, "q_a_layernorm between q_a_proj and q_b_proj")

	noKVNorm := spec
	noKVNorm.normKVLatent = false
	deepseekOracleAssertAxisLive(t, m, hf, base, noKVNorm, "kv_a_layernorm before kv_b_proj")

	kFirst := spec
	kFirst.kPEFirst = true
	deepseekOracleAssertAxisLive(t, m, hf, base, kFirst, "key head assembled as [k_nope | k_pe]")

	vFirst := spec
	vFirst.vFirst = true
	deepseekOracleAssertAxisLive(t, m, hf, base, vFirst, "kv_b output split as [k_nope | value]")

	cfgEps := spec
	cfgEps.innerEps = float32(m.Cfg.RMSNormEps)
	deepseekOracleAssertAxisLive(t, m, hf, base, cfgEps, "MLA latent-norm eps 1e-6 vs config rms_norm_eps")
}

func TestDeepSeekCPUNumericOracleIsSensitive(t *testing.T) {
	cfg := deepseekOracleCfg()
	qkNope, kvLora := cfg.QKNopeHeadDim, cfg.KVLoraRank
	H := cfg.HiddenSize

	for _, tc := range []struct {
		name   string
		tensor string
		elem   int // f32 index within the tensor
	}{
		{"input_layernorm", "model.layers.0.input_layernorm.weight", 0},
		{"post_attention_layernorm", "model.layers.0.post_attention_layernorm.weight", 0},
		{"final_norm", "model.norm.weight", 0},
		{"q_a_layernorm", "model.layers.0.self_attn.q_a_layernorm.weight", 0},
		{"kv_a_layernorm", "model.layers.0.self_attn.kv_a_layernorm.weight", 0},
		{"q_a_proj_down", "model.layers.0.self_attn.q_a_proj.weight", 0},
		{"q_b_proj_up_nope", "model.layers.0.self_attn.q_b_proj.weight", 0},
		{"q_b_proj_up_pe", "model.layers.0.self_attn.q_b_proj.weight", qkNope * cfg.QLoraRank},
		{"kv_a_proj_latent_rows", "model.layers.0.self_attn.kv_a_proj_with_mqa.weight", 0},
		{"kv_a_proj_k_pe_rows", "model.layers.0.self_attn.kv_a_proj_with_mqa.weight", kvLora * H},
		{"kv_b_proj_k_nope", "model.layers.0.self_attn.kv_b_proj.weight", 0},
		{"kv_b_proj_value", "model.layers.0.self_attn.kv_b_proj.weight", qkNope * kvLora},
		{"o_proj", "model.layers.0.self_attn.o_proj.weight", 0},
		{"mlp_down_proj", "model.layers.0.mlp.down_proj.weight", 0},
		{"lm_head", "lm_head.weight", 0},
		{"embed_tokens", "model.embed_tokens.weight", deepseekOracleIDs[0] * H},
	} {
		t.Run(tc.name, func(t *testing.T) {
			m, hf := newDeepSeekOracleModel(t)
			ids := deepseekOracleIDs
			ref := deepseekReference(t, m, hf, ids, deepseekOracleSpecFor(m.Cfg))

			meta, ok := m.manifest[tc.tensor]
			if !ok {
				t.Fatalf("fixture tensor %q missing", tc.tensor)
			}
			if tc.elem*4 >= meta.Nbytes {
				t.Fatalf("fixture tensor %q has %d f32 values, element %d is out of range", tc.tensor, meta.Nbytes/4, tc.elem)
			}
			off := meta.Offset + tc.elem*4
			orig := math.Float32frombits(binary.LittleEndian.Uint32(m.raw[off:]))
			binary.LittleEndian.PutUint32(m.raw[off:], math.Float32bits(orig+0.5))

			act := m.Forward(ids)
			var worst float64
			for tt := range ids {
				if d := cpuOracleMaxAbsDiff(act.Logits[tt], ref[tt]); d > worst {
					worst = d
				}
			}
			if worst <= cpuOracleTol {
				t.Fatalf("perturbed fixture still within tolerance (max|delta|=%.3e) — the oracle is vacuous", worst)
			}
		})
	}
}

func TestDeepSeekMLADerivedHeadDimCoversRopeSlice(t *testing.T) {
	const cfgJSON = `{
		"model_type": "deepseek2",
		"architectures": ["DeepseekV3ForCausalLM"],
		"hidden_size": 7168,
		"num_attention_heads": 128,
		"num_key_value_heads": 128,
		"num_hidden_layers": 61,
		"intermediate_size": 18432,
		"vocab_size": 129280,
		"rms_norm_eps": 1e-6,
		"rope_theta": 10000,
		"q_lora_rank": 1536,
		"kv_lora_rank": 512,
		"qk_nope_head_dim": 128,
		"qk_rope_head_dim": 64,
		"v_head_dim": 128
	}`

	var cfg Config
	if err := json.Unmarshal([]byte(cfgJSON), &cfg); err != nil {
		t.Fatalf("decode deepseek config: %v", err)
	}
	if !cfg.usesMLAMoELayout() {
		t.Fatal("fixture config does not take the MLA forward — the axis under test is unreachable")
	}

	wantHead := 128 + 64
	if cfg.HeadDim != wantHead {
		t.Errorf("derived head_dim = %d, want q_head_dim = qk_nope %d + qk_rope %d = %d "+
			"(hidden_size/num_heads = %d is not the MLA head width)",
			cfg.HeadDim, cfg.QKNopeHeadDim, cfg.QKRopeHeadDim, wantHead,
			cfg.HiddenSize/cfg.NumHeads)
	}

	inv := cachedInvFreq(cfg, 0)
	if need := cfg.QKRopeHeadDim / 2; len(inv) < need {
		t.Fatalf("rotary table has %d frequencies but the MLA rotary indexes %d of them "+
			"(qk_rope_head_dim %d / 2): glmDsaApplyInterleavedRoPE panics on the first token",
			len(inv), need, cfg.QKRopeHeadDim)
	}

	for j := 0; j < cfg.QKRopeHeadDim/2; j++ {
		want := 1.0 / math.Pow(cfg.RopeTheta, float64(2*j)/float64(cfg.QKRopeHeadDim))
		if math.Abs(inv[j]-want) > 1e-12*math.Max(1, math.Abs(want)) {
			t.Fatalf("inv_freq[%d] = %v, want theta^(-2j/qk_rope_head_dim) = %v", j, inv[j], want)
		}
	}
}
