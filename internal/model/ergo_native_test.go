package model

import (
	"encoding/json"
	"errors"
	"math"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/model/ffn"
)

const ergoTinyConfigJSON = `{
  "architectures": ["ErgoForCausalLM"],
  "model_type": "ergo",
  "hidden_size": 16,
  "num_hidden_layers": 4,
  "num_attention_heads": 4,
  "num_kv_attention_heads": 2,
  "head_dim": 4,
  "global_attention_every_n_layers": 4,
  "local_attention_window": 3,
  "first_dense_intermediate_size": 24,
  "num_dense_blocks": 1,
  "num_experts": 8,
  "num_experts_per_tok": 2,
  "moe_intermediate_size": 8,
  "shared_expert_intermediate_size": 12,
  "moe_routing_method": "sigmoid_topk",
  "moe_routed_scaling_factor": 2.8284271247461903,
  "moe_expert_output_rms_norm": true,
  "hidden_act": "relu2",
  "rms_norm_eps": 1e-6,
  "rope_theta": 10000.0,
  "vocab_size": 32
}`

func ergoTinyConfig(t *testing.T) Config {
	t.Helper()
	var cfg Config
	if err := json.Unmarshal([]byte(ergoTinyConfigJSON), &cfg); err != nil {
		t.Fatalf("json.Unmarshal(ergoTinyConfigJSON): %v", err)
	}
	return cfg
}

// fak-test:runtime fast est=1ms
func TestErgoNoPEAndSWAPerLayerAxes(t *testing.T) {
	cfg := ergoTinyConfig(t)
	if cfg.BlockTopology != SandwichNorm || !cfg.QKNorm {
		t.Fatalf("BlockTopology=%v QKNorm=%v, want SandwichNorm/true", cfg.BlockTopology, cfg.QKNorm)
	}
	if len(cfg.NoPELayers) != 4 {
		t.Fatalf("NoPELayers len = %d, want 4", len(cfg.NoPELayers))
	}
	for l := 0; l < 4; l++ {
		global := l == 3
		if cfg.layerIsNoPE(l) != global {
			t.Fatalf("layer %d: layerIsNoPE=%v, want %v", l, cfg.layerIsNoPE(l), global)
		}
		wantWin := 3
		if global {
			wantWin = -1
		}
		if got := cfg.windowForLayer(l); got != wantWin {
			t.Fatalf("layer %d: window=%d, want %d", l, got, wantWin)
		}
		wantRope := 4
		if global {
			wantRope = 0
		}
		if got := cfg.ropeDimForLayer(l); got != wantRope {
			t.Fatalf("layer %d: ropeDimForLayer=%d, want %d", l, got, wantRope)
		}
		cos, sin := ropeRowForLayer(cfg, l, 7)
		identity := true
		for j := range cos {
			if cos[j] != 1 || sin[j] != 0 {
				identity = false
			}
		}
		if identity != global {
			t.Fatalf("layer %d pos 7: identity rotation=%v, want %v (cos=%v sin=%v)", l, identity, global, cos, sin)
		}
	}

	plain := Config{HeadDim: 4, NumHeads: 1, NumKVHeads: 1, NumLayers: 2, RopeTheta: 10000,
		RopeDimPerLayer: []int{0, 0}, RopeThetaPerLayer: []float64{0, 0}}
	if got := plain.ropeDimForLayer(1); got != 4 {
		t.Fatalf("plain ropeDimForLayer(1) = %d, want default 4", got)
	}
	if _, sin := ropeRowForLayer(plain, 1, 7); sin[0] == 0 {
		t.Fatal("plain config without NoPELayers must still rotate")
	}
}

// fak-test:runtime fast est=1ms
func TestErgoClassifyForwardPathAdmitsNative(t *testing.T) {
	cfg := ergoTinyConfig(t)
	kind, err := ClassifyForwardPath(cfg, nil)
	if err != nil || kind != ForwardErgo {
		t.Fatalf("ClassifyForwardPath(ergo) = (%q, %v), want (%q, nil)", kind, err, ForwardErgo)
	}
	if err := refuseUnsupportedHybridArch(cfg, nil); err != nil {
		t.Fatalf("refuseUnsupportedHybridArch(ergo) = %v, want nil", err)
	}
	bad := cfg
	bad.MoERoutingMethod = "softmax_topk"
	_, err = ClassifyForwardPath(bad, nil)
	var unsupported *UnsupportedErgoExecutionError
	if !errors.As(err, &unsupported) {
		t.Fatalf("ClassifyForwardPath(ergo softmax) err = %T (%v), want *UnsupportedErgoExecutionError", err, err)
	}
}

// fak-test:runtime fast est=1ms
func TestErgoRoutedExpertNamesRecognized(t *testing.T) {
	cfg := ergoTinyConfig(t)
	for _, name := range []string{expertName(1, 3, "up_proj.weight"), expertName(1, 3, "down_proj.weight")} {
		if !isRoutedExpertWeight(name) || !hostOffloadWeight(name) || !isQuantWeight(name) {
			t.Fatalf("%s: routed=%v offload=%v quant=%v, want all true", name, isRoutedExpertWeight(name), hostOffloadWeight(name), isQuantWeight(name))
		}
	}
	for _, name := range []string{layerName(1, ErgoExpertOutputNormSuffix), layerName(1, ErgoSharedOutputNormSuffix), layerName(1, ErgoRouterBiasSuffix)} {
		if isRoutedExpertWeight(name) || isQuantWeight(name) {
			t.Fatalf("%s must stay resident f32 (routed=%v quant=%v)", name, isRoutedExpertWeight(name), isQuantWeight(name))
		}
	}
	if !isSharedExpertWeight(layerName(1, "mlp.shared_experts.up_proj.weight")) {
		t.Fatal("Ergo shared expert up_proj not recognized as shared expert weight")
	}
	got := routedExpertProjSuffixes(cfg)
	if len(got) != 2 || got[0] != "up_proj.weight" || got[1] != "down_proj.weight" {
		t.Fatalf("routedExpertProjSuffixes(ergo) = %v, want [up_proj.weight down_proj.weight]", got)
	}
	if probe := expertRingProbeName(cfg, 2, 5); probe != expertName(2, 5, "up_proj.weight") {
		t.Fatalf("expertRingProbeName(ergo) = %q", probe)
	}
	if len(routedExpertProjSuffixes(Config{})) != 3 {
		t.Fatal("gated experts must keep gate/up/down ring staging")
	}
}

// fak-test:runtime fast est=5ms
func TestErgoMoERoutingMatchesReference(t *testing.T) {
	cfg := ergoTinyConfig(t)
	m := NewSyntheticErgo(cfg)
	H, E := cfg.HiddenSize, cfg.NumExperts
	const layer = 1
	if _, ok := m.ffnForLayer(0).(ergoDenseFFN); !ok {
		t.Fatalf("layer 0 ffn = %T, want ergoDenseFFN", m.ffnForLayer(0))
	}
	if _, ok := m.ffnForLayer(layer).(ergoMoEFFN); !ok {
		t.Fatalf("layer 1 ffn = %T, want ergoMoEFFN", m.ffnForLayer(layer))
	}
	norms := m.tensor(layerName(layer, ErgoExpertOutputNormSuffix))
	p := ErgoMoELayerParams{
		HiddenSize: H, NumExperts: E, TopK: cfg.NumExpertsPerTok,
		MoEIntermediateSize: cfg.MoEIntermediateSize, SharedIntermediateSize: cfg.SharedIntermediateSize,
		RoutedScalingFactor: cfg.ergoRoutedScale(), RMSNormEps: float32(cfg.RMSNormEps),
		WRouter:              m.tensor(routerName(layer)),
		EScoreCorrectionBias: m.tensor(layerName(layer, ErgoRouterBiasSuffix)),
		SharedUpProj:         m.tensor(layerName(layer, "mlp.shared_experts.up_proj.weight")),
		SharedDownProj:       m.tensor(layerName(layer, "mlp.shared_experts.down_proj.weight")),
		SharedNormWeight:     m.tensor(layerName(layer, ErgoSharedOutputNormSuffix)),
	}
	for e := 0; e < E; e++ {
		p.ExpertUpProj = append(p.ExpertUpProj, m.tensor(expertName(layer, e, "up_proj.weight")))
		p.ExpertDownProj = append(p.ExpertDownProj, m.tensor(expertName(layer, e, "down_proj.weight")))
		p.ExpertOutputNormWeights = append(p.ExpertOutputNormWeights, norms[e*H:(e+1)*H])
	}
	for trial := 0; trial < 6; trial++ {
		x := make([]float32, H)
		for i := range x {
			x[i] = float32(math.Sin(float64(trial*31+i*7))) * 1.5
		}
		want, err := ErgoMoELayerForward(x, p)
		if err != nil {
			t.Fatalf("ErgoMoELayerForward: %v", err)
		}
		got := ergoMoEFFN{}.apply(m, layer, x, residentKernel{m})
		ergoAssertClose(t, "moe trial", got, want, 1e-5)

		route, err := ErgoSigmoidTopKRoute(x, p.WRouter, p.EScoreCorrectionBias, E, cfg.NumExpertsPerTok, cfg.ergoRoutedScale())
		if err != nil {
			t.Fatal(err)
		}
		picks := ergoRoute(m, layer, x, residentKernel{m})
		var sum float32
		for i, pk := range picks {
			if pk.expert != route.ExpertIndices[i] || math.Abs(float64(pk.weight-route.Weights[i])) > 1e-6 {
				t.Fatalf("trial %d pick %d = %+v, want expert %d weight %v", trial, i, pk, route.ExpertIndices[i], route.Weights[i])
			}
			sum += pk.weight
		}
		if math.Abs(float64(sum-cfg.ergoRoutedScale())) > 1e-4 {
			t.Fatalf("trial %d routed weights sum %v, want expert_weights_scale %v", trial, sum, cfg.ergoRoutedScale())
		}
	}
}

// fak-test:runtime fast est=1ms
func TestErgoRouteBiasSelectsButDoesNotWeight(t *testing.T) {
	logits := []float32{2, 1, 0, -1}
	bias := []float32{0, 0, 5, 0}
	res, err := ErgoSigmoidTopKRouteLogits(logits, bias, 2, 1)
	if err != nil {
		t.Fatal(err)
	}
	if res.ExpertIndices[0] != 2 || res.ExpertIndices[1] != 0 {
		t.Fatalf("selection = %v, want [2 0]", res.ExpertIndices)
	}
	s2 := 1 / (1 + math.Exp(0))
	s0 := 1 / (1 + math.Exp(-2))
	if math.Abs(float64(res.Weights[0])-s2/(s2+s0)) > 1e-6 || math.Abs(float64(res.Weights[1])-s0/(s2+s0)) > 1e-6 {
		t.Fatalf("weights = %v, want unbiased normalized sigmoid [%v %v]", res.Weights, s2/(s2+s0), s0/(s2+s0))
	}
}

// fak-test:runtime fast est=20ms
func TestErgoForwardMatchesReferenceGraph(t *testing.T) {
	cfg := ergoTinyConfig(t)
	m := NewSyntheticErgo(cfg)
	ids := []int{3, 17, 5, 29, 11, 2, 8}
	want := ergoReferenceLogits(t, m, ids)
	act := m.Forward(ids)
	for pos := range ids {
		ergoAssertClose(t, "forward logits", act.Logits[pos], want[pos], 2e-4)
	}
}

// fak-test:runtime fast est=20ms
func TestErgoSessionPrefillStepMatchesReferenceGraph(t *testing.T) {
	cfg := ergoTinyConfig(t)
	m := NewSyntheticErgo(cfg)
	ids := []int{3, 17, 5, 29, 11, 2, 8}
	want := ergoReferenceLogits(t, m, ids)

	s := m.NewSession()
	got := s.Prefill(ids[:4])
	ergoAssertClose(t, "prefill logits", got, want[3], 2e-4)
	for pos := 4; pos < len(ids); pos++ {
		got = s.Step(ids[pos])
		ergoAssertClose(t, "step logits", got, want[pos], 2e-4)
	}
	if s.Cache.Len() != len(ids) {
		t.Fatalf("cache len = %d, want %d", s.Cache.Len(), len(ids))
	}
}

func ergoAssertClose(t *testing.T, what string, got, want []float32, tol float64) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s: len %d, want %d", what, len(got), len(want))
	}
	for i := range got {
		if d := math.Abs(float64(got[i] - want[i])); d > tol*math.Max(1, math.Abs(float64(want[i]))) || math.IsNaN(float64(got[i])) {
			t.Fatalf("%s[%d] = %v, want %v (|d|=%g)", what, i, got[i], want[i], d)
		}
	}
}

func ergoReferenceLogits(t *testing.T, m *Model, ids []int) [][]float32 {
	t.Helper()
	cfg := m.Cfg
	H, nH, nKV, hd := cfg.HiddenSize, cfg.NumHeads, cfg.NumKVHeads, cfg.HeadDim
	eps := float32(cfg.RMSNormEps)
	T := len(ids)
	get := func(l int, s string) []float32 { return m.tensor(layerName(l, s)) }
	rms := func(x, w []float32) []float32 {
		var ss float64
		for _, v := range x {
			ss += float64(v) * float64(v)
		}
		inv := 1 / math.Sqrt(ss/float64(len(x))+float64(eps))
		out := make([]float32, len(x))
		for i, v := range x {
			out[i] = float32(float64(v)*inv) * w[i]
		}
		return out
	}
	mv := func(w, x []float32, out, in int) []float32 {
		y := make([]float32, out)
		for o := 0; o < out; o++ {
			var s float64
			for i := 0; i < in; i++ {
				s += float64(w[o*in+i]) * float64(x[i])
			}
			y[o] = float32(s)
		}
		return y
	}
	rope := func(v []float32, pos int) {
		half := hd / 2
		for h := 0; h < len(v)/hd; h++ {
			hv := v[h*hd : (h+1)*hd]
			for j := 0; j < half; j++ {
				ang := float64(pos) * math.Pow(cfg.RopeTheta, -float64(2*j)/float64(hd))
				c, s := float32(math.Cos(ang)), float32(math.Sin(ang))
				a, b := hv[j], hv[j+half]
				hv[j] = a*c - b*s
				hv[j+half] = b*c + a*s
			}
		}
	}

	embed := m.tensor("model.embed_tokens.weight")
	x := make([][]float32, T)
	for i, id := range ids {
		x[i] = append([]float32(nil), embed[id*H:(id+1)*H]...)
	}
	for l := 0; l < cfg.NumLayers; l++ {
		global := (l+1)%4 == 0
		q := make([][]float32, T)
		k := make([][]float32, T)
		v := make([][]float32, T)
		for p := 0; p < T; p++ {
			xn := rms(x[p], get(l, "input_layernorm.weight"))
			q[p] = mv(get(l, "self_attn.q_proj.weight"), xn, nH*hd, H)
			k[p] = mv(get(l, "self_attn.k_proj.weight"), xn, nKV*hd, H)
			v[p] = mv(get(l, "self_attn.v_proj.weight"), xn, nKV*hd, H)
			for h := 0; h < nH; h++ {
				copy(q[p][h*hd:(h+1)*hd], rms(q[p][h*hd:(h+1)*hd], get(l, "self_attn.q_norm.weight")))
			}
			for h := 0; h < nKV; h++ {
				copy(k[p][h*hd:(h+1)*hd], rms(k[p][h*hd:(h+1)*hd], get(l, "self_attn.k_norm.weight")))
			}
			if !global {
				rope(q[p], p)
				rope(k[p], p)
			}
		}
		for p := 0; p < T; p++ {
			attn := make([]float32, nH*hd)
			for h := 0; h < nH; h++ {
				kvh := h / (nH / nKV)
				var keys []int
				for j := 0; j <= p; j++ {
					if global || p-j < cfg.LocalAttentionWindow {
						keys = append(keys, j)
					}
				}
				sc := make([]float64, len(keys))
				mx := math.Inf(-1)
				for i, j := range keys {
					var d float64
					for c := 0; c < hd; c++ {
						d += float64(q[p][h*hd+c]) * float64(k[j][kvh*hd+c])
					}
					sc[i] = d / math.Sqrt(float64(hd))
					mx = math.Max(mx, sc[i])
				}
				var z float64
				for i := range sc {
					sc[i] = math.Exp(sc[i] - mx)
					z += sc[i]
				}
				for i, j := range keys {
					for c := 0; c < hd; c++ {
						attn[h*hd+c] += float32(sc[i] / z * float64(v[j][kvh*hd+c]))
					}
				}
			}
			o := rms(mv(get(l, "self_attn.o_proj.weight"), attn, H, nH*hd), get(l, "post_attention_layernorm.weight"))
			rs := get(l, ergoAttnResidScale)
			h1 := make([]float32, H)
			for i := range h1 {
				h1[i] = o[i] + x[p][i]*rs[i]
			}
			fn := rms(h1, get(l, "pre_feedforward_layernorm.weight"))
			var f []float32
			if l < cfg.NumDenseBlocks {
				var err error
				f, err = ffn.NonGatedReLU2Forward(fn, get(l, "mlp.up_proj.weight"), get(l, "mlp.down_proj.weight"), H, cfg.FirstDenseIntermediateSize, H)
				if err != nil {
					t.Fatal(err)
				}
			} else {
				norms := get(l, ErgoExpertOutputNormSuffix)
				mp := ErgoMoELayerParams{
					HiddenSize: H, NumExperts: cfg.NumExperts, TopK: cfg.NumExpertsPerTok,
					MoEIntermediateSize: cfg.MoEIntermediateSize, SharedIntermediateSize: cfg.SharedIntermediateSize,
					RoutedScalingFactor: float32(cfg.MoERoutedScalingFactor), RMSNormEps: eps,
					WRouter: get(l, "mlp.gate.weight"), EScoreCorrectionBias: get(l, ErgoRouterBiasSuffix),
					SharedUpProj: get(l, "mlp.shared_experts.up_proj.weight"), SharedDownProj: get(l, "mlp.shared_experts.down_proj.weight"),
					SharedNormWeight: get(l, ErgoSharedOutputNormSuffix),
				}
				for e := 0; e < cfg.NumExperts; e++ {
					mp.ExpertUpProj = append(mp.ExpertUpProj, m.tensor(expertName(l, e, "up_proj.weight")))
					mp.ExpertDownProj = append(mp.ExpertDownProj, m.tensor(expertName(l, e, "down_proj.weight")))
					mp.ExpertOutputNormWeights = append(mp.ExpertOutputNormWeights, norms[e*H:(e+1)*H])
				}
				var err error
				f, err = ErgoMoELayerForward(fn, mp)
				if err != nil {
					t.Fatal(err)
				}
			}
			f = rms(f, get(l, "post_feedforward_layernorm.weight"))
			rs2 := get(l, ergoFFNResidScale)
			out := make([]float32, H)
			for i := range out {
				out[i] = f[i] + h1[i]*rs2[i]
			}
			x[p] = out
		}
	}
	logits := make([][]float32, T)
	for p := 0; p < T; p++ {
		logits[p] = mv(embed, rms(x[p], m.tensor("model.norm.weight")), cfg.VocabSize, H)
	}
	return logits
}
