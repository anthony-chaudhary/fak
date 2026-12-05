package model

import (
	"errors"
	"fmt"
	"math"
	"strings"
	"testing"
)

func v41ReducedModel(t *testing.T) *Model {
	t.Helper()
	return v41ReducedModelLayers(t, 1)
}

func v41ReducedModelLayers(t testing.TB, layers int) *Model {
	t.Helper()
	cfg := v41TestReducedConfig(t, layers, V41RouterExperts)
	cfg.NumExpertsPerTok = V41RouterTopK
	cfg.NSharedExperts = 1
	cfg.RoutedScalingFactor = 1.5
	cfg.RopeScaling = ""
	cfg.LongRope = nil
	cfg.RopeFactor = 0
	cfg.RopeOrigContext = 0
	if cfg.RopeTheta == 0 {
		cfg.RopeTheta = 10000
	}

	H := cfg.HiddenSize
	I := cfg.MoEIntermediateSize
	hd := cfg.HeadDim
	nH := cfg.NumHeads
	qHeadDim := nH * hd
	oDim := cfg.OLoraRank * cfg.OGroups

	type ts = synthTensor
	tensors := []ts{
		{"model.embed_tokens.weight", []int{cfg.VocabSize, H}},
		{"lm_head.weight", []int{cfg.VocabSize, H}},
		{"model.norm.weight", []int{H}},
	}
	for l := 0; l < cfg.NumLayers; l++ {
		tensors = append(tensors,
			ts{layerName(l, "attn_norm.weight"), []int{H}},
			ts{layerName(l, "ffn_norm.weight"), []int{H}},
			ts{layerName(l, "mhc.mixes.weight"), []int{v41MHCMixWidth, H}},
			ts{layerName(l, "mhc.base"), []int{v41MHCMixWidth}},
			ts{layerName(l, "mhc.scale"), []int{3}},
			ts{layerName(l, "attn.wq_a.weight"), []int{cfg.QLoraRank, H}},
			ts{layerName(l, "attn.wq_b.weight"), []int{qHeadDim, cfg.QLoraRank}},
			ts{layerName(l, "attn.wkv.weight"), []int{v41KVLoraRankReduced(cfg), H}},
			ts{layerName(l, "attn.wo_a.weight"), []int{cfg.OLoraRank, qHeadDim}},
			ts{layerName(l, "attn.wo_b.weight"), []int{H, oDim}},
			ts{layerName(l, "attn.sink"), []int{nH}},
			ts{layerName(l, "ffn.gate.weight"), []int{cfg.NumExperts, H}},
			ts{layerName(l, "ffn.gate.e_score_correction_bias"), []int{cfg.NumExperts}},
			ts{layerName(l, "ffn.shared_experts.w1.weight"), []int{I, H}},
			ts{layerName(l, "ffn.shared_experts.w3.weight"), []int{I, H}},
			ts{layerName(l, "ffn.shared_experts.w2.weight"), []int{H, I}},
		)
		for e := 0; e < cfg.NumExperts; e++ {
			stem := "ffn.experts." + itoa(e)
			tensors = append(tensors,
				ts{layerName(l, stem+".w1.weight"), []int{I, H}},
				ts{layerName(l, stem+".w3.weight"), []int{I, H}},
				ts{layerName(l, stem+".w2.weight"), []int{H, I}},
			)
		}
	}

	man, raw := synthBuildRawResolved(tensors, func(name string) synthElemFill {
		switch {
		case name == "model.norm.weight" || hasSuffix(name, "attn_norm.weight") || hasSuffix(name, "ffn_norm.weight"):
			return synthConstFill(1.0) // well-conditioned norms
		case hasSuffix(name, "mhc.scale"):
			return synthConstFill(1.0)
		case hasSuffix(name, "mhc.base"):
			return synthConstFill(0.0)
		case hasSuffix(name, "attn.sink"):
			return synthScaledFill(0.25)
		default:
			return synthMatmulFillFor(name)
		}
	})
	return &Model{Cfg: cfg, manifest: man, raw: raw}
}

func hasSuffix(s, suffix string) bool {
	return len(s) >= len(suffix) && s[len(s)-len(suffix):] == suffix
}

func cpuOracleRopeTailInterleaved(hv []float32, pos, hd, ropeDim int, theta float64) {
	tail := hd - ropeDim
	for j := 0; j < ropeDim/2; j++ {
		angle := float64(pos) / math.Pow(theta, float64(2*j)/float64(ropeDim))
		c, s := float32(math.Cos(angle)), float32(math.Sin(angle))
		i := tail + 2*j
		a, b := hv[i], hv[i+1]
		hv[i] = float32(a*c) - float32(b*s)
		hv[i+1] = float32(b*c) + float32(a*s)
	}
}

func v41OracleForward(t *testing.T, m *Model, ids []int) [][]float32 {
	t.Helper()
	cfg := m.Cfg
	H, hd, nH := cfg.HiddenSize, cfg.HeadDim, cfg.NumHeads
	eps := float32(cfg.RMSNormEps)
	seq := len(ids)

	tensor := func(name string) []float32 { return cpuOracleTensor(t, m, name) }
	embed := tensor("model.embed_tokens.weight")
	x := make([][]float32, seq)
	for tt, id := range ids {
		x[tt] = append([]float32(nil), embed[id*H:(id+1)*H]...)
	}

	scale := float32(1.0 / math.Sqrt(float64(hd)))
	hcIters := 1
	hcEps := float64(1e-6)
	if cfg.DeepSeekV41 != nil {
		if cfg.DeepSeekV41.HCSinkhornIters > 0 {
			hcIters = cfg.DeepSeekV41.HCSinkhornIters
		}
		if cfg.DeepSeekV41.HCEps > 0 {
			hcEps = cfg.DeepSeekV41.HCEps
		}
	}
	routeScale := cfg.RoutedScalingFactor
	if routeScale == 0 {
		routeScale = 1.5
	}

	for l := 0; l < cfg.NumLayers; l++ {
		attnNorm := tensor(layerName(l, "attn_norm.weight"))
		ffnNorm := tensor(layerName(l, "ffn_norm.weight"))
		wMix := tensor(layerName(l, "mhc.mixes.weight"))
		mixBase := tensor(layerName(l, "mhc.base"))
		mixScale := tensor(layerName(l, "mhc.scale"))
		wQA := tensor(layerName(l, "attn.wq_a.weight"))
		wQB := tensor(layerName(l, "attn.wq_b.weight"))
		wKV := tensor(layerName(l, "attn.wkv.weight"))
		woA := tensor(layerName(l, "attn.wo_a.weight"))
		woB := tensor(layerName(l, "attn.wo_b.weight"))
		sink := tensor(layerName(l, "attn.sink"))
		wGate := tensor(layerName(l, "ffn.gate.weight"))
		gateBias := tensor(layerName(l, "ffn.gate.e_score_correction_bias"))
		shW1 := tensor(layerName(l, "ffn.shared_experts.w1.weight"))
		shW3 := tensor(layerName(l, "ffn.shared_experts.w3.weight"))
		shW2 := tensor(layerName(l, "ffn.shared_experts.w2.weight"))

		preByPos := make([][]float32, seq)
		pre := make([][]float64, seq)
		post := make([][]float64, seq)
		comb := make([][]float64, seq)
		for tt := 0; tt < seq; tt++ {
			xn := cpuOracleRMSNorm(x[tt], attnNorm, eps)
			mixes := cpuOracleMatVec(wMix, xn, v41MHCMixWidth, H)
			mixF := toF64(mixes)
			baseF := toF64(mixBase)
			scaleF := toF64(mixScale)
			p, po, c := oracleV41MHCKernel(mixF, scaleF, baseF, 4, hcIters, hcEps)
			pre[tt], post[tt], comb[tt] = p, po, c
			streams := [][]float64{toF64(xn), toF64(xn), toF64(xn), toF64(xn)}
			collapsed := oracleV41MHCPre(streams, p)
			preByPos[tt] = toF32(collapsed)
		}

		qHeads := make([][]float32, seq)
		kvRows := make([][]float32, seq)
		for tt := 0; tt < seq; tt++ {
			c := preByPos[tt]
			qLat := cpuOracleMatVec(wQA, c, cfg.QLoraRank, H)
			q := cpuOracleMatVec(wQB, qLat, nH*hd, cfg.QLoraRank)
			kv := cpuOracleMatVec(wKV, c, hd, H)
			cos, sin := v41OracleRopeTable(t, cfg, l, tt)
			for h := 0; h < nH; h++ {
				v41OracleRopeTailInterleaved(q[h*hd:(h+1)*hd], cos, sin, cfg.QKRopeHeadDim)
			}
			v41OracleRopeTailInterleaved(kv, cos, sin, cfg.QKRopeHeadDim)
			qHeads[tt] = q
			kvRows[tt] = kv
		}

		attnOut := make([][]float32, seq)
		for tt := 0; tt < seq; tt++ {
			rows := tt + 1
			o := make([]float32, nH*hd)
			for h := 0; h < nH; h++ {
				qh := qHeads[tt][h*hd : (h+1)*hd]
				maxScore := float64(sink[h])
				dots := make([]float64, rows)
				for i := 0; i < rows; i++ {
					var d float64
					for j := 0; j < hd; j++ {
						d += float64(qh[j]) * float64(kvRows[i][j])
					}
					d *= float64(scale)
					dots[i] = d
					if d > maxScore {
						maxScore = d
					}
				}
				sum := math.Exp(float64(sink[h]) - maxScore)
				for i := 0; i < rows; i++ {
					sum += math.Exp(dots[i] - maxScore)
				}
				if sum == 0 {
					continue
				}
				for i := 0; i < rows; i++ {
					w := math.Exp(dots[i]-maxScore) / sum
					for j := 0; j < hd; j++ {
						o[h*hd+j] += float32(w * float64(kvRows[i][j]))
					}
				}
			}
			v41OracleInverseOutput(t, cfg, l, tt, o)
			attnOut[tt] = v41OracleGroupedOutput(o, woA, woB, nH, hd, cfg.OGroups, cfg.OLoraRank, H)
		}

		for tt := 0; tt < seq; tt++ {
			xn := cpuOracleRMSNorm(x[tt], ffnNorm, eps)
			router := cpuOracleMatVec(wGate, xn, cfg.NumExperts, H)
			logits := toF64(router)
			bias := toF64(gateBias)
			picks, weights := oracleV41Route(logits, bias, cfg.NumExpertsPerTok, routeScale)
			routed := make([]float64, H)
			for pi, e := range picks {
				stem := "ffn.experts." + itoa(e)
				w1 := tensor(layerName(l, stem+".w1.weight"))
				w3 := tensor(layerName(l, stem+".w3.weight"))
				w2 := tensor(layerName(l, stem+".w2.weight"))
				y := oracleSwiGLU(w1, w3, w2, xn, cfg.MoEIntermediateSize, H)
				for d := range routed {
					routed[d] += weights[pi] * y[d]
				}
			}
			shared := oracleSwiGLU(shW1, shW3, shW2, xn, cfg.MoEIntermediateSize, H)
			moe := oracleV41SharedExpertAdd(routed, shared)

			delta := make([]float64, H)
			for i := 0; i < H; i++ {
				delta[i] = float64(attnOut[tt][i]) + moe[i]
			}
			streams := [][]float64{toF64(preByPos[tt]), toF64(preByPos[tt]), toF64(preByPos[tt]), toF64(preByPos[tt])}
			next := oracleV41MHCPost(delta, streams, post[tt], comb[tt], 4, false)
			copy(x[tt], toF32(next[0]))
		}
	}

	norm := tensor("model.norm.weight")
	head := tensor("lm_head.weight")
	logits := make([][]float32, seq)
	for tt := 0; tt < seq; tt++ {
		xf := cpuOracleRMSNorm(x[tt], norm, eps)
		logits[tt] = cpuOracleMatVec(head, xf, cfg.VocabSize, H)
	}
	return logits
}

func v41OracleGroupedOutput(o, woA, woB []float32, heads, headDim, groups, oLoRARank, dim int) []float32 {
	headsPerGroup := heads / groups
	aRow := headsPerGroup * headDim
	joined := make([]float64, groups*oLoRARank)
	for g := 0; g < groups; g++ {
		groupBase := g * aRow
		for r := 0; r < oLoRARank; r++ {
			aBase := (g*oLoRARank + r) * aRow
			var acc float64
			for k := 0; k < aRow; k++ {
				acc += float64(o[groupBase+k]) * float64(woA[aBase+k])
			}
			joined[g*oLoRARank+r] = acc
		}
	}
	out := make([]float32, dim)
	for d := 0; d < dim; d++ {
		bBase := d * groups * oLoRARank
		var acc float64
		for k := 0; k < groups*oLoRARank; k++ {
			acc += float64(woB[bBase+k]) * joined[k]
		}
		out[d] = float32(acc)
	}
	return out
}

func oracleSwiGLU(w1, w3, w2, xn []float32, I, H int) []float64 {
	h1 := cpuOracleMatVec(w1, xn, I, H)
	h3 := cpuOracleMatVec(w3, xn, I, H)
	h := make([]float32, I)
	for i := 0; i < I; i++ {
		h[i] = cpuOracleSilu(h1[i]) * h3[i]
	}
	down := cpuOracleMatVec(w2, h, H, I)
	out := make([]float64, H)
	for i := range down {
		out[i] = float64(down[i])
	}
	return out
}

func toF64(v []float32) []float64 {
	out := make([]float64, len(v))
	for i := range v {
		out[i] = float64(v[i])
	}
	return out
}

func toF32(v []float64) []float32 {
	out := make([]float32, len(v))
	for i := range v {
		out[i] = float32(v[i])
	}
	return out
}

func v41LogitsClose(t *testing.T, name string, got, want []float32) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s logits length = %d, want %d", name, len(got), len(want))
	}
	for i := range got {
		if d := math.Abs(float64(got[i] - want[i])); d > cpuOracleTol {
			t.Fatalf("%s logits[%d] = %v, want %v (|delta| = %.3e > tol %.0e)", name, i, got[i], want[i], d, cpuOracleTol)
		}
	}
}

func TestV41Forward(t *testing.T) {
	m := v41ReducedModel(t)

	t.Run("logits match independent oracle", func(t *testing.T) {
		ids := []int{1, 3, 5}
		act := m.Forward(ids)
		if act == nil || len(act.Logits) != len(ids) {
			t.Fatalf("Forward returned %v positions, want %d", act, len(ids))
		}
		want := v41OracleForward(t, m, ids)
		for tPos := range ids {
			v41LogitsClose(t, "forward", act.Logits[tPos], want[tPos])
		}
	})

	t.Run("prefill step continuation", func(t *testing.T) {
		s := &Session{M: m}
		prefill := s.Prefill([]int{2, 4})
		if len(prefill) == 0 {
			t.Fatal("Prefill returned no logits")
		}
		step := s.Step(6)
		long := m.Forward([]int{2, 4, 6})
		v41LogitsClose(t, "step-vs-forward", step, long.Logits[2])
	})

	t.Run("missing stage fails closed", func(t *testing.T) {
		broken := v41ReducedModel(t)
		delete(broken.manifest, layerName(0, "attn.wq_b.weight"))
		if err := broken.v41ForwardAdmitted(); !errors.Is(err, ErrV41ForwardStage) {
			t.Fatalf("missing-stage admission error = %v, want ErrV41ForwardStage", err)
		}
		if errors.Is(broken.v41ForwardAdmitted(), ErrV41NativeUnsupported) {
			t.Fatal("missing-stage error incorrectly reported ErrV41NativeUnsupported")
		}
		if err := panicAsError(func() { _ = broken.Forward([]int{1, 2}) }); !errors.Is(err, ErrV41ForwardStage) {
			t.Fatalf("Forward missing-stage panic = %v, want ErrV41ForwardStage", err)
		}

		_, cfg := readDeepSeekV41Config(t)
		weightless := &Model{Cfg: cfg}
		if err := panicAsError(func() { _ = weightless.Forward([]int{1, 2, 3}) }); !errors.Is(err, ErrV41NativeUnsupported) {
			t.Fatalf("weightless Forward error = %v, want ErrV41NativeUnsupported", err)
		}
	})
}

func TestV41ForwardEngramDeclaredFailsClosed(t *testing.T) {
	declared := v41ReducedModel(t)
	declared.Cfg.DeepSeekV41.EngramLayerIDs = []int{0}
	declared.Cfg.DeepSeekV41.EngramNumEmbeddings = []int{8}

	if err := declared.v41ForwardAdmitted(); !errors.Is(err, ErrV41NativeUnsupported) {
		t.Fatalf("in-range Engram admission error = %v, want ErrV41NativeUnsupported", err)
	}
	if err := panicAsError(func() { _ = declared.Forward([]int{1, 2}) }); !errors.Is(err, ErrV41NativeUnsupported) {
		t.Fatalf("in-range Engram Forward panic = %v, want ErrV41NativeUnsupported", err)
	}

	reduced := v41ReducedModel(t)
	if err := reduced.v41ForwardAdmitted(); err != nil {
		t.Fatalf("reduced out-of-range Engram admission error = %v, want nil", err)
	}
}

func TestV41ForwardCompressIndexDeclaredFailsClosed(t *testing.T) {
	compressed := v41ReducedModel(t)
	compressed.Cfg.DeepSeekV41.CompressRatios = []int{2}
	if err := compressed.v41ForwardAdmitted(); !errors.Is(err, ErrV41ForwardStage) {
		t.Fatalf("in-range compressor admission error = %v, want ErrV41ForwardStage", err)
	}
	if err := panicAsError(func() { _ = compressed.Forward([]int{1, 2}) }); !errors.Is(err, ErrV41ForwardStage) {
		t.Fatalf("in-range compressor Forward panic = %v, want ErrV41ForwardStage", err)
	}

	indexed := v41ReducedCompressIndexModel(t)
	missingIndex := layerName(0, "indexer.wq_b.weight")
	delete(indexed.manifest, missingIndex)
	var stage *V41ForwardError
	if err := indexed.v41ForwardAdmitted(); !errors.Is(err, ErrV41ForwardStage) || !errors.As(err, &stage) || stage.Stage != v41StageIndexer || !strings.Contains(err.Error(), missingIndex) {
		t.Fatalf("in-range indexer admission error = %v, want named indexer refusal for %s", err, missingIndex)
	}
	if err := panicAsError(func() { _ = indexed.Forward([]int{1, 2}) }); !errors.Is(err, ErrV41ForwardStage) {
		t.Fatalf("in-range indexer Forward panic = %v, want ErrV41ForwardStage", err)
	}

	reduced := v41ReducedModel(t)
	if err := reduced.v41ForwardAdmitted(); err != nil {
		t.Fatalf("reduced out-of-range compress/index admission error = %v, want nil", err)
	}
}

func TestV41ForwardCompressRatioMalformedFailsClosed(t *testing.T) {
	for _, ratio := range []int{-1, -2} {
		malformed := v41ReducedModel(t)
		malformed.Cfg.DeepSeekV41.CompressRatios = []int{ratio}
		if err := malformed.v41ForwardAdmitted(); !errors.Is(err, ErrV41ForwardStage) {
			t.Fatalf("negative compressor ratio %d admission error = %v, want ErrV41ForwardStage", ratio, err)
		}
		if err := panicAsError(func() { _ = malformed.Forward([]int{1, 2}) }); !errors.Is(err, ErrV41ForwardStage) {
			t.Fatalf("negative compressor ratio %d Forward panic = %v, want ErrV41ForwardStage", ratio, err)
		}
	}

	short := v41ReducedModel(t)
	short.Cfg.DeepSeekV41.CompressRatios = nil
	if err := short.v41ForwardAdmitted(); !errors.Is(err, ErrV41ForwardStage) {
		t.Fatalf("short compressor schedule admission error = %v, want ErrV41ForwardStage", err)
	}
	ok := v41ReducedModel(t)
	ok.Cfg.DeepSeekV41.CompressRatios = []int{0}
	if err := ok.v41ForwardAdmitted(); err != nil {
		t.Fatalf("window-only admission error = %v, want nil", err)
	}
}

// fak-test:runtime fast est=100ms lane=default
func TestV41ForwardRatioOneUnsourcedFailsClosed(t *testing.T) {
	check := func(label string, err error) {
		t.Helper()
		var stage *V41ForwardError
		if !errors.Is(err, ErrV41ForwardStage) || !errors.As(err, &stage) || stage.Stage != v41StageCompress || stage.Layer != 0 {
			t.Fatalf("%s: error = %v, want a layer-zero compress-stage refusal", label, err)
		}
	}
	for _, source := range []bool{false, true} {
		m := v41ReducedModel(t)
		m.Cfg.DeepSeekV41.CompressRatios = []int{1}
		m.Cfg.DeepSeekV41.KVSourceLayerIDs = nil
		m.Cfg.DeepSeekV41.IndexSourceLayerIDs = nil
		if source {
			m.Cfg.DeepSeekV41.KVSourceLayerIDs = []int{0}
		}
		label := "producer without compressor tensors source=" + itoa(boolToIntV41Expert(source))
		check(label, m.v41ForwardAdmitted())
		act, err := m.forwardV41([]int{1, 2}, nil)
		check(label, err)
		if act != nil {
			t.Fatal("refused ratio-one forward returned activations")
		}
		check(label, panicAsError(func() { _ = m.Forward([]int{1, 2}) }))
	}
	flat := v41ReducedModel(t)
	flat.Cfg.ModelType = "deepseek41"
	flat.Cfg.DeepSeekV41 = nil
	flat.Cfg.CompressRatios = []int{1}
	check("flat-only admission", flat.v41ForwardAdmitted())
	if act, err := flat.forwardV41([]int{1, 2}, nil); act != nil || !errors.Is(err, ErrV41ForwardStage) {
		t.Fatalf("flat-only ratio-one forward returned act=%v err=%v", act, err)
	}
	flat.Cfg.CompressRatios = []int{0, 1}
	if err := flat.v41ForwardAdmitted(); err != nil {
		t.Fatalf("flat-only inactive auxiliary ratio changed admission: %v", err)
	}

	plain := v41ReducedModel(t)
	plain.Cfg.DeepSeekV41.CompressRatios = []int{0, 1, 1}
	plain.Cfg.DeepSeekV41.IndexSourceLayerIDs = []int{0}
	if err := plain.v41ForwardAdmitted(); err != nil {
		t.Fatalf("window-only active layer with dormant metadata: %v", err)
	}
	if act, err := plain.forwardV41([]int{1, 2}, nil); err != nil || act == nil || len(act.Logits) != 2 {
		t.Fatalf("window-only forward with dormant index declaration: act=%v err=%v", act, err)
	}
}

func TestV41ForwardKVSourceDeclaredFailsClosed(t *testing.T) {
	shared := v41ReducedModel(t)
	shared.Cfg.DeepSeekV41.KVSourceLayerIDs = []int{0}

	if err := shared.v41ForwardAdmitted(); !errors.Is(err, ErrV41ForwardStage) {
		t.Fatalf("in-range KV source admission error = %v, want ErrV41ForwardStage", err)
	}
	if err := panicAsError(func() { _ = shared.Forward([]int{1, 2}) }); !errors.Is(err, ErrV41ForwardStage) {
		t.Fatalf("in-range KV source Forward panic = %v, want ErrV41ForwardStage", err)
	}

	reduced := v41ReducedModel(t)
	if err := reduced.v41ForwardAdmitted(); err != nil {
		t.Fatalf("reduced out-of-range KV source admission error = %v, want nil", err)
	}
}

func TestV41ForwardHCMultDeclaredFailsClosed(t *testing.T) {
	other := v41ReducedModel(t)
	other.Cfg.DeepSeekV41.HCMult = 2
	if err := other.v41ForwardAdmitted(); !errors.Is(err, ErrV41ForwardStage) {
		t.Fatalf("hc_mult=2 admission error = %v, want ErrV41ForwardStage", err)
	}
	if err := panicAsError(func() { _ = other.Forward([]int{1, 2}) }); !errors.Is(err, ErrV41ForwardStage) {
		t.Fatalf("hc_mult=2 Forward panic = %v, want ErrV41ForwardStage", err)
	}

	reduced := v41ReducedModel(t)
	if reduced.Cfg.DeepSeekV41.HCMult != 4 {
		t.Fatalf("reduced fixture hc_mult = %d, want 4", reduced.Cfg.DeepSeekV41.HCMult)
	}
	if err := reduced.v41ForwardAdmitted(); err != nil {
		t.Fatalf("hc_mult=4 admission error = %v, want nil", err)
	}
}

func TestV41FullGeometryRouterConfigFailsClosed(t *testing.T) {
	fewerExperts := v41ReducedModel(t)
	fewerExperts.Cfg.NumExperts = V41RouterExperts / 2
	if err := fewerExperts.v41ForwardAdmitted(); !errors.Is(err, ErrV41ForwardStage) {
		t.Fatalf("NumExperts=%d admission error = %v, want ErrV41ForwardStage", fewerExperts.Cfg.NumExperts, err)
	}
	if err := panicAsError(func() { _ = fewerExperts.Forward([]int{1, 2}) }); !errors.Is(err, ErrV41ForwardStage) {
		t.Fatalf("NumExperts=%d Forward panic = %v, want ErrV41ForwardStage", fewerExperts.Cfg.NumExperts, err)
	}

	badTopK := v41ReducedModel(t)
	badTopK.Cfg.NumExpertsPerTok = V41RouterTopK + 1
	if err := badTopK.v41ForwardAdmitted(); !errors.Is(err, ErrV41ForwardStage) {
		t.Fatalf("NumExpertsPerTok=%d admission error = %v, want ErrV41ForwardStage", badTopK.Cfg.NumExpertsPerTok, err)
	}

	badScale := v41ReducedModel(t)
	badScale.Cfg.RoutedScalingFactor = 2.5
	if err := badScale.v41ForwardAdmitted(); !errors.Is(err, ErrV41ForwardStage) {
		t.Fatalf("RoutedScalingFactor=%g admission error = %v, want ErrV41ForwardStage", badScale.Cfg.RoutedScalingFactor, err)
	}

	reduced := v41ReducedModel(t)
	if reduced.Cfg.NumExperts != V41RouterExperts || reduced.Cfg.NumExpertsPerTok != V41RouterTopK ||
		reduced.Cfg.NSharedExperts != V41RouterSharedCount || reduced.Cfg.RoutedScalingFactor != float64(V41RouterRouteScale) {
		t.Fatalf("reduced fixture router envelope = experts %d topk %d shared %d scale %g, want published",
			reduced.Cfg.NumExperts, reduced.Cfg.NumExpertsPerTok, reduced.Cfg.NSharedExperts, reduced.Cfg.RoutedScalingFactor)
	}
	if err := reduced.v41ForwardAdmitted(); err != nil {
		t.Fatalf("published router envelope admission error = %v, want nil", err)
	}
}

func v41EngramTestLayout(cfg Config) V41EngramLayout {
	primes := make([]uint32, 24)
	for i := range primes {
		primes[i] = 2
	}
	tokenMap := make([]uint32, cfg.VocabSize)
	for i := range tokenMap {
		tokenMap[i] = uint32(i % 4)
	}
	return V41EngramLayout{
		TokenMap:        tokenMap,
		CompressedVocab: 4,
		PadID:           0,
		Rows:            []uint32{48},
		Multipliers:     [][]uint64{{17, 13, 19, 11}},
		Primes:          [][]uint32{primes},
		MaxNgramSize:    4,
		HeadsPerNgram:   8,
	}
}

func v41EngramTestPackedRows(rows int) []byte {
	out := make([]byte, rows*V41EngramPackedRowBytes)
	for r := 0; r < rows; r++ {
		for j := 0; j < 256; j++ {
			code := byte((r*131 + j*7 + 3) & 0x7f)
			if code == 127 {
				code = 126
			}
			out[r*V41EngramPackedRowBytes+j] = code
		}
		for s := 0; s < 8; s++ {
			out[r*V41EngramPackedRowBytes+256+s] = byte(120 + (r+s)%8)
		}
	}
	return out
}

type v41EngramMemorySource struct {
	packed []byte
	rows   int
}

func (s *v41EngramMemorySource) RowBytes() int { return V41EngramPackedRowBytes }

func (s *v41EngramMemorySource) ReadRows(start, count int, dst []byte) (int, error) {
	if start < 0 || count <= 0 || start+count > s.rows {
		return 0, fmt.Errorf("engram memory source: range [%d,%d) outside [0,%d)", start, start+count, s.rows)
	}
	n := count * V41EngramPackedRowBytes
	copy(dst, s.packed[start*V41EngramPackedRowBytes:start*V41EngramPackedRowBytes+n])
	return n, nil
}

func v41ReducedEngramModel(t *testing.T) (*Model, V41EngramLayout) {
	t.Helper()
	cfg := v41TestReducedConfig(t, 2, V41RouterExperts)
	cfg.NumExpertsPerTok = V41RouterTopK
	cfg.NSharedExperts = 1
	cfg.RoutedScalingFactor = 1.5
	cfg.RopeScaling = ""
	cfg.LongRope = nil
	cfg.RopeFactor = 0
	cfg.RopeOrigContext = 0
	if cfg.RopeTheta == 0 {
		cfg.RopeTheta = 10000
	}
	cfg.DeepSeekV41.EngramLayerIDs = []int{1}
	cfg.DeepSeekV41.EngramNumEmbeddings = []int{48}
	cfg.DeepSeekV41.EngramMaxNgramSize = 4
	cfg.DeepSeekV41.EngramNHeads = 8
	cfg.DeepSeekV41.EngramHeadDim = cfg.HiddenSize

	H := cfg.HiddenSize
	I := cfg.MoEIntermediateSize
	hd := cfg.HeadDim
	nH := cfg.NumHeads
	qHeadDim := nH * hd
	oDim := cfg.OLoraRank * cfg.OGroups
	cols := (cfg.DeepSeekV41.EngramMaxNgramSize - 1) * cfg.DeepSeekV41.EngramNHeads

	type ts = synthTensor
	tensors := []ts{
		{"model.embed_tokens.weight", []int{cfg.VocabSize, H}},
		{"lm_head.weight", []int{cfg.VocabSize, H}},
		{"model.norm.weight", []int{H}},
	}
	for l := 0; l < cfg.NumLayers; l++ {
		tensors = append(tensors,
			ts{layerName(l, "attn_norm.weight"), []int{H}},
			ts{layerName(l, "ffn_norm.weight"), []int{H}},
			ts{layerName(l, "mhc.mixes.weight"), []int{v41MHCMixWidth, H}},
			ts{layerName(l, "mhc.base"), []int{v41MHCMixWidth}},
			ts{layerName(l, "mhc.scale"), []int{3}},
			ts{layerName(l, "attn.wq_a.weight"), []int{cfg.QLoraRank, H}},
			ts{layerName(l, "attn.wq_b.weight"), []int{qHeadDim, cfg.QLoraRank}},
			ts{layerName(l, "attn.wkv.weight"), []int{v41KVLoraRankReduced(cfg), H}},
			ts{layerName(l, "attn.wo_a.weight"), []int{cfg.OLoraRank, qHeadDim}},
			ts{layerName(l, "attn.wo_b.weight"), []int{H, oDim}},
			ts{layerName(l, "attn.sink"), []int{nH}},
			ts{layerName(l, "ffn.gate.weight"), []int{cfg.NumExperts, H}},
			ts{layerName(l, "ffn.gate.e_score_correction_bias"), []int{cfg.NumExperts}},
			ts{layerName(l, "ffn.shared_experts.w1.weight"), []int{I, H}},
			ts{layerName(l, "ffn.shared_experts.w3.weight"), []int{I, H}},
			ts{layerName(l, "ffn.shared_experts.w2.weight"), []int{H, I}},
		)
		for e := 0; e < cfg.NumExperts; e++ {
			stem := "ffn.experts." + itoa(e)
			tensors = append(tensors,
				ts{layerName(l, stem+".w1.weight"), []int{I, H}},
				ts{layerName(l, stem+".w3.weight"), []int{I, H}},
				ts{layerName(l, stem+".w2.weight"), []int{H, I}},
			)
		}
	}
	for _, id := range cfg.DeepSeekV41.EngramLayerIDs {
		tensors = append(tensors,
			ts{layerName(id, "engram_kv.weight"), []int{cols * cfg.DeepSeekV41.EngramHeadDim, (4 + 1) * H}},
			ts{layerName(id, "engram_q_norm.weight"), []int{4 * H}},
			ts{layerName(id, "engram_k_norm.weight"), []int{4 * H}},
		)
	}

	man, raw := synthBuildRawResolved(tensors, func(name string) synthElemFill {
		switch {
		case name == "model.norm.weight" || hasSuffix(name, "attn_norm.weight") || hasSuffix(name, "ffn_norm.weight"):
			return synthConstFill(1.0)
		case hasSuffix(name, "mhc.scale"):
			return synthConstFill(1.0)
		case hasSuffix(name, "mhc.base"):
			return synthConstFill(0.0)
		case hasSuffix(name, "attn.sink"):
			return synthScaledFill(0.25)
		default:
			return synthMatmulFillFor(name)
		}
	})
	m := &Model{Cfg: cfg, manifest: man, raw: raw}

	layout := v41EngramTestLayout(cfg)
	src := &v41EngramMemorySource{packed: v41EngramTestPackedRows(int(layout.Rows[0])), rows: int(layout.Rows[0])}
	if err := m.wireV41Engram(layout, []V41EngramRowSource{src}, int64(V41EngramPackedRowBytes)*4); err != nil {
		t.Fatalf("wire Engram stage: %v", err)
	}
	return m, layout
}

func v41OracleBF16(x float32) float32 {
	bits := math.Float32bits(x)
	if bits&0x7f800000 != 0x7f800000 {
		bits += 0x7fff + ((bits >> 16) & 1)
	}
	return math.Float32frombits(bits & 0xffff0000)
}

func v41OracleEngramDequant(t *testing.T, row []byte, dim int) []float32 {
	t.Helper()
	if len(row) != V41EngramPackedRowBytes {
		t.Fatalf("packed row %d bytes, want %d", len(row), V41EngramPackedRowBytes)
	}
	out := make([]float32, dim)
	for j := 0; j < dim; j++ {
		code := row[j]
		scale := row[256+j/32]
		if code&127 == 127 || scale == 255 {
			t.Fatalf("invalid packed row byte at %d", j)
		}
		out[j] = v41OracleBF16(fp8E4M3ToF32(code) * float32(math.Ldexp(1, int(scale)-127)))
	}
	return out
}

func v41OracleEngramInject(t *testing.T, m *Model, layout V41EngramLayout, l int, x [][]float32, ids []int, eps float32) {
	t.Helper()
	cfg := m.Cfg
	H := cfg.HiddenSize
	dim := cfg.DeepSeekV41.EngramHeadDim
	hc := 4
	cols := (layout.MaxNgramSize - 1) * layout.HeadsPerNgram

	stage := m.v41EngramStageFor()
	if stage == nil {
		t.Fatal("oracle: Engram stage not wired")
	}
	hash, err := NewV41EngramHashState(layout)
	if err != nil {
		t.Fatal(err)
	}
	allRows, err := hash.Hash(ids, nil)
	if err != nil {
		t.Fatal(err)
	}
	layers := len(layout.Rows)
	cacheIdx := stage.cacheIndex(l)
	layerRows := make([]uint32, 0, len(ids)*cols)
	for tt := range ids {
		base := tt*layers*cols + cacheIdx*cols
		layerRows = append(layerRows, allRows[base:base+cols]...)
	}
	gathered, err := GatherV41EngramRows([]*V41EngramRowCache{stage.caches[cacheIdx]}, layerRows, cols)
	if err != nil {
		t.Fatal(err)
	}

	wKV := cpuOracleTensor(t, m, layerName(l, "engram_kv.weight"))
	qNorm := cpuOracleTensor(t, m, layerName(l, "engram_q_norm.weight"))
	kNorm := cpuOracleTensor(t, m, layerName(l, "engram_k_norm.weight"))

	for tt := range ids {
		rowVec := make([]float32, cols*dim)
		for c := 0; c < cols; c++ {
			copy(rowVec[c*dim:], v41OracleEngramDequant(t, gathered[tt*cols+c], dim))
		}
		projected := cpuOracleMatVec(wKV, rowVec, (hc+1)*H, cols*dim)
		value := make([]float32, H)
		for i := 0; i < H; i++ {
			value[i] = v41OracleBF16(projected[hc*H+i])
		}
		h := x[tt]
		acc := make([]float64, H)
		for s := 0; s < hc; s++ {
			key := make([]float32, H)
			var h2, k2, dot float64
			for i := 0; i < H; i++ {
				key[i] = v41OracleBF16(projected[s*H+i])
				hh := float64(h[i])
				kk := float64(key[i])
				h2 += hh * hh
				k2 += kk * kk
				dot += hh * float64(qNorm[s*H+i]) * float64(kNorm[s*H+i]) * kk
			}
			dot *= 1 / math.Sqrt(h2/float64(H)+float64(eps))
			dot *= 1 / math.Sqrt(k2/float64(H)+float64(eps))
			dot *= 1 / math.Sqrt(float64(H))
			gate := 1 / (1 + math.Exp(-math.Copysign(math.Sqrt(math.Max(math.Abs(dot), 1e-6)), dot)))
			for i := 0; i < H; i++ {
				acc[i] += float64(v41OracleBF16(float32(gate) * value[i]))
			}
		}
		for i := 0; i < H; i++ {
			h[i] += float32(acc[i])
		}
	}
}

func v41OracleEngramForward(t *testing.T, m *Model, layout V41EngramLayout, ids []int) [][]float32 {
	t.Helper()
	cfg := m.Cfg
	H, hd, nH := cfg.HiddenSize, cfg.HeadDim, cfg.NumHeads
	eps := float32(cfg.RMSNormEps)
	seq := len(ids)

	tensor := func(name string) []float32 { return cpuOracleTensor(t, m, name) }
	embed := tensor("model.embed_tokens.weight")
	x := make([][]float32, seq)
	for tt, id := range ids {
		x[tt] = append([]float32(nil), embed[id*H:(id+1)*H]...)
	}

	scale := float32(1.0 / math.Sqrt(float64(hd)))
	hcIters := 1
	hcEps := float64(1e-6)
	if cfg.DeepSeekV41 != nil {
		if cfg.DeepSeekV41.HCSinkhornIters > 0 {
			hcIters = cfg.DeepSeekV41.HCSinkhornIters
		}
		if cfg.DeepSeekV41.HCEps > 0 {
			hcEps = cfg.DeepSeekV41.HCEps
		}
	}
	routeScale := cfg.RoutedScalingFactor
	if routeScale == 0 {
		routeScale = 1.5
	}

	for l := 0; l < cfg.NumLayers; l++ {
		if cfg.DeepSeekV41 != nil {
			for _, eng := range cfg.DeepSeekV41.EngramLayerIDs {
				if eng == l {
					v41OracleEngramInject(t, m, layout, l, x, ids, eps)
					break
				}
			}
		}

		attnNorm := tensor(layerName(l, "attn_norm.weight"))
		ffnNorm := tensor(layerName(l, "ffn_norm.weight"))
		wMix := tensor(layerName(l, "mhc.mixes.weight"))
		mixBase := tensor(layerName(l, "mhc.base"))
		mixScale := tensor(layerName(l, "mhc.scale"))
		wQA := tensor(layerName(l, "attn.wq_a.weight"))
		wQB := tensor(layerName(l, "attn.wq_b.weight"))
		wKV := tensor(layerName(l, "attn.wkv.weight"))
		woA := tensor(layerName(l, "attn.wo_a.weight"))
		woB := tensor(layerName(l, "attn.wo_b.weight"))
		sink := tensor(layerName(l, "attn.sink"))
		wGate := tensor(layerName(l, "ffn.gate.weight"))
		gateBias := tensor(layerName(l, "ffn.gate.e_score_correction_bias"))
		shW1 := tensor(layerName(l, "ffn.shared_experts.w1.weight"))
		shW3 := tensor(layerName(l, "ffn.shared_experts.w3.weight"))
		shW2 := tensor(layerName(l, "ffn.shared_experts.w2.weight"))

		preByPos := make([][]float32, seq)
		pre := make([][]float64, seq)
		post := make([][]float64, seq)
		comb := make([][]float64, seq)
		for tt := 0; tt < seq; tt++ {
			xn := cpuOracleRMSNorm(x[tt], attnNorm, eps)
			mixes := cpuOracleMatVec(wMix, xn, v41MHCMixWidth, H)
			mixF := toF64(mixes)
			baseF := toF64(mixBase)
			scaleF := toF64(mixScale)
			p, po, c := oracleV41MHCKernel(mixF, scaleF, baseF, 4, hcIters, hcEps)
			pre[tt], post[tt], comb[tt] = p, po, c
			streams := [][]float64{toF64(xn), toF64(xn), toF64(xn), toF64(xn)}
			collapsed := oracleV41MHCPre(streams, p)
			preByPos[tt] = toF32(collapsed)
		}

		qHeads := make([][]float32, seq)
		kvRows := make([][]float32, seq)
		for tt := 0; tt < seq; tt++ {
			c := preByPos[tt]
			qLat := cpuOracleMatVec(wQA, c, cfg.QLoraRank, H)
			q := cpuOracleMatVec(wQB, qLat, nH*hd, cfg.QLoraRank)
			kv := cpuOracleMatVec(wKV, c, hd, H)
			cos, sin := v41OracleRopeTable(t, cfg, l, tt)
			for h := 0; h < nH; h++ {
				v41OracleRopeTailInterleaved(q[h*hd:(h+1)*hd], cos, sin, cfg.QKRopeHeadDim)
			}
			v41OracleRopeTailInterleaved(kv, cos, sin, cfg.QKRopeHeadDim)
			qHeads[tt] = q
			kvRows[tt] = kv
		}

		attnOut := make([][]float32, seq)
		for tt := 0; tt < seq; tt++ {
			rows := tt + 1
			o := make([]float32, nH*hd)
			for h := 0; h < nH; h++ {
				qh := qHeads[tt][h*hd : (h+1)*hd]
				maxScore := float64(sink[h])
				dots := make([]float64, rows)
				for i := 0; i < rows; i++ {
					var d float64
					for j := 0; j < hd; j++ {
						d += float64(qh[j]) * float64(kvRows[i][j])
					}
					d *= float64(scale)
					dots[i] = d
					if d > maxScore {
						maxScore = d
					}
				}
				sum := math.Exp(float64(sink[h]) - maxScore)
				for i := 0; i < rows; i++ {
					sum += math.Exp(dots[i] - maxScore)
				}
				if sum == 0 {
					continue
				}
				for i := 0; i < rows; i++ {
					w := math.Exp(dots[i]-maxScore) / sum
					for j := 0; j < hd; j++ {
						o[h*hd+j] += float32(w * float64(kvRows[i][j]))
					}
				}
			}
			v41OracleInverseOutput(t, cfg, l, tt, o)
			attnOut[tt] = v41OracleGroupedOutput(o, woA, woB, nH, hd, cfg.OGroups, cfg.OLoraRank, H)
		}

		for tt := 0; tt < seq; tt++ {
			xn := cpuOracleRMSNorm(x[tt], ffnNorm, eps)
			router := cpuOracleMatVec(wGate, xn, cfg.NumExperts, H)
			logits := toF64(router)
			bias := toF64(gateBias)
			picks, weights := oracleV41Route(logits, bias, cfg.NumExpertsPerTok, routeScale)
			routed := make([]float64, H)
			for pi, e := range picks {
				stem := "ffn.experts." + itoa(e)
				w1 := tensor(layerName(l, stem+".w1.weight"))
				w3 := tensor(layerName(l, stem+".w3.weight"))
				w2 := tensor(layerName(l, stem+".w2.weight"))
				y := oracleSwiGLU(w1, w3, w2, xn, cfg.MoEIntermediateSize, H)
				for d := range routed {
					routed[d] += weights[pi] * y[d]
				}
			}
			shared := oracleSwiGLU(shW1, shW3, shW2, xn, cfg.MoEIntermediateSize, H)
			moe := oracleV41SharedExpertAdd(routed, shared)

			delta := make([]float64, H)
			for i := 0; i < H; i++ {
				delta[i] = float64(attnOut[tt][i]) + moe[i]
			}
			streams := [][]float64{toF64(preByPos[tt]), toF64(preByPos[tt]), toF64(preByPos[tt]), toF64(preByPos[tt])}
			next := oracleV41MHCPost(delta, streams, post[tt], comb[tt], 4, false)
			copy(x[tt], toF32(next[0]))
		}
	}

	norm := tensor("model.norm.weight")
	head := tensor("lm_head.weight")
	logits := make([][]float32, seq)
	for tt := 0; tt < seq; tt++ {
		xf := cpuOracleRMSNorm(x[tt], norm, eps)
		logits[tt] = cpuOracleMatVec(head, xf, cfg.VocabSize, H)
	}
	return logits
}

func TestV41EngramRetrievalForward(t *testing.T) {
	m, layout := v41ReducedEngramModel(t)
	ids := []int{1, 3, 5}

	if err := m.v41ForwardAdmitted(); err != nil {
		t.Fatalf("admission with wired Engram stage = %v, want nil", err)
	}
	act := m.Forward(ids)
	if act == nil || len(act.Logits) != len(ids) {
		t.Fatalf("Forward returned %v positions, want %d", act, len(ids))
	}
	want := v41OracleEngramForward(t, m, layout, ids)
	for tPos := range ids {
		v41LogitsClose(t, "engram-forward", act.Logits[tPos], want[tPos])
	}

	off, _ := v41ReducedEngramModel(t)
	off.Cfg.DeepSeekV41.EngramLayerIDs = []int{99}
	off.Cfg.DeepSeekV41.EngramNumEmbeddings = []int{48}
	baseline := off.Forward(ids)
	if baseline == nil || len(baseline.Logits) != len(ids) {
		t.Fatalf("out-of-range Forward returned %v positions", baseline)
	}
	changed := false
	for tPos := range ids {
		for i := range act.Logits[tPos] {
			if math.Abs(float64(act.Logits[tPos][i]-baseline.Logits[tPos][i])) > cpuOracleTol {
				changed = true
			}
		}
	}
	if !changed {
		t.Fatal("Engram injection did not change the logits; the stage is a no-op")
	}
}

func TestV41EngramNoSourceFailsClosed(t *testing.T) {
	m, _ := v41ReducedEngramModel(t)
	m.v41DetachEngramStage()

	if err := m.v41ForwardAdmitted(); !errors.Is(err, ErrV41NativeUnsupported) {
		t.Fatalf("unwired Engram admission error = %v, want ErrV41NativeUnsupported", err)
	}
	if errors.Is(m.v41ForwardAdmitted(), ErrV41ForwardStage) {
		t.Fatal("unwired Engram error incorrectly reported ErrV41ForwardStage")
	}
	if err := panicAsError(func() { _ = m.Forward([]int{1, 2}) }); !errors.Is(err, ErrV41NativeUnsupported) {
		t.Fatalf("unwired Engram Forward panic = %v, want ErrV41NativeUnsupported", err)
	}
}

func TestV41ForwardCandidateSourcePoolBound(t *testing.T) {
	refused := func(label string, err error) {
		t.Helper()
		var stage *V41ForwardError
		if !errors.Is(err, ErrV41ForwardStage) || !errors.As(err, &stage) || stage.Stage != v41StageIndexer || stage.Layer != 0 {
			t.Fatalf("%s: error = %v, want an indexer-stage refusal at candidate source 0", label, err)
		}
	}
	within := v41ReducedModel(t)
	within.Cfg.DeepSeekV41.CandidateSourceLayerID = 0
	within.Cfg.DeepSeekV41.CandidateTopKBlocks, within.Cfg.DeepSeekV41.CandidateBlockSize = 1, 2
	if err := within.v41ForwardAdmitted(); err != nil {
		t.Fatalf("in-range candidate source with a covering pool refused: %v", err)
	}
	if act, err := within.forwardV41([]int{1, 2}, nil); err != nil || len(act.Logits) != 2 {
		t.Fatalf("forward within the candidate pool: act=%v err=%v", act, err)
	}
	act, err := within.forwardV41([]int{1, 2, 3}, nil)
	refused("past the pool", err)
	if act != nil {
		t.Fatal("refused forward returned activations")
	}
	refused("Forward past the pool", panicAsError(func() { _ = within.Forward([]int{1, 2, 3}) }))

	malformed := v41ReducedModel(t)
	malformed.Cfg.DeepSeekV41.CandidateSourceLayerID = 0
	malformed.Cfg.DeepSeekV41.CandidateTopKBlocks = 0
	refused("malformed pool", malformed.v41ForwardAdmitted())

	reduced := v41ReducedModel(t)
	if err := reduced.v41ForwardAdmitted(); err != nil {
		t.Fatalf("reduced out-of-range candidate source admission error = %v, want nil", err)
	}
}

func v41ReducedCompressIndexModel(t *testing.T) *Model {
	t.Helper()
	m := v41ReducedModel(t)
	cfg := m.Cfg
	H := cfg.HiddenSize
	width := v41CompressorWidth(cfg)
	cfg.DeepSeekV41.CompressRatios = []int{2}
	cfg.DeepSeekV41.IndexSourceLayerIDs = []int{0}
	cfg.IndexNHeads = 1
	cfg.IndexHeadDim = H
	cfg.IndexTopK = 2
	m.Cfg = cfg

	type ts = synthTensor
	tensors := []ts{
		{layerName(0, "attn.compressor.wkv.weight"), []int{width, H}},
		{layerName(0, "attn.compressor.wgate.weight"), []int{width, H}},
		{layerName(0, "attn.compressor.norm.weight"), []int{width}},
		{layerName(0, "indexer.wq_b.weight"), []int{cfg.IndexNHeads * cfg.IndexHeadDim, cfg.QLoraRank}},
		{layerName(0, "indexer.wk.weight"), []int{cfg.IndexHeadDim, width}},
		{layerName(0, "indexer.k_norm.weight"), []int{cfg.IndexHeadDim}},
		{layerName(0, "indexer.weights_proj.weight"), []int{cfg.IndexNHeads, H}},
	}
	man, raw := synthBuildRawResolved(tensors, func(name string) synthElemFill {
		switch {
		case hasSuffix(name, "compressor.norm.weight") || hasSuffix(name, "indexer.k_norm.weight"):
			return synthConstFill(1.0)
		default:
			return synthMatmulFillFor(name)
		}
	})
	for k, v := range man {
		m.manifest[k] = v
	}
	for k, v := range raw {
		m.raw[k] = v
	}
	return m
}

func TestV41CEDCSA2Stages(t *testing.T) {
	m := v41ReducedCompressIndexModel(t)
	if err := m.v41ForwardAdmitted(); err != nil {
		t.Fatalf("declared in-range compressor/index admission error = %v, want nil (stage now executes)", err)
	}
	act := m.Forward([]int{1, 2, 3, 4})
	if act == nil || len(act.Logits) == 0 {
		t.Fatal("compressed forward produced no logits")
	}
	for t2, row := range act.Logits {
		if len(row) == 0 {
			t.Fatalf("logits row %d empty", t2)
		}
		for i, v := range row {
			if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
				t.Fatalf("logits[%d][%d] = %v is non-finite", t2, i, v)
			}
		}
	}

	plain := v41ReducedCompressIndexModel(t)
	plain.Cfg.DeepSeekV41.CompressRatios = []int{0}
	plain.Cfg.DeepSeekV41.IndexSourceLayerIDs = nil
	plainAct := plain.Forward([]int{1, 2, 3, 4})
	same := true
	if plainAct != nil && len(plainAct.Logits) == len(act.Logits) {
		for i := range act.Logits {
			for j := range act.Logits[i] {
				if act.Logits[i][j] != plainAct.Logits[i][j] {
					same = false
					break
				}
			}
			if !same {
				break
			}
		}
	} else {
		same = false
	}
	if same {
		t.Fatal("compressed forward logits equal the uncompressed forward; compressor stage did not execute")
	}

	pool, err := NewV41CompressorPool(2, 2)
	if err != nil {
		t.Fatal(err)
	}
	if got, emitted, err := pool.Push(0, []float32{1, 10}, []float32{0, 2}); err != nil || emitted || got != nil {
		t.Fatalf("partial group = (%v,%v,%v), want (nil,false,nil)", got, emitted, err)
	}
	got, emitted, err := pool.Push(1, []float32{3, 20}, []float32{float32(math.Log(3)), 0})
	if err != nil || !emitted {
		t.Fatalf("completed group = (%v,%v,%v), want emitted", got, emitted, err)
	}
	w0 := float32(math.Exp(float64(-float32(math.Log(3)))))
	w1 := float32(1)
	d0 := w0 + w1
	v0 := 1*(w0/d0) + 3*(w1/d0)
	w1d0 := float32(1)
	w1d1 := float32(math.Exp(-2))
	d1 := w1d0 + w1d1
	v1 := 10*(w1d0/d1) + 20*(w1d1/d1)
	if got[0] != v0 || got[1] != v1 {
		t.Fatalf("pooled = %v, want [%g %g]", got, v0, v1)
	}

	q := []float32{1, 1, 1, -1}
	keys := []float32{1, 1, 1, -1, 2, 2, 3, -1}
	weights := []float32{0.5, 2.0}
	score, err := V41IndexerScore(q, keys, weights, 2, 2, 4)
	if err != nil {
		t.Fatal(err)
	}
	want := []float32{1, 4, 2, 9}
	for i := range want {
		if score[i] != want[i] {
			t.Fatalf("indexer score[%d] = %g, want %g", i, score[i], want[i])
		}
	}

	for _, ratio := range []int{-1, -2} {
		bad := v41ReducedCompressIndexModel(t)
		bad.Cfg.DeepSeekV41.CompressRatios = []int{ratio}
		if err := bad.v41ForwardAdmitted(); !errors.Is(err, ErrV41ForwardStage) {
			t.Fatalf("malformed compressor ratio %d admission error = %v, want ErrV41ForwardStage", ratio, err)
		}
	}
	short := v41ReducedCompressIndexModel(t)
	short.Cfg.DeepSeekV41.CompressRatios = nil
	if err := short.v41ForwardAdmitted(); !errors.Is(err, ErrV41ForwardStage) {
		t.Fatalf("short compressor schedule admission error = %v, want ErrV41ForwardStage", err)
	}

	missing := v41ReducedModel(t)
	missing.Cfg.DeepSeekV41.CompressRatios = []int{2}
	if err := missing.v41ForwardAdmitted(); !errors.Is(err, ErrV41ForwardStage) {
		t.Fatalf("declared compressor without weights admission error = %v, want ErrV41ForwardStage", err)
	}
}

func TestV41CEDCSA2StagesIndependent(t *testing.T) {
	m := v41ReducedModel(t)
	cfg := m.Cfg
	H := cfg.HiddenSize
	width := cfg.HeadDim
	cfg.DeepSeekV41.CompressRatios = []int{2}
	cfg.DeepSeekV41.IndexSourceLayerIDs = []int{0}
	cfg.IndexNHeads = 2
	cfg.IndexHeadDim = cfg.QKRopeHeadDim
	cfg.IndexTopK = 2
	m.Cfg = cfg

	type ts = synthTensor
	extra := []ts{
		{layerName(0, "attn.compressor.wkv.weight"), []int{width, H}},
		{layerName(0, "attn.compressor.wgate.weight"), []int{width, H}},
		{layerName(0, "attn.compressor.norm.weight"), []int{width}},
		{layerName(0, "indexer.wq_b.weight"), []int{cfg.IndexNHeads * cfg.IndexHeadDim, cfg.QLoraRank}},
		{layerName(0, "indexer.wk.weight"), []int{cfg.IndexHeadDim, width}},
		{layerName(0, "indexer.k_norm.weight"), []int{cfg.IndexHeadDim}},
		{layerName(0, "indexer.weights_proj.weight"), []int{cfg.IndexNHeads, H}},
	}
	man, raw := synthBuildRawResolved(extra, func(name string) synthElemFill {
		switch {
		case hasSuffix(name, "compressor.norm.weight") || hasSuffix(name, "indexer.k_norm.weight"):
			return synthConstFill(1.0)
		default:
			return synthMatmulFillFor(name)
		}
	})
	for k, v := range man {
		m.manifest[k] = v
	}
	for k, v := range raw {
		m.raw[k] = v
	}

	if err := m.v41ForwardAdmitted(); err != nil {
		t.Fatalf("(a) admission error = %v, want nil", err)
	}
	act := m.Forward([]int{2, 5, 1, 7})
	if act == nil || len(act.Logits) == 0 {
		t.Fatal("(a) forward produced no logits")
	}
	for ti, row := range act.Logits {
		if len(row) == 0 {
			t.Fatalf("(a) logits row %d empty", ti)
		}
		for i, v := range row {
			if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
				t.Fatalf("(a) logits[%d][%d]=%v non-finite", ti, i, v)
			}
		}
	}

	noW := v41ReducedModel(t)
	{
		c2 := noW.Cfg
		c2.DeepSeekV41.CompressRatios = []int{2}
		c2.DeepSeekV41.IndexSourceLayerIDs = []int{0}
		c2.IndexNHeads = 2
		c2.IndexHeadDim = c2.QKRopeHeadDim
		c2.IndexTopK = 2
		noW.Cfg = c2
	}
	if err := noW.v41ForwardAdmitted(); !errors.Is(err, ErrV41ForwardStage) {
		t.Fatalf("(b) missing-compressor admission error = %v, want ErrV41ForwardStage", err)
	}
	if err := panicAsError(func() { _ = noW.Forward([]int{1, 2}) }); !errors.Is(err, ErrV41ForwardStage) {
		t.Fatalf("(b) missing-compressor Forward panic = %v, want ErrV41ForwardStage", err)
	}

	for _, r := range []int{-1, -7} {
		bad := v41ReducedModel(t)
		bad.Cfg.DeepSeekV41.CompressRatios = []int{r}
		if err := bad.v41ForwardAdmitted(); !errors.Is(err, ErrV41ForwardStage) {
			t.Fatalf("(c) ratio %d admission error = %v, want ErrV41ForwardStage", r, err)
		}
	}

	p3, err := NewV41CompressorPool(3, 2)
	if err != nil {
		t.Fatal(err)
	}
	kvIn := [][]float32{{1.5, -2.0}, {4.0, 0.5}, {-3.0, 7.25}}
	scIn := [][]float32{{0.25, 1.0}, {-1.5, 0.0}, {2.0, -0.75}}
	var poolOut []float32
	for pos := 0; pos < 3; pos++ {
		got, emitted, err := p3.Push(pos, kvIn[pos], scIn[pos])
		if err != nil {
			t.Fatalf("(d) push %d: %v", pos, err)
		}
		if pos < 2 && (emitted || got != nil) {
			t.Fatalf("(d) push %d early emit = (%v,%v), want (nil,false)", pos, got, emitted)
		}
		if pos == 2 {
			if !emitted {
				t.Fatal("(d) final push did not emit")
			}
			poolOut = got
		}
	}
	want := make([]float32, 2)
	for dim := 0; dim < 2; dim++ {
		maxS := scIn[0][dim]
		for tok := 1; tok < 3; tok++ {
			if scIn[tok][dim] > maxS {
				maxS = scIn[tok][dim]
			}
		}
		exps := make([]float32, 3)
		var denom float32
		for tok := 0; tok < 3; tok++ {
			exps[tok] = float32(math.Exp(float64(scIn[tok][dim] - maxS)))
			denom += exps[tok]
		}
		var acc float32
		for tok := 0; tok < 3; tok++ {
			acc += kvIn[tok][dim] * (exps[tok] / denom)
		}
		want[dim] = acc
	}
	for dim := 0; dim < 2; dim++ {
		if poolOut[dim] != want[dim] {
			t.Fatalf("(d) pooled[%d] = %g, want %g (input kv=%v score=%v)", dim, poolOut[dim], want[dim], kvIn, scIn)
		}
	}

	qi := []float32{1, 1, 1, -1} // head0=(1,1), head1=(1,-1)
	ki := []float32{-2, -3}      // single key (headDim=2): head0 dot=-5, head1 dot=1
	wi := []float32{10, 1}
	sc, err := V41IndexerScore(qi, ki, wi, 2, 2, 1)
	if err != nil {
		t.Fatalf("(e) indexer score: %v", err)
	}
	if got := sc[0]; got != 1 {
		t.Fatalf("(e) score = %g, want 1 (ReLU-before); ReLU-after would be 0", got)
	}

	d0 := qi[0]*ki[0] + qi[1]*ki[1]
	d1 := qi[2]*ki[0] + qi[3]*ki[1]
	after := float32(0)
	if s := d0*wi[0] + d1*wi[1]; s > 0 {
		after = s
	}
	if after != 0 {
		t.Fatalf("(e) discriminating construction failed: ReLU-after = %g, want 0", after)
	}
}

func TestV41ForwardRopeTailInterleavedContract(t *testing.T) {
	const (
		hd      = 32
		ropeDim = 16
		theta   = 10000.0
	)
	cfg := Config{HeadDim: hd, QKNopeHeadDim: hd - ropeDim, QKRopeHeadDim: ropeDim, RopeTheta: theta}
	ident := func(n int) []float32 {
		v := make([]float32, n)
		for i := range v {
			v[i] = float32(i+1) * 0.125
		}
		return v
	}
	for _, pos := range []int{0, 1, 7, 41} {
		cos, sin := v41RopeTableForLayer(cfg, 0, pos)
		if len(cos) != ropeDim/2 || len(sin) != ropeDim/2 {
			t.Fatalf("pos %d: table len = %d/%d, want %d", pos, len(cos), len(sin), ropeDim/2)
		}
		got := ident(hd)
		applyRopeTailInterleaved(got, cos, sin, ropeDim)
		want := ident(hd)
		cpuOracleRopeTailInterleaved(want, pos, hd, ropeDim, theta)
		for i := 0; i < hd-ropeDim; i++ {
			if got[i] != float32(i+1)*0.125 {
				t.Fatalf("pos %d: prefix[%d] = %g, want %g (rotation leaked into the nope lane)", pos, i, got[i], float32(i+1)*0.125)
			}
			if got[i] != want[i] {
				t.Fatalf("pos %d: prefix[%d] = %g, oracle %g", pos, i, got[i], want[i])
			}
		}
		for i := 0; i < hd; i++ {
			if got[i] != want[i] {
				t.Fatalf("pos %d: tail-interleaved[%d] = %g, oracle %g", pos, i, got[i], want[i])
			}
		}
		if pos == 0 {
			continue
		}
		legacy := ident(hd)
		applyRopeRow(legacy, cos, sin)
		prefixMoved, tailMoved := false, false
		for i := 0; i < hd-ropeDim; i++ {
			if legacy[i] != got[i] {
				prefixMoved = true
			}
		}
		for i := hd - ropeDim; i < hd; i++ {
			if legacy[i] != got[i] {
				tailMoved = true
			}
		}
		if !prefixMoved || !tailMoved {
			t.Fatalf("pos %d: legacy half-split did not diverge (prefixMoved=%v tailMoved=%v); construction is not discriminating", pos, prefixMoved, tailMoved)
		}
	}
}

func TestV41ForwardRopeDimFailsClosed(t *testing.T) {
	for _, tc := range []struct {
		name string
		rope int
		hd   int
	}{
		{"zero", 0, 32},
		{"negative", -16, 32},
		{"odd", 15, 32},
		{"wider than head_dim", 64, 32},
	} {
		t.Run(tc.name, func(t *testing.T) {
			m := v41ReducedModel(t)
			m.Cfg.HeadDim = tc.hd
			m.Cfg.QKRopeHeadDim = tc.rope
			err := panicAsError(func() { _ = m.Forward([]int{1, 2}) })
			if !errors.Is(err, ErrV41ForwardStage) {
				t.Fatalf("Forward with qk_rope_head_dim=%d head_dim=%d error = %v, want ErrV41ForwardStage", tc.rope, tc.hd, err)
			}
		})
	}
}
