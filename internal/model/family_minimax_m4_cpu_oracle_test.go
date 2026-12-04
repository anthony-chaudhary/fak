package model

import (
	"encoding/binary"
	"encoding/json"
	"fmt"
	"math"
	"path/filepath"
	"sort"
	"testing"
)

type m4TestBuilder struct {
	cfg Config
	man map[string]tensorMeta
	raw []byte
}

func newM4TestBuilder(cfg Config) *m4TestBuilder {
	return &m4TestBuilder{cfg: cfg, man: make(map[string]tensorMeta)}
}

func (b *m4TestBuilder) add(name string, shape []int, vals []float32) {
	off := len(b.raw)
	nbytes := len(vals) * 4
	b.man[name] = tensorMeta{Dtype: "F32", Shape: shape, Offset: off, Nbytes: nbytes}
	buf := make([]byte, nbytes)
	for i, v := range vals {
		binary.LittleEndian.PutUint32(buf[i*4:], math.Float32bits(v))
	}
	b.raw = append(b.raw, buf...)
}

func (b *m4TestBuilder) build() *Model {
	return &Model{Cfg: b.cfg, manifest: b.man, raw: b.raw}
}

func buildMiniMaxM4Fixture(t *testing.T, lookahead, compress, topK int) (*Model, []int) {
	t.Helper()
	cfg := Config{
		ModelType:              "minimax_m4",
		Architectures:          []string{"MiniMaxM4ForCausalLM"},
		VocabSize:              32,
		HiddenSize:             64,
		IntermediateSize:       48,
		DenseIntermediateSize:  48,
		SharedIntermediateSize: 48,
		NumLayers:              6,
		NumHeads:               8,
		NumKVHeads:             1,
		HeadDim:                32,
		PartialRotaryFactor:    0.25,
		RopeTheta:              10000,
		RMSNormEps:             1e-6,
		QKNorm:                 true,
		NormGain1p:             true,
		UseMSA2:                true,
		SharedKV:               true,
		RotaryFreeValue:        true,
		IndexNHeads:            2,
		IndexHeadDim:           16,
		IndexBlockSize:         4,
		IndexTopKBlocks:        topK,
		IndexLocalBlocks:       1,
		IndexInitBlocks:        1,
		IndexCompressFactor:    compress,
		IndexLookaheadLayers:   lookahead,
		NumExperts:             4,
		NumExpertsPerTok:       2,
		NSharedExperts:         1,
		MoELayerSchedule:       []int{0, 0, 1, 1, 1, 1},
		RoutedScalingFactor:    1.5,
		ScoringFunc:            "sigmoid",
		NormTopKProb:           true,
		LayerTypes:             []string{"minimax_m4_msa2", "minimax_m4_msa2", "minimax_m4_msa2", "minimax_m4_msa2", "minimax_m4_msa2", "minimax_m4_msa2"},
	}

	m := newM4TestBuilder(cfg)
	seq := 0
	fill := func(n int) []float32 {
		out := make([]float32, n)
		for i := range out {
			seq++
			out[i] = float32(math.Sin(float64(seq)*0.37)) * 0.08
		}
		return out
	}
	fillSmall := func(n int) []float32 {
		out := make([]float32, n)
		for i := range out {
			seq++
			out[i] = float32(math.Cos(float64(seq)*0.23)) * 0.02
		}
		return out
	}

	H, hd, nH := cfg.HiddenSize, cfg.HeadDim, cfg.NumHeads
	vDim := cfg.msa2ValueDim()
	nIdx, dI := cfg.IndexNHeads, cfg.IndexHeadDim
	I := cfg.IntermediateSize

	m.add("model.embed_tokens.weight", []int{cfg.VocabSize, H}, fill(cfg.VocabSize*H))
	m.add("model.norm.weight", []int{H}, fillSmall(H))
	m.add("lm_head.weight", []int{cfg.VocabSize, H}, fill(cfg.VocabSize*H))

	for l := 0; l < cfg.NumLayers; l++ {
		p := func(s string) string { return layerName(l, s) }
		m.add(p("input_layernorm.weight"), []int{H}, fillSmall(H))
		m.add(p("post_attention_layernorm.weight"), []int{H}, fillSmall(H))
		m.add(p("self_attn.q_proj.weight"), []int{nH * hd, H}, fill(nH*hd*H))
		m.add(p("self_attn.kv_proj.weight"), []int{hd, H}, fill(hd*H))
		m.add(p("self_attn.o_proj.weight"), []int{H, nH * vDim}, fill(H*nH*vDim))
		m.add(p("self_attn.q_norm.weight"), []int{hd}, fillSmall(hd))
		m.add(p("self_attn.k_norm.weight"), []int{hd}, fillSmall(hd))

		m.add(p("self_attn.indexer.q_proj.weight"), []int{nIdx * dI, H}, fill(nIdx*dI*H))
		m.add(p("self_attn.indexer.k_proj.weight"), []int{dI, H}, fill(dI*H))
		m.add(p("self_attn.indexer.q_norm.weight"), []int{dI}, fillSmall(dI))
		m.add(p("self_attn.indexer.k_norm.weight"), []int{dI}, fillSmall(dI))
		m.add(p("self_attn.indexer.pool_q.weight"), []int{dI}, fill(dI))

		if cfg.MoELayerSchedule[l] == 0 {
			m.add(p("mlp.gate_proj.weight"), []int{I, H}, fill(I*H))
			m.add(p("mlp.up_proj.weight"), []int{I, H}, fill(I*H))
			m.add(p("mlp.down_proj.weight"), []int{H, I}, fill(H*I))
		} else {
			m.add(routerName(l), []int{cfg.NumExperts, H}, fill(cfg.NumExperts*H))
			m.add(p("mlp.gate.e_score_correction_bias"), []int{cfg.NumExperts}, fillSmall(cfg.NumExperts))
			for e := 0; e < cfg.NumExperts; e++ {
				m.add(expertName(l, e, "gate_proj.weight"), []int{I, H}, fill(I*H))
				m.add(expertName(l, e, "up_proj.weight"), []int{I, H}, fill(I*H))
				m.add(expertName(l, e, "down_proj.weight"), []int{H, I}, fill(H*I))
			}
			m.add(p("mlp.shared_experts.gate_proj.weight"), []int{I, H}, fill(I*H))
			m.add(p("mlp.shared_experts.up_proj.weight"), []int{I, H}, fill(I*H))
			m.add(p("mlp.shared_experts.down_proj.weight"), []int{H, I}, fill(H*I))
		}
	}

	prompt := []int{1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31, 2}
	return m.build(), prompt
}

func m4RefRMSNorm1p(x, w []float32, eps float32) []float32 {
	var ss float64
	for _, v := range x {
		ss += float64(v) * float64(v)
	}
	inv := float32(1.0 / math.Sqrt(ss/float64(len(x))+float64(eps)))
	out := make([]float32, len(x))
	for i, v := range x {
		out[i] = v * inv * (1.0 + w[i])
	}
	return out
}

func m4RefMatVec(w, x []float32, rows, cols int) []float32 {
	out := make([]float32, rows)
	for r := 0; r < rows; r++ {
		var sum float64
		row := w[r*cols : (r+1)*cols]
		for c := 0; c < cols; c++ {
			sum += float64(row[c]) * float64(x[c])
		}
		out[r] = float32(sum)
	}
	return out
}

func m4RefPartialRope(v []float32, pos, rotDim int, theta float64) {
	half := rotDim / 2
	for i := 0; i < half; i++ {
		freq := 1.0 / math.Pow(theta, float64(2*i)/float64(rotDim))
		ang := float64(pos) * freq
		c, s := float32(math.Cos(ang)), float32(math.Sin(ang))
		x1, x2 := v[i], v[i+half]
		v[i] = x1*c - x2*s
		v[i+half] = x2*c + x1*s
	}
}

func m4RefSoftmax(x []float64) []float64 {
	mx := x[0]
	for _, v := range x[1:] {
		if v > mx {
			mx = v
		}
	}
	out := make([]float64, len(x))
	var sum float64
	for i, v := range x {
		out[i] = math.Exp(v - mx)
		sum += out[i]
	}
	for i := range out {
		out[i] /= sum
	}
	return out
}

func m4IndependentRefForward(m *Model, ids []int) []float32 {
	cfg := m.Cfg
	seq := len(ids)
	H, hd, nH := cfg.HiddenSize, cfg.HeadDim, cfg.NumHeads
	rot := cfg.rotaryDim()
	vDim := hd - rot
	nIdx, dI := cfg.IndexNHeads, cfg.IndexHeadDim
	B_k, topK, local, initB := cfg.IndexBlockSize, cfg.IndexTopKBlocks, cfg.IndexLocalBlocks, cfg.IndexInitBlocks
	comp := cfg.IndexCompressFactor
	lookahead := cfg.IndexLookaheadLayers
	eps := float32(cfg.RMSNormEps)
	I := cfg.IntermediateSize

	embed := m.tensor("model.embed_tokens.weight")
	x := make([][]float32, seq)
	for t, id := range ids {
		x[t] = append([]float32(nil), embed[id*H:(id+1)*H]...)
	}
	postAttn := make([][][]float32, cfg.NumLayers)

	for l := 0; l < cfg.NumLayers; l++ {
		p := func(s string) string { return layerName(l, s) }
		inNorm := m.tensor(p("input_layernorm.weight"))
		xn := make([][]float32, seq)
		idxIn := make([][]float32, seq)
		for t := 0; t < seq; t++ {
			xn[t] = m4RefRMSNorm1p(x[t], inNorm, eps)
			if lookahead > 0 && l >= lookahead {
				idxIn[t] = m4RefRMSNorm1p(postAttn[l-lookahead][t], inNorm, eps)
			} else {
				idxIn[t] = xn[t]
			}
		}

		wq := m.tensor(p("self_attn.q_proj.weight"))
		wkv := m.tensor(p("self_attn.kv_proj.weight"))
		wo := m.tensor(p("self_attn.o_proj.weight"))
		qn := m.tensor(p("self_attn.q_norm.weight"))
		kn := m.tensor(p("self_attn.k_norm.weight"))

		q := make([][]float32, seq)
		c := make([][]float32, seq)
		for t := 0; t < seq; t++ {
			qt := m4RefMatVec(wq, xn[t], nH*hd, H)
			ct := m4RefMatVec(wkv, xn[t], hd, H)
			for h := 0; h < nH; h++ {
				sub := m4RefRMSNorm1p(qt[h*hd:(h+1)*hd], qn, eps)
				m4RefPartialRope(sub, t, rot, cfg.RopeTheta)
				copy(qt[h*hd:(h+1)*hd], sub)
			}
			ct = m4RefRMSNorm1p(ct, kn, eps)
			m4RefPartialRope(ct, t, rot, cfg.RopeTheta)
			q[t] = qt
			c[t] = ct
		}

		wiq := m.tensor(p("self_attn.indexer.q_proj.weight"))
		wik := m.tensor(p("self_attn.indexer.k_proj.weight"))
		iqn := m.tensor(p("self_attn.indexer.q_norm.weight"))
		ikn := m.tensor(p("self_attn.indexer.k_norm.weight"))
		qHat := m.tensor(p("self_attn.indexer.pool_q.weight"))

		iq := make([][]float32, seq)
		ik := make([][]float32, seq)
		for t := 0; t < seq; t++ {
			iqt := m4RefMatVec(wiq, idxIn[t], nIdx*dI, H)
			for h := 0; h < nIdx; h++ {
				sub := m4RefRMSNorm1p(iqt[h*dI:(h+1)*dI], iqn, eps)
				m4RefPartialRope(sub, t, rot, cfg.RopeTheta)
				copy(iqt[h*dI:(h+1)*dI], sub)
			}
			ikt := m4RefRMSNorm1p(m4RefMatVec(wik, idxIn[t], dI, H), ikn, eps)
			m4RefPartialRope(ikt, t, rot, cfg.RopeTheta)
			iq[t] = iqt
			ik[t] = ikt
		}

		postAttn[l] = make([][]float32, seq)
		for t := 0; t < seq; t++ {
			nCausal := t + 1
			nWin := (nCausal + comp - 1) / comp
			bscores := map[int]float64{}
			for w := 0; w < nWin; w++ {
				s, e := w*comp, (w+1)*comp
				if e > nCausal {
					e = nCausal
				}
				ck := make([]float32, dI)
				if e-s == 1 {
					copy(ck, ik[s])
				} else {
					wl := make([]float64, e-s)
					for i := s; i < e; i++ {
						var d float64
						for k := 0; k < dI; k++ {
							d += float64(qHat[k]) * float64(ik[i][k])
						}
						wl[i-s] = d / math.Sqrt(float64(dI))
					}
					pw := m4RefSoftmax(wl)
					for i := s; i < e; i++ {
						for k := 0; k < dI; k++ {
							ck[k] += float32(pw[i-s]) * ik[i][k]
						}
					}
				}
				b := s / B_k
				for h := 0; h < nIdx; h++ {
					var d float64
					for k := 0; k < dI; k++ {
						d += float64(iq[t][h*dI+k]) * float64(ck[k])
					}
					sc := d / math.Sqrt(float64(dI))
					if cur, ok := bscores[b]; !ok || sc > cur {
						bscores[b] = sc
					}
				}
			}
			qb := t / B_k
			type cand struct {
				b int
				s float64
			}
			var cands []cand
			for b, sc := range bscores {
				if (initB > 0 && b < initB) || (local > 0 && b <= qb && b >= qb-local+1) {
					sc = math.Inf(1)
				}
				cands = append(cands, cand{b, sc})
			}
			sort.SliceStable(cands, func(i, j int) bool {
				if cands[i].s == cands[j].s {
					return cands[i].b < cands[j].b
				}
				return cands[i].s > cands[j].s
			})
			selBlocks := map[int]bool{}
			for i := 0; i < topK && i < len(cands); i++ {
				selBlocks[cands[i].b] = true
			}
			var keys []int
			for j := 0; j < nCausal; j++ {
				if selBlocks[j/B_k] {
					keys = append(keys, j)
				}
			}

			attnFlat := make([]float32, nH*vDim)
			for h := 0; h < nH; h++ {
				logits := make([]float64, len(keys))
				for i, kp := range keys {
					var d float64
					for k := 0; k < hd; k++ {
						d += float64(q[t][h*hd+k]) * float64(c[kp][k])
					}
					logits[i] = d / math.Sqrt(float64(hd))
				}
				probs := m4RefSoftmax(logits)
				for i, kp := range keys {
					for k := 0; k < vDim; k++ {
						attnFlat[h*vDim+k] += float32(probs[i]) * c[kp][rot+k]
					}
				}
			}
			ao := m4RefMatVec(wo, attnFlat, H, nH*vDim)
			for k := 0; k < H; k++ {
				x[t][k] += ao[k]
			}
			postAttn[l][t] = append([]float32(nil), x[t]...)
		}

		mlpNorm := m.tensor(p("post_attention_layernorm.weight"))
		runMLP := func(gateW, upW, downW, in []float32) []float32 {
			g := m4RefMatVec(gateW, in, I, H)
			u := m4RefMatVec(upW, in, I, H)
			act := make([]float32, I)
			for i := 0; i < I; i++ {
				sig := float32(1.0 / (1.0 + math.Exp(-float64(g[i]))))
				act[i] = g[i] * sig * u[i]
			}
			return m4RefMatVec(downW, act, H, I)
		}
		for t := 0; t < seq; t++ {
			mn := m4RefRMSNorm1p(x[t], mlpNorm, eps)
			delta := make([]float32, H)
			if cfg.MoELayerSchedule[l] == 0 {
				delta = runMLP(m.tensor(p("mlp.gate_proj.weight")), m.tensor(p("mlp.up_proj.weight")), m.tensor(p("mlp.down_proj.weight")), mn)
			} else {
				rlogits := m4RefMatVec(m.tensor(routerName(l)), mn, cfg.NumExperts, H)
				bias := m.tensor(p("mlp.gate.e_score_correction_bias"))
				sig := make([]float64, cfg.NumExperts)
				type rpick struct {
					e int
					s float64
				}
				picks := make([]rpick, cfg.NumExperts)
				for e := 0; e < cfg.NumExperts; e++ {
					sig[e] = 1.0 / (1.0 + math.Exp(-float64(rlogits[e])))
					picks[e] = rpick{e, sig[e] + float64(bias[e])}
				}
				sort.SliceStable(picks, func(i, j int) bool { return picks[i].s > picks[j].s })
				var wsum float64
				for i := 0; i < cfg.NumExpertsPerTok; i++ {
					wsum += sig[picks[i].e]
				}
				for i := 0; i < cfg.NumExpertsPerTok; i++ {
					e := picks[i].e
					wt := float32(cfg.RoutedScalingFactor * sig[e] / wsum)
					eo := runMLP(m.tensor(expertName(l, e, "gate_proj.weight")), m.tensor(expertName(l, e, "up_proj.weight")), m.tensor(expertName(l, e, "down_proj.weight")), mn)
					for k := 0; k < H; k++ {
						delta[k] += wt * eo[k]
					}
				}
				sh := runMLP(m.tensor(p("mlp.shared_experts.gate_proj.weight")), m.tensor(p("mlp.shared_experts.up_proj.weight")), m.tensor(p("mlp.shared_experts.down_proj.weight")), mn)
				for k := 0; k < H; k++ {
					delta[k] += sh[k]
				}
			}
			for k := 0; k < H; k++ {
				x[t][k] += delta[k]
			}
		}
	}

	fn := m4RefRMSNorm1p(x[seq-1], m.tensor("model.norm.weight"), eps)
	return m4RefMatVec(m.tensor("lm_head.weight"), fn, cfg.VocabSize, H)
}

// fak-test:runtime fast est=1s
func TestMiniMaxM4CPUNumericOracle(t *testing.T) {
	m, prompt := buildMiniMaxM4Fixture(t, 2, 4, 3)
	refLogits := m4IndependentRefForward(m, prompt)
	act := m.Forward(prompt)
	goLogits := act.Logits[len(act.Logits)-1]
	if diff := maxAbsDiffF32(goLogits, refLogits); diff > 1e-4 {
		t.Fatalf("cacheless Forward vs independent ref maxAbsDiff = %g > 1e-4", diff)
	}

	s := &Session{M: m, Cache: NewKVCache(m.Cfg)}
	_ = s.Prefill(prompt[:len(prompt)-1])
	stepLogits := s.Step(prompt[len(prompt)-1])
	if diff := maxAbsDiffF32(stepLogits, refLogits); diff > 1e-4 {
		t.Fatalf("Session Prefill+Step vs ref maxAbsDiff = %g > 1e-4", diff)
	}

	cloned := s.Cache.CloneWithReserve(4)
	if cloned.Len() != len(prompt) {
		t.Fatalf("CloneWithReserve len = %d, want %d", cloned.Len(), len(prompt))
	}

	// Middle-span Evict(2, 2): verify survivor re-RoPE is bit-exact on C and IndexK.
	s2 := &Session{M: m, Cache: NewKVCache(m.Cfg)}
	s2.Prefill(prompt)
	if removed := s2.Cache.Evict(2, 2); removed != 2 || s2.Cache.Len() != len(prompt)-2 {
		t.Fatalf("Evict removed = %d (len=%d), want 2", removed, s2.Cache.Len())
	}
	rot := m.Cfg.rotaryDim()
	hd := m.Cfg.HeadDim
	idxDim := m.Cfg.IndexHeadDim
	for l := 0; l < m.Cfg.NumLayers; l++ {
		for pos := 2; pos < s2.Cache.Len(); pos++ {
			cos, sin := ropeRowForLayer(m.Cfg, l, pos)
			wantC := append([]float32(nil), s2.Cache.msa2.Craw[l][pos*hd:(pos+1)*hd]...)
			applyRopeRow(wantC[:rot], cos, sin)
			if d := maxAbsDiffF32(s2.Cache.msa2.C[l][pos*hd:(pos+1)*hd], wantC); d != 0 {
				t.Fatalf("layer %d pos %d C re-RoPE drift = %g", l, pos, d)
			}
			wantK := append([]float32(nil), s2.Cache.msa2.IndexKraw[l][pos*idxDim:(pos+1)*idxDim]...)
			applyRopeRow(wantK[:rot], cos, sin)
			if d := maxAbsDiffF32(s2.Cache.msa2.IndexK[l][pos*idxDim:(pos+1)*idxDim], wantK); d != 0 {
				t.Fatalf("layer %d pos %d IndexK re-RoPE drift = %g", l, pos, d)
			}
		}
	}

	// Tail-span Evict + Step must match fresh Forward on the truncated prefix + new token.
	s3 := &Session{M: m, Cache: NewKVCache(m.Cfg)}
	s3.Prefill(prompt)
	if removed := s3.Cache.Evict(len(prompt)-2, 2); removed != 2 {
		t.Fatalf("tail Evict removed = %d, want 2", removed)
	}
	evictNext := s3.Step(19)
	survivors := append(append([]int(nil), prompt[:len(prompt)-2]...), 19)
	freshAct := m.Forward(survivors)
	fresh := freshAct.Logits[len(freshAct.Logits)-1]
	if diff := maxAbsDiffF32(evictNext, fresh); diff > 1e-4 {
		t.Fatalf("tail Evict + Step vs fresh Forward maxAbsDiff = %g > 1e-4", diff)
	}

	// Non-vacuity: changing lookahead (2 vs 1) or topK (3 vs 5) must change logits.
	mLook1, _ := buildMiniMaxM4Fixture(t, 1, 4, 3)
	look1Act := mLook1.Forward(prompt)
	if diff := maxAbsDiffF32(goLogits, look1Act.Logits[len(look1Act.Logits)-1]); diff < 1e-6 {
		t.Fatalf("lookahead=2 vs lookahead=1 produced identical logits (diff=%g)", diff)
	}
	mDenseK, _ := buildMiniMaxM4Fixture(t, 2, 4, 5)
	denseKAct := mDenseK.Forward(prompt)
	if diff := maxAbsDiffF32(goLogits, denseKAct.Logits[len(denseKAct.Logits)-1]); diff < 1e-6 {
		t.Fatalf("topK=2 vs topK=4 produced identical logits (diff=%g)", diff)
	}
}

// fak-test:runtime fast est=1s
func TestMiniMaxM4MFlashKVOffloadParity(t *testing.T) {
	tmp := filepath.Join(t.TempDir(), "mflashkv.bin")
	store, err := NewMFlashKVStore(tmp, 68, 16, 256, 1)
	if err != nil {
		t.Fatal(err)
	}
	defer store.Close()
	if store.BlockBytes() != 4096 {
		t.Fatalf("real M4 FP8 block size = %d, want 4096", store.BlockBytes())
	}

	payload0 := make([]byte, 4096)
	payload1 := make([]byte, 4096)
	for i := range payload0 {
		payload0[i] = byte((i*7 + 3) & 0xff)
		payload1[i] = byte((i*13 + 5) & 0xff)
	}
	if err := store.PutBlock(0, 0, payload0); err != nil {
		t.Fatal(err)
	}
	if err := store.PutBlock(0, 1, payload1); err != nil {
		t.Fatal(err)
	}
	if err := store.Prefetch(0, []int{0, 1}); err != nil {
		t.Fatal(err)
	}
	got0, err := store.GetBlock(0, 0)
	if err != nil {
		t.Fatal(err)
	}
	got1, err := store.GetBlock(0, 1)
	if err != nil {
		t.Fatal(err)
	}
	for i := range payload0 {
		if got0[i] != payload0[i] || got1[i] != payload1[i] {
			t.Fatalf("MFlashKV byte mismatch at %d", i)
		}
	}
	st := store.Stats()
	if st.Hits != 2 || st.Misses != 0 || st.SSDReads != 2 || st.BytesRead != 8192 {
		t.Fatalf("unexpected MFlashKV stats = %+v", st)
	}
}

// fak-test:runtime fast est=1s
func TestMiniMaxM4RealDimsGeometryAndKVBudget(t *testing.T) {
	raw := `{
		"model_type": "minimax_m4",
		"architectures": ["MiniMaxM4ForCausalLM"],
		"hidden_size": 7168,
		"num_hidden_layers": 68,
		"num_attention_heads": 128,
		"num_key_value_heads": 1,
		"head_dim": 256,
		"rotary_dim": 64,
		"partial_rotary_factor": 0.25,
		"intermediate_size": 5120,
		"shared_intermediate_size": 5120,
		"num_local_experts": 384,
		"num_experts_per_tok": 4,
		"n_shared_experts": 1,
		"max_position_embeddings": 1048576,
		"norm_gain_1p": true,
		"qk_norm": true,
		"sparse_attention_config": {
			"use_sparse_attention": true,
			"sparse_attention_version": 2,
			"use_msa2": true,
			"shared_kv": true,
			"rotary_free_value": true,
			"sparse_index_dim": 128,
			"sparse_num_index_heads": 16,
			"sparse_topk_blocks": 128,
			"sparse_block_size": 16,
			"sparse_score_type": "max",
			"sparse_init_block": 1,
			"sparse_local_block": 1,
			"sparse_index_compress_factor": 4,
			"sparse_lookahead_layers": 2,
			"sparse_attention_freq": ` + func() string {
		a := make([]int, 68)
		for i := range a {
			a[i] = 1
		}
		b, _ := json.Marshal(a)
		return string(b)
	}() + `,
			"sparse_disable_index_value": ` + func() string {
		a := make([]int, 68)
		for i := range a {
			a[i] = 1
		}
		b, _ := json.Marshal(a)
		return string(b)
	}() + `
		}
	}`
	var cfg Config
	if err := json.Unmarshal([]byte(raw), &cfg); err != nil {
		t.Fatal(err)
	}
	if !cfg.isMiniMaxM4() || cfg.msa2ValueDim() != 192 || cfg.msa2CompressFactor() != 4 || cfg.msa2LookaheadLayers() != 2 {
		t.Fatalf("unexpected M4 derived axes: m4=%v vdim=%d comp=%d look=%d", cfg.isMiniMaxM4(), cfg.msa2ValueDim(), cfg.msa2CompressFactor(), cfg.msa2LookaheadLayers())
	}
	fp, err := ClassifyForwardPath(cfg, nil)
	if err != nil || fp != ForwardMiniMaxM4 {
		t.Fatalf("ClassifyForwardPath = (%q, %v), want %q", fp, err, ForwardMiniMaxM4)
	}
	fp8KVBytesPerToken := cfg.NumLayers * cfg.HeadDim
	if fp8KVBytesPerToken != 17408 {
		t.Fatalf("FP8 shared-KV bytes/token = %d, want 17408", fp8KVBytesPerToken)
	}
	ssdPageBytes := cfg.IndexBlockSize * cfg.HeadDim
	if ssdPageBytes != 4096 {
		t.Fatalf("SSD page bytes = %d, want 4096", ssdPageBytes)
	}
}

func BenchmarkMiniMaxM4Indexer(b *testing.B) {
	for _, seq := range []int{64, 256, 1024, 4096} {
		b.Run(fmt.Sprintf("N=%d", seq), func(b *testing.B) {
			idxDim, nIdx, B_k, comp := 128, 16, 16, 4
			q := make([][]float32, nIdx)
			for h := range q {
				q[h] = make([]float32, idxDim)
				q[h][0] = 1
			}
			nWin := seq / comp
			ck := make([][]float32, nWin)
			for w := range ck {
				ck[w] = make([]float32, idxDim)
				ck[w][0] = 0.5
			}
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				bs := make(map[int]float64, seq/B_k)
				for w := 0; w < nWin; w++ {
					blk := (w * comp) / B_k
					for h := 0; h < nIdx; h++ {
						sc := float64(dot(q[h], ck[w]))
						if cur, ok := bs[blk]; !ok || sc > cur {
							bs[blk] = sc
						}
					}
				}
				_ = msa2SelectBlocks(bs, seq-1, B_k, 128, 1, 1)
			}
		})
	}
}
