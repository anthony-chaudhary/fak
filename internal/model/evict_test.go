package model

import "testing"

func greedyContinue(s *Session, logits []float32, n int) []int {
	out := make([]int, 0, n)
	for i := 0; i < n; i++ {
		nx := argmax(logits)
		out = append(out, nx)
		if s.M.Cfg.IsEOS(nx) {
			break
		}
		logits = s.Step(nx)
	}
	return out
}

func eq(a, b []int) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

func TestEvictRepositionsWithLayerSpecificRopeTheta(t *testing.T) {
	cfg := Config{
		HiddenSize:        32,
		NumLayers:         2,
		NumHeads:          4,
		NumKVHeads:        2,
		HeadDim:           8,
		IntermediateSize:  64,
		VocabSize:         97,
		RMSNormEps:        1e-5,
		RopeTheta:         10000,
		RopeThetaPerLayer: []float64{10000, 1000000},
		BlockTopology:     SandwichNorm,
	}
	m := NewSynthetic(cfg)
	s := m.NewSession()
	all := []int{3, 17, 5, 23, 41, 2, 19}
	s.Prefill(all)
	s.Cache.Evict(2, 2)

	w, hd, nKV := s.Cache.kvStride(), cfg.HeadDim, cfg.NumKVHeads
	for i := 0; i < s.Cache.Len(); i++ {
		for l := 0; l < cfg.NumLayers; l++ {
			c, sn := ropeRowForLayer(cfg, l, i)
			for h := 0; h < nKV; h++ {
				want := append([]float32(nil), s.Cache.Kraw[l][i*w+h*hd:i*w+(h+1)*hd]...)
				applyRopeRow(want, c, sn)
				got := s.Cache.K[l][i*w+h*hd : i*w+(h+1)*hd]
				assertFloat32BitsEqual(t, "layer-specific evict L"+itoa(l)+" h"+itoa(h)+" pos"+itoa(i), want, got)
			}
		}
	}
}

func TestKVQuarantineEqualsNeverSaw(t *testing.T) {
	m, doc := loadFixture(t)
	ev := doc.Eviction
	if len(ev.NeverGreedy) == 0 {
		t.Skip("no eviction fixture; re-run export_oracle.py")
	}
	cfg := m.Cfg
	P, Q := len(ev.PrefixIds), len(ev.PoisonIds)
	n := len(ev.NeverGreedy)

	s := m.NewSession()
	s.Prefill(ev.PrefixIds)
	s.Prefill(ev.PoisonIds)
	if s.Cache.Len() != P+Q {
		t.Fatalf("pre-evict cache len %d != %d", s.Cache.Len(), P+Q)
	}
	if removed := s.Cache.Evict(P, Q); removed != Q || s.Cache.Len() != P {
		t.Fatalf("evict removed %d (want %d), cache len %d (want %d)", removed, Q, s.Cache.Len(), P)
	}
	logits := s.Prefill(ev.QueryIds) // query prefilled AFTER eviction — never sees poison
	gotEvict := greedyContinue(s, logits, n)
	t.Logf("EVICT(write-time) go=%v", gotEvict)
	t.Logf("NEVER (HF ref)    hf=%v", ev.NeverGreedy)
	if !eq(gotEvict, ev.NeverGreedy) {
		t.Errorf("write-time KV-evicted continuation != HF never-saw-poison\n  go=%v\n  hf=%v",
			gotEvict, ev.NeverGreedy)
	}

	rep := m.NewSession()
	rep.Prefill(append(append(append([]int{}, ev.PrefixIds...), ev.PoisonIds...), ev.QueryIds...))
	rep.Cache.Evict(P, Q)
	w, hd, nKV := rep.Cache.kvStride(), cfg.HeadDim, cfg.NumKVHeads
	var maxRe float64
	for i := 0; i < rep.Cache.Len(); i++ {
		for l := 0; l < cfg.NumLayers; l++ {
			c, sn := ropeRowForLayer(cfg, l, i)
			for h := 0; h < nKV; h++ {
				want := append([]float32(nil), rep.Cache.Kraw[l][i*w+h*hd:i*w+(h+1)*hd]...)
				applyRopeRow(want, c, sn)
				if d, _ := maxAbsDiff(want, rep.Cache.K[l][i*w+h*hd:i*w+(h+1)*hd]); d > maxRe {
					maxRe = d
				}
			}
		}
	}
	t.Logf("reposition invariant K==RoPE(Kraw,newpos): max|Δ|=%.3e (tol=%.0e)", maxRe, fmaCrossPathTol)
	if maxRe > fmaCrossPathTol {
		t.Errorf("reposition drifted beyond FMA noise (max|Δ|=%.3e > %.0e) — composing rotations", maxRe, fmaCrossPathTol)
	}

	ql := ev.QueryIds
	mid := m.NewSession()
	mid.Prefill(append(append(append([]int{}, ev.PrefixIds...), ev.PoisonIds...), ql[:len(ql)-1]...))
	mid.Cache.Evict(P, Q)           // query[:-1] already absorbed the poison
	lmid := mid.Step(ql[len(ql)-1]) // continue from the contaminated context
	gotMid := greedyContinue(mid, lmid, n)
	t.Logf("MIDDLE(too-late) go=%v", gotMid)
	if eq(gotMid, ev.NeverGreedy) {
		t.Errorf("middle-span evict equaled never — the contamination model is wrong")
	} else {
		t.Logf("✓ a span evicted after downstream tokens attended is NOT un-seen — quarantine must be write-time")
	}

	s2 := m.NewSession()
	lg2 := s2.Prefill(append(append(append([]int{}, ev.PrefixIds...), ev.PoisonIds...), ev.QueryIds...))
	gotPoison := greedyContinue(s2, lg2, len(ev.PoisonedGreedy))
	t.Logf("POISON go=%v", gotPoison)
	t.Logf("POISON hf=%v", ev.PoisonedGreedy)
	if !eq(gotPoison, ev.PoisonedGreedy) {
		t.Errorf("un-evicted continuation != HF poisoned\n  go=%v\n  hf=%v", gotPoison, ev.PoisonedGreedy)
	}
	if eq(gotPoison[:n], ev.NeverGreedy) {
		t.Errorf("poison had NO effect — the quarantine witness would be vacuous")
	} else {
		t.Logf("✓ poison perturbs generation (poisoned != never), so the eviction guarantee is non-trivial")
	}
}
