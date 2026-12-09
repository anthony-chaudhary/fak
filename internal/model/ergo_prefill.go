package model

import (
	"fmt"
	"os"
)

type ergoWavePair struct {
	tok  int
	slot int
	eid  int32
}

type ergoExpertWave struct {
	experts []int32
	pairs   []ergoWavePair
}

func planErgoExpertWaves(picks [][]routePick, numExperts, slots int, isResident func(int) bool) []ergoExpertWave {
	if len(picks) == 0 || numExperts <= 0 || slots <= 0 {
		return nil
	}
	seen := make([]bool, numExperts)
	var resident, cold []int32
	for _, tPicks := range picks {
		for _, pk := range tPicks {
			e := pk.expert
			if e < 0 || e >= numExperts || seen[e] {
				continue
			}
			seen[e] = true
			if isResident != nil && isResident(e) {
				resident = append(resident, int32(e))
			} else {
				cold = append(cold, int32(e))
			}
		}
	}
	ordered := make([]int32, 0, len(resident)+len(cold))
	ordered = append(ordered, resident...)
	ordered = append(ordered, cold...)
	if len(ordered) == 0 {
		return nil
	}
	nwaves := (len(ordered) + slots - 1) / slots
	waves := make([]ergoExpertWave, nwaves)
	expWave := make([]int, numExperts)
	for i, eid := range ordered {
		w := i / slots
		waves[w].experts = append(waves[w].experts, eid)
		expWave[eid] = w
	}
	for t, tPicks := range picks {
		for sIdx, pk := range tPicks {
			e := pk.expert
			if e < 0 || e >= numExperts {
				continue
			}
			w := expWave[e]
			waves[w].pairs = append(waves[w].pairs, ergoWavePair{tok: t, slot: sIdx, eid: int32(e)})
		}
	}
	return waves
}

func (l *ergoExpertLRU) routedWave(m *Model, layer int, xns [][]float32, picks [][]routePick) [][]float32 {
	cfg := m.Cfg
	T, H, I := len(xns), cfg.HiddenSize, cfg.expertIntermediate()
	k := cfg.NumExpertsPerTok
	ug, dg := l.up.group(layer), l.down.group(layer)
	entries, err := ug.b.LayerEntries(layer)
	if err != nil {
		panic(err)
	}
	waves := planErgoExpertWaves(picks, cfg.NumExperts, l.slots, func(eid int) bool {
		return eid >= 0 && eid < len(entries) && entries[eid].Resident
	})
	rawOut := make([]float32, T*k*H)
	for _, w := range waves {
		before := l.refillBytes()
		if _, err := ug.b.PrepareExpertPtrs(layer, w.experts); err != nil {
			panic(fmt.Sprintf("model: ergo expert-lru layer %d wave prepare up: %v", layer, err))
		}
		if _, err := dg.b.PrepareExpertPtrs(layer, w.experts); err != nil {
			panic(fmt.Sprintf("model: ergo expert-lru layer %d wave prepare down: %v", layer, err))
		}
		l.curTokenMiss += l.refillBytes() - before

		for p := 0; p < len(w.pairs); {
			tok := w.pairs[p].tok
			q := p + 1
			for q < len(w.pairs) && w.pairs[q].tok == tok {
				q++
			}
			mCount := q - p
			ids := make([]int32, mCount)
			for i := 0; i < mCount; i++ {
				ids[i] = w.pairs[p+i].eid
			}
			down := growF32(&l.down32, mCount*H)
			fused, err := ug.b.ExpertReLU2MLP(dg.b, layer, I, H, ug.dt, dg.dt, ids, xns[tok], down, mCount)
			if err != nil {
				panic(fmt.Sprintf("model: ergo expert-lru layer %d wave fused relu2 mlp: %v", layer, err))
			}
			if fused {
				l.fusedMLPs++
				l.requireResident(ug.b, layer, ids)
				l.requireResident(dg.b, layer, ids)
			} else {
				l.routedTwoStep(layer, I, H, ug, dg, ids, xns[tok], down)
			}
			for i := 0; i < mCount; i++ {
				slot := w.pairs[p+i].slot
				dstOff := (tok*k + slot) * H
				copy(rawOut[dstOff:dstOff+H], down[i*H:(i+1)*H])
			}
			p = q
		}
	}
	deltas := make([][]float32, T)
	for t := 0; t < T; t++ {
		deltas[t] = ergoAccumulateExpertOutputs(m, layer, picks[t], rawOut[t*k*H:(t+1)*k*H])
	}
	return deltas
}

func (s *Session) tryPrefillErgoWave(ids []int) ([]float32, bool) {
	if len(ids) <= 1 || s.tapActive != nil || os.Getenv("FAK_ERGO_PREFILL_WAVE") == "0" {
		return nil, false
	}
	m, cfg := s.M, s.M.Cfg
	if cfg.BlockTopology == ParallelResidual {
		return nil, false
	}
	mat := s.ergoMatKernel()
	lru, _, ok := ergoLRUFor(mat, make([]float32, cfg.HiddenSize))
	if !ok || lru == nil {
		return nil, false
	}

	T := len(ids)
	H := cfg.HiddenSize
	eps := float32(cfg.RMSNormEps)
	pos0 := s.Cache.Len()
	xs := make([][]float32, T)
	for t, id := range ids {
		xs[t] = s.ergoEmbed(id)
		s.Cache.appendPosition(pos0+t, id)
	}

	for l := 0; l < cfg.NumLayers; l++ {
		attnNorm := m.attentionNorms(l)
		mlpNorm := m.mlpNorms(l)
		for t := 0; t < T; t++ {
			cos, sin := ropeRowForLayer(cfg, l, pos0+t)
			composeSublayer(cfg.BlockTopology, xs[t], attnNorm, eps, cfg, s.attnSublayer(l, pos0+t, cos, sin, mat))
		}
		if m.hasWeight(routerName(l)) {
			xns := make([][]float32, T)
			picks := make([][]routePick, T)
			for t := 0; t < T; t++ {
				xns[t] = normCfg(xs[t], mlpNorm.pre, mlpNorm.preBias, eps, cfg)
				picks[t] = ergoRoute(m, l, mat.prep(xns[t]), mat)
			}
			deltas := lru.routedWave(m, l, xns, picks)
			sharedUp := layerName(l, "mlp.shared_experts.up_proj.weight")
			sharedDown := layerName(l, "mlp.shared_experts.down_proj.weight")
			hasShared := m.hasWeight(sharedUp)
			sharedNorm := m.tensorOptional(layerName(l, ErgoSharedOutputNormSuffix))
			sharedI := cfg.ergoSharedIntermediate()
			for t := 0; t < T; t++ {
				if hasShared {
					shared := ergoReLU2(mat, sharedUp, sharedDown, mat.prep(xns[t]), sharedI, H)
					if sharedNorm != nil {
						shared = rmsnorm(shared, sharedNorm, eps)
					}
					for i := range deltas[t] {
						deltas[t][i] += shared[i]
					}
				}
				nout := normCfg(deltas[t], mlpNorm.post, mlpNorm.postBias, eps, cfg)
				addResidual(xs[t], nout, mlpNorm.residScale)
				invokeResidualHook(cfg, l, xs[t])
			}
		} else {
			denseFFN := m.ergoFFNForLayer(l)
			mlpBody := func(xn []float32) []float32 {
				return denseFFN.apply(m, l, mat.prep(xn), mat)
			}
			for t := 0; t < T; t++ {
				composeSublayer(cfg.BlockTopology, xs[t], mlpNorm, eps, cfg, mlpBody)
				invokeResidualHook(cfg, l, xs[t])
			}
		}
	}

	for t, id := range ids {
		lru.endToken()
		s.rememberTargetHidden(pos0+t, id, xs[t])
	}
	if r, ok := s.Backend.(interface{ Recycle() }); ok {
		r.Recycle()
	}
	return s.ergoHead(m.finalNorm(xs[T-1])), true
}
