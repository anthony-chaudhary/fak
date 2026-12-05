package model

import (
	"fmt"
	"strconv"
	"strings"
	"testing"
)

func modelWithExpertBandForTest(src *Model, lo, hi int) *Model {
	cp := *src // shallow copy; we replace the weight-store maps with band-filtered clones
	keep := func(name string) bool {
		e, ok := expertIndexOfTestKey(name)
		if !ok {
			return true // not an expert-indexed tensor (dense / router / shared) — replicated
		}
		return e >= lo && e < hi
	}
	if src.manifest != nil {
		m := make(map[string]tensorMeta, len(src.manifest))
		for k, v := range src.manifest {
			if keep(k) {
				m[k] = v
			}
		}
		cp.manifest = m
	}
	if src.q8w != nil {
		m := make(map[string]*q8Tensor, len(src.q8w))
		for k, v := range src.q8w {
			if keep(k) {
				m[k] = v
			}
		}
		cp.q8w = m
	}
	if src.q4kw != nil {
		m := make(map[string]*q4kTensor, len(src.q4kw))
		for k, v := range src.q4kw {
			if keep(k) {
				m[k] = v
			}
		}
		cp.q4kw = m
	}
	if src.kqw != nil {
		m := make(map[string]*kQuantTensor, len(src.kqw))
		for k, v := range src.kqw {
			if keep(k) {
				m[k] = v
			}
		}
		cp.kqw = m
	}
	return &cp
}

func expertIndexOfTestKey(name string) (int, bool) {
	const marker = "mlp.experts."
	i := strings.Index(name, marker)
	if i < 0 {
		return 0, false
	}
	rest := name[i+len(marker):]
	dot := strings.IndexByte(rest, '.')
	if dot <= 0 {
		return 0, false
	}
	e, err := strconv.Atoi(rest[:dot])
	if err != nil {
		return 0, false
	}
	return e, true
}

func glmFixtureRoutedLayer(t *testing.T) (*Model, Config, matKernel, []float32, int) {
	t.Helper()
	path, cfg := writeTinyGLMDsaSafetensorsFixture(t, "F32", true, false, true /*withMoE*/, true /*withSharedExperts*/)
	m, err := LoadSafetensors(path, cfg)
	if err != nil {
		t.Fatalf("LoadSafetensors: %v", err)
	}
	mat := residentKernel{m}
	layer := -1
	for l := 0; l < cfg.NumLayers; l++ {
		if m.hasWeight(routerName(l)) && m.hasWeight(expertName(l, 0, "gate_proj.weight")) {
			layer = l
			break
		}
	}
	if layer < 0 {
		t.Fatalf("no routed MoE layer in the glm fixture")
	}
	xn := make([]float32, cfg.HiddenSize)
	for i := range xn {
		xn[i] = float32((float64(i)*0.11 + 0.3))
	}
	return m, cfg, mat, xn, layer
}

func TestRankLocalEPForwardMatchesFullEP(t *testing.T) {
	full, cfg, mat, xn, layer := glmFixtureRoutedLayer(t)

	var rankCounts []int
	for r := 2; r <= cfg.NumExperts; r++ {
		rankCounts = append(rankCounts, r)
	}
	if len(rankCounts) == 0 {
		t.Skipf("fixture NumExperts=%d has no multi-rank sharding", cfg.NumExperts)
	}
	for _, ranks := range rankCounts {
		plan, err := ExpertParallelPlan(cfg.NumExperts, ranks)
		if err != nil {
			t.Fatalf("ExpertParallelPlan(%d): %v", ranks, err)
		}
		picks := glmRoute(full, layer, xn, mat)
		want, err := full.expertParallelGLMMoEDelta(layer, xn, mat, picks, plan, LocalCollective{})
		if err != nil {
			t.Fatalf("ranks=%d full EP oracle: %v", ranks, err)
		}

		results, errs := runGroup(t, ranks, func(g *DistComm) ([]float32, error) {
			s := plan.Shards[g.Rank()]
			local := modelWithExpertBandForTest(full, s.Lo, s.Hi)
			local.SetExpertParallelRanks(ranks)
			local.SetExpertParallelRank(g.Rank())
			local.SetExpertParallelCollective(NewDistCommCollective(g))
			lmat := residentKernel{local}
			kind := local.ffnForLayer(layer)
			ep, ok := kind.(glmMoeEPFFN)
			if !ok {
				return nil, fmt.Errorf("rank %d ffnForLayer = %T, want glmMoeEPFFN", g.Rank(), kind)
			}
			if !ep.rankLocal || ep.rank != g.Rank() {
				return nil, fmt.Errorf("rank %d dispatched rankLocal=%v rank=%d, want rankLocal=true rank=%d", g.Rank(), ep.rankLocal, ep.rank, g.Rank())
			}
			return ep.apply(local, layer, xn, lmat), nil
		})
		for r, err := range errs {
			if err != nil {
				t.Fatalf("ranks=%d rank %d: %v", ranks, r, err)
			}
		}
		for r := 0; r < ranks; r++ {
			distAssertBitsEqual(t, fmt.Sprintf("rank-local EP ranks=%d rank=%d", ranks, r), results[r], want)
		}
		t.Logf("sharded EP ranks=%d: per-rank band-only models through the live dispatch == full-model EP (bit-exact)", ranks)
	}
}

func TestRankLocalEPFailsClosedOnMissingBand(t *testing.T) {
	full, cfg, _, xn, layer := glmFixtureRoutedLayer(t)
	if cfg.NumExperts < 2 {
		t.Skipf("need >=2 experts to build a missing-band rank, have %d", cfg.NumExperts)
	}
	plan, err := ExpertParallelPlan(cfg.NumExperts, 2)
	if err != nil {
		t.Fatalf("ExpertParallelPlan(2): %v", err)
	}
	wrong := modelWithExpertBandForTest(full, plan.Shards[1].Lo, plan.Shards[1].Hi)
	wrong.SetExpertParallelRanks(2)
	wrong.SetExpertParallelRank(0)
	wrong.SetExpertParallelCollective(LocalCollective{}) // identity at the reduce; the miss is upstream
	mat := residentKernel{wrong}
	picks := glmRoute(wrong, layer, xn, mat)
	ownsAPick := false
	for _, pk := range picks {
		if pk.expert >= plan.Shards[0].Lo && pk.expert < plan.Shards[0].Hi {
			ownsAPick = true
			break
		}
	}
	if !ownsAPick {
		t.Skip("router picked no expert in rank 0's band; no missing-band pick to witness")
	}

	kind := wrong.ffnForLayer(layer)
	ep, ok := kind.(glmMoeEPFFN)
	if !ok || !ep.rankLocal {
		t.Fatalf("ffnForLayer = %T (rankLocal=%v), want a rank-local glmMoeEPFFN", kind, ok && ep.rankLocal)
	}
	defer func() {
		if r := recover(); r == nil {
			t.Fatalf("rank-local EP apply on a model missing its band did NOT panic — a silent monolith fallback would mis-serve")
		}
	}()
	_ = ep.apply(wrong, layer, xn, mat)
}
