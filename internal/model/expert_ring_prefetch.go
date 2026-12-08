package model

import "github.com/anthony-chaudhary/fak/internal/compute"

type ExpertPrefetchMode int

const (
	ExpertPrefetchActivatedSet ExpertPrefetchMode = iota
	ExpertPrefetchOnDemand
	ExpertPrefetchCrossLayer
)

// String names the mode for a report or a log line.
func (m ExpertPrefetchMode) String() string {
	switch m {
	case ExpertPrefetchOnDemand:
		return "on-demand"
	case ExpertPrefetchCrossLayer:
		return "cross-layer"
	default:
		return "activated-set"
	}
}

func (w expertWeight) ringStaging() (key string, mk func() compute.Tensor, dt compute.Dtype, bytes int64, ok bool) {
	switch {
	case w.ck != nil:
		return w.ck.key, w.ck.mk, w.ck.dt, w.ck.bytes, true
	case w.q4 != nil:
		qt := w.q4
		if qt.lazy != nil {
			return "", nil, 0, 0, false
		}
		return w.halKey(), func() compute.Tensor {
			return compute.NewQ4K(compute.Default(), []int{qt.out, qt.in}, qt.raw)
		}, compute.Q4_K, q4kResidentBytes(qt), true
	case w.kq != nil:
		qt := w.kq
		if qt.lazy != nil {
			return "", nil, 0, 0, false
		}
		if dt, ok := w.deviceDtype(); ok {
			if desc, ok := LookupQuantDescriptor(qt.kind); ok {
				return w.halKey(), func() compute.Tensor {
					return desc.NewHostTensor(qt.out, qt.in, qt.raw)
				}, dt, kQuantResidentBytes(qt), true
			}
		}
	}
	return "", nil, 0, 0, false
}

var (
	gatedExpertProjSuffixes    = []string{"gate_proj.weight", "up_proj.weight", "down_proj.weight"}
	nonGatedExpertProjSuffixes = []string{"up_proj.weight", "down_proj.weight"}
)

func routedExpertProjSuffixes(cfg Config) []string {
	if cfg.IsErgo() {
		return nonGatedExpertProjSuffixes
	}
	return gatedExpertProjSuffixes
}

func expertRingProbeName(cfg Config, layer, expert int) string {
	return expertName(layer, expert, routedExpertProjSuffixes(cfg)[0])
}

func (s *Session) activatedExpertWeights(layer, expert int) ([]expertWeight, bool) {
	if s == nil || s.M == nil {
		return nil, false
	}
	suffixes := routedExpertProjSuffixes(s.M.Cfg)
	ws := make([]expertWeight, len(suffixes))
	for i, suffix := range suffixes {
		w, ok := s.resolveExpertWeight(expertName(layer, expert, suffix))
		if !ok {
			return nil, false
		}
		ws[i] = w
	}
	return ws, true
}

type activatedExpertStage struct {
	key   string
	mk    func() compute.Tensor
	dt    compute.Dtype
	bytes int64
}

type activatedExpertPlan struct {
	expert int
	bytes  int64
	stage  []activatedExpertStage
}

func (s *Session) prefetchActivatedExperts(layer int, picks []routePick) {
	if s == nil || s.M == nil || len(picks) == 0 || s.ExpertRingBytes <= 0 || s.ExpertPrefetch == ExpertPrefetchOnDemand {
		return
	}
	r := s.routedExpertRing(expertRingProbeName(s.M.Cfg, layer, picks[0].expert))
	if r == nil {
		return
	}

	plans := make([]activatedExpertPlan, 0, len(picks))
	for _, pk := range picks {
		if s.expertSpilledTransient(expertRingProbeName(s.M.Cfg, layer, pk.expert)) {
			continue // a graded spilled layer never enters the device ring, not even as a hint (#ds41 ncpumoe)
		}
		ws, ok := s.activatedExpertWeights(layer, pk.expert)
		if !ok {
			continue // not a ring candidate (missing or unstageable projection)
		}
		p := activatedExpertPlan{expert: pk.expert, stage: make([]activatedExpertStage, len(ws))}
		for i, w := range ws {
			key, mk, dt, b, ok := w.ringStaging()
			if !ok || b <= 0 {
				p.bytes = -1
				break
			}
			p.stage[i].key, p.stage[i].mk, p.stage[i].dt, p.stage[i].bytes = key, mk, dt, b
			p.bytes += b
		}
		if p.bytes <= 0 {
			continue
		}
		plans = append(plans, p)
	}
	if len(plans) == 0 {
		return
	}
	release := s.ringEnter(r)
	defer release()
	r.activatedExperts += len(plans)

	r.prefetching = true
	defer func() { r.prefetching = false }()

	effective := BatchAwareHotSetBytes(r.budget(), s.ExpertAdmittedBatch, s.ExpertRingBatchAware)
	var reserved int64
	for _, p := range plans {
		if reserved+p.bytes > effective {
			break // do not prefetch what cannot stay; the rest of the set is lower-confidence anyway
		}
		pinned := r.isExpertPinned(layer, p.expert)
		staged := 0
		for _, d := range p.stage {
			if r.isResident(d.key) {
				staged++ // already resident: it costs nothing and is already covered
				continue
			}
			if _, ok := r.stage(d.key, d.mk, d.dt, d.bytes, pinned); !ok {
				break // the ring refused (a durable pin left no room) — take the hint no further
			}
			r.prefetched++
			staged++
		}
		if staged < len(p.stage) {
			break // a partial expert is useless; stop rather than start another on top of it
		}
		reserved += p.bytes
		r.activatedCovered++
	}
}

func prefetchActivatedExperts(m *Model, layer int, picks []routePick, mat matKernel) {
	if m == nil || m.Cfg.isGPTOSS() || !routedExpertKQuantActive(mat) {
		return
	}
	var sess *Session
	switch mk := mat.(type) {
	case sessionQ4KKernel:
		sess = mk.s
	case backendKernel:
		sess = mk.s
	}
	sess.recordPrefillWarmPicks(layer, picks)
	sess.prefetchActivatedExperts(layer, picks)
}
