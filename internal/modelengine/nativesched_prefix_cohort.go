package modelengine

import (
	"sync"

	"github.com/anthony-chaudhary/fak/internal/ctxmmu"
	"github.com/anthony-chaudhary/fak/internal/model"
)

type PrefixCohortSchedulerConfig struct {
	Enabled          bool
	MinCohortSize    int
	MinPrefixTokens  int
	CascadeStepBatch func(bs *model.BatchSession, ids []int, sharedPrefix []int) [][]float32
}

type PrefixCohortStats struct {
	Enabled                       bool
	BatchesPartitioned            uint64
	CascadeCohortsDispatched      uint64
	CascadeLanesDispatched        uint64
	CascadeSteps                  uint64
	StandardDecodeLanesDispatched uint64
	StandardDecodeSteps           uint64
	CrossCohortLeakageErrors      uint64
}

type nativePrefixCohortState struct {
	mu        sync.Mutex
	cfg       PrefixCohortSchedulerConfig
	base      ForwardImpl
	installed bool
	stats     PrefixCohortStats
}

var prefixCohortRegistry sync.Map

func NewNativeSchedulerWithPrefixCohorts(m *model.Model, cfg PrefixCohortSchedulerConfig) *NativeScheduler {
	cfg.Enabled = true
	s := NewNativeScheduler(m)
	_ = s.ConfigurePrefixCohort(cfg)
	return s
}

func newNativeSchedulerWithPrefixCohorts(m *model.Model, prepare schedPrepareFunc, cfg PrefixCohortSchedulerConfig) *NativeScheduler {
	cfg.Enabled = true
	s := newNativeScheduler(m, prepare)
	_ = s.ConfigurePrefixCohort(cfg)
	return s
}

func (s *NativeScheduler) prefixCohortState() *nativePrefixCohortState {
	if s == nil {
		return nil
	}
	if v, ok := prefixCohortRegistry.Load(s); ok {
		return v.(*nativePrefixCohortState)
	}
	st := &nativePrefixCohortState{}
	actual, _ := prefixCohortRegistry.LoadOrStore(s, st)
	return actual.(*nativePrefixCohortState)
}

func (s *NativeScheduler) ConfigurePrefixCohort(cfg PrefixCohortSchedulerConfig) error {
	st := s.prefixCohortState()
	if st == nil {
		return errSchedClosed
	}
	if cfg.MinCohortSize < 2 {
		cfg.MinCohortSize = 2
	}
	if cfg.MinPrefixTokens < 1 {
		cfg.MinPrefixTokens = 1
	}

	st.mu.Lock()
	st.cfg = cfg
	needInstall := cfg.Enabled && !st.installed && s.fwd != nil
	st.mu.Unlock()

	if needInstall {
		gen := s.fwd.Load()
		st.mu.Lock()
		if !st.installed {
			st.base = gen.Impl
			impl := ForwardImpl{
				Name: "prefix-cohort-cascade",
				Step: gen.Impl.Step,
				StepBatch: func(bs *model.BatchSession, ids []int) [][]float32 {
					return s.dispatchPrefixCohortBatch(st, bs, ids)
				},
			}
			st.mu.Unlock()
			if _, err := s.fwd.Install(ForwardDelta{
				Base:   gen.Generation,
				Impl:   impl,
				Reason: "prefix-cohort-cascade",
			}); err != nil {
				return err
			}
			st.mu.Lock()
			st.installed = true
		}
		st.mu.Unlock()
	}
	return nil
}

func (s *NativeScheduler) PrefixCohortStats() PrefixCohortStats {
	st := s.prefixCohortState()
	if st == nil {
		return PrefixCohortStats{}
	}
	st.mu.Lock()
	defer st.mu.Unlock()
	out := st.stats
	out.Enabled = st.cfg.Enabled
	return out
}

func (s *NativeScheduler) PartitionActiveLanes(active []*schedLane) ctxmmu.PrefixCohortPartition {
	st := s.prefixCohortState()
	var cfg ctxmmu.PrefixCohortConfig
	if st != nil {
		st.mu.Lock()
		cfg = ctxmmu.PrefixCohortConfig{
			MinCohortSize:   st.cfg.MinCohortSize,
			MinPrefixTokens: st.cfg.MinPrefixTokens,
		}
		st.mu.Unlock()
	}
	reqs := make([]ctxmmu.PrefixCohortRequest, len(active))
	s.mu.Lock()
	for i, ln := range active {
		if ln != nil {
			reqs[i] = ctxmmu.PrefixCohortRequest{
				ID:     ln.seqNo,
				Tokens: ln.prompt,
			}
		}
	}
	s.mu.Unlock()
	return ctxmmu.PartitionPrefixCohorts(reqs, cfg)
}

func (s *NativeScheduler) sessionPromptsForBatch(seqs []*model.Session) []ctxmmu.PrefixCohortRequest {
	reqs := make([]ctxmmu.PrefixCohortRequest, len(seqs))
	s.mu.Lock()
	defer s.mu.Unlock()
	bySess := make(map[*model.Session]*schedLane, len(s.lanes))
	for _, ln := range s.lanes {
		if ln == nil {
			continue
		}
		if ln.inflightSess != nil {
			bySess[ln.inflightSess] = ln
		}
		if ln.sess != nil {
			bySess[ln.sess] = ln
		}
	}
	for i, sess := range seqs {
		if ln := bySess[sess]; ln != nil {
			reqs[i] = ctxmmu.PrefixCohortRequest{
				ID:     ln.seqNo,
				Tokens: ln.prompt,
			}
		} else {
			reqs[i] = ctxmmu.PrefixCohortRequest{
				ID: int64(i),
			}
		}
	}
	return reqs
}

func (s *NativeScheduler) dispatchPrefixCohortBatch(st *nativePrefixCohortState, bs *model.BatchSession, ids []int) [][]float32 {
	st.mu.Lock()
	cfg := st.cfg
	base := st.base
	st.mu.Unlock()

	if bs == nil || len(bs.Seqs) == 0 {
		return nil
	}
	if !cfg.Enabled {
		return base.StepBatch(bs, ids)
	}
	if len(bs.Seqs) == 1 {
		st.mu.Lock()
		st.stats.BatchesPartitioned++
		st.stats.StandardDecodeLanesDispatched++
		st.stats.StandardDecodeSteps++
		st.mu.Unlock()
		return [][]float32{base.Step(bs.Seqs[0], ids[0])}
	}

	reqs := s.sessionPromptsForBatch(bs.Seqs)
	part := ctxmmu.PartitionPrefixCohorts(reqs, ctxmmu.PrefixCohortConfig{
		MinCohortSize:   cfg.MinCohortSize,
		MinPrefixTokens: cfg.MinPrefixTokens,
	})
	if err := ctxmmu.VerifyNoCrossCohortLeakage(reqs, part); err != nil {
		st.mu.Lock()
		st.stats.CrossCohortLeakageErrors++
		st.mu.Unlock()
		out := make([][]float32, len(bs.Seqs))
		for i, sess := range bs.Seqs {
			out[i] = base.Step(sess, ids[i])
		}
		return out
	}

	out := make([][]float32, len(bs.Seqs))
	cascadeFn := cfg.CascadeStepBatch
	if cascadeFn == nil {
		cascadeFn = func(cbs *model.BatchSession, cids []int, _ []int) [][]float32 {
			return base.StepBatch(cbs, cids)
		}
	}

	for _, cohort := range part.Cohorts {
		cSeqs := make([]*model.Session, len(cohort.Indices))
		cIDs := make([]int, len(cohort.Indices))
		for j, idx := range cohort.Indices {
			cSeqs[j] = bs.Seqs[idx]
			cIDs[j] = ids[idx]
		}
		cBS := &model.BatchSession{
			M:                 bs.M,
			Seqs:              cSeqs,
			Quant:             bs.Quant,
			ObserveSerialStep: bs.ObserveSerialStep,
		}
		cOut := cascadeFn(cBS, cIDs, cohort.SharedPrefix)
		for j, idx := range cohort.Indices {
			out[idx] = cOut[j]
		}
	}

	for _, idx := range part.SingletonIndices {
		out[idx] = base.Step(bs.Seqs[idx], ids[idx])
	}

	st.mu.Lock()
	st.stats.BatchesPartitioned++
	st.stats.CascadeCohortsDispatched += uint64(len(part.Cohorts))
	for _, c := range part.Cohorts {
		st.stats.CascadeLanesDispatched += uint64(len(c.Indices))
		st.stats.CascadeSteps++
	}
	st.stats.StandardDecodeLanesDispatched += uint64(len(part.SingletonIndices))
	st.stats.StandardDecodeSteps += uint64(len(part.SingletonIndices))
	st.mu.Unlock()

	return out
}
