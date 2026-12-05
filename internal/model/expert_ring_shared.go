package model

import (
	"errors"
	"fmt"
	"sync"

	"github.com/anthony-chaudhary/fak/internal/compute"
	"github.com/anthony-chaudhary/fak/internal/polymodel"
)

var (
	// ErrSharedRingClosed means the ring has been torn down; its device handles are gone.
	ErrSharedRingClosed    = errors.New("model: shared expert ring is closed")
	ErrSharedRingModel     = errors.New("model: session serves a different model than the shared expert ring")
	ErrSharedRingBackend   = errors.New("model: session runs on a different backend than the shared expert ring")
	ErrSharedRingAgent     = errors.New("model: agent name is empty or already attached to the shared expert ring")
	ErrSharedRingResidency = errors.New("model: session already has routed-expert residency")
	ErrSharedRingBusy      = errors.New("model: shared expert ring still has attached agents")
)

type SharedExpertRingConfig struct {
	// Model and Backend are the identity every attaching session must match.
	Model       *Model
	Backend     compute.Backend
	BudgetBytes int64
	Evict       ExpertRingEvictPolicy
	StableBytes int64
}

type SharedExpertRing struct {
	mu   sync.Mutex
	m    *Model
	be   compute.Backend
	ring *pagedRing

	attached     map[string]*Session
	peakAttached int
	closed       bool
	modelManaged map[string]bool

	inSpan sharedRingAgentIdentity
	span   *expertRingSpan

	ledger sharedRingLedger
}

type expertRingSpan struct {
	session   *Session
	cancelled bool
}

type sharedRingAgentIdentity struct {
	name         string
	modelManaged bool
}

type sharedRingLedger struct {
	demands     int64
	payer       map[polymodel.ModelID]sharedRingAgentIdentity
	served      map[polymodel.ModelID]map[sharedRingAgentIdentity]bool
	servedState map[polymodel.ModelID]uint8

	distinctServes    int64
	crossAgentHits    int64
	sharedResidencies int64

	pageInBytes int64
	agentTokens int64

	refusals int64
}

func NewSharedExpertRing(cfg SharedExpertRingConfig) (*SharedExpertRing, error) {
	if cfg.Model == nil {
		return nil, ErrSharedRingModel
	}
	if cfg.Backend == nil {
		return nil, ErrSharedRingBackend
	}
	if cfg.BudgetBytes <= 0 {
		return nil, errors.New("model: shared expert ring needs a positive byte budget")
	}
	if cfg.StableBytes < 0 || (cfg.StableBytes > 0 && cfg.StableBytes >= cfg.BudgetBytes) {
		return nil, errors.New("model: shared expert ring stable set must be smaller than the byte budget")
	}
	sh := &SharedExpertRing{
		m:        cfg.Model,
		be:       cfg.Backend,
		attached: map[string]*Session{},
	}
	sh.ledger.payer = map[polymodel.ModelID]sharedRingAgentIdentity{}
	sh.ledger.served = map[polymodel.ModelID]map[sharedRingAgentIdentity]bool{}
	sh.ledger.servedState = map[polymodel.ModelID]uint8{}
	sh.ring = newPagedRing(cfg.Backend, cfg.BudgetBytes)
	sh.ring.policy = cfg.Evict
	sh.ring.stableCap = cfg.StableBytes
	sh.ring.shared = sh
	return sh, nil
}

func (sh *SharedExpertRing) Attach(s *Session, agent string) error {
	return sh.attach(s, agent, false)
}

func (sh *SharedExpertRing) attach(s *Session, agent string, modelManaged bool) error {
	if sh == nil {
		return ErrSharedRingClosed
	}
	if s == nil || s.M == nil {
		return ErrSharedRingModel
	}
	sh.mu.Lock()
	defer sh.mu.Unlock()
	if sh.closed {
		return ErrSharedRingClosed
	}
	if s.M != sh.m {
		return ErrSharedRingModel
	}
	if s.Backend == nil || s.Backend != sh.be {
		return ErrSharedRingBackend
	}
	if s.expertRing != nil || s.sharedRing != nil {
		return ErrSharedRingResidency
	}
	if agent == "" {
		return ErrSharedRingAgent
	}
	if _, live := sh.attached[agent]; live {
		return ErrSharedRingAgent
	}
	sh.attached[agent] = s
	if modelManaged {
		if sh.modelManaged == nil {
			sh.modelManaged = map[string]bool{}
		}
		sh.modelManaged[agent] = true
	}
	if n := len(sh.attached); n > sh.peakAttached {
		sh.peakAttached = n
	}
	s.sharedRing = sh
	s.ringAgent = agent
	s.expertRing = sh.ring
	s.ExpertRingBytes = sh.ring.budget()
	s.armPrefillExpertWarmFromEnv()
	return nil
}

func (sh *SharedExpertRing) Detach(s *Session) {
	if sh == nil || s == nil {
		return
	}
	sh.mu.Lock()
	defer sh.mu.Unlock()
	if s.ringAgent != "" && sh.attached[s.ringAgent] == s {
		if sh.modelManaged[s.ringAgent] {
			agent := sharedRingAgentIdentity{name: s.ringAgent, modelManaged: true}
			for id, set := range sh.ledger.served {
				delete(set, agent)
				if len(set) == 0 {
					delete(sh.ledger.served, id)
				}
			}
			delete(sh.modelManaged, s.ringAgent)
			if len(sh.modelManaged) == 0 {
				sh.modelManaged = nil
			}
		}
		delete(sh.attached, s.ringAgent)
	}
	s.sharedRing = nil
	s.ringAgent = ""
	s.expertRing = nil
}

func (sh *SharedExpertRing) NoteAgentToken() {
	if sh == nil {
		return
	}
	sh.mu.Lock()
	sh.ledger.agentTokens++
	sh.mu.Unlock()
}

func (sh *SharedExpertRing) Close() (err error) {
	if sh == nil {
		return nil
	}
	scope := beginBackendExecution(sh.be)
	complete := false
	defer scope.finishCompleted(&complete)
	err = sh.closeOwned()
	complete = err == nil // Preserve a returned error over queued cleanup failure.
	return err
}

func (sh *SharedExpertRing) closeOwned() error {
	if sh == nil {
		return nil
	}
	sh.mu.Lock()
	defer sh.mu.Unlock()
	if sh.closed {
		return nil
	}
	if len(sh.attached) > 0 {
		return ErrSharedRingBusy
	}
	sh.ring.freeAll()
	sh.closed = true
	return nil
}

type SharedExpertRingStats struct {
	Enabled           bool            `json:"enabled"`
	Agents            int             `json:"agents"`
	PeakAgents        int             `json:"peak_agents"`
	Ring              ExpertRingStats `json:"ring"`
	Demands           int64           `json:"demands"`
	DistinctServes    int64           `json:"distinct_serves"`
	CrossAgentHits    int64           `json:"cross_agent_hits"`
	SharedResidencies int64           `json:"shared_residencies"`
	// PageInBytes is what was actually uploaded; AgentTokens what the agents produced over it.
	PageInBytes int64 `json:"page_in_bytes"`
	AgentTokens int64 `json:"agent_tokens"`
	Refusals    int64 `json:"refusals"`
}

func (sh *SharedExpertRing) SwapExpertRingEvictPolicy(policy ExpertRingEvictPolicy) (ExpertRingPolicySwapReceipt, error) {
	if sh == nil || sh.ring == nil {
		return ExpertRingPolicySwapReceipt{}, fmt.Errorf("shared expert ring: not enabled")
	}
	sh.mu.Lock()
	defer sh.mu.Unlock()
	return sh.ring.swapPolicy(policy)
}

func (s SharedExpertRingStats) CoalescingRatio() float64 {
	if s.Ring.PageIns <= 0 {
		return 0
	}
	return float64(s.Demands) / float64(s.Ring.PageIns)
}

func (s SharedExpertRingStats) AgentsPerPageIn() float64 {
	if s.Ring.PageIns <= 0 {
		return 0
	}
	return float64(s.DistinctServes) / float64(s.Ring.PageIns)
}

func (s SharedExpertRingStats) BytesPerAgentToken() float64 {
	if s.AgentTokens <= 0 {
		return 0
	}
	return float64(s.PageInBytes) / float64(s.AgentTokens)
}

func (sh *SharedExpertRing) Stats() SharedExpertRingStats {
	if sh == nil {
		return SharedExpertRingStats{}
	}
	sh.mu.Lock()
	defer sh.mu.Unlock()
	return sh.statsLocked()
}

func (sh *SharedExpertRing) statsLocked() SharedExpertRingStats {
	if sh == nil {
		return SharedExpertRingStats{}
	}
	return SharedExpertRingStats{
		Enabled:           !sh.closed,
		Agents:            len(sh.attached),
		PeakAgents:        sh.peakAttached,
		Ring:              sh.ring.stats(),
		Demands:           sh.ledger.demands,
		DistinctServes:    sh.ledger.distinctServes,
		CrossAgentHits:    sh.ledger.crossAgentHits,
		SharedResidencies: sh.ledger.sharedResidencies,
		PageInBytes:       sh.ledger.pageInBytes,
		AgentTokens:       sh.ledger.agentTokens,
		Refusals:          sh.ledger.refusals,
	}
}

func (s *Session) ringEnter(r *pagedRing) func() {
	s.armRingDomainDrain(r)
	if s == nil || r == nil || r.shared == nil {
		return func() {}
	}
	if s.ringDepth > 0 {
		span := r.shared.span
		s.ringDepth++
		return func() {
			if !span.cancelled {
				s.ringDepth--
			}
		}
	}
	sh := r.shared
	sh.mu.Lock()
	sh.inSpan = sharedRingAgentIdentity{name: s.ringAgent, modelManaged: sh.modelManaged[s.ringAgent]}
	span := &expertRingSpan{session: s}
	sh.span = span
	s.ringDepth = 1
	return func() {
		if span.cancelled {
			return
		}
		s.ringDepth--
		if s.ringDepth == 0 {
			sh.inSpan = sharedRingAgentIdentity{}
			sh.span = nil
			sh.mu.Unlock()
		}
	}
}

func (s *Session) armRingDomainDrain(r *pagedRing) {
	if s == nil || r == nil || r.shared != nil {
		return
	}
	scope := s.backendExecutionScope
	if scope == nil || !scope.live || r.drainScope == scope {
		return
	}
	if owner := backendExecutionOwner(r.be); owner == nil || owner != scope.owner {
		return
	}
	r.drainScope = scope
	scope.beforeRelease(r.settlePendingTransfers)
}

func (s *Session) cancelRingSpan(r *pagedRing) {
	if s == nil || r == nil || r.shared == nil || s.ringDepth == 0 {
		return
	}
	sh := r.shared
	span := sh.span
	if span == nil || span.session != s {
		return
	}
	span.cancelled = true
	s.ringDepth = 0
	sh.inSpan = sharedRingAgentIdentity{}
	sh.span = nil
	sh.mu.Unlock()
}

func (sh *SharedExpertRing) noteRefusal() { sh.ledger.refusals++ }

func (sh *SharedExpertRing) noteDemand() { sh.ledger.demands++ }

func (sh *SharedExpertRing) notePageIn(id polymodel.ModelID, weightBytes int64) {
	sh.ledger.pageInBytes += weightBytes
	sh.ledger.payer[id] = sh.inSpan
	delete(sh.ledger.served, id)
	delete(sh.ledger.servedState, id)
}

func (sh *SharedExpertRing) noteServe(id polymodel.ModelID) {
	agent := sh.inSpan
	if agent.name == "" {
		return // no attached agent owns this span; nothing to attribute
	}
	if payer, ok := sh.ledger.payer[id]; ok && payer != agent {
		sh.ledger.crossAgentHits++
	}
	set := sh.ledger.served[id]
	if set == nil {
		set = map[sharedRingAgentIdentity]bool{}
		sh.ledger.served[id] = set
	}
	if set[agent] {
		return
	}
	if sh.ledger.servedState[id] == 1 {
		sh.ledger.sharedResidencies++
	}
	if sh.ledger.servedState[id] < 2 {
		sh.ledger.servedState[id]++
	}
	set[agent] = true
	sh.ledger.distinctServes++
}

func (sh *SharedExpertRing) endResidency(id polymodel.ModelID) {
	delete(sh.ledger.payer, id)
	delete(sh.ledger.served, id)
	delete(sh.ledger.servedState, id)
}
