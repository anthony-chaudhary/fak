package gateway

import (
	"context"
	"errors"
	"fmt"
	"strings"
	"sync"
	"time"

	"github.com/anthony-chaudhary/fak/internal/agent"
)

// fak-native worker (which has no external lifecycle manager, so fak owns its

type WorkerRole string

const (
	RolePrefill WorkerRole = "prefill"
	RoleDecode  WorkerRole = "decode"
	RoleUnified WorkerRole = "unified"
)

type EngineKind string

const (
	EngineExternal EngineKind = "external"
	EngineNative   EngineKind = "native"
)

type WorkerHealth string

const (
	HealthUnknown   WorkerHealth = "unknown"
	HealthHealthy   WorkerHealth = "healthy"
	HealthUnhealthy WorkerHealth = "unhealthy"
)

type WorkerSpec struct {
	ID       string
	Role     WorkerRole
	Engine   EngineKind
	Endpoint string
	Models   []string
}

var (
	ErrNoHealthyWorker  = errors.New("gateway: no admissible worker in fleet membership")
	ErrNoWorkerForModel = errors.New("gateway: no worker in fleet membership holds the requested model")
	// ErrWorkerExists guards a duplicate registration.
	ErrWorkerExists = errors.New("gateway: worker already registered")
	// ErrWorkerUnknown guards a mutation of an unregistered worker.
	ErrWorkerUnknown = errors.New("gateway: worker not registered")
)

type Probe func(ctx context.Context, spec WorkerSpec) bool

// MembershipKind tags a membership transition for the metrics surface.
type MembershipKind string

const (
	EventAdded         MembershipKind = "added"
	EventRemoved       MembershipKind = "removed"
	EventHealthChanged MembershipKind = "health_changed"
	EventDrainStarted  MembershipKind = "drain_started"
	EventFailover      MembershipKind = "failover"
)

type MembershipEvent struct {
	Kind     MembershipKind
	WorkerID string
	From     WorkerHealth // populated for health_changed
	To       WorkerHealth // populated for health_changed
	Draining bool         // populated for drain_started
}

type memberWorker struct {
	incarnation        uint64
	legacyInflight     int
	spec               WorkerSpec
	health             WorkerHealth
	draining           bool
	okStreak           int                                  // consecutive successful probes (drives the healthy hysteresis)
	failStreak         int                                  // consecutive failed probes (drives the unhealthy hysteresis)
	inflight           int                                  // in-flight requests acquired against this worker
	bookedOutputBlocks int                                  // anticipated decode blocks owned by those requests
	observedPrefills   map[*observedPrefillAttempt]struct{} // active measured attempts, guarded by FleetMembership.mu
	ejections          int                                  // escalation level of the current dispatch-ejection run (replica_ejection.go)
	ejectedUntil       time.Time                            // probes cannot re-admit before this instant
}

func (w *memberWorker) admissible() bool {
	return w.health == HealthHealthy && !w.draining
}

func (w *memberWorker) servesModel(model string) bool {
	if len(w.spec.Models) == 0 || model == "" {
		return true
	}
	for _, held := range w.spec.Models {
		if held == model {
			return true
		}
	}
	return false
}

func normalizeModels(models []string) []string {
	if len(models) == 0 {
		return nil
	}
	out := make([]string, 0, len(models))
	for _, m := range models {
		if m = strings.TrimSpace(m); m != "" {
			out = append(out, m)
		}
	}
	if len(out) == 0 {
		return nil
	}
	return out
}

type FleetMembership struct {
	healthyAfter   int // consecutive OK probes to (re)admit a worker
	unhealthyAfter int // consecutive failed probes to evict a healthy worker (hysteresis)
	probe          Probe
	ejectBase      time.Duration // first dispatch-ejection window and per-repeat increment
	ejectMax       time.Duration // ejection window cap and escalation reset period
	now            func() time.Time

	mu              sync.Mutex
	workers         map[string]*memberWorker
	retired         map[string]*memberWorker // ID-only legacy bookings fence replacement until released
	nextIncarnation uint64
	order           []string // stable registration order, for deterministic keyed ties
	events          []MembershipEvent
}

type fleetReservation struct {
	worker             *memberWorker         // captured incarnation; never charge a replacement
	prefillEpoch       *observedPrefillEpoch // unique physical reservation placement; fences ABA
	mu                 sync.Mutex
	fleet              *FleetMembership
	workerID           string
	engine             EngineKind
	bookedOutputBlocks int
	released           bool
}

type fleetReservationPickResult struct {
	workerID           string
	bookedOutputBlocks int
}

type fleetReservationPick func([]WorkerStatus) (fleetReservationPickResult, bool)

type MembershipConfig struct {
	HealthyAfter   int
	UnhealthyAfter int
	Probe          Probe
	EjectBase      time.Duration
	EjectMax       time.Duration
	Now            func() time.Time
}

func NewFleetMembership(cfg MembershipConfig) *FleetMembership {
	ha := cfg.HealthyAfter
	if ha < 1 {
		ha = 1
	}
	ua := cfg.UnhealthyAfter
	if ua < 1 {
		ua = 2
	}
	eb := cfg.EjectBase
	if eb <= 0 {
		eb = defaultEjectBase
	}
	em := cfg.EjectMax
	if em < eb {
		em = defaultEjectMax
		if em < eb {
			em = eb
		}
	}
	now := cfg.Now
	if now == nil {
		now = time.Now
	}
	return &FleetMembership{
		healthyAfter:   ha,
		unhealthyAfter: ua,
		probe:          cfg.Probe,
		ejectBase:      eb,
		ejectMax:       em,
		now:            now,
		workers:        make(map[string]*memberWorker),
	}
}

func (m *FleetMembership) Add(spec WorkerSpec) error {
	if spec.ID == "" {
		return errors.New("gateway: worker spec has empty id")
	}
	if spec.Role == "" {
		spec.Role = RoleUnified
	}
	if spec.Engine == "" {
		spec.Engine = EngineExternal
	}
	spec.Models = normalizeModels(spec.Models)
	m.mu.Lock()
	defer m.mu.Unlock()
	if _, ok := m.workers[spec.ID]; ok || m.retired[spec.ID] != nil {
		return fmt.Errorf("%w: %q", ErrWorkerExists, spec.ID)
	}
	m.nextIncarnation++
	m.workers[spec.ID] = &memberWorker{spec: spec, health: HealthUnknown, incarnation: m.nextIncarnation}
	m.order = append(m.order, spec.ID)
	m.emit(MembershipEvent{Kind: EventAdded, WorkerID: spec.ID, To: HealthUnknown})
	return nil
}

func (m *FleetMembership) Remove(id string) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.removeLocked(id)
}

func (m *FleetMembership) removeLocked(id string) error {
	if _, ok := m.workers[id]; !ok {
		return fmt.Errorf("%w: %q", ErrWorkerUnknown, id)
	}
	if w := m.workers[id]; w.legacyInflight > 0 {
		if m.retired == nil {
			m.retired = make(map[string]*memberWorker)
		}
		m.retired[id] = w
	}
	delete(m.workers, id)
	for i, wid := range m.order {
		if wid == id {
			m.order = append(m.order[:i], m.order[i+1:]...)
			break
		}
	}
	m.emit(MembershipEvent{Kind: EventRemoved, WorkerID: id})
	return nil
}

func (m *FleetMembership) emit(ev MembershipEvent) {
	m.events = append(m.events, ev)
}

func (m *FleetMembership) DrainEvents() []MembershipEvent {
	m.mu.Lock()
	defer m.mu.Unlock()
	if len(m.events) == 0 {
		return nil
	}
	out := m.events
	m.events = nil
	return out
}

func (m *FleetMembership) Admissible() []WorkerSpec {
	m.mu.Lock()
	defer m.mu.Unlock()
	var out []WorkerSpec
	for _, id := range m.order {
		if w := m.workers[id]; w != nil && w.admissible() {
			out = append(out, w.spec)
		}
	}
	return out
}

type WorkerStatus struct {
	Incarnation             uint64
	Spec                    WorkerSpec
	Health                  WorkerHealth
	Draining                bool
	Inflight                int
	BookedOutputBlocks      int
	ObservedPrefillTokens   int
	ObservedPrefillAttempts int
	ObservedPrefillOverflow bool
}

// Snapshot returns the current per-worker status in registration order.
func (m *FleetMembership) Snapshot() []WorkerStatus {
	m.mu.Lock()
	defer m.mu.Unlock()
	out := make([]WorkerStatus, 0, len(m.order))
	for _, id := range m.order {
		if w := m.workers[id]; w != nil {
			out = append(out, w.statusWithObservedPrefillLocked())
		}
	}
	return out
}

func (m *FleetMembership) reserveForModel(model string, engine EngineKind, allowed, skip map[string]struct{}, pick fleetReservationPick) (*fleetReservation, error) {
	if m == nil {
		return nil, ErrNoHealthyWorker
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	decision, err := m.reserveForModelLocked(model, engine, allowed, skip, pick)
	if err != nil {
		return nil, err
	}
	return &fleetReservation{
		fleet:              m,
		prefillEpoch:       &observedPrefillEpoch{},
		worker:             m.workers[decision.workerID],
		workerID:           decision.workerID,
		engine:             m.workers[decision.workerID].spec.Engine,
		bookedOutputBlocks: decision.bookedOutputBlocks,
	}, nil
}

// reserveForModelLocked is reserveForModel's lock-held core.
func (m *FleetMembership) reserveForModelLocked(model string, engine EngineKind, allowed, skip map[string]struct{}, pick fleetReservationPick) (fleetReservationPickResult, error) {
	ids, err := m.classifyForModelLocked(model)
	if err != nil {
		return fleetReservationPickResult{}, err
	}
	statuses := make([]WorkerStatus, 0, len(ids))
	candidates := make(map[string]struct{}, len(ids))
	for _, id := range ids {
		if allowed != nil {
			if _, ok := allowed[id]; !ok {
				continue
			}
		}
		if _, tried := skip[id]; tried {
			continue
		}
		w := m.workers[id]
		if w == nil {
			continue
		}
		if engine != "" && w.spec.Engine != engine {
			continue
		}
		statuses = append(statuses, w.statusWithObservedPrefillLocked())
		candidates[id] = struct{}{}
	}
	if len(statuses) == 0 {
		return fleetReservationPickResult{}, ErrNoHealthyWorker
	}
	if pick == nil {
		return fleetReservationPickResult{}, ErrNoHealthyWorker
	}
	decision, ok := pick(statuses)
	if !ok {
		return fleetReservationPickResult{}, ErrNoHealthyWorker
	}
	if _, ok := candidates[decision.workerID]; !ok {
		return fleetReservationPickResult{}, ErrNoHealthyWorker
	}
	w := m.workers[decision.workerID]
	if w == nil {
		return fleetReservationPickResult{}, ErrNoHealthyWorker
	}
	if decision.bookedOutputBlocks < 0 {
		decision.bookedOutputBlocks = 0
	}
	w.inflight++
	w.bookedOutputBlocks = saturatingNonnegativeAdd(w.bookedOutputBlocks, decision.bookedOutputBlocks)
	return decision, nil
}

func (r *fleetReservation) Engine() EngineKind {
	if r == nil {
		return ""
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	return r.engine
}

// WorkerID returns the worker currently carrying the reservation.
func (r *fleetReservation) WorkerID() string {
	if r == nil {
		return ""
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.released {
		return ""
	}
	return r.workerID
}

func (r *fleetReservation) Retarget(model string, allowed, skip map[string]struct{}, pick fleetReservationPick, cause error) (string, error) {
	if r == nil || r.fleet == nil {
		return "", ErrNoHealthyWorker
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.released {
		return "", ErrNoHealthyWorker
	}

	m := r.fleet
	m.mu.Lock()
	defer m.mu.Unlock()

	failed := r.workerID
	// Fence all callbacks bound to the previous placement, including A-B-A.
	r.prefillEpoch = nil
	if m.workers[failed] == r.worker {
		m.releaseReservationLocked(failed, r.bookedOutputBlocks)
		m.markDispatchFailureLocked(failed, cause)
	}

	decision, err := m.reserveForModelLocked(model, r.engine, allowed, skip, pick)
	if err != nil {
		r.workerID = ""
		r.released = true
		return "", err
	}
	r.worker = m.workers[decision.workerID]
	r.prefillEpoch = &observedPrefillEpoch{}
	r.workerID = decision.workerID
	r.bookedOutputBlocks = decision.bookedOutputBlocks
	return decision.workerID, nil
}

// Release frees the current occupancy booking exactly once.
func (r *fleetReservation) Release() {
	if r == nil || r.fleet == nil {
		return
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.released {
		return
	}
	r.fleet.mu.Lock()
	if r.fleet.workers[r.workerID] == r.worker {
		r.fleet.releaseReservationLocked(r.workerID, r.bookedOutputBlocks)
	}
	r.fleet.mu.Unlock()
	r.prefillEpoch = nil
	r.workerID = ""
	r.released = true
}

func (m *FleetMembership) ProbeOnce(ctx context.Context) {
	if m.probe == nil {
		return
	}
	m.mu.Lock()
	specs := make([]WorkerSpec, 0, len(m.order))
	incarnations := make(map[string]*memberWorker, len(m.order))
	for _, id := range m.order {
		if w := m.workers[id]; w != nil {
			specs = append(specs, w.spec)
			incarnations[id] = w
		}
	}
	m.mu.Unlock()

	results := make(map[string]bool, len(specs))
	for _, spec := range specs {
		results[spec.ID] = m.probe(ctx, spec)
	}

	m.mu.Lock()
	defer m.mu.Unlock()
	for _, spec := range specs {
		if w := m.workers[spec.ID]; w != nil && w == incarnations[spec.ID] { // fence replaced workers
			m.applyProbeLocked(w, results[spec.ID])
		}
	}
}

func (m *FleetMembership) applyProbeLocked(w *memberWorker, ok bool) {
	if ok {
		w.failStreak = 0
		w.okStreak++
		if w.health != HealthHealthy && w.okStreak >= m.healthyAfter && !m.ejectedLocked(w) {
			m.setHealthLocked(w, HealthHealthy)
		}
		return
	}
	w.okStreak = 0
	w.failStreak++
	if w.health != HealthUnhealthy && w.failStreak >= m.unhealthyAfter {
		m.setHealthLocked(w, HealthUnhealthy)
	}
}

func (m *FleetMembership) setHealthLocked(w *memberWorker, to WorkerHealth) {
	if w.health == to {
		return
	}
	from := w.health
	w.health = to
	m.emit(MembershipEvent{Kind: EventHealthChanged, WorkerID: w.spec.ID, From: from, To: to})
}

func (m *FleetMembership) RunHealthLoop(ctx context.Context, interval time.Duration) {
	if interval <= 0 {
		interval = time.Second
	}
	m.ProbeOnce(ctx)
	t := time.NewTicker(interval)
	defer t.Stop()
	for {
		select {
		case <-ctx.Done():
			return
		case <-t.C:
			m.ProbeOnce(ctx)
		}
	}
}

func (m *FleetMembership) withWorkerLock(id string, fn func(w *memberWorker) error) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	w := m.workers[id]
	if w == nil {
		return fmt.Errorf("%w: %q", ErrWorkerUnknown, id)
	}
	return fn(w)
}

func (m *FleetMembership) withWorkerLockVoid(id string, fn func(w *memberWorker)) {
	m.mu.Lock()
	defer m.mu.Unlock()
	w := m.workers[id]
	if w == nil {
		return
	}
	fn(w)
}

func (m *FleetMembership) Drain(id string) error {
	return m.withWorkerLock(id, func(w *memberWorker) error {
		if !w.draining {
			w.draining = true
			m.emit(MembershipEvent{Kind: EventDrainStarted, WorkerID: id, Draining: true})
		}
		if w.inflight == 0 {
			return m.removeLocked(id)
		}
		return nil
	})
}

func (m *FleetMembership) Acquire(id string) error {
	return m.withWorkerLock(id, func(w *memberWorker) error {
		if !w.admissible() {
			return ErrNoHealthyWorker
		}
		w.inflight++
		w.legacyInflight++
		return nil
	})
}

func (m *FleetMembership) Release(id string) {
	m.mu.Lock()
	defer m.mu.Unlock()
	w := m.workers[id]
	retired := false
	if old := m.retired[id]; old != nil {
		w = old
		retired = true
	}
	if w == nil || w.legacyInflight == 0 {
		return
	}
	w.legacyInflight--
	if retired {
		w.inflight--
		if w.legacyInflight == 0 {
			delete(m.retired, id)
		}
		return
	}
	m.releaseWorkerLocked(id, w)
}

func (m *FleetMembership) releaseLocked(id string) {
	w := m.workers[id]
	if w == nil {
		return
	}
	m.releaseWorkerLocked(id, w)
}

func (m *FleetMembership) releaseReservationLocked(id string, bookedOutputBlocks int) {
	w := m.workers[id]
	if w == nil {
		return
	}
	if bookedOutputBlocks > 0 {
		w.bookedOutputBlocks -= bookedOutputBlocks
		if w.bookedOutputBlocks < 0 {
			w.bookedOutputBlocks = 0
		}
	}
	m.releaseWorkerLocked(id, w)
}

func (m *FleetMembership) releaseWorkerLocked(id string, w *memberWorker) {
	if w.inflight > 0 {
		w.inflight--
	}
	if w.draining && w.inflight == 0 {
		_ = m.removeLocked(id)
	}
}

func (m *FleetMembership) Pick() (WorkerSpec, bool) {
	spec, err := m.pickKeyedForModel("", nil, "")
	return spec, err == nil
}

func (m *FleetMembership) PickForModel(model string) (WorkerSpec, error) {
	return m.pickKeyedForModel(model, nil, "")
}

func (m *FleetMembership) CandidatesForModel(model string) ([]WorkerSpec, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	ids, err := m.classifyForModelLocked(model)
	if err != nil {
		return nil, err
	}
	out := make([]WorkerSpec, 0, len(ids))
	for _, id := range ids {
		out = append(out, m.workers[id].spec)
	}
	return out, nil
}

func (m *FleetMembership) classifyForModelLocked(model string) ([]string, error) {
	var ids, failOpen []string
	held := false
	for _, id := range m.order {
		w := m.workers[id]
		if w == nil || !w.servesModel(model) {
			continue
		}
		held = true
		if w.admissible() {
			ids = append(ids, id)
		} else if w.failOpenCandidate() {
			failOpen = append(failOpen, id)
		}
	}
	if !held && len(m.order) > 0 {
		return nil, fmt.Errorf("%w: %q", ErrNoWorkerForModel, model)
	}
	if len(ids) == 0 {
		ids = failOpen
	}
	if len(ids) == 0 {
		return nil, ErrNoHealthyWorker
	}
	return ids, nil
}

func (m *FleetMembership) pickKeyedForModel(model string, skip map[string]struct{}, key string) (WorkerSpec, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.pickKeyedForModelLocked(model, skip, key)
}

func (m *FleetMembership) pickKeyedForModelLocked(model string, skip map[string]struct{}, key string) (WorkerSpec, error) {
	adm, err := m.classifyForModelLocked(model)
	if err != nil {
		return WorkerSpec{}, err
	}
	best, found := "", false
	var bestScore uint64
	for _, id := range adm {
		if _, done := skip[id]; done {
			continue
		}
		score := hrwScore(key, id)
		if !found || score > bestScore || (score == bestScore && id < best) {
			best, bestScore, found = id, score, true
		}
	}
	if !found {
		return WorkerSpec{}, ErrNoHealthyWorker
	}
	return m.workers[best].spec, nil
}

func (m *FleetMembership) Dispatch(ctx context.Context, send func(ctx context.Context, spec WorkerSpec) error) (WorkerSpec, error) {
	return m.DispatchForModel(ctx, "", send)
}

func (m *FleetMembership) DispatchForModel(ctx context.Context, model string, send func(ctx context.Context, spec WorkerSpec) error) (WorkerSpec, error) {
	tried := make(map[string]struct{})
	var lastErr error
	for {
		m.mu.Lock()
		spec, pickErr := m.pickKeyedForModelLocked(model, tried, "")
		var member *memberWorker
		if pickErr == nil {
			member = m.workers[spec.ID]
			member.inflight++
		}
		m.mu.Unlock()
		if pickErr != nil {
			if errors.Is(pickErr, ErrNoWorkerForModel) {
				return WorkerSpec{}, pickErr
			}
			if lastErr != nil {
				return WorkerSpec{}, fmt.Errorf("%w: every admissible worker failed: %w", ErrNoHealthyWorker, lastErr)
			}
			return WorkerSpec{}, ErrNoHealthyWorker
		}
		err := send(ctx, spec)
		m.mu.Lock()
		if m.workers[spec.ID] == member {
			m.releaseWorkerLocked(spec.ID, member)
			if err != nil && m.workers[spec.ID] == member {
				m.markDispatchFailureWorkerLocked(spec.ID, member, err)
			}
		}
		m.mu.Unlock()
		if err == nil {
			return spec, nil
		}
		lastErr = err
		tried[spec.ID] = struct{}{}
	}
}

func (m *FleetMembership) markDispatchFailure(id string, cause error) {
	m.withWorkerLockVoid(id, func(w *memberWorker) {
		m.markDispatchFailureWorkerLocked(id, w, cause)
	})
}

func (m *FleetMembership) markDispatchFailureLocked(id string, cause error) {
	w := m.workers[id]
	if w == nil {
		return
	}
	m.markDispatchFailureWorkerLocked(id, w, cause)
}

func (m *FleetMembership) markDispatchFailureWorkerLocked(id string, w *memberWorker, cause error) {
	m.emit(MembershipEvent{Kind: EventFailover, WorkerID: id})
	if dispatchOutcomeNeutral(cause) {
		return
	}
	wasUnhealthy := w.health == HealthUnhealthy
	m.applyProbeLocked(w, false)
	if !wasUnhealthy && w.health == HealthUnhealthy {
		m.ejectLocked(w)
	}
}

func dispatchOutcomeNeutral(err error) bool {
	var status *agent.UpstreamStatusError
	if !errors.As(err, &status) {
		return false
	}
	switch status.Status {
	case 429, 500, 503, 504, 529:
		return true
	}
	return false
}
