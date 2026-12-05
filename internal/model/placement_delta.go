package model

import (
	"errors"
	"fmt"
	"math"
)

var ErrPlacementDeltaKind = errors.New("model: unsupported placement-delta kind")

var ErrPlacementDelta = errors.New("model: placement delta refused")

var ErrRebalanceDenied = errors.New("model: rebalance denied by cadence")

var ErrRebalanceState = errors.New("model: rebalance state transition refused")

type PlacementDeltaKind int

const (
	PlacementReRank PlacementDeltaKind = iota
	PlacementPromote
	PlacementDemote
)

// String renders the kind for receipts and logs.
func (k PlacementDeltaKind) String() string {
	switch k {
	case PlacementReRank:
		return "re-rank"
	case PlacementPromote:
		return "promote"
	case PlacementDemote:
		return "demote"
	default:
		return fmt.Sprintf("unknown(%d)", int(k))
	}
}

type PlacementDelta struct {
	Kind       PlacementDeltaKind
	From       ActiveRankMask
	To         ActiveRankMask
	Plan       TPPlan // re-rank payload: the new expert→rank banding; zero for membership moves
	Reason     string
	AppliedAt  int    // logical step at which the store applied it; stamped at apply
	Generation uint64 // placement-generation stamp assigned by the store; stamped at apply
}

func (d PlacementDelta) Ranks() []int {
	switch d.Kind {
	case PlacementPromote:
		out := make([]int, 0, d.To.ActiveCount()-d.From.ActiveCount())
		for r := 0; r < d.To.WorldSize(); r++ {
			if !d.From.Active(r) && d.To.Active(r) {
				out = append(out, r)
			}
		}
		return out
	case PlacementDemote:
		out := make([]int, 0, d.From.ActiveCount()-d.To.ActiveCount())
		for r := 0; r < d.From.WorldSize(); r++ {
			if d.From.Active(r) && !d.To.Active(r) {
				out = append(out, r)
			}
		}
		return out
	case PlacementReRank:
		out := make([]int, len(d.Plan.Shards))
		for i, s := range d.Plan.Shards {
			out[i] = s.Rank
		}
		return out
	default:
		return nil
	}
}

func (d PlacementDelta) Validate() error {
	if d.From.WorldSize() <= 0 || d.From.WorldSize() != d.To.WorldSize() {
		return fmt.Errorf("%w: From world %d, To world %d (want equal, > 0)", ErrPlacementDelta, d.From.WorldSize(), d.To.WorldSize())
	}
	if d.From.ActiveCount() == 0 || d.To.ActiveCount() == 0 {
		return fmt.Errorf("%w: empty membership snapshot", ErrPlacementDelta)
	}
	switch d.Kind {
	case PlacementReRank:
		if err := d.Plan.Validate(); err != nil {
			return fmt.Errorf("%w: re-rank plan: %v", ErrPlacementDelta, err)
		}
		if len(d.Plan.Shards) != d.From.WorldSize() {
			return fmt.Errorf("%w: re-rank plan has %d shards, want world size %d", ErrPlacementDelta, len(d.Plan.Shards), d.From.WorldSize())
		}
		if !sameMembership(d.From, d.To) {
			return fmt.Errorf("%w: re-rank must leave membership unchanged (live=%v target=%v)", ErrPlacementDelta, d.From.ActiveRanks(), d.To.ActiveRanks())
		}
	case PlacementPromote:
		if !isStrictSuperset(d.From, d.To) {
			return fmt.Errorf("%w: promote requires To a strict superset of From (live=%v target=%v)", ErrPlacementDelta, d.From.ActiveRanks(), d.To.ActiveRanks())
		}
	case PlacementDemote:
		if !isStrictSubset(d.From, d.To) {
			return fmt.Errorf("%w: demote requires To a strict subset of From (live=%v target=%v)", ErrPlacementDelta, d.From.ActiveRanks(), d.To.ActiveRanks())
		}
	default:
		return fmt.Errorf("%w: %v", ErrPlacementDeltaKind, d.Kind)
	}
	return nil
}

func NewPlacementDelta(kind PlacementDeltaKind, from, to ActiveRankMask, plan TPPlan, reason string) (PlacementDelta, error) {
	d := PlacementDelta{Kind: kind, From: from, To: to, Plan: plan, Reason: reason}
	if err := d.Validate(); err != nil {
		return PlacementDelta{}, err
	}
	return d, nil
}

func sameMembership(a, b ActiveRankMask) bool {
	if a.WorldSize() != b.WorldSize() {
		return false
	}
	for r := 0; r < a.WorldSize(); r++ {
		if a.Active(r) != b.Active(r) {
			return false
		}
	}
	return true
}

func isStrictSuperset(sub, super ActiveRankMask) bool {
	if sub.WorldSize() != super.WorldSize() || sub.ActiveCount() >= super.ActiveCount() {
		return false
	}
	for r := 0; r < sub.WorldSize(); r++ {
		if sub.Active(r) && !super.Active(r) {
			return false
		}
	}
	return true
}

// isStrictSubset reports sub ⊊ super.
func isStrictSubset(sub, super ActiveRankMask) bool {
	return isStrictSuperset(super, sub)
}

// plansEqual reports whether two plans tile the same dimension with identical shards.
func plansEqual(a, b TPPlan) bool {
	if a.Dim != b.Dim || len(a.Shards) != len(b.Shards) {
		return false
	}
	for i := range a.Shards {
		if a.Shards[i] != b.Shards[i] {
			return false
		}
	}
	return true
}

func balancedOrNil(load []int, p TPPlan) *float64 {
	b, err := Balancedness(load, p)
	if err != nil {
		return nil
	}
	return &b
}

type CadenceDenyReason int

const (
	CadenceOK       CadenceDenyReason = iota // allow
	CadenceTooEarly                          // before the first-fire threshold (~horizon/4)
	CadenceTooSoon                           // inside the steady interval of the last fire
	CadenceInFlight                          // a rebalance is proposed but unapplied
)

// String renders the reason for receipts and logs.
func (r CadenceDenyReason) String() string {
	switch r {
	case CadenceOK:
		return "ok"
	case CadenceTooEarly:
		return "too-early"
	case CadenceTooSoon:
		return "too-soon"
	case CadenceInFlight:
		return "in-flight"
	default:
		return fmt.Sprintf("unknown(%d)", int(r))
	}
}

type RebalanceCadence struct {
	FirstFireFraction float64
	MinIntervalSteps  int

	inFlight     bool
	lastFireStep int // -1 until the first fire
}

func DefaultRebalanceCadence() *RebalanceCadence {
	return &RebalanceCadence{FirstFireFraction: 0.25, MinIntervalSteps: 0, lastFireStep: -1}
}

// NewRebalanceCadence validates the knobs: fraction in (0,1], interval >= 0.
func NewRebalanceCadence(firstFireFraction float64, minIntervalSteps int) (*RebalanceCadence, error) {
	if !(firstFireFraction > 0 && firstFireFraction <= 1) {
		return nil, fmt.Errorf("model: RebalanceCadence FirstFireFraction = %g, want (0,1]", firstFireFraction)
	}
	if minIntervalSteps < 0 {
		return nil, fmt.Errorf("model: RebalanceCadence MinIntervalSteps = %d, want >= 0", minIntervalSteps)
	}
	return &RebalanceCadence{FirstFireFraction: firstFireFraction, MinIntervalSteps: minIntervalSteps, lastFireStep: -1}, nil
}

func (c *RebalanceCadence) FirstFireThreshold(horizon int) int {
	if horizon <= 0 {
		return 0
	}
	x := float64(horizon) * c.FirstFireFraction
	r := math.Round(x)
	if math.Abs(x-r) < 1e-9 {
		return int(r)
	}
	return int(math.Ceil(x))
}

func (c *RebalanceCadence) SteadyInterval(horizon int) int {
	if c.MinIntervalSteps > 0 {
		return c.MinIntervalSteps
	}
	return c.FirstFireThreshold(horizon)
}

func (c *RebalanceCadence) Allow(step, horizon int) (bool, CadenceDenyReason) {
	if c.inFlight {
		return false, CadenceInFlight
	}
	if step < 0 || horizon <= 0 {
		return false, CadenceTooEarly
	}
	if c.lastFireStep < 0 {
		if step < c.FirstFireThreshold(horizon) {
			return false, CadenceTooEarly
		}
		return true, CadenceOK
	}
	if step-c.lastFireStep < c.SteadyInterval(horizon) {
		return false, CadenceTooSoon
	}
	return true, CadenceOK
}

// Begin marks a rebalance in flight. Refused while one already is (ErrRebalanceState).
func (c *RebalanceCadence) Begin() error {
	if c.inFlight {
		return fmt.Errorf("%w: rebalance already in flight", ErrRebalanceState)
	}
	c.inFlight = true
	return nil
}

func (c *RebalanceCadence) Complete(step int) error {
	if !c.inFlight {
		return fmt.Errorf("%w: no rebalance in flight to complete", ErrRebalanceState)
	}
	if step < 0 {
		return fmt.Errorf("%w: fire step %d, want >= 0", ErrRebalanceState, step)
	}
	c.inFlight = false
	c.lastFireStep = step
	return nil
}

func (c *RebalanceCadence) Abort() error {
	if !c.inFlight {
		return fmt.Errorf("%w: no rebalance in flight to abort", ErrRebalanceState)
	}
	c.inFlight = false
	return nil
}

// cadenceDenial wraps ErrRebalanceDenied with the closed-vocabulary reason.
type cadenceDenial struct{ reason CadenceDenyReason }

func (e cadenceDenial) Error() string { return "model: rebalance denied: " + e.reason.String() }
func (e cadenceDenial) Unwrap() error { return ErrRebalanceDenied }

// DenialReason extracts the closed-vocabulary reason from a gate denial.
func DenialReason(err error) (CadenceDenyReason, bool) {
	var d cadenceDenial
	if errors.As(err, &d) {
		return d.reason, true
	}
	return CadenceOK, false
}

type PlacementStore struct {
	mask       ActiveRankMask
	plan       TPPlan
	generation uint64
	pending    *PlacementDelta
	last       *PlacementReceipt
}

func NewPlacementStore(mask ActiveRankMask, plan TPPlan) (*PlacementStore, error) {
	if mask.WorldSize() <= 0 || mask.ActiveCount() == 0 {
		return nil, fmt.Errorf("%w: initial mask unusable (world %d, active %d)", ErrPlacementDelta, mask.WorldSize(), mask.ActiveCount())
	}
	if err := plan.Validate(); err != nil {
		return nil, fmt.Errorf("%w: initial plan: %v", ErrPlacementDelta, err)
	}
	return &PlacementStore{mask: mask, plan: plan}, nil
}

func (s *PlacementStore) Mask() ActiveRankMask { return s.mask }

// Plan returns the live expert→rank banding.
func (s *PlacementStore) Plan() TPPlan { return s.plan }

// Generation is the placement-generation stamp of the live placement.
func (s *PlacementStore) Generation() uint64 { return s.generation }

// Pending returns the in-flight (proposed, unapplied) delta, or nil.
func (s *PlacementStore) Pending() *PlacementDelta { return s.pending }

// LastReceipt returns the receipt of the most recently applied delta, or nil.
func (s *PlacementStore) LastReceipt() *PlacementReceipt { return s.last }

func (s *PlacementStore) Propose(d PlacementDelta) error {
	if s.pending != nil {
		return fmt.Errorf("%w: delta already in flight", ErrRebalanceState)
	}
	if err := d.Validate(); err != nil {
		return err
	}
	if !sameMembership(d.From, s.mask) {
		return fmt.Errorf("%w: delta From is not the live mask (base drifted since the delta was built)", ErrPlacementDelta)
	}
	cp := d
	s.pending = &cp
	return nil
}

func (s *PlacementStore) Apply(step int, load []int) (PlacementReceipt, error) {
	if s.pending == nil {
		return PlacementReceipt{}, fmt.Errorf("%w: nothing pending to apply", ErrPlacementDelta)
	}
	d := *s.pending
	if !sameMembership(d.From, s.mask) {
		return PlacementReceipt{}, fmt.Errorf("%w: CAS mismatch — delta From is not the live mask", ErrPlacementDelta)
	}
	nextPlan := s.plan
	if d.Kind == PlacementReRank {
		nextPlan = d.Plan
	}
	before := balancedOrNil(load, s.plan)
	after := balancedOrNil(load, nextPlan)
	nextMask, err := NewActiveRankMask(s.mask.WorldSize(), d.To.ActiveRanks())
	if err != nil {
		return PlacementReceipt{}, fmt.Errorf("%w: reconstruct To mask: %v", ErrPlacementDelta, err)
	}
	s.generation++
	d.AppliedAt = step
	d.Generation = s.generation
	receipt := PlacementReceipt{Delta: d, Step: step, BalancedBefore: before, BalancedAfter: after}
	s.mask = nextMask
	s.plan = nextPlan
	s.last = &receipt
	s.pending = nil
	return receipt, nil
}

// Abort discards the pending delta without applying it. Refused when nothing is pending.
func (s *PlacementStore) Abort() error {
	if s.pending == nil {
		return fmt.Errorf("%w: nothing pending to abort", ErrRebalanceState)
	}
	s.pending = nil
	return nil
}

type PlacementReceipt struct {
	Delta          PlacementDelta
	Step           int
	BalancedBefore *float64
	BalancedAfter  *float64
}

type PlacementDeltaSource struct {
	store   *PlacementStore
	cadence *RebalanceCadence
}

// NewPlacementDeltaSource wires a store and its cadence gate into one driver.
func NewPlacementDeltaSource(store *PlacementStore, cadence *RebalanceCadence) *PlacementDeltaSource {
	return &PlacementDeltaSource{store: store, cadence: cadence}
}

func (s *PlacementDeltaSource) Plan(step, horizon int, load []int) (PlacementDelta, bool, error) {
	if ok, reason := s.cadence.Allow(step, horizon); !ok {
		return PlacementDelta{}, false, cadenceDenial{reason: reason}
	}
	world := s.store.Mask().WorldSize()
	p, err := LoadBalancedExpertBands(load, world)
	if err != nil {
		return PlacementDelta{}, false, err
	}
	if plansEqual(p, s.store.Plan()) {
		return PlacementDelta{}, false, nil
	}
	m := s.store.Mask()
	d, err := NewPlacementDelta(PlacementReRank, m, m, p, fmt.Sprintf("load-aware re-rank at step %d of %d", step, horizon))
	if err != nil {
		return PlacementDelta{}, false, err
	}
	if err := s.store.Propose(d); err != nil {
		return PlacementDelta{}, false, err
	}
	if err := s.cadence.Begin(); err != nil {
		s.store.Abort()
		return PlacementDelta{}, false, err
	}
	return d, true, nil
}

func (s *PlacementDeltaSource) PlanMembership(step, horizon int, alive []int) (PlacementDelta, bool, error) {
	if ok, reason := s.cadence.Allow(step, horizon); !ok {
		return PlacementDelta{}, false, cadenceDenial{reason: reason}
	}
	cur := s.store.Mask()
	target, err := NewActiveRankMask(cur.WorldSize(), alive)
	if err != nil {
		return PlacementDelta{}, false, err
	}
	if sameMembership(cur, target) {
		return PlacementDelta{}, false, nil
	}
	var kind PlacementDeltaKind
	switch {
	case isStrictSuperset(cur, target):
		kind = PlacementPromote
	case isStrictSubset(cur, target):
		kind = PlacementDemote
	default:
		return PlacementDelta{}, false, fmt.Errorf("%w: membership change mixes promotions and demotions (live=%v target=%v); sequence two deltas", ErrPlacementDelta, cur.ActiveRanks(), target.ActiveRanks())
	}
	d, err := NewPlacementDelta(kind, cur, target, TPPlan{}, fmt.Sprintf("%s at step %d of %d", kind, step, horizon))
	if err != nil {
		return PlacementDelta{}, false, err
	}
	if err := s.store.Propose(d); err != nil {
		return PlacementDelta{}, false, err
	}
	if err := s.cadence.Begin(); err != nil {
		s.store.Abort()
		return PlacementDelta{}, false, err
	}
	return d, true, nil
}

func (s *PlacementDeltaSource) Apply(step int, load []int) (PlacementReceipt, error) {
	r, err := s.store.Apply(step, load)
	if err != nil {
		return r, err
	}
	if err := s.cadence.Complete(step); err != nil {
		return r, err
	}
	return r, nil
}

func (s *PlacementDeltaSource) Abort() error {
	if err := s.store.Abort(); err != nil {
		return err
	}
	return s.cadence.Abort()
}
