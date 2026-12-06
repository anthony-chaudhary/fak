package gateway

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"math"
	neturl "net/url"
	"strings"
	"sync/atomic"
	"time"

	"github.com/anthony-chaudhary/fak/internal/agent"
	"github.com/anthony-chaudhary/fak/internal/fleet"
)

var ErrReplicaDispatchEmpty = errors.New("gateway: replica dispatch has no replicas")

type PickPolicy interface {
	Pick(candidates []PlannerReplica, prefix []string, load func(name string) int) (PlannerReplica, bool)
}

// PlannerReplica is one statically-declared upstream in a gateway fleet.
type PlannerReplica struct {
	Name    string
	Planner agent.Planner

	Endpoint string
}

// ReplicaInfo is the read-only registry view exposed by ReplicaDispatch.
type ReplicaInfo struct {
	Name  string
	Model string
}

type ReplicaDispatch struct {
	model    string
	replicas []PlannerReplica

	membership atomic.Pointer[FleetMembership]

	fleet *FleetMembership

	policy PickPolicy

	// Hedge is default-off and applies only to buffered Complete calls.
	Hedge *HedgePolicy
}

type reservedPlannerReplica struct {
	replica        PlannerReplica
	reservation    *fleetReservation
	prefix         []string
	model          string
	decode         *decodeFootprintReservation
	decodeDecision DecodeFootprintRouteDecision
	runnerUp       PlannerReplica
	hasRunnerUp    bool
}

type runnerUpPickPolicy interface {
	PickPolicy
	pickWithRunnerUp(candidates []PlannerReplica, prefix []string, load func(name string) int) (primary PlannerReplica, runnerUp PlannerReplica, hasRunnerUp bool, ok bool)
}

type runnerUpCapture struct {
	replica     PlannerReplica
	hasRunnerUp bool
}

func (r reservedPlannerReplica) Release() {
	if r.decode != nil {
		r.decode.releaseOnce("released")
	}
	if r.reservation != nil {
		r.reservation.Release()
	}
}

func (r reservedPlannerReplica) finish(ctx context.Context, comp *agent.Completion, err error, stream bool) {
	if r.decode != nil {
		if comp != nil {
			r.decode.reconcileObserved(comp.Usage.CompletionTokens)
		}
		reason := "completion"
		switch {
		case (ctx != nil && ctx.Err() != nil) || errors.Is(err, context.Canceled):
			reason = "cancellation"
		case stream && err == nil:
			reason = "stream_completion"
		case err != nil:
			reason = "error"
		}
		r.decode.releaseOnce(reason)
	}
	if r.reservation != nil {
		r.reservation.Release()
	}
}

func (r reservedPlannerReplica) currentDecodeDecision() (DecodeFootprintRouteDecision, bool) {
	if r.decode == nil {
		return DecodeFootprintRouteDecision{}, false
	}
	return r.decode.decisionSnapshot()
}

func NewReplicaDispatch(model string, replicas []PlannerReplica) (*ReplicaDispatch, error) {
	if model == "" {
		return nil, errors.New("gateway: replica dispatch model id is empty")
	}
	if len(replicas) == 0 {
		return nil, ErrReplicaDispatchEmpty
	}
	seen := make(map[string]struct{}, len(replicas))
	cp := make([]PlannerReplica, len(replicas))
	for i, repl := range replicas {
		if repl.Name == "" {
			return nil, fmt.Errorf("gateway: replica %d has an empty name", i)
		}
		if repl.Planner == nil {
			return nil, fmt.Errorf("gateway: replica %q has nil planner", repl.Name)
		}
		if _, ok := seen[repl.Name]; ok {
			return nil, fmt.Errorf("gateway: duplicate replica name %q", repl.Name)
		}
		seen[repl.Name] = struct{}{}
		cp[i] = repl
	}
	return &ReplicaDispatch{model: model, replicas: cp}, nil
}

func parseReplicaEntry(raw string) (name, url string) {
	raw = strings.TrimSpace(raw)
	if i := strings.IndexByte(raw, '='); i > 0 {
		if lhs := raw[:i]; !strings.ContainsAny(lhs, ":/") {
			return strings.TrimSpace(lhs), strings.TrimSpace(raw[i+1:])
		}
	}
	return "", raw
}

func deriveReplicaName(rawURL string) string {
	key := strings.TrimSpace(rawURL)
	if u, err := neturl.Parse(key); err == nil && u.Host != "" {
		key = u.Scheme + "://" + u.Host
	}
	sum := sha256.Sum256([]byte(key))
	return "replica-" + hex.EncodeToString(sum[:3])
}

func (r *ReplicaDispatch) FleetMembership() *FleetMembership {
	if r == nil {
		return nil
	}
	return r.fleet
}

func (r *ReplicaDispatch) WithMembership(m *FleetMembership) *ReplicaDispatch {
	if r == nil {
		return nil
	}
	r.membership.Store(m)
	return r
}

func (r *ReplicaDispatch) liveMembership() *FleetMembership {
	if r == nil {
		return nil
	}
	return r.membership.Load()
}

func (r *ReplicaDispatch) WithPickPolicy(p PickPolicy) *ReplicaDispatch {
	if r == nil {
		return nil
	}
	r.policy = p
	return r
}

func (r *ReplicaDispatch) WithCacheAwareRouting(skew SkewThreshold) *ReplicaDispatch {
	return r.WithPickPolicy(NewCacheAwarePolicy(NewPrefixResidencyIndex(8), skew))
}

type servedOutputObserver interface {
	ObserveServedOutput(replica string, outputTokens int, elapsed time.Duration)
}

const (
	capacityAlpha          = 1.0
	capacityCriticalFreeKV = 0.05
	capacityLearnerDecay   = 0.2
)

type CapacityAwarePolicy struct {
	learn  *fleet.CapacityLearner
	kvUsed func(name string) (float64, bool)
}

func NewCapacityAwarePolicy(kvUsed func(name string) (float64, bool)) *CapacityAwarePolicy {
	learn, err := fleet.NewCapacityLearner(capacityLearnerDecay)
	if err != nil {
		panic(fmt.Sprintf("gateway: capacity learner construction: %v", err))
	}
	return &CapacityAwarePolicy{learn: learn, kvUsed: kvUsed}
}

func (p *CapacityAwarePolicy) ObserveServedOutput(replica string, outputTokens int, elapsed time.Duration) {
	p.learn.ObserveOutput(replica, outputTokens, elapsed)
}

func capacityScore(load int, capacity, baseline float64, kvUsedFrac float64, kvKnown bool, alpha, criticalFreeKV float64) float64 {
	if kvKnown {
		if kvUsedFrac < 0 {
			kvUsedFrac = 0
		} else if kvUsedFrac > 1 {
			kvUsedFrac = 1
		}
		if 1-kvUsedFrac < criticalFreeKV {
			return math.Inf(1)
		}
	}
	effective := capacity
	if effective <= 0 {
		effective = baseline
	}
	if effective <= 0 {
		effective = 1
	}
	score := float64(load) / effective
	if kvKnown {
		score *= 1 + alpha*kvUsedFrac*kvUsedFrac
	}
	return score
}

func (p *CapacityAwarePolicy) Pick(candidates []PlannerReplica, prefix []string, load func(name string) int) (PlannerReplica, bool) {
	if p == nil || len(candidates) == 0 {
		return PlannerReplica{}, false
	}
	if load == nil {
		load = func(string) int { return 0 }
	}
	capacities := make(map[string]float64, len(candidates))
	var capSum float64
	capCount := 0
	for _, c := range candidates {
		if rate, ok := p.learn.OutputRate(c.Name); ok && rate > 0 {
			capacities[c.Name] = rate
			capSum += rate
			capCount++
		}
	}
	baseline := 0.0
	if capCount > 0 {
		baseline = capSum / float64(capCount)
	}
	var best, lastResort PlannerReplica
	var bestScore, bestLoad, lastResortLoad float64
	haveBest, haveLastResort := false, false
	for _, c := range candidates {
		l := float64(load(c.Name))
		kvFrac, kvKnown := 0.0, false
		if p.kvUsed != nil {
			kvFrac, kvKnown = p.kvUsed(c.Name)
		}
		score := capacityScore(int(l), capacities[c.Name], baseline, kvFrac, kvKnown, capacityAlpha, capacityCriticalFreeKV)
		switch {
		case math.IsInf(score, 1):
			if !haveLastResort || l < lastResortLoad || (l == lastResortLoad && c.Name < lastResort.Name) {
				lastResort, lastResortLoad, haveLastResort = c, l, true
			}
		case !haveBest || score < bestScore || (score == bestScore && (l < bestLoad || (l == bestLoad && c.Name < best.Name))):
			best, bestScore, bestLoad, haveBest = c, score, l, true
		}
	}
	if haveBest {
		return best, true
	}
	if haveLastResort {
		return lastResort, true
	}
	return PlannerReplica{}, false
}

func (r *ReplicaDispatch) Model() string {
	if r == nil {
		return ""
	}
	return r.model
}

// Replicas returns a stable snapshot of the static registry.
func (r *ReplicaDispatch) Replicas() []ReplicaInfo {
	if r == nil || len(r.replicas) == 0 {
		return nil
	}
	out := make([]ReplicaInfo, len(r.replicas))
	for i, repl := range r.replicas {
		out[i] = ReplicaInfo{Name: repl.Name, Model: repl.Planner.Model()}
	}
	return out
}

// WalkPlanners traverses each direct child planner in the replica set.
func (r *ReplicaDispatch) WalkPlanners(fn func(agent.Planner)) {
	if r == nil {
		return
	}
	for _, repl := range r.replicas {
		if repl.Planner != nil {
			fn(repl.Planner)
		}
	}
}

func (r *ReplicaDispatch) pickDistinctReplica(primary string) (PlannerReplica, bool) {
	admit, err := r.admitSet()
	if err != nil {
		return PlannerReplica{}, false
	}
	for _, candidate := range r.replicas {
		if candidate.Name == primary {
			continue
		}
		if admit != nil {
			if _, ok := admit[candidate.Name]; !ok {
				continue
			}
		}
		return candidate, true
	}
	return PlannerReplica{}, false
}
func (r *ReplicaDispatch) Complete(ctx context.Context, messages []agent.Message, tools []agent.ToolDef, opts ...agent.SampleOpt) (*agent.Completion, error) {
	opts = r.resolveHTTPSampleOpts(opts)
	route, err := r.reserveForMessages(messages, opts)
	if err != nil {
		return nil, err
	}
	repl := route.replica
	if r.Hedge == nil {
		return r.completeReserved(ctx, route, messages, tools, opts...)
	}
	if reason := hedgeIneligibility(r.Hedge, len(r.replicas), tools, opts); reason != "" {
		r.observeHedgeAbstention(repl, reason)
		return r.completeReserved(ctx, route, messages, tools, opts...)
	}
	return r.completeHedged(ctx, route, messages, tools, opts...)
}

func (r *ReplicaDispatch) completeReserved(ctx context.Context, route reservedPlannerReplica, messages []agent.Message, tools []agent.ToolDef, opts ...agent.SampleOpt) (comp *agent.Completion, err error) {
	if len(r.replicas) > 1 {
		var cancel context.CancelFunc
		ctx, cancel = agent.WithSerialRetryBudget(ctx)
		defer cancel()
	}
	defer func() { route.finish(ctx, comp, err, false) }()
	tried := make(map[string]struct{}, len(r.replicas))
	var previous error
	var callStart time.Time
	for {
		callCtx := agent.WithReplicaFailover(ctx, r.hasUntriedReplica(route, tried))
		callCtx = route.withObservedPrefill(callCtx)
		callStart = time.Now()
		comp, err = route.replica.Planner.Complete(callCtx, messages, tools, opts...)
		if err == agent.ErrSerialRetryBudgetExhausted && previous != nil {
			err = errors.Join(err, previous)
		}
		agent.RecordSerialReplicaError(ctx, err)
		if err == nil {
			r.observeServedOutput(route.replica.Name, comp, time.Since(callStart))
			return comp, nil
		}
		if !replicaFallbackAllowed(ctx, err) || (route.reservation == nil && !agent.SerialReplicaFallbackAllowed(err)) {
			return nil, err
		}
		tried[route.replica.Name] = struct{}{}
		retargetErr := r.retargetRoute(&route, tried, opts, err)
		if retargetErr != nil {
			if errors.Is(retargetErr, ErrReplicaDispatchEmpty) {
				return nil, err
			}
			if errors.Is(retargetErr, ErrNoWorkerForModel) {
				return nil, retargetErr
			}
			return nil, fmt.Errorf("%w: every admissible worker failed: %w", ErrNoHealthyWorker, err)
		}
		previous = err
	}
}

func (r *ReplicaDispatch) hasUntriedReplica(route reservedPlannerReplica, tried map[string]struct{}) bool {
	var admissible map[string]struct{}
	if membership := r.liveMembership(); membership != nil {
		candidates, err := membership.CandidatesForModel(r.effectiveModel(route.model))
		if err != nil {
			return false
		}
		admissible = make(map[string]struct{}, len(candidates))
		for _, candidate := range candidates {
			if route.reservation == nil || candidate.Engine == route.reservation.Engine() {
				admissible[candidate.ID] = struct{}{}
			}
		}
	}
	for _, replica := range r.replicas {
		if replica.Name == route.replica.Name {
			continue
		}
		if _, excluded := tried[replica.Name]; excluded {
			continue
		}
		if admissible != nil {
			if _, allowed := admissible[replica.Name]; !allowed {
				continue
			}
		}
		return true
	}
	return false
}

func (r *ReplicaDispatch) retargetRoute(route *reservedPlannerReplica, tried map[string]struct{}, opts []agent.SampleOpt, cause error) error {
	if route.reservation == nil {
		if route.hasRunnerUp && route.runnerUp.Name != "" {
			if _, excluded := tried[route.runnerUp.Name]; !excluded {
				for _, repl := range r.replicas {
					if repl.Name == route.runnerUp.Name {
						route.Release()
						*route = reservedPlannerReplica{replica: repl, prefix: route.prefix, model: route.model}
						return nil
					}
				}
			}
		}
		route.Release()
		next, err := r.reserveWithDecode(route.prefix, tried, decodeFootprintRouteRequest{ExpectedOutputTokens: sampleMaxTokens(opts), Model: r.effectiveModel(route.model)})
		if err == nil {
			*route = next
		}
		return err
	}
	preferred := ""
	if route.hasRunnerUp {
		preferred = route.runnerUp.Name
	}
	route.runnerUp = PlannerReplica{}
	route.hasRunnerUp = false
	var nextRunnerUp runnerUpCapture
	next, err := r.retargetReserved(route.reservation, route.decode, route.prefix, r.effectiveModel(route.model), tried, cause, preferred, &nextRunnerUp)
	if err == nil {
		route.replica = next
		route.runnerUp = nextRunnerUp.replica
		route.hasRunnerUp = nextRunnerUp.hasRunnerUp
		if decision, ok := route.currentDecodeDecision(); ok {
			route.decodeDecision = decision
		}
	}
	return err
}

func replicaFallbackAllowed(ctx context.Context, err error) bool {
	if err == nil {
		return false
	}
	if ctx != nil && ctx.Err() != nil {
		return false
	}
	if IsHaltException(err) {
		return false
	}
	var ceiling *agent.RetryCeilingError
	var interrupted *agent.RetryInterruptedError
	if errors.As(err, &ceiling) || errors.As(err, &interrupted) {
		return false
	}
	return !errors.Is(err, context.Canceled) && !errors.Is(err, context.DeadlineExceeded) &&
		!errors.Is(err, agent.ErrSerialRetryBudgetExhausted)
}

func (r *ReplicaDispatch) StreamingSupported() bool {
	if r == nil || len(r.replicas) == 0 {
		return false
	}
	for _, repl := range r.replicas {
		sp, ok := repl.Planner.(agent.StreamingPlanner)
		if !ok || !sp.StreamingSupported() {
			return false
		}
	}
	return true
}

func (r *ReplicaDispatch) CompleteStream(ctx context.Context, sink agent.StreamSink, messages []agent.Message, tools []agent.ToolDef, opts ...agent.SampleOpt) (comp *agent.Completion, err error) {
	opts = r.resolveHTTPSampleOpts(opts)
	route, err := r.reserveForMessages(messages, opts)
	if err != nil {
		return nil, err
	}
	if len(r.replicas) > 1 {
		var cancel context.CancelFunc
		ctx, cancel = agent.WithSerialRetryBudget(ctx)
		defer cancel()
	}
	defer func() { route.finish(ctx, comp, err, true) }()
	tried := make(map[string]struct{}, len(r.replicas))
	var previous error
	var emitted atomic.Bool
	ctx = agent.WithSerialStreamBoundary(ctx, func() { emitted.Store(true) })
	guarded := func(delta string) error {
		if delta != "" {
			emitted.Store(true)
		}
		if sink == nil {
			return nil
		}
		return sink(delta)
	}
	for {
		repl := route.replica
		sp, ok := repl.Planner.(agent.StreamingPlanner)
		if !ok || !sp.StreamingSupported() {
			return nil, agent.ErrStreamingUnsupported
		}
		callCtx := agent.WithReplicaFailover(ctx, r.hasUntriedReplica(route, tried))
		callCtx = route.withObservedPrefill(callCtx)
		callStart := time.Now()
		comp, err = sp.CompleteStream(callCtx, guarded, messages, tools, opts...)
		if err == agent.ErrSerialRetryBudgetExhausted && previous != nil {
			err = errors.Join(err, previous)
		}
		agent.RecordSerialReplicaError(ctx, err)
		if err == nil {
			r.observeServedOutput(route.replica.Name, comp, time.Since(callStart))
			return comp, nil
		}
		// Static and reserved routes share the irreversible emission boundary.
		if emitted.Load() || !replicaFallbackAllowed(ctx, err) || (route.reservation == nil && !agent.SerialReplicaFallbackAllowed(err)) {
			return comp, err
		}
		tried[route.replica.Name] = struct{}{}
		retargetErr := r.retargetRoute(&route, tried, opts, err)
		if retargetErr != nil {
			if errors.Is(retargetErr, ErrReplicaDispatchEmpty) {
				return nil, err
			}
			if errors.Is(retargetErr, ErrNoWorkerForModel) {
				return nil, retargetErr
			}
			return nil, fmt.Errorf("%w: every admissible worker failed: %w", ErrNoHealthyWorker, err)
		}
		previous = err
	}
}

func (r *ReplicaDispatch) reserveForMessages(messages []agent.Message, opts []agent.SampleOpt) (reservedPlannerReplica, error) {
	var prefix []string
	if r != nil {
		prefix = prefixSegments(messages)
	}
	return r.reserveWithDecode(prefix, nil, decodeFootprintRouteRequest{ExpectedOutputTokens: sampleMaxTokens(opts), Model: sampleModel(opts)})
}

func (r *ReplicaDispatch) effectiveModel(reqModel string) string {
	if m := strings.TrimSpace(reqModel); m != "" {
		return m
	}
	if r == nil {
		return ""
	}
	return r.model
}

func sampleModel(opts []agent.SampleOpt) string {
	if len(opts) == 0 {
		return ""
	}
	var sp agent.SampleParams
	for _, o := range opts {
		if o != nil {
			o(&sp)
		}
	}
	return strings.TrimSpace(sp.Model)
}

func (r *ReplicaDispatch) reserve(prefix []string, skip map[string]struct{}) (reservedPlannerReplica, error) {
	return r.reserveWithDecode(prefix, skip, decodeFootprintRouteRequest{})
}

func (r *ReplicaDispatch) reserveWithDecode(prefix []string, skip map[string]struct{}, req decodeFootprintRouteRequest) (reservedPlannerReplica, error) {
	return r.reserveOnEngineWithDecode(prefix, skip, "", req)
}

func (r *ReplicaDispatch) reserveOnEngineWithDecode(prefix []string, skip map[string]struct{}, engine EngineKind, req decodeFootprintRouteRequest) (reservedPlannerReplica, error) {
	if r == nil || len(r.replicas) == 0 {
		return reservedPlannerReplica{}, ErrReplicaDispatchEmpty
	}
	targetModel := r.effectiveModel(req.Model)
	membership := r.liveMembership()
	if membership == nil {
		candidates := r.replicas
		if len(skip) > 0 {
			candidates = make([]PlannerReplica, 0, len(r.replicas))
			for _, repl := range r.replicas {
				if _, excluded := skip[repl.Name]; !excluded {
					candidates = append(candidates, repl)
				}
			}
		}
		if len(candidates) == 0 {
			return reservedPlannerReplica{}, ErrReplicaDispatchEmpty
		}
		if policy, ok := r.policy.(decodeFootprintPickPolicy); ok {
			if repl, booking, picked := policy.reserveDecodeFootprint(candidates, prefix, nil, nil, req); picked {
				booking.setIdentity(engine, targetModel)
				decision, _ := booking.decisionSnapshot()
				return reservedPlannerReplica{replica: repl, prefix: prefix, model: targetModel, decode: booking, decodeDecision: decision}, nil
			}
		}
		if len(skip) > 0 {
			if rp, ok := r.policy.(runnerUpPickPolicy); ok {
				if primary, runnerUp, hasRunnerUp, picked := rp.pickWithRunnerUp(candidates, prefix, nil); picked {
					for _, candidate := range candidates {
						if candidate.Name == primary.Name {
							return reservedPlannerReplica{replica: candidate, prefix: prefix, model: targetModel, runnerUp: runnerUp, hasRunnerUp: hasRunnerUp}, nil
						}
					}
				}
			}
			if r.policy != nil {
				if chosen, ok := r.policy.Pick(candidates, prefix, nil); ok {
					for _, candidate := range candidates {
						if candidate.Name == chosen.Name {
							return reservedPlannerReplica{replica: candidate, prefix: prefix, model: targetModel}, nil
						}
					}
				}
			}
			eligible := make(map[string]int, len(candidates))
			for _, candidate := range candidates {
				eligible[candidate.Name] = 0
			}
			winner, _ := r.keyedCandidate(eligible, prefix)
			for _, candidate := range candidates {
				if candidate.Name == winner {
					return reservedPlannerReplica{replica: candidate, prefix: prefix, model: targetModel}, nil
				}
			}
			return reservedPlannerReplica{}, ErrReplicaDispatchEmpty
		}
		if rp, ok := r.policy.(runnerUpPickPolicy); ok {
			if primary, runnerUp, hasRunnerUp, picked := rp.pickWithRunnerUp(candidates, prefix, nil); picked {
				return reservedPlannerReplica{replica: primary, prefix: prefix, model: targetModel, runnerUp: runnerUp, hasRunnerUp: hasRunnerUp}, nil
			}
		}
		repl, err := r.pick(prefix)
		return reservedPlannerReplica{replica: repl, prefix: prefix, model: targetModel}, err
	}
	byName := make(map[string]PlannerReplica, len(r.replicas))
	allowed := make(map[string]struct{}, len(r.replicas))
	for _, repl := range r.replicas {
		byName[repl.Name] = repl
		allowed[repl.Name] = struct{}{}
	}
	var booking *decodeFootprintReservation
	var runnerUp runnerUpCapture
	reservation, err := membership.reserveForModel(targetModel, engine, allowed, skip, r.reservationPicker(prefix, byName, req, nil, &booking, "", &runnerUp))
	if err != nil {
		if booking != nil {
			booking.releaseOnce("booking_failure")
		}
		return reservedPlannerReplica{}, err
	}
	workerID := reservation.WorkerID()
	repl, ok := byName[workerID]
	if !ok {
		reservation.Release()
		if booking != nil {
			booking.releaseOnce("booking_failure")
		}
		return reservedPlannerReplica{}, ErrNoHealthyWorker
	}
	if booking != nil {
		booking.setIdentity(reservation.Engine(), targetModel)
	}
	decision, _ := booking.decisionSnapshot()
	return reservedPlannerReplica{
		replica:        repl,
		reservation:    reservation,
		prefix:         prefix,
		model:          targetModel,
		decode:         booking,
		decodeDecision: decision,
		runnerUp:       runnerUp.replica,
		hasRunnerUp:    runnerUp.hasRunnerUp,
	}, nil
}

func (r *ReplicaDispatch) retargetReserved(reservation *fleetReservation, booking *decodeFootprintReservation, prefix []string, targetModel string, skip map[string]struct{}, cause error, preferred string, runnerUpOut *runnerUpCapture) (PlannerReplica, error) {
	byName := make(map[string]PlannerReplica, len(r.replicas))
	allowed := make(map[string]struct{}, len(r.replicas))
	for _, repl := range r.replicas {
		byName[repl.Name] = repl
		allowed[repl.Name] = struct{}{}
	}
	targetModel = r.effectiveModel(targetModel)
	workerID, err := reservation.Retarget(targetModel, allowed, skip, r.reservationPicker(prefix, byName, decodeFootprintRouteRequest{Model: targetModel}, booking, nil, preferred, runnerUpOut), cause)
	if err != nil {
		return PlannerReplica{}, err
	}
	repl, ok := byName[workerID]
	if !ok {
		reservation.Release()
		return PlannerReplica{}, ErrNoHealthyWorker
	}
	if booking != nil {
		booking.setIdentity(reservation.Engine(), targetModel)
	}
	return repl, nil
}

func (r *ReplicaDispatch) reservationPicker(prefix []string, byName map[string]PlannerReplica, req decodeFootprintRouteRequest, existing *decodeFootprintReservation, capture **decodeFootprintReservation, preferred string, runnerUpOut *runnerUpCapture) fleetReservationPick {
	return func(statuses []WorkerStatus) (fleetReservationPickResult, bool) {
		candidates := make([]PlannerReplica, 0, len(statuses))
		inflight := make(map[string]int, len(statuses))
		bookedOutput := make(map[string]int, len(statuses))
		for _, status := range statuses {
			repl, ok := byName[status.Spec.ID]
			if !ok {
				continue
			}
			candidates = append(candidates, repl)
			inflight[repl.Name] = status.Inflight
			bookedOutput[repl.Name] = status.BookedOutputBlocks
		}
		if len(candidates) == 0 {
			return fleetReservationPickResult{}, false
		}
		if preferred != "" {
			if _, valid := inflight[preferred]; valid {
				return fleetReservationPickResult{workerID: preferred}, true
			}
		}
		if policy, ok := r.policy.(decodeFootprintPickPolicy); ok {
			load := func(name string) int { return inflight[name] }
			booked := func(name string) int { return bookedOutput[name] }
			var chosen PlannerReplica
			var booking *decodeFootprintReservation
			var picked bool
			if existing != nil {
				chosen, picked = policy.retargetDecodeFootprint(existing, candidates, prefix, load, booked)
			} else {
				chosen, booking, picked = policy.reserveDecodeFootprint(candidates, prefix, load, booked, req)
			}
			if picked {
				if capture != nil {
					*capture = booking
				}
				if _, valid := inflight[chosen.Name]; valid {
					return fleetReservationPickResult{workerID: chosen.Name, bookedOutputBlocks: bookingBlocks(booking, existing)}, true
				}
				if booking != nil {
					booking.releaseOnce("booking_failure")
				}
			}
		}
		if rp, ok := r.policy.(runnerUpPickPolicy); ok {
			if primary, runnerUp, hasRunnerUp, picked := rp.pickWithRunnerUp(candidates, prefix, func(name string) int { return inflight[name] }); picked {
				if _, valid := inflight[primary.Name]; valid {
					if runnerUpOut != nil {
						runnerUpOut.replica = runnerUp
						runnerUpOut.hasRunnerUp = hasRunnerUp
					}
					return fleetReservationPickResult{workerID: primary.Name}, true
				}
			}
		}
		if r.policy != nil {
			if chosen, ok := r.policy.Pick(candidates, prefix, func(name string) int { return inflight[name] }); ok {
				if _, valid := inflight[chosen.Name]; valid {
					return fleetReservationPickResult{workerID: chosen.Name}, true
				}
			}
		}
		workerID, ok := r.keyedCandidate(inflight, prefix)
		return fleetReservationPickResult{workerID: workerID}, ok
	}
}

func bookingBlocks(created, existing *decodeFootprintReservation) int {
	booking := created
	if booking == nil {
		booking = existing
	}
	return booking.bookedBlocks()
}

func (r *ReplicaDispatch) keyedCandidate(candidates map[string]int, prefix []string) (string, bool) {
	if len(candidates) == 0 {
		return "", false
	}
	key := replicaRendezvousKey(prefix)
	var best string
	var bestScore uint64
	for name := range candidates {
		score := hrwScore(key, name)
		if best == "" || score > bestScore || (score == bestScore && name < best) {
			best, bestScore = name, score
		}
	}
	return best, best != ""
}

func replicaRendezvousKey(prefix []string) string {
	if len(prefix) == 0 {
		return ""
	}
	return strings.Join(prefix, "\x00")
}

func hrwScore(key, memberID string) uint64 {
	const (
		offset64 = 14695981039346656037
		prime64  = 1099511628211
	)
	hash := uint64(offset64)
	for i := 0; i < len(key); i++ {
		hash ^= uint64(key[i])
		hash *= prime64
	}
	hash ^= uint64(':')
	hash *= prime64
	for i := 0; i < len(memberID); i++ {
		hash ^= uint64(memberID[i])
		hash *= prime64
	}
	hash ^= hash >> 30
	hash *= 0xbf58476d1ce4e5b9
	hash ^= hash >> 27
	hash *= 0x94d049bb133111eb
	hash ^= hash >> 31
	return hash
}

func (r *ReplicaDispatch) pick(prefix []string) (PlannerReplica, error) {
	if r == nil || len(r.replicas) == 0 {
		return PlannerReplica{}, ErrReplicaDispatchEmpty
	}
	if r.policy != nil {
		if repl, err, handled := r.pickByPolicy(prefix); handled {
			return repl, err
		}
	}
	return r.pickKeyed(prefix)
}

// pickKeyed selects an admissible replica via rendezvous hashing on prefix.
func (r *ReplicaDispatch) pickKeyed(prefix []string) (PlannerReplica, error) {
	if len(r.replicas) == 0 {
		return PlannerReplica{}, ErrReplicaDispatchEmpty
	}
	if r.liveMembership() == nil {
		key := replicaRendezvousKey(prefix)
		var best PlannerReplica
		var bestScore uint64
		for _, repl := range r.replicas {
			score := hrwScore(key, repl.Name)
			if best.Name == "" || score > bestScore || (score == bestScore && repl.Name < best.Name) {
				best, bestScore = repl, score
			}
		}
		return best, nil
	}
	admit, err := r.admitSet()
	if err != nil {
		return PlannerReplica{}, err
	}
	key := replicaRendezvousKey(prefix)
	var best PlannerReplica
	var bestScore uint64
	found := false
	for _, repl := range r.replicas {
		if _, ok := admit[repl.Name]; !ok {
			continue
		}
		score := hrwScore(key, repl.Name)
		if !found || score > bestScore || (score == bestScore && repl.Name < best.Name) {
			best, bestScore, found = repl, score, true
		}
	}
	if !found {
		return PlannerReplica{}, ErrNoHealthyWorker
	}
	return best, nil
}

func (r *ReplicaDispatch) observeServedOutput(name string, comp *agent.Completion, elapsed time.Duration) {
	if r == nil || comp == nil {
		return
	}
	obs, ok := r.policy.(servedOutputObserver)
	if !ok {
		return
	}
	obs.ObserveServedOutput(name, comp.Usage.CompletionTokens, elapsed)
}

func (r *ReplicaDispatch) pickByPolicy(prefix []string) (repl PlannerReplica, err error, handled bool) {
	candidates, load, cerr := r.candidatesAndLoad()
	if cerr != nil {
		return PlannerReplica{}, cerr, true
	}
	if len(candidates) == 0 {
		if r.liveMembership() != nil {
			return PlannerReplica{}, ErrNoHealthyWorker, true
		}
		return PlannerReplica{}, ErrReplicaDispatchEmpty, true
	}
	if chosen, ok := r.policy.Pick(candidates, prefix, load); ok {
		return chosen, nil, true
	}
	return PlannerReplica{}, nil, false
}

func (r *ReplicaDispatch) admitSet() (map[string]struct{}, error) {
	membership := r.liveMembership()
	if membership == nil {
		return nil, nil
	}
	adm, err := membership.CandidatesForModel(r.model)
	if err != nil {
		return nil, err
	}
	admit := make(map[string]struct{}, len(adm))
	for _, spec := range adm {
		admit[spec.ID] = struct{}{}
	}
	return admit, nil
}

func (r *ReplicaDispatch) candidatesAndLoad() ([]PlannerReplica, func(string) int, error) {
	membership := r.liveMembership()
	if membership == nil {
		return r.replicas, nil, nil
	}
	admit, err := r.admitSet()
	if err != nil {
		return nil, nil, err
	}
	candidates := make([]PlannerReplica, 0, len(r.replicas))
	for _, repl := range r.replicas {
		if _, ok := admit[repl.Name]; ok {
			candidates = append(candidates, repl)
		}
	}
	inflight := make(map[string]int, len(candidates))
	for _, st := range membership.Snapshot() {
		inflight[st.Spec.ID] = st.Inflight
	}
	return candidates, func(name string) int { return inflight[name] }, nil
}

func prefixSegments(messages []agent.Message) []string {
	if len(messages) == 0 {
		return nil
	}
	segs := make([]string, len(messages))
	for i, m := range messages {
		sum := sha256.Sum256([]byte(m.Role + "\x00" + m.Content))
		segs[i] = hex.EncodeToString(sum[:12])
	}
	return segs
}
