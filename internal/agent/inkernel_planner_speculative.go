package agent

import (
	"context"
	"errors"
	"fmt"
	"math"
	"math/rand"
	"time"

	"github.com/anthony-chaudhary/fak/internal/compute"
	"github.com/anthony-chaudhary/fak/internal/enginestep"
	"github.com/anthony-chaudhary/fak/internal/model"
	"github.com/anthony-chaudhary/fak/internal/nativeperf"
	"github.com/anthony-chaudhary/fak/internal/radixkv"
)

// greedySpeculativeRequestEligible keeps the target verifier's exact-greedy
// contract at the request boundary. Sampling and score transforms retain the
// ordinary target path; top-p, top-k and min_p are inert when temperature is
// zero because none of them can drop the most probable token.
func (p *InKernelPlanner) greedySpeculativeRequestEligible(temp float64, logitBias model.LogitBias, freqPenalty, presPenalty float64) bool {
	return p.speculativeEngine != nil && temp <= 0 && len(logitBias) == 0 && freqPenalty == 0 && presPenalty == 0
}

// sampledSpeculativeRequestEligible admits only the request-owned native MTP
// producer. Generic proposal factories and stateful score transforms retain the
// target-only route; request seed/grammar/vision fences are checked by the caller.
// Target truncation remains the host sampler's policy, not the draft sampler's.
func (p *InKernelPlanner) sampledSpeculativeRequestEligible(temp float64, logitBias model.LogitBias, freqPenalty, presPenalty float64) bool {
	return p.VulkanMTPEnabled() && p.vulkanMTPDraftFactory == nil &&
		temp > 0 && float32(temp) > 0 && !math.IsInf(float64(float32(temp)), 0) &&
		len(logitBias) == 0 && freqPenalty == 0 && presPenalty == 0
}

func sampledMTPRequestKey(seed int64) uint64 {
	key := model.SplitMix64(uint64(seed))
	if key == 0 {
		key = 1 // zero is the planner's explicit unkeyed sentinel
	}
	return key
}

// SetSpeculativeEngine configures the speculative decoding engine for this planner.
func (p *InKernelPlanner) SetSpeculativeEngine(eng *model.SpeculativeEngine) {
	p.speculativeEngine = eng
	p.vulkanMTP = false
}

// SpeculativeEngine returns the configured speculative decoding engine, if any.
func (p *InKernelPlanner) SpeculativeEngine() *model.SpeculativeEngine {
	return p.speculativeEngine
}

// EnableSpeculativeDecoding enables speculative decoding using the given proposal generator and draft depth K.
func (p *InKernelPlanner) EnableSpeculativeDecoding(gen model.ProposalGenerator, draftDepth int) {
	if draftDepth <= 0 {
		draftDepth = 4
	}
	p.specDraftDepth = draftDepth
	cfg := model.DefaultSpeculativeEngineConfig()
	cfg.MaxDraft = draftDepth
	cfg.Temperature = p.temp
	p.speculativeEngine = model.NewSpeculativeEngine(nil, gen, cfg)
	p.vulkanMTP = false
}

// EnableVulkanMTP enables request-bound resident Vulkan MTP drafting. The
// draft session itself is constructed only after the request's target session
// exists, so mutable draft state is never shared across requests.
func (p *InKernelPlanner) EnableVulkanMTP(draftDepth int) error {
	if draftDepth <= 0 {
		draftDepth = model.Qwen35MTPMaxDraftDepth
	}
	if draftDepth > model.Qwen35MTPMaxDraftDepth {
		return fmt.Errorf("agent: Vulkan MTP draft depth %d exceeds supported maximum %d", draftDepth, model.Qwen35MTPMaxDraftDepth)
	}
	p.specDraftDepth = draftDepth
	cfg := model.DefaultSpeculativeEngineConfig()
	cfg.MaxDraft = draftDepth
	cfg.Temperature = p.temp
	p.speculativeEngine = model.NewSpeculativeEngine(nil, nil, cfg)
	p.vulkanMTP = true
	return nil
}

// VulkanMTPEnabled reports planner admission only. Request responses use the
// VulkanMTPExecution receipt to distinguish actual execution from downgrade.
func (p *InKernelPlanner) VulkanMTPEnabled() bool {
	return p != nil && p.vulkanMTP && p.speculativeEngine != nil
}

// DisableSpeculativeDecoding disables speculative decoding on this planner.
func (p *InKernelPlanner) DisableSpeculativeDecoding() {
	p.speculativeEngine = nil
	p.specDraftDepth = 0
	p.vulkanMTP = false
}

// SetMetalMTPCoordinator configures an explicit MetalMTPCoordinator on this planner.
// This is the pre-existing explicit operator API: installing a coordinator this way
// records an explicit override, so the canary evidence gate is bypassed (the caller
// has taken responsibility for execution). Use ConfigureQwen38MTPCanary for the
// evidence-bound path.
func (p *InKernelPlanner) SetMetalMTPCoordinator(c *model.MetalMTPCoordinator) {
	p.metalMTPMu.Lock()
	p.metalMTPCoordinator = c
	if c != nil {
		p.mtpExplicitOverride = true
	}
	p.metalMTPMu.Unlock()
}

// MetalMTPCoordinator returns the active MetalMTPCoordinator, if any.
func (p *InKernelPlanner) MetalMTPCoordinator() *model.MetalMTPCoordinator {
	p.metalMTPMu.Lock()
	defer p.metalMTPMu.Unlock()
	return p.metalMTPCoordinator
}

// EnableMetalMTP enables the in-kernel Metal MTP draft-verify-rollback execution loop.
// Installing a coordinator this way is NOT an explicit override: without a canary
// manager bound to witnessed qualification evidence, qwen38MTPCanaryAllowsExecution
// stays fail-closed and the planner runs ordinary target decode. Callers that have
// witnessed evidence must bind it through ConfigureQwen38MTPCanary; callers that are
// deliberately overriding the gate must use SetMetalMTPCoordinator.
func (p *InKernelPlanner) EnableMetalMTP(cfg ...model.MetalMTPConfig) error {
	c, err := model.NewMetalMTPCoordinator(nil, cfg...)
	if err != nil {
		return err
	}
	p.metalMTPMu.Lock()
	p.metalMTPCoordinator = c
	p.mtpExplicitOverride = false
	p.metalMTPMu.Unlock()
	return nil
}

// installMetalMTPCoordinator installs a coordinator without touching override or
// canary state. It backs ConfigureQwen38MTPCanary, whose decision already governs
// execution.
func (p *InKernelPlanner) installMetalMTPCoordinator(cfg ...model.MetalMTPConfig) error {
	c, err := model.NewMetalMTPCoordinator(nil, cfg...)
	if err != nil {
		return err
	}
	p.metalMTPMu.Lock()
	p.metalMTPCoordinator = c
	p.metalMTPMu.Unlock()
	return nil
}

// DisableMetalMTP disables the Metal MTP execution loop on this planner.
func (p *InKernelPlanner) DisableMetalMTP() {
	p.metalMTPMu.Lock()
	coord := p.metalMTPCoordinator
	p.metalMTPCoordinator = nil
	p.mtpExplicitOverride = false
	p.metalMTPMu.Unlock()
	if coord != nil {
		_ = coord.Close()
	}
}

// ConfigureQwen38MTPCanary connects witnessed canary admission to the planner's
// real Metal MTP decode branch. A fresh matching witness or explicit operator
// opt-in enables the coordinator; every other decision leaves ordinary
// fak-native target decode selected. The kill switch is retained and rechecked
// on every generation so an operator can revoke an already-admitted planner.
func (p *InKernelPlanner) ConfigureQwen38MTPCanary(
	manager *model.Qwen38MTPCanaryManager,
	request model.Qwen38CanaryRequest,
	killSwitch *model.Qwen38MTPKillSwitch,
	cfg ...model.MetalMTPConfig,
) (model.Qwen38CanaryDecision, error) {
	if manager == nil {
		manager = model.NewQwen38MTPCanaryManager()
	}
	decision := manager.EvaluateCanary(request)
	if killSwitch != nil {
		if allowed, reason := killSwitch.CheckEligible(); !allowed {
			decision = qwen38MTPTargetOnlyResult(request.Envelope, reason, "MTP runtime kill switch is engaged")
		}
	}

	p.mtpCanaryMu.Lock()
	p.mtpCanaryManager = manager
	p.mtpCanaryRequest = request
	p.mtpKillSwitch = killSwitch
	p.mtpCanaryResult = decision
	p.mtpCanaryMu.Unlock()

	if decision.Engine != model.Qwen38EngineMTP {
		p.DisableMetalMTP()
		return decision, nil
	}
	p.DisableMetalMTP()
	if err := p.installMetalMTPCoordinator(cfg...); err != nil {
		decision = qwen38MTPTargetOnlyResult(request.Envelope, model.Qwen38MTPAttemptFailed, err.Error())
		p.mtpCanaryMu.Lock()
		p.mtpCanaryResult = decision
		p.mtpCanaryMu.Unlock()
		return decision, err
	}
	return decision, nil
}

// Qwen38MTPCanaryResult returns the last production admission result. The
// returned value is a copy and cannot mutate planner state.
func (p *InKernelPlanner) Qwen38MTPCanaryResult() model.Qwen38CanaryDecision {
	p.mtpCanaryMu.RLock()
	defer p.mtpCanaryMu.RUnlock()
	return p.mtpCanaryResult
}

func (p *InKernelPlanner) qwen38MTPCanaryAllowsExecution() bool {
	p.mtpCanaryMu.RLock()
	manager := p.mtpCanaryManager
	request := p.mtpCanaryRequest
	killSwitch := p.mtpKillSwitch
	p.mtpCanaryMu.RUnlock()
	p.metalMTPMu.Lock()
	explicitOverride := p.mtpExplicitOverride
	p.metalMTPMu.Unlock()

	// Fail-closed when no canary manager is bound to witnessed qualification
	// evidence: an unconfigured planner must not execute speculative decode. The
	// one exception is a coordinator installed through the pre-existing explicit
	// API (SetMetalMTPCoordinator), where the caller has deliberately taken the
	// admission decision — that path stays an explicit operator override.
	if manager == nil {
		if explicitOverride {
			return true
		}
		p.mtpCanaryMu.Lock()
		p.mtpCanaryResult = qwen38MTPTargetOnlyResult(request.Envelope, model.Qwen38MTPEvidenceMissing, "no witnessed MTP canary admission is configured for this planner")
		p.mtpCanaryMu.Unlock()
		return false
	}
	decision := manager.EvaluateCanary(request)
	if killSwitch != nil {
		if allowed, reason := killSwitch.CheckEligible(); !allowed {
			decision = qwen38MTPTargetOnlyResult(request.Envelope, reason, "MTP runtime kill switch is engaged")
		}
	}
	p.mtpCanaryMu.Lock()
	p.mtpCanaryResult = decision
	p.mtpCanaryMu.Unlock()
	return decision.Engine == model.Qwen38EngineMTP
}

// MetalMTPAdmitted reports whether Metal MTP speculative decode is admitted for
// actual execution on this planner right now. It is the single truth that both
// the decode dispatch and any reported speculative status must consult: it is
// true only when a coordinator is installed AND the canary admission (or an
// explicit operator override) currently selects the MTP engine. It also refreshes
// the stored Qwen38MTPCanaryResult so reported status agrees with execution.
func (p *InKernelPlanner) MetalMTPAdmitted() bool {
	if p == nil || p.MetalMTPCoordinator() == nil {
		return false
	}
	return p.qwen38MTPCanaryAllowsExecution()
}

func qwen38MTPTargetOnlyResult(envelope model.Qwen38CanaryEnvelope, reason model.Qwen38MTPDowngradeReason, detail string) model.Qwen38CanaryDecision {
	return model.Qwen38CanaryDecision{
		Engine:          model.Qwen38EngineTargetDecode,
		DowngradeReason: reason,
		RejectionReason: detail,
		Envelope:        envelope,
	}
}

func (p *InKernelPlanner) generateReusedSpeculative(
	ctx context.Context,
	ids []int,
	maxNew int,
	temp, topP float64,
	topK int,
	logitBias model.LogitBias,
	freqPenalty, presPenalty float64,
	stops map[int]bool,
	emit func(int) bool,
	measurementOpt ...*nativeInferenceMeasurement,
) (res inKernelGenerateResult, err error) {
	st := &speculativeRunState{
		p:           p,
		ids:         ids,
		maxNew:      maxNew,
		temp:        temp,
		topP:        topP,
		topK:        topK,
		logitBias:   logitBias,
		freqPenalty: freqPenalty,
		presPenalty: presPenalty,
		stops:       stops,
		emit:        emit,
	}
	defer func() {
		if r := recover(); r != nil {
			if e, ok := recoverDevicePanic(r); ok {
				err = e
				st.attempt.outcome = speculativeAttemptIncomplete
				st.attempt.close(st.gen, err, ctx.Err(), st.diagnosticNow)
				res.gen = st.gen
				res.specCost = st.attempt.totals
				res.spec = st.round.tally
				if st.round.active {
					res.spec.Rounds++
					res.spec.DraftTokens += st.round.proposed
					res.spec.AcceptedTokens += st.round.accepted
				}
				return
			}
			panic(r)
		}
	}()
	promptTok := len(ids)
	if p.VulkanMTPEnabled() {
		backendName := ""
		if p.backend != nil {
			backendName = p.backend.Name()
		}
		st.mtpExecution = &VulkanMTPExecution{
			Engine:         residentMTPExecutionEngine(backendName),
			Backend:        backendName,
			RequestedDepth: p.specDraftDepth,
		}
		started := time.Now()
		defer func() {
			st.mtpExecution.Elapsed = time.Since(started)
			if errors.Is(err, context.Canceled) || errors.Is(err, context.DeadlineExceeded) {
				st.mtpExecution.Cancelled = true
				if st.mtpExecution.DowngradeReason == "" {
					st.mtpExecution.DowngradeReason = vulkanMTPDowngradeCancelled
				}
			}
			res.vulkanMTP = st.mtpExecution
		}()
	}
	if len(measurementOpt) > 0 {
		st.measurement = measurementOpt[0]
	}
	if promptTok == 0 {
		return inKernelGenerateResult{}, nil
	}
	if err = ctx.Err(); err != nil {
		return inKernelGenerateResult{}, err
	}
	nonDecode := nativeperf.BeginNonDecodeWork()
	defer nonDecode.End()

	reuse := p.tree != nil && inKernelPlannerPrefixReuseSupported(p.m, p.backend)
	cachedLogits, matched, cacheable, structural, sourceTier, skipExactDeviceL1Readmission, err := st.lookupPrefix(ctx, reuse)
	if err != nil {
		return inKernelGenerateResult{}, err
	}
	if st.s == nil {
		matched = 0
		st.s = p.newSpeculativeSession(ctx)
	}
	defer func() {
		if p.specSessionCloseHook != nil {
			p.specSessionCloseHook(st.s)
		}
		st.s.Close()
	}()
	defer func() {
		primary := recover()
		if primary != nil {
			defer func() {
				_ = recover()
				panic(primary)
			}()
		}
		if st.emissionOwner != nil {
			if abortErr := st.emissionOwner.Abort(); err == nil {
				err = abortErr
			}
		}
	}()
	p.configureNativeSession(st.s)
	applyPromptPanelHeadroom(ctx, st.s)

	requestSeed := p.requestSampleSeed(ctx, temp)
	sampled := p.sampledSpeculativeRequestEligible(temp, logitBias, freqPenalty, presPenalty)
	st.eng = p.speculativeEngine
	st.eng.ResetAcceptanceMonitor()
	st.proposalGenerator = st.eng.PrimaryGenerator()

	if st.mtpExecution != nil {
		closeDraft, draftErr := st.initMTPDraft(ctx, sampled, requestSeed, &matched, &cachedLogits, &sourceTier, &skipExactDeviceL1Readmission)
		if draftErr != nil {
			return inKernelGenerateResult{}, draftErr
		}
		if closeDraft != nil {
			defer closeDraft()
		}
	}

	p.recordTurnTax(promptTok, cacheable, matched)
	enginestep.Default.ObservePrefixMatched(matched)

	logits, prefillS, err := st.prefillAndAdmit(ctx, reuse, skipExactDeviceL1Readmission, matched, structural, cachedLogits, measurementOpt...)
	if err != nil {
		return inKernelGenerateResult{}, err
	}

	st.measurement.startDecodeTrace()
	nonDecode.End()
	hostSpan := nativeperf.StartDecodeSpan()
	defer hostSpan.Abandon()
	st.hostSpan = &hostSpan
	td := time.Now()
	st.runDecodeLoop(ctx, logits, requestSeed)
	err = st.err

	st.round.close(st.gen)
	st.attempt.close(st.gen, err, ctx.Err(), st.diagnosticNow)
	decodeS := time.Since(td).Seconds()
	hostSpan.Finish(ctx, max(st.gen-1, 0))
	nonDecode = nativeperf.BeginNonDecodeWork()
	enginestep.Default.ObservePhase(enginestep.PhaseDecode, time.Since(td))
	p.recordNativePhase(nativePhaseTraceID(ctx), NativePhaseDecode, td, time.Since(td), err == nil)
	p.recordNativePhase(nativePhaseTraceID(ctx), NativePhaseTerminal, time.Now(), 0, err == nil)
	return inKernelGenerateResult{
		gen:        st.gen,
		promptTok:  promptTok,
		cacheable:  cacheable,
		matched:    matched,
		sourceTier: sourceTier,
		prefillS:   prefillS,
		decodeS:    decodeS,
		stopped:    st.stopped,
		vulkanMTP:  st.mtpExecution,
		spec:       st.round.tally,
		specCost:   st.attempt.totals,
	}, err
}

type speculativeRunState struct {
	p                     *InKernelPlanner
	s                     *model.Session
	eng                   *model.SpeculativeEngine
	ids                   []int
	maxNew                int
	temp, topP            float64
	topK                  int
	logitBias             model.LogitBias
	freqPenalty           float64
	presPenalty           float64
	stops                 map[int]bool
	emit                  func(int) bool
	measurement           *nativeInferenceMeasurement
	mtpExecution          *VulkanMTPExecution
	proposalGenerator     model.ProposalGenerator
	sampledDraft          *model.Qwen35MTPDraftSession
	emissionOwner         *model.SpeculativeVerificationRound
	hostSpan              *nativeperf.DecodeSpan
	attempt               speculativeAttemptObservation
	round                 speculativeRoundObservation
	diagnosticNow         func() time.Time
	diagnosticDecodeStart time.Time
	structured            *nativeStructuredConstraint
	samplingWS            samplerWorkspace
	counts                []int32
	rng                   *rand.Rand
	requestKey            uint64
	stepOffset            int
	minP                  float64
	committed             []int
	curLogits             []float32
	gen                   int
	stopped               bool
	err                   error
}

func (st *speculativeRunState) lookupPrefix(ctx context.Context, reuse bool) (
	cachedLogits []float32, matched, cacheable, structural int, sourceTier radixkv.SnapshotTier, skipExactDeviceL1Readmission bool, err error,
) {
	if !reuse {
		return nil, 0, 0, 0, sourceTier, false, nil
	}
	p := st.p
	ids := st.ids
	owner, scoped := prefixCacheIdentityFromContext(ctx)
	scopedLookup := scoped && p.scopedTree != nil
	var matchedKV *model.KVCache
	var matchedSnapshot *model.PrefixSnapshot
	var m int
	var tier radixkv.SnapshotTier
	var sourceScope radixkv.ShareScope
	if scopedLookup {
		if p.backend != nil {
			if visible, visErr := p.scopedTree.MatchLen(owner, ids); visErr == nil {
				structural = visible
			}
			matchedSnapshot, cachedLogits, m, sourceScope, tier, err = p.scopedTree.LookupSnapshotTieredContext(ctx, owner, ids)
		} else {
			matchedKV, cachedLogits, m, _, err = p.scopedTree.Lookup(owner, ids)
		}
	} else {
		p.mu.Lock()
		if p.backend != nil {
			b, snap, legacyMatched, lookupTier, lookupErr := p.tree.LookupSnapshotTieredContext(ctx, ids)
			matchedSnapshot, m, err = snap, legacyMatched, lookupErr
			if b != nil {
				structural = b.Plen()
			}
			tier = lookupTier
			if m >= len(ids) {
				cachedLogits = b.Logits()
			}
			p.tree.Done(b)
		} else {
			b, legacyMatched := p.tree.Lookup(ids)
			m = legacyMatched
			if k := b.KV(); k != nil {
				matchedKV = k.Clone()
				if m >= len(ids) {
					cachedLogits = b.Logits()
				}
			}
			p.tree.Done(b)
		}
		p.mu.Unlock()
	}
	if err != nil {
		return nil, 0, 0, 0, tier, false, err
	}
	cacheable = m
	if matchedSnapshot != nil {
		st.s, err = p.m.NewBackendSessionCheckedDeferredState(p.turnCompute(ctx))
		if err != nil {
			matchedSnapshot.Close()
			return nil, 0, 0, 0, tier, false, err
		}
		if err = matchedSnapshot.Restore(st.s); err != nil {
			matchedSnapshot.Close()
			st.s.Close()
			st.s = nil
			return nil, 0, 0, 0, tier, false, err
		}
		matchedSnapshot.Close()
		matched, sourceTier = m, tier
	} else if matchedKV != nil {
		st.s = p.sessionFromPrefixClone(ctx, matchedKV)
		matched = m
		sourceTier = radixkv.SnapshotTierDeviceL1
	}
	if st.s != nil && matched >= len(ids) && cachedLogits == nil {
		if inKernelRefeedLastTokenForExactHit(st.s, len(ids)) {
			matched = len(ids) - 1
		} else {
			st.s.Close()
			st.s, matched = nil, 0
			sourceTier = radixkv.SnapshotTierMiss
		}
	}
	skipExactDeviceL1Readmission = ((!scopedLookup) || (scopedLookup && (sourceScope == radixkv.ScopeTenant || sourceScope == radixkv.ScopeAgent))) &&
		matchedSnapshot != nil && matched == len(ids) && cachedLogits != nil && sourceTier == radixkv.SnapshotTierDeviceL1
	return cachedLogits, matched, cacheable, structural, sourceTier, skipExactDeviceL1Readmission, nil
}

func (st *speculativeRunState) initMTPDraft(
	ctx context.Context,
	sampled bool,
	requestSeed int64,
	matched *int,
	cachedLogits *[]float32,
	sourceTier *radixkv.SnapshotTier,
	skipExactDeviceL1Readmission *bool,
) (func(), error) {
	p := st.p
	newDraft := func(target *model.Session) (model.ProposalGenerator, func(), error) {
		if !sampled {
			return p.newVulkanMTPProposalGenerator(target, p.specDraftDepth)
		}
		cfg := model.Qwen38SamplerConfig{Temperature: float32(st.temp), TopP: 1, Seed: uint64(requestSeed)}
		d, err := model.NewQwen35MTPDraftSessionWithConfig(target, model.Qwen35MTPDraftConfig{Depth: p.specDraftDepth, SamplerConfig: &cfg})
		if err != nil {
			return nil, nil, err
		}
		st.sampledDraft = d
		return nil, d.Close, nil
	}
	var closeDraft func()
	var err error
	st.proposalGenerator, closeDraft, err = newDraft(st.s)
	if err != nil && closeDraft != nil {
		closeDraft()
		closeDraft = nil
	}
	if err != nil && *matched > 0 && (!sampled || errors.Is(err, model.ErrQwen35MTPSpecDecodeUnsupported)) {
		st.s.Close()
		st.s = p.newSpeculativeSession(ctx)
		p.configureNativeSession(st.s)
		applyPromptPanelHeadroom(ctx, st.s)
		*matched = 0
		*cachedLogits = nil
		*sourceTier = radixkv.SnapshotTierMiss
		*skipExactDeviceL1Readmission = false
		st.proposalGenerator, closeDraft, err = newDraft(st.s)
		if err != nil && closeDraft != nil {
			closeDraft()
			closeDraft = nil
		}
	}
	if err == nil && st.proposalGenerator == nil && st.sampledDraft == nil {
		if closeDraft != nil {
			closeDraft()
			closeDraft = nil
		}
		err = model.ErrSpeculativeNilGenerator
	}
	if err != nil {
		st.mtpExecution.DowngradeReason = vulkanMTPDowngradeConstructorRefused
		if sampled {
			return nil, err
		}
		st.proposalGenerator = nil
		return nil, nil
	}
	st.mtpExecution.EffectiveDepth = p.specDraftDepth
	return closeDraft, nil
}

func (st *speculativeRunState) prefillAndAdmit(
	ctx context.Context,
	reuse, skipExactDeviceL1Readmission bool,
	matched, structural int,
	cachedLogits []float32,
	measurementOpt ...*nativeInferenceMeasurement,
) ([]float32, float64, error) {
	p := st.p
	ids := st.ids
	logits := cachedLogits
	var prefillS float64
	if logits == nil {
		tp := time.Now()
		prefillAt := matched
		if reuse && p.backend != nil {
			if structural < matched {
				structural = matched
			}
			sharedBoundary := inKernelSharedPrefixBoundaryFromContext(ctx)
			required := inKernelAdaptiveSnapshotCheckpoint(prefillAt, structural, len(ids))
			for _, checkpoint := range inKernelPrefillCheckpoints(prefillAt, structural, sharedBoundary, len(ids)) {
				logits = st.s.Prefill(ids[prefillAt:checkpoint])
				if admitErr := p.admitPrefillCheckpoint(ctx, st.s, ids[:checkpoint], logits, checkpoint != required); admitErr != nil {
					return nil, 0, admitErr
				}
				prefillAt = checkpoint
			}
		}
		if prefillAt < len(ids) {
			rawLogits, err := p.prefillDivergentSuffix(ctx, st.s, ids[prefillAt:], measurementOpt...)
			if err != nil {
				p.recordNativePhase(nativePhaseTraceID(ctx), NativePhasePrefill, tp, time.Since(tp), false)
				return nil, 0, err
			}
			logits = append([]float32(nil), rawLogits...)
		}
		prefillS = time.Since(tp).Seconds()
		enginestep.Default.ObservePhase(enginestep.PhasePrefill, time.Since(tp))
		p.recordNativePhase(nativePhaseTraceID(ctx), NativePhasePrefill, tp, time.Since(tp), true)
		p.observeFirstPrefillPlanLedgerDiff(len(ids), st.maxNew)
	} else {
		logits = append([]float32(nil), cachedLogits...)
	}
	if err := ctx.Err(); err != nil {
		return nil, 0, err
	}
	if reuse {
		if p.backend != nil {
			if !skipExactDeviceL1Readmission {
				snapshot, snapshotErr := st.s.PrefixSnapshot()
				if snapshotErr != nil {
					return nil, 0, snapshotErr
				}
				if admitErr := p.admitPrefixSnapshot(ctx, ids, snapshot, logits); admitErr != nil {
					snapshot.Close()
					return nil, 0, admitErr
				}
			}
		} else if owner, scoped := prefixCacheIdentityFromContext(ctx); scoped && p.scopedTree != nil {
			if admitErr := p.scopedTree.AdmitPrivate(owner, ids, st.s.Cache, logits); admitErr != nil {
				return nil, 0, admitErr
			}
		} else {
			p.mu.Lock()
			b, m := p.tree.Lookup(ids)
			leaf := p.tree.InsertCloneWithLogits(b, ids[m:], st.s.Cache, logits)
			p.tree.Done(leaf)
			p.mu.Unlock()
		}
	}
	return logits, prefillS, nil
}

func (st *speculativeRunState) runDecodeLoop(ctx context.Context, logits []float32, requestSeed int64) {
	st.committed = append([]int(nil), st.ids...)
	if st.freqPenalty != 0 || st.presPenalty != 0 {
		st.counts = make([]int32, len(logits))
	}
	st.rng = rand.New(rand.NewSource(requestSeed))
	st.requestKey = sampledMTPRequestKey(requestSeed)
	st.minP = nativeMinPFromContext(ctx)
	st.curLogits = logits
	st.structured = nativeStructuredConstraintFromContext(ctx)
	maxDraft := st.eng.Config().MaxDraft
	if maxDraft <= 0 {
		maxDraft = 4
	}
	st.diagnosticNow = vulkanMTPDiagnosticClock(ctx)
	st.diagnosticDecodeStart = st.diagnosticNow()

	for st.gen < st.maxNew {
		st.round.close(st.gen)
		st.attempt.close(st.gen, st.err, ctx.Err(), st.diagnosticNow)
		if st.err = ctx.Err(); st.err != nil {
			break
		}
		if st.sampledDraft != nil {
			cont, brk := st.stepSampledRound(ctx)
			if brk {
				break
			}
			if cont {
				continue
			}
		}
		if st.proposalGenerator != nil && st.eng.InFallback() {
			st.proposalGenerator = nil
			if st.mtpExecution != nil {
				st.mtpExecution.DowngradeReason = vulkanMTPDowngradeAcceptanceFloor
				st.mtpExecution.AcceptanceFallback = &VulkanMTPFallbackDiagnostic{
					Phase: "decode", AfterRounds: st.mtpExecution.ProposalRounds,
					EmittedTokens: st.gen, DecodeElapsed: st.diagnosticNow().Sub(st.diagnosticDecodeStart),
					Acceptance: st.eng.AcceptanceStats(),
				}
			}
		}
		diagnosticStart, proposal, ok := st.proposeDraft(ctx, maxDraft)
		if !ok {
			break
		}
		if len(proposal.Tokens) == 0 && proposal.Tree == nil {
			if !st.stepSerialFallback(ctx) {
				break
			}
			continue
		}
		if !st.stepVerifiedRound(ctx, proposal, diagnosticStart) {
			break
		}
	}
}

func (st *speculativeRunState) stepSampledRound(ctx context.Context) (cont bool, brk bool) {
	diagnosticStart := st.diagnosticNow()
	roundStart := time.Now()
	st.attempt.begin(diagnosticStart, st.gen)
	before := append([]float32(nil), st.curLogits...)
	sampledRound, beginErr := st.sampledDraft.BeginSampledRoundWithTargetProbabilitiesLimit(ctx, st.committed, before, st.requestKey, st.stepOffset, st.maxNew-st.gen, func(row []float32) (model.SpecProbabilityRow, error) {
		return sampleLogitsWithPenaltyDistributionWS(row, st.temp, st.topP, st.topK, st.minP, nil, 0, 0, nil, &st.samplingWS)
	})
	if beginErr != nil {
		if !errors.Is(beginErr, model.ErrQwen35MTPSampledNoProposal) {
			st.attempt.verificationFailed(beginErr)
			st.err = beginErr
			return false, true
		}
		st.attempt.emptyProposal()
		st.mtpExecution.DowngradeReason = vulkanMTPDowngradeEmptyProposal
		st.sampledDraft = nil
		return false, false
	}
	plan, targetRows := sampledRound.Plan(), sampledRound.TargetLogits()
	proposed, accepted := len(targetRows), len(plan.AcceptedTokens)
	for range accepted + 1 {
		observeHostSampledToken(st.p.backend)
	}
	st.attempt.draftFinished(sampledRound.DraftElapsed(), nil)
	st.mtpExecution.Used = true
	st.mtpExecution.ProposalRounds++
	st.mtpExecution.ProposedTokens += proposed
	st.round.open(roundStart, proposed, accepted, st.gen)
	emitted, roundStopped := 0, false
	for i, tok := range plan.AcceptedTokens {
		if st.err = ctx.Err(); st.err != nil {
			roundStopped = true
			break
		}
		if tok < 0 || st.stops[tok] {
			st.stopped, roundStopped = true, true
			break
		}
		choice := before
		if i > 0 {
			choice = targetRows[i-1]
		}
		if st.err = st.measurement.record(choice, tok); st.err != nil {
			roundStopped = true
			break
		}
		emitStopped := st.emit != nil && st.emit(tok)
		st.gen++
		st.committed = append(st.committed, tok)
		emitted++
		st.round.acceptedEmitted++
		if st.err = st.measurement.recordDecodeTrace(st.gen, tok); st.err != nil {
			roundStopped = true
			break
		}
		if emitStopped || st.gen == st.maxNew {
			st.stopped, roundStopped = emitStopped, true
			break
		}
	}
	if emitted == 0 && !roundStopped {
		if st.err = ctx.Err(); st.err != nil {
			roundStopped = true
		} else if accepted == 0 {
			if plan.CorrectionToken < 0 || st.stops[plan.CorrectionToken] {
				st.stopped, roundStopped = true, true
			} else if st.measurement != nil && !st.measurement.inferenceDisabled {
				_, st.err = chosenTokenLogprob(before, plan.CorrectionToken)
				roundStopped = st.err != nil
			}
		}
	}
	if emitted == 0 && roundStopped {
		st.err = errors.Join(st.err, sampledRound.Abort())
		return false, true
	}
	var commitErr error
	st.curLogits, commitErr = sampledRound.Commit(emitted)
	if commitErr != nil {
		st.attempt.verificationFailed(commitErr)
		st.err = errors.Join(st.err, commitErr)
		return false, true
	}
	st.stepOffset = plan.NextStep
	st.attempt.outcome = speculativeAttemptCompleted
	receipt := sampledRound.VerificationReceipt()
	st.mtpExecution.AcceptedTokens += accepted
	st.mtpExecution.RejectedTokens += proposed - accepted
	st.mtpExecution.RollbackTokens += proposed - emitted
	st.mtpExecution.TargetOperations += receipt.TargetVerificationOperations
	st.mtpExecution.TargetDecodeSteps += receipt.TargetDecodeSteps
	st.mtpExecution.FullTargetReplaySteps += receipt.FullTargetReplaySteps
	st.mtpExecution.RecurrentRepairTokens += receipt.RecurrentRepairTokens
	if st.mtpExecution.ClosedRoundTotals == nil {
		st.mtpExecution.ClosedRoundTotals = &VulkanMTPClosedRoundTotals{Scope: "closed-successfully-verified-rounds-only"}
	}
	st.round.totals = st.mtpExecution.ClosedRoundTotals
	st.round.diagnosticStart, st.round.diagnosticNow = diagnosticStart, st.diagnosticNow
	st.round.draftElapsed = sampledRound.DraftElapsed()
	if len(st.mtpExecution.RoundDiagnostics) < vulkanMTPDiagnosticRoundLimit {
		st.round.diagnostic = newVulkanMTPRoundDiagnostic(st.mtpExecution.ProposalRounds, st.round.genAtOpen, proposed, accepted, sampledRound.DraftElapsed(), &receipt)
		st.round.diagnostic.AcceptedEmittedTokens = emitted
		st.mtpExecution.RoundDiagnostics = append(st.mtpExecution.RoundDiagnostics, st.round.diagnostic)
	} else {
		st.mtpExecution.RoundDiagnosticsDropped++
	}
	if roundStopped || st.gen == st.maxNew {
		st.eng.RecordVerificationOutcome(proposed, accepted, proposed-emitted, false)
		return false, true
	}
	if st.err = ctx.Err(); st.err != nil {
		st.eng.RecordVerificationOutcome(proposed, accepted, proposed-emitted, false)
		return false, true
	}
	bonus := plan.CorrectionToken
	if bonus < 0 || st.stops[bonus] {
		st.stopped = true
		st.eng.RecordVerificationOutcome(proposed, accepted, proposed-emitted, false)
		return false, true
	}
	if st.err = st.measurement.record(st.curLogits, bonus); st.err != nil {
		st.eng.RecordVerificationOutcome(proposed, accepted, proposed-emitted, false)
		return false, true
	}
	emitStopped := st.emit != nil && st.emit(bonus)
	st.gen++
	st.committed = append(st.committed, bonus)
	st.round.bonusEmitted = true
	if st.round.diagnostic != nil {
		st.round.diagnostic.BonusEmitted = true
	}
	st.err = st.measurement.recordDecodeTrace(st.gen, bonus)
	st.eng.RecordVerificationOutcome(proposed, accepted, proposed-emitted, true)
	st.curLogits = st.s.Step(bonus)
	if st.err != nil || emitStopped || st.gen == st.maxNew {
		st.stopped = emitStopped
		return false, true
	}
	return true, false
}

func (st *speculativeRunState) proposeDraft(ctx context.Context, maxDraft int) (time.Time, model.DraftProposal, bool) {
	var diagnosticStart time.Time
	var proposal model.DraftProposal
	roundDraft := maxDraft
	if remaining := st.maxNew - st.gen; roundDraft > remaining {
		roundDraft = remaining
	}
	if st.structured != nil && st.p.structuredSpeculationSupported() && roundDraft > 0 {
		forcedStart := st.diagnosticNow()
		if forced := proposeStructuredForcedTokens(st.structured, len(st.curLogits), roundDraft); len(forced.Tokens) > 0 {
			diagnosticStart = forcedStart
			st.attempt.begin(diagnosticStart, st.gen)
			st.attempt.draftFinished(st.diagnosticNow().Sub(diagnosticStart), nil)
			proposal = forced
		}
	}
	if len(proposal.Tokens) == 0 && st.proposalGenerator != nil {
		var propErr error
		diagnosticStart = st.diagnosticNow()
		st.attempt.begin(diagnosticStart, st.gen)
		proposal, propErr = st.proposalGenerator.Propose(ctx, st.committed, roundDraft)
		st.attempt.draftFinished(st.diagnosticNow().Sub(diagnosticStart), propErr)
		if propErr != nil {
			if ctxErr := ctx.Err(); ctxErr != nil {
				st.err = ctxErr
				return diagnosticStart, proposal, false
			}
			proposal = model.DraftProposal{}
			if st.mtpExecution != nil {
				st.mtpExecution.DowngradeReason = vulkanMTPDowngradeProposalError
				st.proposalGenerator = nil
			}
		} else if proposal.Tree == nil && len(proposal.Tokens) > roundDraft {
			proposal.Tokens = append([]int(nil), proposal.Tokens[:roundDraft]...)
		}
	}
	if st.err = ctx.Err(); st.err != nil {
		return diagnosticStart, proposal, false
	}
	if st.structured != nil && proposal.Tree != nil {
		proposal, st.proposalGenerator = model.DraftProposal{}, nil
	}
	return diagnosticStart, proposal, true
}

func (st *speculativeRunState) stepSerialFallback(ctx context.Context) bool {
	st.attempt.emptyProposal()
	if st.mtpExecution != nil && st.proposalGenerator != nil {
		st.mtpExecution.DowngradeReason = vulkanMTPDowngradeEmptyProposal
		st.proposalGenerator = nil
	}
	effective := st.curLogits
	if st.structured != nil {
		effective, st.err = st.structured.maskLogits(st.curLogits, st.stops)
		if st.err != nil {
			return false
		}
	}
	next := sampleLogitsWithPenaltyCoreWS(effective, st.temp, st.topP, st.topK, st.minP, st.logitBias, st.freqPenalty, st.presPenalty, st.counts, st.rng, 0, false, &st.samplingWS)
	observeHostSampledToken(st.p.backend)
	if st.samplingWS.nonFinite {
		st.err = ErrNonFiniteLogits
		return false
	}
	if next < 0 || st.stops[next] {
		st.stopped = true
		return false
	}
	if st.err = st.measurement.record(st.curLogits, next); st.err != nil {
		return false
	}
	if st.counts != nil && next < len(st.counts) {
		st.counts[next]++
	}
	if st.structured != nil {
		stepStart := time.Now()
		st.curLogits = st.s.Step(next)
		enginestep.Default.ObserveDecodeStep(enginestep.PathSerial, 1, time.Since(stepStart))
		if st.err = st.structured.acceptEmitted(next, st.p.m.Cfg.VocabSize, st.stops); st.err != nil {
			st.s.RollbackResidentSuffix(1)
			return false
		}
	}
	emitStopped := st.emit != nil && st.emit(next)
	st.gen++
	st.committed = append(st.committed, next)
	if st.err = st.measurement.recordDecodeTrace(st.gen, next); st.err != nil {
		return false
	}
	if emitStopped || st.gen == st.maxNew {
		st.stopped = emitStopped
		return false
	}
	if st.emit != nil {
		if st.err = ctx.Err(); st.err != nil {
			return false
		}
	}
	if st.structured == nil {
		stepStart := time.Now()
		st.curLogits = st.s.Step(next)
		enginestep.Default.ObserveDecodeStep(enginestep.PathSerial, 1, time.Since(stepStart))
	}
	return true
}

func (st *speculativeRunState) stepVerifiedRound(ctx context.Context, proposal model.DraftProposal, diagnosticStart time.Time) bool {
	if st.mtpExecution != nil {
		st.mtpExecution.Used = true
		st.mtpExecution.ProposalRounds++
		st.mtpExecution.ProposedTokens += len(proposal.Tokens)
	}
	draftElapsed := st.diagnosticNow().Sub(diagnosticStart)
	roundStart := time.Now()
	var vRes model.VerificationResult
	var deviceReceipt *model.TargetVerificationReceipt
	var emissionRound *model.SpeculativeVerificationRound
	var vErr error
	if st.structured != nil {
		vRes, vErr = verifyStructuredSpeculativeRound(ctx, st.s, proposal, st.curLogits, st.structured, st.stops)
	} else {
		vRes, deviceReceipt, emissionRound, vErr = verifyGreedySpeculativeRoundForEmission(ctx, st.s, st.committed, proposal, st.curLogits, st.eng.Sanitizer(), st.counts)
	}
	if vErr != nil {
		st.attempt.verificationFailed(vErr)
		st.err = vErr
		return false
	}
	if discarded := vRes.ScalarVerifyDiscard; discarded != nil {
		st.hostSpan.RecordScalarVerifyDiscard(discarded.Rows, time.Duration(discarded.StepWallNS))
	}
	if emissionRound != nil {
		st.emissionOwner = emissionRound
	}
	st.attempt.outcome = speculativeAttemptCompleted
	st.round.open(roundStart, speculativeProposalSize(proposal), vRes.NumAccepted, st.gen)
	if st.mtpExecution != nil {
		st.recordMTPVerification(proposal, vRes, diagnosticStart, draftElapsed, deviceReceipt)
	}
	var acceptedChoiceLogits [][]float32
	var bonusChoiceLogits []float32
	if st.measurement != nil {
		var choiceErr error
		acceptedChoiceLogits, bonusChoiceLogits, choiceErr = speculativeVerificationChoiceLogits(proposal, vRes, st.curLogits)
		if choiceErr != nil {
			st.err = choiceErr
			st.eng.RecordVerificationOutcome(len(proposal.Tokens), vRes.NumAccepted, vRes.RollbackKVCount, false)
			return false
		}
	}

	roundStopped, emittedThisRound := st.emitVerifiedAccepted(ctx, vRes, acceptedChoiceLogits)
	if emissionRound != nil {
		if finishErr := emissionRound.Finish(emittedThisRound); finishErr != nil {
			if st.err == nil {
				st.err = finishErr
			}
			return false
		}
		st.emissionOwner = nil
	} else if unemitted := len(vRes.AcceptedTokens) - emittedThisRound; unemitted > 0 {
		st.s.RollbackResidentSuffix(unemitted)
	}
	if roundStopped || st.gen == st.maxNew {
		st.eng.RecordVerificationOutcome(len(proposal.Tokens), vRes.NumAccepted, vRes.RollbackKVCount, false)
		return false
	}
	return st.emitVerifiedBonus(ctx, proposal, vRes, emissionRound, bonusChoiceLogits)
}

func (st *speculativeRunState) recordMTPVerification(proposal model.DraftProposal, vRes model.VerificationResult, diagnosticStart time.Time, draftElapsed time.Duration, deviceReceipt *model.TargetVerificationReceipt) {
	if st.mtpExecution.ClosedRoundTotals == nil {
		st.mtpExecution.ClosedRoundTotals = &VulkanMTPClosedRoundTotals{Scope: "closed-successfully-verified-rounds-only"}
	}
	st.round.totals = st.mtpExecution.ClosedRoundTotals
	st.round.diagnosticStart, st.round.diagnosticNow = diagnosticStart, st.diagnosticNow
	st.round.draftElapsed = draftElapsed
	if len(st.mtpExecution.RoundDiagnostics) < vulkanMTPDiagnosticRoundLimit {
		st.round.diagnostic = newVulkanMTPRoundDiagnostic(st.mtpExecution.ProposalRounds, st.gen, speculativeProposalSize(proposal), vRes.NumAccepted, draftElapsed, deviceReceipt)
		st.round.diagnosticStart, st.round.diagnosticNow = diagnosticStart, st.diagnosticNow
		st.mtpExecution.RoundDiagnostics = append(st.mtpExecution.RoundDiagnostics, st.round.diagnostic)
	} else {
		st.mtpExecution.RoundDiagnosticsDropped++
	}
	st.mtpExecution.AcceptedTokens += vRes.NumAccepted
	st.mtpExecution.RejectedTokens += len(proposal.Tokens) - vRes.NumAccepted
	st.mtpExecution.RollbackTokens += vRes.RollbackKVCount
	if deviceReceipt == nil {
		st.mtpExecution.DowngradeReason = vulkanMTPDowngradeTargetVerifier
		st.proposalGenerator = nil
		return
	}
	st.mtpExecution.TargetOperations += deviceReceipt.TargetVerificationOperations
	st.mtpExecution.TargetDecodeSteps += deviceReceipt.TargetDecodeSteps
	st.mtpExecution.FullTargetReplaySteps += deviceReceipt.FullTargetReplaySteps
	st.mtpExecution.RecurrentRepairTokens += deviceReceipt.RecurrentRepairTokens
}

func (st *speculativeRunState) emitVerifiedAccepted(ctx context.Context, vRes model.VerificationResult, acceptedChoiceLogits [][]float32) (bool, int) {
	roundStopped := false
	emittedThisRound := 0
	for i, tok := range vRes.AcceptedTokens {
		if st.err = ctx.Err(); st.err != nil {
			roundStopped = true
			break
		}
		if tok < 0 || st.stops[tok] {
			roundStopped = true
			st.stopped = true
			break
		}
		if st.measurement != nil {
			if st.err = st.measurement.record(acceptedChoiceLogits[i], tok); st.err != nil {
				roundStopped = true
				break
			}
		}
		if st.counts != nil && tok < len(st.counts) {
			st.counts[tok]++
		}
		if st.structured != nil {
			if st.err = st.structured.acceptEmitted(tok, st.p.m.Cfg.VocabSize, st.stops); st.err != nil {
				roundStopped = true
				break
			}
		}
		emitStopped := st.emit != nil && st.emit(tok)
		st.gen++
		st.committed = append(st.committed, tok)
		emittedThisRound++
		st.round.acceptedEmitted++
		if st.round.diagnostic != nil {
			st.round.diagnostic.AcceptedEmittedTokens++
		}
		if st.err = st.measurement.recordDecodeTrace(st.gen, tok); st.err != nil {
			roundStopped = true
			break
		}
		if emitStopped || st.gen == st.maxNew {
			roundStopped = true
			st.stopped = emitStopped
			break
		}
		if st.emit != nil {
			if st.err = ctx.Err(); st.err != nil {
				roundStopped = true
				break
			}
		}
	}
	return roundStopped, emittedThisRound
}

func (st *speculativeRunState) emitVerifiedBonus(ctx context.Context, proposal model.DraftProposal, vRes model.VerificationResult, emissionRound *model.SpeculativeVerificationRound, bonusChoiceLogits []float32) bool {
	if st.err = ctx.Err(); st.err != nil {
		st.eng.RecordVerificationOutcome(len(proposal.Tokens), vRes.NumAccepted, vRes.RollbackKVCount, false)
		return false
	}
	bonus := vRes.CorrectionToken
	if bonus < 0 || st.stops[bonus] {
		st.stopped = true
		st.eng.RecordVerificationOutcome(len(proposal.Tokens), vRes.NumAccepted, vRes.RollbackKVCount, false)
		return false
	}
	if st.measurement != nil {
		if st.err = st.measurement.record(bonusChoiceLogits, bonus); st.err != nil {
			st.eng.RecordVerificationOutcome(len(proposal.Tokens), vRes.NumAccepted, vRes.RollbackKVCount, false)
			return false
		}
	}
	if st.counts != nil && bonus < len(st.counts) {
		st.counts[bonus]++
	}
	if st.structured != nil {
		st.curLogits = st.s.Step(bonus)
		if st.err = st.structured.acceptEmitted(bonus, st.p.m.Cfg.VocabSize, st.stops); st.err != nil {
			st.s.RollbackResidentSuffix(1)
			return false
		}
	}
	emitStopped := st.emit != nil && st.emit(bonus)
	st.gen++
	st.committed = append(st.committed, bonus)
	st.round.bonusEmitted = true
	if st.round.diagnostic != nil {
		st.round.diagnostic.BonusEmitted = true
	}
	if emissionRound != nil {
		st.curLogits = st.s.Step(bonus)
	}
	if st.err = st.measurement.recordDecodeTrace(st.gen, bonus); st.err != nil {
		st.eng.RecordVerificationOutcome(len(proposal.Tokens), vRes.NumAccepted, vRes.RollbackKVCount, true)
		return false
	}
	st.eng.RecordVerificationOutcome(len(proposal.Tokens), vRes.NumAccepted, vRes.RollbackKVCount, true)
	if emitStopped || st.gen == st.maxNew {
		st.stopped = emitStopped
		return false
	}
	if st.emit != nil {
		if st.err = ctx.Err(); st.err != nil {
			return false
		}
	}
	if emissionRound == nil && st.structured == nil {
		st.curLogits = st.s.Step(bonus)
	}
	return true
}

type speculativeRoundObservation struct {
	start              time.Time
	proposed, accepted int
	genAtOpen          int
	active             bool
	diagnosticStart    time.Time
	diagnosticNow      func() time.Time
	diagnostic         *VulkanMTPRoundDiagnostic
	totals             *VulkanMTPClosedRoundTotals
	draftElapsed       time.Duration
	acceptedEmitted    int
	bonusEmitted       bool
	// tally accumulates every closed round of the request; open never resets it.
	tally SpeculativeDecodeTally
}

func (r *speculativeRoundObservation) open(start time.Time, proposed, accepted, gen int) {
	r.start, r.proposed, r.accepted, r.genAtOpen, r.active = start, proposed, accepted, gen, true
	r.diagnostic = nil
	r.totals = nil
	r.acceptedEmitted, r.bonusEmitted = 0, false
}

func (r *speculativeRoundObservation) close(gen int) {
	if !r.active {
		return
	}
	r.active = false
	r.tally.Rounds++
	r.tally.DraftTokens += r.proposed
	r.tally.AcceptedTokens += r.accepted
	var inclusiveElapsed time.Duration
	if r.totals != nil {
		inclusiveElapsed = r.diagnosticNow().Sub(r.diagnosticStart)
		r.totals.Rounds++
		r.totals.ProposedTokens += r.proposed
		r.totals.AcceptedTokens += r.accepted
		r.totals.AcceptedEmittedTokens += r.acceptedEmitted
		if r.bonusEmitted {
			r.totals.BonusEmittedTokens++
		}
		r.totals.EmittedTokens += gen - r.genAtOpen
		r.totals.DraftElapsed += r.draftElapsed
		r.totals.InclusiveElapsed += inclusiveElapsed
	}
	if r.diagnostic != nil {
		r.diagnostic.InclusiveElapsed = inclusiveElapsed
		r.diagnostic.EmittedTokens = gen - r.genAtOpen
		r.diagnostic.RoundClosed = true
	}
	// The caller supplies the actual measured start for its transaction scope.
	enginestep.Default.ObserveSpeculativeRound(r.proposed, r.accepted, gen-r.genAtOpen, time.Since(r.start))
}

func speculativeProposalSize(p model.DraftProposal) int {
	if len(p.Tokens) > 0 || p.Tree == nil {
		return len(p.Tokens)
	}
	return len(p.Tree.Nodes)
}

func (p *InKernelPlanner) newSpeculativeSession(ctx context.Context) *model.Session {
	if be := p.turnCompute(ctx); be != nil {
		return p.m.NewBackendSession(be)
	}
	return p.m.NewSession()
}

func (p *InKernelPlanner) newVulkanMTPProposalGenerator(target *model.Session, depth int) (model.ProposalGenerator, func(), error) {
	if p.vulkanMTPDraftFactory != nil {
		return p.vulkanMTPDraftFactory(target, depth)
	}
	draft, err := model.NewQwen35MTPDraftSession(target, depth)
	if err != nil {
		return nil, nil, err
	}
	return model.NewMTPProposalGenerator(draft), draft.Close, nil
}

// verifyGreedySpeculativeRound selects the strict resident-device transaction
// for a bounded linear draft. A typed capability downgrade retains the existing
// verifier, whose linear fallback is ordinary target decode. Other device errors
// propagate instead of being hidden behind a second execution.
func verifyGreedySpeculativeRound(
	ctx context.Context,
	target *model.Session,
	committed []int,
	proposal model.DraftProposal,
	lastLogits []float32,
	sanitizer *model.RepetitionPenaltySanitizer,
	counts []int32,
) (model.VerificationResult, error) {
	result, _, err := verifyGreedySpeculativeRoundObserved(ctx, target, committed, proposal, lastLogits, sanitizer, counts)
	return result, err
}

// verifyGreedySpeculativeRoundForEmission retains V4.1 transaction ownership
// until the serving consumer knows how many accepted tokens it actually emitted.
// Other architectures retain their existing device/fallback verification path.
func verifyGreedySpeculativeRoundForEmission(
	ctx context.Context,
	target *model.Session,
	committed []int,
	proposal model.DraftProposal,
	lastLogits []float32,
	sanitizer *model.RepetitionPenaltySanitizer,
	counts []int32,
) (model.VerificationResult, *model.TargetVerificationReceipt, *model.SpeculativeVerificationRound, error) {
	if target != nil && target.M != nil && target.M.Cfg.IsDeepSeekV41() && proposal.Tree == nil {
		owned, err := model.ParallelVerifyKernelOwned(ctx, target, committed, proposal, lastLogits, sanitizer, counts)
		if err != nil {
			return model.VerificationResult{}, nil, nil, err
		}
		return owned.Result, owned.Receipt, owned, nil
	}
	result, receipt, err := verifyGreedySpeculativeRoundObserved(ctx, target, committed, proposal, lastLogits, sanitizer, counts)
	return result, receipt, nil, err
}

func verifyGreedySpeculativeRoundObserved(
	ctx context.Context,
	target *model.Session,
	committed []int,
	proposal model.DraftProposal,
	lastLogits []float32,
	sanitizer *model.RepetitionPenaltySanitizer,
	counts []int32,
) (model.VerificationResult, *model.TargetVerificationReceipt, error) {
	if qwen35DeviceVerifierAvailable(target) && proposal.Tree == nil && len(proposal.Tokens) > 0 {
		device, err := target.VerifyGreedyDeviceDraft(ctx, proposal.Tokens, lastLogits)
		if err == nil {
			rollback := len(proposal.Tokens) - len(device.Accepted)
			if device.Receipt.TargetVerificationOperations == 0 && device.Receipt.TargetDecodeSteps == 0 {
				// A known-boundary first-token rejection performs no target
				// mutation, so there is no speculative state to roll back.
				rollback = 0
			}
			return model.VerificationResult{
				AcceptedTokens:  device.Accepted,
				CorrectionToken: device.Correction,
				NumAccepted:     len(device.Accepted),
				RollbackKVCount: rollback,
				TargetLogits:    device.TargetLogits,
			}, &device.Receipt, nil
		}
		if !errors.Is(err, model.ErrTargetVerificationDowngrade) {
			return model.VerificationResult{}, nil, err
		}
	}
	result, err := model.ParallelVerifyKernel(ctx, target, committed, proposal, lastLogits, sanitizer, counts)
	return result, nil, err
}

// speculativeVerificationChoiceLogits maps each emitted target decision back to
// the logits that selected it. Linear proposals use the round boundary followed
// by the preceding target row. Tree proposals follow the accepted parent chain.
func speculativeVerificationChoiceLogits(
	proposal model.DraftProposal,
	result model.VerificationResult,
	boundary []float32,
) (accepted [][]float32, bonus []float32, err error) {
	accepted = make([][]float32, len(result.AcceptedTokens))
	if proposal.Tree == nil {
		bonus = boundary
		for i := range result.AcceptedTokens {
			if i == 0 {
				accepted[i] = boundary
			} else {
				if i-1 >= len(result.TargetLogits) {
					return nil, nil, fmt.Errorf("speculative verification returned %d target rows for %d accepted tokens", len(result.TargetLogits), len(result.AcceptedTokens))
				}
				accepted[i] = result.TargetLogits[i-1]
			}
		}
		if len(result.AcceptedTokens) > 0 {
			row := len(result.AcceptedTokens) - 1
			if row >= len(result.TargetLogits) {
				return nil, nil, fmt.Errorf("speculative verification returned %d target rows for correction after %d accepted tokens", len(result.TargetLogits), len(result.AcceptedTokens))
			}
			bonus = result.TargetLogits[row]
		}
		return accepted, bonus, nil
	}

	parent := -1
	next := boundary
	for i, token := range result.AcceptedTokens {
		accepted[i] = next
		nodeIndex := -1
		for candidate, node := range proposal.Tree.Nodes {
			if node.Parent == parent && node.Token == token {
				nodeIndex = candidate
				break
			}
		}
		if nodeIndex < 0 || nodeIndex >= len(result.TargetLogits) {
			return nil, nil, fmt.Errorf("speculative tree result does not map accepted token %d at depth %d to a target row", token, i)
		}
		parent = nodeIndex
		next = result.TargetLogits[nodeIndex]
	}
	return accepted, next, nil
}

func qwen35DeviceVerifierAvailable(target *model.Session) bool {
	if target == nil || target.M == nil || target.Backend == nil || !target.M.Cfg.IsQwen35Hybrid() {
		return false
	}
	backend, ok := target.Backend.(compute.Qwen35SequenceAllLogitsBackend)
	return ok && backend.Qwen35SequenceAllLogitsPath() == compute.Qwen35SequenceAllLogitsPath
}
