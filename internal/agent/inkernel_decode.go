package agent

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"log"
	"math"
	"math/rand"
	"os"
	"runtime"
	"strconv"
	"strings"
	"time"

	"github.com/anthony-chaudhary/fak/internal/enginestep"
	"github.com/anthony-chaudhary/fak/internal/model"
	"github.com/anthony-chaudhary/fak/internal/nativeperf"
	"github.com/anthony-chaudhary/fak/internal/radixkv"
)

const inKernelCPUPrefixFlightMinShared = 64

// batchDiagAgentEnabled gates the agent-level batch-step diagnostic line
// (fak_batch_agent_diag) used by the q2kxl concurrency-collapse investigation.
// Off by default; FAK_BATCH_DIAG=1 turns it on. Pure observation: no behavior change.
var batchDiagAgentEnabled = os.Getenv("FAK_BATCH_DIAG") == "1"

const inKernelLegacyPrefixFlightNamespace = "legacy/unscoped"

// inKernelPrefixFlightNamespace follows the same tenant ownership boundary as
// ScopedTree.AdmitPrivate. Agent identity is intentionally omitted so sibling
// agents within one authenticated tenant can share prefill work; unscoped
// legacy calls live in a disjoint namespace.
func inKernelPrefixFlightNamespace(ctx context.Context) string {
	if owner, scoped := prefixCacheIdentityFromContext(ctx); scoped {
		return "private/tenant/" + owner.Tenant
	}
	return inKernelLegacyPrefixFlightNamespace
}

func (p *InKernelPlanner) cpuPrefixFlightEligible(reuse bool, matched int) bool {
	// The bounded CPU cohort qualified coalescing only with one runnable Go P.
	// Multi-P prefill keeps its existing concurrent path until clone and wait
	// overhead are shown to pay back there as well.
	return p != nil && reuse && matched == 0 && p.backend == nil && !p.metal &&
		p.speculativeEngine == nil && p.MetalMTPCoordinator() == nil && runtime.GOMAXPROCS(0) == 1
}

func (p *InKernelPlanner) configureNativeSession(s *model.Session) {
	if p.requireDeviceExecution {
		s.SetExecutionPolicy(model.ExecutionPolicyDeviceOnly)
	} else if p.deviceOnlyBypass != "" {
		p.applyDeviceOnlyBypass(s)
	}
	s.Quant = p.quant
	// Realize the planner's KV storage tier before any prefill/decode append. The
	// default (model.KVPrecisionFP32) is a no-op, so every existing planner is
	// byte-for-byte unchanged. ConvertToPrecision handles a session that already
	// holds rows (a preserved/reused session) by re-encoding in place.
	if p.backend != nil && deviceKV16(p.kvPrecision) {
		// Construction already resolved this tier against the backend and geometry
		// (resolveInKernelKVPrecision), so a refusal here is a broken invariant.
		if err := s.SetDeviceKVPrecision(p.kvPrecision); err != nil {
			panic(fmt.Sprintf("model: --kv-precision=%s: %v", p.kvPrecision, err))
		}
		s.KVPrecision = p.kvPrecision
	} else if p.kvPrecision != "" && p.kvPrecision != model.KVPrecisionFP32 {
		// Fail closed on a path this realization does not cover (ValidateKVPrecision,
		// checked at construction). Request entries refuse first; a direct caller gets
		// the typed error as a panic payload that recoverDevicePanic converts.
		if p.kvPrecisionErr != nil {
			panic(p.kvPrecisionErr)
		}
		if s.Cache != nil {
			s.Cache.ConvertToPrecision(p.kvPrecision)
		}
		s.KVPrecision = p.kvPrecision
	}
	// Resident Q4_K decode runs on both host and device paths. The slab selector is
	// session-scoped alongside that mode, so an explicit planner setting reaches every
	// real request session and never leaks between planners.
	s.Q4K = p.q4k
	s.Q4KGateUpOutputSlab = p.q4kGateUpOutputSlab
	s.CPUOffloadExperts = p.cpuOffloadExperts
	s.DenseGPULayers = p.denseGPULayers
	s.GPULayers = p.denseGPULayers
	p.applyExpertSpill(s)
	if p.backend == nil && p.metal {
		s.Metal = true
		s.MetalQ4K = p.q4k
	}
}

func packedQ4KRequestReserveSupported(p *InKernelPlanner, s *model.Session) bool {
	if p == nil || p.m == nil || s == nil || s.M == nil || s.Cache == nil ||
		s.M.Q2KEmbedding == nil || (s.M.Q2KEmbedding.Format() != "Q4_K" && s.M.Q2KEmbedding.Format() != "Q6_K") {
		return false
	}
	return s.M.Cfg.IsQwen35Hybrid() && !s.M.Cfg.IsMoE() &&
		p.backend == nil && p.q4k && p.metal &&
		s.Backend == nil && s.Q4K && s.Metal && s.MetalQ4K &&
		!s.Q4 && !s.F16 && !s.GPTQ && s.PrecisionPolicy == nil &&
		s.DenseGPULayers == 0 && s.GPULayers == 0
}

func requestReserveExtra(promptTokens, maxNew, resident int) int {
	if promptTokens < 0 || maxNew < 0 || resident < 0 ||
		maxNew > int(^uint(0)>>1)-promptTokens {
		return 0
	}
	if extra := promptTokens + maxNew - resident; extra > 0 {
		return extra
	}
	return 0
}

func (p *InKernelPlanner) preReservePackedQ4KRequest(s *model.Session, promptTokens, maxNew int) {
	if !packedQ4KRequestReserveSupported(p, s) {
		return
	}
	if extra := requestReserveExtra(promptTokens, maxNew, s.Cache.Len()); extra > 0 {
		s.Reserve(extra)
	}
}

func (p *InKernelPlanner) generateReused(ids []int, maxNew int, temp, topP float64, topK int, stops map[int]bool, emit func(int) bool) (gen, promptTok, matched int, prefillS, decodeS float64, stopped bool) {
	gen, promptTok, matched, prefillS, decodeS, stopped, _ = p.generateReusedContext(context.Background(), ids, maxNew, temp, topP, topK, stops, emit)
	return
}

func (p *InKernelPlanner) generateReusedContext(ctx context.Context, ids []int, maxNew int, temp, topP float64, topK int, stops map[int]bool, emit func(int) bool) (gen, promptTok, matched int, prefillS, decodeS float64, stopped bool, err error) {
	gen, promptTok, _, matched, _, prefillS, decodeS, stopped, err = p.generateReusedContextWithBias(ctx, ids, maxNew, temp, topP, topK, nil, 0, 0, stops, emit)
	return
}

// generateReusedContextWithBias runs the decode loop, sampling each next token with
// sampleLogitsWithPenalty. freqPenalty/presPenalty are the OpenAI repetition
// penalties (#1705); both zero is a byte-for-byte no-op versus the pre-penalty
// path, so every existing caller (which passes 0, 0) is unaffected. The per-token
// generation-count histogram (counts) is built from THIS turn's decode loop only —
// it is sized to the logits vocab on first use and never persists across turns.
func (p *InKernelPlanner) generateReusedContextWithBias(ctx context.Context, ids []int, maxNew int, temp, topP float64, topK int, logitBias model.LogitBias, freqPenalty, presPenalty float64, stops map[int]bool, emit func(int) bool, measurementOpt ...*nativeInferenceMeasurement) (gen, promptTok, cacheable, matched int, sourceTier radixkv.SnapshotTier, prefillS, decodeS float64, stopped bool, err error) {
	p.qwen35MetalGDNExecuted.Store(false)
	p.prefillQ4KGEMM.Store("")
	traceID := nativePhaseTraceID(ctx)
	p.beginNativeFirstDraw(traceID, maxNew)
	defer func() {
		p.recordNativePhase(traceID, NativePhaseTerminal, time.Now(), 0, err == nil)
	}()
	var measurement *nativeInferenceMeasurement
	if len(measurementOpt) > 0 {
		measurement = measurementOpt[0]
	}
	visionPrefill, _ := ctx.Value(visionPrefillKey{}).(*nativeVisionPrefill)
	promptTok = len(ids)
	if visionPrefill != nil {
		promptTok = visionPrefill.sequenceTokens
	}
	if len(ids) == 0 {
		return
	}
	if err = ctx.Err(); err != nil {
		return
	}
	// Prefill, restore and admission share the process-wide kernel profile with
	// any concurrent decode window, which must not book them as decode kernels.
	nonDecode := nativeperf.BeginNonDecodeWork()
	defer nonDecode.End()
	// CW-03 (#13351): when this run is a cache-POPULATE, the caller has asked only
	// for the production lookup -> suffix prefill -> full-state admission to happen.
	// The purpose exits at the step-4 seam below, BEFORE the decode lane is built, so
	// a prime can never sample, emit, run a tool or bill demand usage. Read from both
	// ctx (race-free concurrent PrimeCacheState) and legacy p.cachePopulate (test hook).
	cachePopulate := p.cachePopulate || inKernelCachePopulateFromContext(ctx)
	reuse := visionPrefill == nil && p.tree != nil && inKernelPlannerPrefixReuseSupported(p.m, p.backend)
	// admit gates every prefix-cache ADMISSION (checkpoint, full prompt, continuation) while
	// lookup keeps using reuse: a turn the host-memory arm admitted without room for its
	// retained copies (#13267, inkernel_host_budget.go) still reuses a cached prefix but
	// leaves nothing new behind in the cache.
	admit := reuse && !inKernelSkipPrefixAdmission(ctx)
	var pageLease *inKernelPagedPrefixLease
	if reuse {
		// Lease this prompt's KV pages from the paged prefix pool for the request's
		// lifetime: shared prefix pages are bound, only the divergent tail is allocated.
		ns := ""
		if owner, scoped := prefixCacheIdentityFromContext(ctx); scoped {
			ns = owner.Tenant
		}
		pageLease = p.pagedPrefix.acquire(ns, ids)
		defer pageLease.release()
	}

	var s *model.Session
	closeSession := false
	var cachedLogits []float32
	skipExactDeviceL1Readmission := false
	lookupStart := time.Now()
	var lookupLegacyM, lookupSnapshotM int
	lookupSnapshotConsulted := false
	if reuse {
		s, cachedLogits, cacheable, matched, sourceTier, closeSession, skipExactDeviceL1Readmission, lookupLegacyM, lookupSnapshotM, lookupSnapshotConsulted = p.lookupOwnedNativePrefix(ctx, ids, lookupStart, &err)
		if err != nil {
			return
		}
		if _, armed := p.radixAttrBegin(); armed {
			p.radixAttrRecordTurn(string(sourceTier), time.Since(lookupStart).Nanoseconds(), len(ids), matched)
		}
	}
	var qwen35MetalStateIdentityEnabled bool
	s, matched, sourceTier, closeSession, skipExactDeviceL1Readmission, qwen35MetalStateIdentityEnabled, err = p.prepareDecodeSession(
		ctx, s, ids, maxNew, matched, sourceTier, cachedLogits, closeSession, skipExactDeviceL1Readmission, measurement,
	)
	if err != nil {
		return
	}
	if closeSession || p.v41EngramLookAhead || visionPrefill != nil || (p.qwen35MetalGDNSequence && p.backend == nil && p.metal && p.q4k && p.m.Cfg.IsQwen35Hybrid() && cachedLogits == nil) {
		defer finishInKernelCleanup(&err, s.Close)
	}
	if measurement != nil {
		defer func() {
			measurement.hostFallbackObserved = measurement.hostFallbackObserved || s.HostFallbackObserved()
			measurement.hostPathBypass = s.HostPathBypass()
			measurement.hostStages = s.HostStages()
		}()
	}
	if qwen35MetalStateIdentityEnabled {
		defer s.ResetQwen35MetalStateIdentityReceipt()
	}

	// Deadline credit describes this request's owned state, after exact-hit and
	// restored-prefix fallbacks. The same session is consumed below, so eviction
	// cannot invalidate the credit. A retry must acquire and check again.
	if err = p.checkExecutionDeadline(ctx, promptTok, matched, maxNew); err != nil {
		return
	}

	// Unregistered requests do no observer route eligibility work. Cold CPU
	// reuse is conservatively excluded: GOMAXPROCS may change before the flight
	// branch below and make additional prefix sharing eligible later.
	var finishPrefill func(bool)
	if observation, ok := ctx.Value(ownedPrefillObservationKey{}).(ownedPrefillObservation); ok && observation.start != nil {
		if ownedPrefillRouteEligible(visionPrefill != nil, cachePopulate, p.backend == nil, reuse, matched) {
			finishPrefill = p.beginOwnedPrefillObservation(ctx, promptTok, matched)
		}
	}
	if finishPrefill != nil {
		// Also releases an attempt on cancellation, error or a recovered panic.
		defer finishPrefill(false)
	}

	// 1b) RECORD this turn's cache decision (#1538, inkernel_turntax.go). This is the seam the
	// turn-tax planner is defined on: the persistent lookup has run and every servability/trust
	// gate above has settled (a prefix that matched but could not be served is still
	// visible as cacheable > 0 with matched == 0), while NO prefill or decode compute has happened
	// yet. Transient CPU flight reuse settles during step 2 and does not rewrite this ahead-of-work
	// persistent-cache decision. One append per demand turn that reaches this seam.
	//
	// CW-03 (#13351): a cache-POPULATE is not demand traffic, so it is EXCLUDED from the
	// turn-tax ledger. The ledger answers "what did this demand turn do about the cache
	// and what did it cost"; a populate is preparation for a later demand turn, and
	// booking it as a demand decision would inflate the strategy counts and tax totals
	// with work no client requested. The exclusion is explicit here rather than a
	// post-hoc filter so the ledger never contains a prime entry to un-count.
	if !cachePopulate {
		p.recordTurnTax(promptTok, cacheable, matched)
	}

	logits := cachedLogits
	if logits == nil {
		logits, matched, cacheable, sourceTier, prefillS, err = p.prefillWithPrefixReuse(
			ctx, s, ids, maxNew, reuse, admit, matched, cacheable,
			lookupLegacyM, lookupSnapshotM, lookupSnapshotConsulted, sourceTier, visionPrefill, measurement,
		)
		if err != nil {
			return
		}
	}
	if finishPrefill != nil {
		finishPrefill(true)
	}
	if err = ctx.Err(); err != nil {
		return
	}
	if p.qwen35MetalGDNSequence && p.backend == nil && p.metal && p.q4k && p.m.Cfg.IsQwen35Hybrid() {
		var executed bool
		executed, err = s.FinalizeQwen35MetalGDNPreprojectedSequence()
		if err != nil {
			captureQwen35MetalForwardSequenceReceipt(p, s, measurement)
			return
		}
		p.qwen35MetalGDNExecuted.Store(executed)
	}
	captureQwen35MetalForwardSequenceReceipt(p, s, measurement)
	if qwen35MetalStateIdentityEnabled {
		if err = finalizeAndCaptureQwen35MetalStateIdentity(s, measurement); err != nil {
			return
		}
	}

	if admit {
		admitStart := time.Now()
		if err = p.admitPromptPrefix(ctx, s, ids, logits, promptTok, matched, sourceTier, skipExactDeviceL1Readmission, cachePopulate); err != nil {
			return
		}
		enginestep.Default.ObservePhase(enginestep.PhasePrefixAdmit, time.Since(admitStart))
	}

	if cachePopulate {
		return
	}

	ln := p.buildDecodeLane(ctx, s, pageLease, logits, promptTok, maxNew, temp, topP, topK, logitBias, freqPenalty, presPenalty, stops, emit, admit, traceID, measurement)
	measurement.startDecodeTrace()
	nonDecode.End()
	hostSpan := nativeperf.StartDecodeSpan()
	defer hostSpan.Abandon()
	td := time.Now()
	coalescedErr := p.runDecodeLane(ctx, ln, visionPrefill)
	if observed := ln.bookkeeping; observed != nil && ln.err == nil {
		hostSpan.RecordHostResultBookkeeping(observed.driver, observed.steps, observed.wall)
	}
	gen, stopped, err = ln.gen, ln.stopped, ln.err
	if err == nil {
		err = coalescedErr
	}
	decodeS = time.Since(td).Seconds()
	hostSpan.Finish(ctx, max(gen-1, 0))
	nonDecode = nativeperf.BeginNonDecodeWork()
	enginestep.Default.ObservePhaseContext(ctx, enginestep.PhaseDecode, time.Since(td))
	if err == nil && ctx.Err() == nil && len(ln.forwarded) > 0 {
		p.admitGeneratedContinuationObserved(ctx, s, ids, ln.forwarded, ln.continuationLogits())
	}
	p.noteMoEResidency(s, int64(promptTok-matched+gen))
	return
}

func (p *InKernelPlanner) prepareDecodeSession(
	ctx context.Context,
	s *model.Session,
	ids []int,
	maxNew int,
	matched int,
	sourceTier radixkv.SnapshotTier,
	cachedLogits []float32,
	closeSession bool,
	skipExactDeviceL1Readmission bool,
	measurement *nativeInferenceMeasurement,
) (*model.Session, int, radixkv.SnapshotTier, bool, bool, bool, error) {
	if s == nil {
		matched = 0
		if be := p.turnCompute(ctx); be != nil {
			var err error
			s, err = p.m.NewBackendSessionChecked(be)
			if err != nil {
				return nil, 0, sourceTier, closeSession, skipExactDeviceL1Readmission, false, err
			}
			closeSession = true
		} else {
			s = p.m.NewSession()
		}
	}
	qwen35MetalStateIdentityEnabled := false
	for {
		p.configureNativeSession(s)
		applyPromptPanelHeadroom(ctx, s)
		p.preReservePackedQ4KRequest(s, len(ids), maxNew)
		qwen35MetalStateIdentityEnabled = false
		if shouldEnableQwen35MetalStateIdentity(p, measurement, ids, matched, cachedLogits) {
			if enableErr := s.EnableQwen35MetalStateIdentityReceipt(ids); enableErr != nil {
				var unavailable *model.Qwen35MetalStateIdentityUnavailableError
				if !errors.As(enableErr, &unavailable) {
					if closeSession {
						s.Close()
					}
					return nil, matched, sourceTier, closeSession, skipExactDeviceL1Readmission, false, enableErr
				}
			} else {
				qwen35MetalStateIdentityEnabled = true
			}
		}
		if p.qwen35MetalGDNSequence && p.backend == nil && p.metal && p.q4k && p.m.Cfg.IsQwen35Hybrid() && cachedLogits == nil {
			if err := s.EnableQwen35MetalGDNPreprojectedSequence(); err != nil {
				if !qwen35GDNSequenceRetryFresh(err, matched) {
					if qwen35MetalStateIdentityEnabled {
						s.ResetQwen35MetalStateIdentityReceipt()
					}
					if closeSession {
						s.Close()
					}
					return nil, matched, sourceTier, closeSession, skipExactDeviceL1Readmission, false, err
				}
				if qwen35MetalStateIdentityEnabled {
					s.ResetQwen35MetalStateIdentityReceipt()
				}
				s.Close()
				s = p.m.NewSession()
				closeSession = true
				matched, sourceTier = 0, radixkv.SnapshotTierMiss
				skipExactDeviceL1Readmission = false
				continue
			}
		}
		break
	}
	return s, matched, sourceTier, closeSession, skipExactDeviceL1Readmission, qwen35MetalStateIdentityEnabled, nil
}

func (p *InKernelPlanner) prefillWithPrefixReuse(
	ctx context.Context,
	s *model.Session,
	ids []int,
	maxNew int,
	reuse, admit bool,
	matched, cacheable, lookupLegacyM, lookupSnapshotM int,
	lookupSnapshotConsulted bool,
	sourceTier radixkv.SnapshotTier,
	visionPrefill *nativeVisionPrefill,
	measurement *nativeInferenceMeasurement,
) (logits []float32, matchedOut, cacheableOut int, sourceTierOut radixkv.SnapshotTier, prefillS float64, err error) {
	matchedOut, cacheableOut, sourceTierOut = matched, cacheable, sourceTier
	tp := time.Now()
	prefillObserved := false
	defer func() {
		if !prefillObserved {
			enginestep.Default.ObservePartialPhaseContext(ctx, enginestep.PhasePrefill, time.Since(tp))
		}
	}()
	s.ResetQ4KPrefillGEMMObservation()
	flightPrefilled := false
	if p.cpuPrefixFlightEligible(reuse, matchedOut) && s.Cache != nil && s.Cache.CanEvict() == nil {
		var flightKV *model.KVCache
		var flightMatched int
		var flightLeader bool
		flightKV, logits, flightMatched, flightLeader, err = p.prefixFlights.CoalesceSharedPrefixNS(
			ctx,
			inKernelPrefixFlightNamespace(ctx),
			ids,
			inKernelCPUPrefixFlightMinShared,
			func(runCtx context.Context) (*model.KVCache, []float32, error) {
				flightLogits, prefillErr := p.prefillDivergentSuffix(runCtx, s, ids, measurement)
				return s.Cache, flightLogits, prefillErr
			},
		)
		if err != nil {
			return
		}
		if flightLeader {
			flightPrefilled = true
		} else if flightKV != nil && flightMatched > 0 {
			s.Cache = flightKV
			p.preReservePackedQ4KRequest(s, len(ids), maxNew)
			matchedOut = flightMatched
			if cacheableOut < matchedOut {
				cacheableOut = matchedOut
			}
			sourceTierOut = radixkv.SnapshotTierDeviceL1
			if matchedOut >= len(ids) && logits == nil {
				if inKernelRefeedLastTokenForExactHit(s, len(ids)) {
					matchedOut = len(ids) - 1
				} else {
					s.Cache = model.NewKVCache(p.m.Cfg)
					p.preReservePackedQ4KRequest(s, len(ids), maxNew)
					matchedOut = 0
					sourceTierOut = radixkv.SnapshotTierMiss
				}
			}
		}
	}
	prefillAt := matchedOut
	checkpointPrefix := cacheableOut
	sharedBoundary := inKernelSharedPrefixBoundaryFromContext(ctx)
	required := inKernelAdaptiveSnapshotCheckpoint(prefillAt, checkpointPrefix, len(ids))
	snapshotSeam := p.backend != nil || inKernelHostSnapshotReuse(p)
	if reuse && snapshotSeam {
		tierLabel := string(sourceTierOut)
		if sourceTierOut == radixkv.SnapshotTierMiss {
			tierLabel = "miss"
		}
		log.Printf("inkernel_prefix_lookup prompt=%dtok cacheable=%dtok reused=%dtok legacy_m=%d snapshot_m=%d snapshot_consulted=%t tier=%s checkpoint=%d checkpoint_planned=%t shared_boundary=%d",
			len(ids), cacheableOut, matchedOut, lookupLegacyM, lookupSnapshotM, lookupSnapshotConsulted, tierLabel, required, admit && required > prefillAt, sharedBoundary)
	}
	if admit && snapshotSeam {
		for _, checkpoint := range inKernelPrefillCheckpoints(prefillAt, checkpointPrefix, sharedBoundary, len(ids)) {
			logits, err = p.prefillDivergentSuffix(ctx, s, ids[prefillAt:checkpoint], measurement)
			if err != nil {
				return
			}
			if err = p.admitPrefillCheckpoint(ctx, s, ids[:checkpoint], logits, checkpoint != required); err != nil {
				return
			}
			prefillAt = checkpoint
		}
	}
	if visionPrefill != nil {
		if prefillAt != 0 || flightPrefilled {
			err = fmt.Errorf("%w: multimodal prefill cannot restore token-only prefix state", model.ErrMultimodalDenied)
			return
		}
		var verdict model.MultimodalVerdict
		logits, verdict, err = s.PrefillMultimodal(*visionPrefill.request, visionPrefill.imageTokenID)
		if err != nil {
			return
		}
		if verdict.Decision != model.MultimodalAllow {
			err = fmt.Errorf("%w: multimodal prefill verdict %q", model.ErrMultimodalDenied, verdict.Decision)
			return
		}
	} else if !flightPrefilled && prefillAt < len(ids) {
		logits, err = p.prefillDivergentSuffix(ctx, s, ids[prefillAt:], measurement)
		if err != nil {
			return
		}
	}
	prefillS = time.Since(tp).Seconds()
	prefillObserved = true
	enginestep.Default.ObservePhaseContext(ctx, enginestep.PhasePrefill, time.Since(tp))
	p.prefillQ4KGEMM.Store(s.Q4KPrefillGEMMObservation())
	p.observeFirstPrefillPlanLedgerDiff(len(ids), maxNew)
	return
}

func (p *InKernelPlanner) admitPromptPrefix(
	ctx context.Context,
	s *model.Session,
	ids []int,
	logits []float32,
	promptTok, matched int,
	sourceTier radixkv.SnapshotTier,
	skipExactDeviceL1Readmission, cachePopulate bool,
) error {
	if p.backend != nil {
		if skipExactDeviceL1Readmission {
			return nil
		}
		captureAt, captureArmed := p.radixAttrBegin()
		snap, err := s.PrefixSnapshot()
		if err != nil {
			return err
		}
		var snapBytes int64
		if captureArmed {
			snapBytes = snap.ResidentBytes()
		}
		evBefore := p.radixEvictions()
		insertAt, insertArmed := p.radixAttrBegin()
		if err := p.admitPrefixSnapshot(ctx, ids, snap, logits); err != nil {
			snap.Close()
			return err
		}
		if captureArmed || insertArmed {
			p.radixAttrRecord("prompt-snapshot", promptTok, matched, string(sourceTier), 0,
				nsSince(captureAt, captureArmed), nsSince(insertAt, insertArmed),
				snapBytes, radixLogitsBytes(logits), false, p.radixEvictions()-evBefore)
		}
		return nil
	}
	if p.hostV41CompleteSnapshot() {
		captureAt, captureArmed := p.radixAttrBegin()
		snap, err := s.PrefixSnapshot()
		if err != nil {
			return err
		}
		var snapBytes int64
		if captureArmed {
			snapBytes = snap.ResidentBytes()
		}
		evBefore := p.radixEvictions()
		insertAt, insertArmed := p.radixAttrBegin()
		if err := p.admitPrefixSnapshot(ctx, ids, snap, logits); err != nil {
			snap.Close()
			return err
		}
		if captureArmed || insertArmed {
			p.radixAttrRecord("prompt-v41-host", promptTok, matched, string(sourceTier), 0,
				nsSince(captureAt, captureArmed), nsSince(insertAt, insertArmed),
				snapBytes, radixLogitsBytes(logits), false, p.radixEvictions()-evBefore)
		}
		return nil
	}
	if owner, scoped := prefixCacheIdentityFromContext(ctx); scoped && p.scopedTree != nil {
		if cachePopulate {
			p.captureWarmDiskCandidate(ctx, s, ids, logits)
		}
		evBefore := p.radixEvictions()
		insertAt, insertArmed := p.radixAttrBegin()
		if err := p.scopedTree.AdmitPrivate(owner, ids, s.Cache, logits); err != nil {
			return err
		}
		if insertArmed {
			p.radixAttrRecord("prompt-scoped", promptTok, matched, string(sourceTier), 0, 0,
				nsSince(insertAt, insertArmed), int64(0), radixLogitsBytes(logits), false,
				p.radixEvictions()-evBefore)
		}
		return nil
	}
	if cachePopulate {
		p.captureWarmDiskCandidate(ctx, s, ids, logits)
	}
	p.admitCPUPayload("prompt", ids, s, logits)
	return nil
}

func (p *InKernelPlanner) buildDecodeLane(
	ctx context.Context,
	s *model.Session,
	pageLease *inKernelPagedPrefixLease,
	logits []float32,
	promptTok, maxNew int,
	temp, topP float64,
	topK int,
	logitBias model.LogitBias,
	freqPenalty, presPenalty float64,
	stops map[int]bool,
	emit func(int) bool,
	admit bool,
	traceID string,
	measurement *nativeInferenceMeasurement,
) *decodeLane {
	rng := rand.New(rand.NewSource(p.requestSampleSeed(ctx, temp)))
	targetSampleKey, targetSampleKeyed := nativeTargetSampleSeedFromContext(ctx)
	var counts []int32
	if freqPenalty != 0 || presPenalty != 0 {
		counts = make([]int32, len(logits))
	}
	ln := &decodeLane{
		pages:       pageLease,
		s:           s,
		logits:      logits,
		counts:      counts,
		rng:         rng,
		emit:        emit,
		stops:       stops,
		temp:        temp,
		topP:        topP,
		topK:        topK,
		minP:        nativeMinPFromContext(ctx),
		logitBias:   logitBias,
		freqPenalty: freqPenalty,
		presPenalty: presPenalty,
		maxNew:      maxNew,
		measurement: measurement,
		thinking:    nativeThinkingConstraintFromContext(ctx),
		structured:  nativeStructuredConstraintFromContext(ctx),
		sampleKey:   targetSampleKey,
		sampleKeyed: targetSampleKeyed,
		sampleBase:  promptTok,
		firstDraw: func(token int) {
			p.recordNativeFirstDraw(traceID, token, stops[token])
		},
		samplerHook: p.cachePrimeSamplerHook,
		emitHook:    p.cachePrimeEmitHook,
	}
	if admit {
		ln.forwarded = make([]int, 0, min(max(0, maxNew-1), inKernelSnapshotCheckpointTokens))
	}
	return ln
}

func (p *InKernelPlanner) runDecodeLane(ctx context.Context, ln *decodeLane, visionPrefill *nativeVisionPrefill) error {
	observation := nativeperf.RequestDecodeHostWork(ctx)
	if coordinated, coordinateErr := coalescedDecode(ctx, ln); coordinated {
		return coordinateErr
	}
	if p.batchDecode && visionPrefill == nil {
		if observation != nil {
			ln.bookkeeping = &decodeResultBookkeeping{driver: "one-lane-batch-wrapper"}
		}
		inKernelDecodeLanesBatched(ctx, []*decodeLane{ln}, p.m, p.quant)
		return nil
	}
	ln.engramAttempt, _ = ctx.Value(inKernelEngramAttemptContextKey{}).(*inKernelEngramAttempt)
	if observation != nil && ln.engramAttempt == nil {
		ln.bookkeeping = &decodeResultBookkeeping{driver: "token-serial"}
	}
	inKernelDecodeSerial(ctx, ln)
	return nil
}

// NativeThinkingBudgetUnsupportedError refuses a positive native reasoning budget
// whose closing delimiter cannot safely enter the model's ordinary token/KV path.
type NativeThinkingBudgetUnsupportedError struct {
	Reason string
}

func (e *NativeThinkingBudgetUnsupportedError) Error() string {
	return "native thinking budget unsupported: " + e.Reason
}

// decodeLane is one request's live decode state. decodeOne runs one token's worth of the
// decode loop body EXCEPT the model forward, so the serial driver (Session.Step) and the
// opt-in batched driver (BatchSession.StepBatchActive) share identical per-token semantics —
// the property that makes the two paths bit-for-bit equivalent.
type decodeResultBookkeeping struct {
	driver string
	steps  int
	wall   time.Duration
}

func (b *decodeResultBookkeeping) record(started time.Time) {
	b.steps++
	b.wall += time.Since(started)
}

type decodeLane struct {
	bookkeeping *decodeResultBookkeeping
	// engramAttempt belongs to this generation, never to a cached Session.
	engramAttempt *inKernelEngramAttempt
	// pages is the request's paged prefix lease, grown as decode appends tokens.
	pages  *inKernelPagedPrefixLease
	ctx    context.Context
	s      *model.Session
	logits []float32
	counts []int32
	rng    *rand.Rand
	emit   func(int) bool
	stops  map[int]bool

	temp        float64
	topP        float64
	topK        int
	minP        float64
	logitBias   model.LogitBias
	freqPenalty float64
	presPenalty float64
	maxNew      int
	measurement *nativeInferenceMeasurement
	// sampling is the per-lane sampler scratch (#13873). Held for the lane's whole
	// life so every served token reuses the size-V probability row, index permutation
	// and sort/heap buffers instead of allocating them per token.
	sampling samplerWorkspace
	compact  compactSamplingState
	// forwardCoverageSource is an injected observation seam for the token/coverage
	// pairing witness. Production leaves it nil and reads the live Session.
	forwardCoverageSource nativeForwardCoverageSource
	thinking              *nativeThinkingConstraint
	structured            *nativeStructuredConstraint
	sampleKey             uint64
	sampleKeyed           bool
	sampleBase            int
	firstDraw             func(int)
	// samplerHook / emitHook are the CW-03 (#13351) purpose-observation taps. They are
	// nil on the served path (a literal no-op) and set only by a cache-prime caller's
	// witness; decodeOne fires them at the exact sample and emit seams, so a prime that
	// ever reached decode would trip them. They observe only; they never change output.
	samplerHook func()
	emitHook    func()
	// forwarded contains generated tokens whose Session.Step (or active batched
	// equivalent) completed. A non-nil empty slice arms continuation tracking.
	forwarded []int
	// greedyNext holds the device-selected token when the last serial forward returned
	// no host logits (greedyReady); vocab keeps the logits width for the thinking budget.
	greedyNext  int
	greedyReady bool
	vocab       int

	gen          int
	stopped      bool
	done         bool
	err          error
	cycleBreaker rollingTokenCycleBreaker
}

func captureQwen35MetalForwardSequenceReceipt(p *InKernelPlanner, s *model.Session, measurement *nativeInferenceMeasurement) {
	if p == nil || s == nil || p.m == nil ||
		p.backend != nil || !p.metal || !p.q4k || !p.m.Cfg.IsQwen35Hybrid() {
		return
	}
	// Read the session's actual route selection unconditionally: the resident GDN
	// sequence owner can be admitted by the model's own auto-eligibility seam
	// (tryPrefillQwen35HybridQ4K) without the operator's
	// --native-qwen35-metal-gdn-sequence opt-in, and the whole-token decode graph
	// records its executed receipt on the session. Recording it here (not only on the
	// flag-gated path) keeps executionIdentity/log forward_path and the
	// native-inference receipt honest about the route that actually ran.
	status := s.Qwen35MetalForwardSequenceStatus()
	if status.SelectorState == model.Qwen35MetalSequenceSelectorOn {
		p.qwen35MetalGDNExecuted.Store(true)
	}
	if measurement == nil || measurement.inferenceDisabled {
		return
	}
	measurement.qwen35MetalForwardSequence = status
}

// qwen35GDNSequenceRetryFresh reports whether a failed opt-in native GDN
// sequence admission should discard the restored prefix and retry the request as
// a cache miss on a fresh session. Only a typed decline of a restored prefix
// (matched > 0) qualifies; a fresh-session decline or any other error still
// fails the request explicitly, preserving the route's no-host-fallback rule.
func qwen35GDNSequenceRetryFresh(err error, matched int) bool {
	if err == nil || matched <= 0 {
		return false
	}
	var unsupported *model.UnsupportedGDNPreprojectedSequenceError
	return errors.As(err, &unsupported)
}

func shouldEnableQwen35MetalStateIdentity(p *InKernelPlanner, measurement *nativeInferenceMeasurement, ids []int, matched int, cachedLogits []float32) bool {
	return p != nil && p.m != nil && measurement != nil && !measurement.inferenceDisabled &&
		p.backend == nil && p.metal && p.q4k && p.m.Cfg.IsQwen35Hybrid() &&
		cachedLogits == nil && matched == 0 && len(ids) == 32
}

type qwen35MetalStateIdentitySession interface {
	FinalizeQwen35MetalStateIdentityReceipt() (bool, error)
	Qwen35MetalStateIdentityReceipt() (model.Qwen35MetalStateIdentityReceipt, bool)
}

func finalizeAndCaptureQwen35MetalStateIdentity(s qwen35MetalStateIdentitySession, measurement *nativeInferenceMeasurement) error {
	if s == nil || measurement == nil {
		return fmt.Errorf("agent: opted-in Qwen Metal state identity has no request-local owner")
	}
	finalized, err := s.FinalizeQwen35MetalStateIdentityReceipt()
	if err != nil {
		return err
	}
	identity, available := s.Qwen35MetalStateIdentityReceipt()
	if !finalized || !available || !identity.Available {
		return fmt.Errorf("agent: opted-in Qwen Metal state identity did not finalize")
	}
	measurement.qwen35MetalStateIdentity = cloneQwen35MetalStateIdentityReceipt(identity)
	return nil
}

type nativeInferenceMeasurement struct {
	startedAt                           time.Time
	tokenIDs                            []int
	logprobs                            []float64
	forwardCoverage                     []model.NativeForwardCoverage
	ttftS                               float64
	inferenceDisabled                   bool
	traceNow                            func() time.Time
	traceStartedAt                      time.Time
	traceEvents                         []NativeDecodeTraceEvent
	decodeTokenIDsEnabled               bool
	decodeTokenIDs                      []int
	topLogprobsK                        int
	topChosen                           []NativeTokenLogprob
	topRows                             [][]NativeTokenLogprob
	qwen35MetalForwardSequence          model.Qwen35MetalForwardSequenceReceipt
	qwen35MetalStateIdentity            *model.Qwen35MetalStateIdentityReceipt
	qwen35SequencePrefillRoute          *model.NativeSequencePrefillRouteReceipt
	cudaImmutableWeightUploadsBefore    model.NativeCUDAImmutableWeightUploadCounters
	cudaImmutableWeightUploadsAvailable bool
	hostFallbackObserved                bool
	hostPathBypass                      string
	hostStages                          []string
}

func (m *nativeInferenceMeasurement) reset() {
	if m == nil {
		return
	}
	m.tokenIDs = m.tokenIDs[:0]
	m.logprobs = m.logprobs[:0]
	m.forwardCoverage = m.forwardCoverage[:0]
	m.ttftS = 0
	m.traceStartedAt = time.Time{}
	m.traceEvents = m.traceEvents[:0]
	m.decodeTokenIDs = m.decodeTokenIDs[:0]
	m.topChosen = m.topChosen[:0]
	m.topRows = m.topRows[:0]
	m.qwen35MetalForwardSequence = model.Qwen35MetalForwardSequenceReceipt{}
	m.qwen35MetalStateIdentity = nil
	m.qwen35SequencePrefillRoute = nil
	m.hostFallbackObserved = false
	m.hostPathBypass = ""
	m.hostStages = nil
}

func (m *nativeInferenceMeasurement) record(logits []float32, token int) error {
	if m == nil {
		return nil
	}
	if m.topLogprobsK > 0 {
		chosen, row, err := nativeTopLogprobs(logits, token, m.topLogprobsK)
		if err != nil {
			return err
		}
		m.topChosen = append(m.topChosen, chosen)
		m.topRows = append(m.topRows, row)
	}
	if m.inferenceDisabled {
		return nil
	}
	lp, err := chosenTokenLogprob(logits, token)
	if err != nil {
		return err
	}
	if len(m.tokenIDs) == 0 {
		m.ttftS = time.Since(m.startedAt).Seconds()
	}
	m.tokenIDs = append(m.tokenIDs, token)
	m.logprobs = append(m.logprobs, lp)
	return nil
}

type nativeForwardCoverageSource interface {
	NativeForwardCoverage() *model.NativeForwardCoverage
}

func (m *nativeInferenceMeasurement) recordForwardCoverage(s nativeForwardCoverageSource) error {
	if m == nil || m.inferenceDisabled {
		return nil
	}
	coverage := s.NativeForwardCoverage()
	if coverage == nil {
		return nil
	}
	if err := coverage.Validate(); err != nil {
		return err
	}
	m.forwardCoverage = append(m.forwardCoverage, *coverage)
	return nil
}

func (m *nativeInferenceMeasurement) startDecodeTrace() {
	if m == nil || m.traceNow == nil {
		return
	}
	m.traceStartedAt = m.traceNow()
	m.traceEvents = m.traceEvents[:0]
}

func (m *nativeInferenceMeasurement) recordDecodeTrace(tokenIndex, tokenID int) error {
	if m == nil || (m.traceNow == nil && !m.decodeTokenIDsEnabled) {
		return nil
	}
	if m.traceNow != nil {
		wantIndex := len(m.traceEvents) + 1
		if tokenIndex != wantIndex {
			return fmt.Errorf("native decode trace token index %d, want %d", tokenIndex, wantIndex)
		}
		elapsed := m.traceNow().Sub(m.traceStartedAt).Nanoseconds()
		if elapsed < 0 || (len(m.traceEvents) > 0 && elapsed < m.traceEvents[len(m.traceEvents)-1].ElapsedNS) {
			return fmt.Errorf("native decode trace clock moved backwards at token %d", tokenIndex)
		}
		m.traceEvents = append(m.traceEvents, NativeDecodeTraceEvent{TokenIndex: tokenIndex, ElapsedNS: elapsed})
	}
	if m.decodeTokenIDsEnabled {
		wantIndex := len(m.decodeTokenIDs) + 1
		if tokenIndex != wantIndex {
			return fmt.Errorf("native decode token ID index %d, want %d", tokenIndex, wantIndex)
		}
		m.decodeTokenIDs = append(m.decodeTokenIDs, tokenID)
	}
	return nil
}

func (m *nativeInferenceMeasurement) recordForwardTiming(tokenIndex int, kind string, activeLanes int, duration time.Duration) error {
	if m == nil || m.traceNow == nil {
		return nil
	}
	if duration < 0 {
		return fmt.Errorf("native decode forward clock moved backwards at token %d", tokenIndex)
	}
	if tokenIndex <= 0 || tokenIndex > len(m.traceEvents) || m.traceEvents[tokenIndex-1].TokenIndex != tokenIndex {
		return fmt.Errorf("native decode forward token index %d has no committed trace event", tokenIndex)
	}
	if activeLanes <= 0 || (kind != NativeForwardSessionStep && kind != NativeForwardStepBatchActive && kind != NativeForwardV41BatchStep) {
		return fmt.Errorf("native decode forward token %d has invalid kind/active lanes %q/%d", tokenIndex, kind, activeLanes)
	}
	event := &m.traceEvents[tokenIndex-1]
	if event.Forward != nil {
		return fmt.Errorf("native decode forward token %d already recorded", tokenIndex)
	}
	event.Forward = &NativeForwardTiming{Kind: kind, DurationNS: duration.Nanoseconds(), ActiveLanes: activeLanes}
	return nil
}

func chosenTokenLogprob(logits []float32, token int) (float64, error) {
	if token < 0 || token >= len(logits) || len(logits) == 0 {
		return 0, fmt.Errorf("chosen token %d outside logits size %d", token, len(logits))
	}
	maxLogit := math.Inf(-1)
	for _, raw := range logits {
		v := float64(raw)
		if math.IsNaN(v) || math.IsInf(v, 0) {
			return 0, fmt.Errorf("non-finite model logit")
		}
		if v > maxLogit {
			maxLogit = v
		}
	}
	var expSum float64
	for _, raw := range logits {
		expSum += math.Exp(float64(raw) - maxLogit)
	}
	lp := float64(logits[token]) - maxLogit - math.Log(expSum)
	if math.IsNaN(lp) || math.IsInf(lp, 0) {
		return 0, fmt.Errorf("non-finite chosen-token log probability")
	}
	return lp, nil
}

// decodeOne runs one decode iteration for a lane EXCEPT the forward step. It mirrors the body
// of the pre-seam serial decode loop exactly — the ctx check, the sample, the token-ID stop,
// the per-token count, the string-suffix emit, the emit-time cancel, and the maxNew-1
// skip-the-unused-final-Step — updating the lane's gen/stopped/err/done. It returns the
// sampled token and whether the caller should advance the lane with a forward. advance==false
// means the lane is finished this step and must not be stepped again (the caller drops it from
// the batch's active set). The gen accounting is identical to the old loop: gen counts exactly
// the tokens that passed the stop check and were emitted.
func inKernelPerTokenStreamEnabled() bool {
	switch strings.ToLower(strings.TrimSpace(os.Getenv("FAK_STREAM_INKERNEL_PER_TOKEN"))) {
	case "1", "true", "yes", "on":
		return true
	default:
		return false
	}
}

func envInt(key string, def int) int {
	if v := os.Getenv(key); v != "" {
		if n, err := strconv.Atoi(v); err == nil {
			return n
		}
	}
	return def
}

func envInt64(key string, def int64) int64 {
	if v := os.Getenv(key); v != "" {
		if n, err := strconv.ParseInt(v, 10, 64); err == nil {
			return n
		}
	}
	return def
}

func envFloat(key string, def float64) float64 {
	if v := os.Getenv(key); v != "" {
		if f, err := strconv.ParseFloat(v, 64); err == nil {
			return f
		}
	}
	return def
}

// admitCPUPayload admits a request-owned session's full-prefix KV into the
// unscoped tree on the plain-CPU seam. Two admissions share it: the pre-decode
// prompt admission (step 3) and the post-decode generated-continuation
// admission. Both run while the session is owned exclusively by this goroutine
// (before decode starts, or after it finished), which is what makes the off-lock
// clone below stable.
//
// Ticket prefill-radix-cold-prefill-tax-20261108: the historical section held
// p.mu across Lookup + InsertCloneWithLogits + Done — i.e. across the
// O(prefix-bytes) session-cache clone, the lock-held memcpy that serialized
// concurrent CPU admissions behind every cold prefill. The clone now runs
// OUTSIDE the lock: reserve room under the lock, release it, clone, re-acquire,
// re-validate the boundary, and attach the pre-cloned payload so the locked
// section holds only the boundary walk + attach + bookkeeping. A topology change
// between the reservation and the attach invalidates the speculative clone and
// falls back to the historical fully-locked path byte-for-byte. Lease accounting
// mirrors the historical section: the speculative lookup lease is released before
// leaving the lock, and the insert's own handoff (leaf.refs++; boundary.refs--)
// balances the re-lookup's lease against the single final Done.
func (p *InKernelPlanner) admitCPUPayload(phase string, ids []int, s *model.Session, logits []float32) {
	if p.tree == nil || s == nil || s.Cache == nil || len(ids) == 0 {
		return
	}
	lookupAt, lookupArmed := p.radixAttrBegin()
	offLockEligible := p.radixOffLockAdmit && !p.tree.SharedDensePrefixes()
	p.mu.Lock()
	b, m := p.tree.Lookup(ids)
	evBefore := p.tree.Evictions()
	var lookupNs int64
	if lookupArmed {
		lookupNs = time.Since(lookupAt).Nanoseconds()
	}
	if m >= len(ids) || !offLockEligible {
		// Exact-hit logits-only update (or the disarmed / shared-dense-prefix arm):
		// keep the historical single locked section; nothing large moves off-lock.
		insertAt, insertArmed := p.radixAttrBegin()
		leaf := p.tree.InsertCloneWithLogits(b, ids[m:], s.Cache, logits)
		p.tree.Done(leaf)
		var insertNs, bytesCloned int64
		if insertArmed {
			insertNs = time.Since(insertAt).Nanoseconds()
			if m < len(ids) {
				bytesCloned = s.Cache.OwnedPayloadBytes()
			}
		}
		evAfter := p.tree.Evictions()
		p.mu.Unlock()
		if lookupArmed || insertArmed {
			p.radixAttrRecord(phase, len(ids), m, "", lookupNs, 0, insertNs, bytesCloned, radixLogitsBytes(logits), false, evAfter-evBefore)
		}
		return
	}
	fits := p.tree.ReserveCPUAdmission(s.Cache.ClonePayloadBytes(), len(logits), b)
	evReserved := p.tree.Evictions()
	if !fits {
		// Budget refusal (oversized, or full with everything pinned): no fill. Mirror
		// the historical rejection, which returned the still-leased boundary and let
		// the caller's Done release it.
		p.tree.Done(b)
		p.mu.Unlock()
		if lookupArmed {
			p.radixAttrRecord(phase, len(ids), m, "", lookupNs, 0, 0, 0, 0, false, evReserved-evBefore)
		}
		return
	}
	// Release the speculative lookup lease before leaving the lock: the re-lookup below
	// takes a fresh one, and the insert's lease handoff (leaf.refs++; boundary.refs--)
	// balances it against the final Done(leaf). Holding it across the off-lock clone
	// would leak one ref per admission.
	p.tree.Done(b)
	p.mu.Unlock()
	captureAt, captureArmed := p.radixAttrBegin()
	cp := s.Cache.Clone()
	var captureNs, bytesCloned int64
	if captureArmed {
		captureNs = time.Since(captureAt).Nanoseconds()
		bytesCloned = cp.OwnedPayloadBytes()
	}
	p.mu.Lock()
	b2, m2 := p.tree.Lookup(ids)
	if b2 != b || m2 != m {
		// Concurrent topology change while off-lock: fall back to the historical
		// fully-locked path; the speculative clone is dropped.
		insertAt, insertArmed := p.radixAttrBegin()
		leaf := p.tree.InsertCloneWithLogits(b2, ids[m2:], s.Cache, logits)
		p.tree.Done(leaf)
		var insertNs int64
		if insertArmed {
			insertNs = time.Since(insertAt).Nanoseconds()
		}
		evAfter := p.tree.Evictions()
		p.mu.Unlock()
		if lookupArmed || captureArmed || insertArmed {
			p.radixAttrRecord(phase, len(ids), m2, "", lookupNs, captureNs, insertNs, bytesCloned, radixLogitsBytes(logits), false, evAfter-evBefore)
		}
		return
	}
	insertAt, insertArmed := p.radixAttrBegin()
	leaf := p.tree.AttachCloned(b2, ids[m2:], cp, logits)
	p.tree.Done(leaf)
	var insertNs int64
	if insertArmed {
		insertNs = time.Since(insertAt).Nanoseconds()
	}
	evAfter := p.tree.Evictions()
	p.mu.Unlock()
	if lookupArmed || captureArmed || insertArmed {
		p.radixAttrRecord(phase, len(ids), m, "", lookupNs, captureNs, insertNs, bytesCloned, radixLogitsBytes(logits), true, evAfter-evBefore)
	}
}

// finishInKernelCleanup is deferred directly by the boundary that owns the
// operation error/panic. A coordinator lane result is not cleanup provenance.
// Attempt every owned cleanup and preserve the primary failure, including its
// panic identity; expose the first cleanup panic only when there is no primary.
func finishInKernelCleanup(err *error, cleanups ...func()) {
	primary := recover()
	var secondary any
	for _, cleanup := range cleanups {
		func() {
			defer func() {
				if r := recover(); r != nil && secondary == nil {
					secondary = r
				}
			}()
			cleanup()
		}()
	}
	if primary != nil {
		panic(primary)
	}
	if secondary != nil && (err == nil || *err == nil) {
		panic(secondary)
	}
}

// NativeContinuationReceipt is emitted to a request-local observer only after a
// scoped native admission actually succeeded for the exact forwarded-token path.
// Handle is the dormant generation-bound radixkv handle (admission alone retains
// nothing; only a later explicit ActivateContinuation applies soft retention).
// Opaque is a bounded identifier for correlation; it is never authorization and
// carries no raw prompt text. A receipt does not promise a future cache hit.
type NativeContinuationReceipt struct {
	Owner  radixkv.CacheIdentity
	Path   string // "cpu" or "snapshot"
	Tokens int    // exact forwarded-token prefix length (prompt + forwarded)
	Opaque string
	Handle *radixkv.ContinuationHandle
}

// NativeContinuationObserver receives at most one receipt per request.
type NativeContinuationObserver func(NativeContinuationReceipt)

type nativeContinuationObserverKey struct{}

// WithNativeContinuationObserver binds a request-local observer to ctx. There is
// no global registry; a ctx without an observer behaves exactly as before.
func WithNativeContinuationObserver(ctx context.Context, obs NativeContinuationObserver) context.Context {
	if obs == nil {
		return ctx
	}
	return context.WithValue(ctx, nativeContinuationObserverKey{}, obs)
}

func nativeContinuationObserverFromContext(ctx context.Context) NativeContinuationObserver {
	if ctx == nil {
		return nil
	}
	obs, _ := ctx.Value(nativeContinuationObserverKey{}).(NativeContinuationObserver)
	return obs
}

// nativeContinuationOpaque binds owner, model identity, state generation and the
// exact token path into a bounded digest. The tokens are hashed, never exposed.
func nativeContinuationOpaque(owner radixkv.CacheIdentity, modelID, path string, gen uint64, tokens []int) string {
	h := sha256.New()
	fmt.Fprintf(h, "%q|%q|%q|%q|%q|%d|%d|", owner.Tenant, owner.Agent, owner.Epoch, modelID, path, gen, len(tokens))
	for _, t := range tokens {
		fmt.Fprintf(h, "%d,", t)
	}
	return hex.EncodeToString(h.Sum(nil)[:16])
}

// admitGeneratedContinuationObserved is admitGeneratedContinuation plus the
// observer edge. With no observer, no scoped owner/tree, or no authoritative
// model identity it delegates unchanged and emits nothing. With one it repeats
// the same gates and admission so that success is known from the admission
// itself, then mints the dormant handle (BeginPrivateContinuation resolves the
// exact path and payload residency; a nil admission error alone is not trusted).
func (p *InKernelPlanner) admitGeneratedContinuationObserved(ctx context.Context, s *model.Session, prompt, forwarded []int, logits []float32) {
	obs := nativeContinuationObserverFromContext(ctx)
	owner, scoped := prefixCacheIdentityFromContext(ctx)
	if obs == nil || !scoped || p == nil || p.scopedTree == nil || p.modelID == "" ||
		p.tree == nil || s == nil || len(forwarded) == 0 || ctx.Err() != nil {
		p.admitGeneratedContinuation(ctx, s, prompt, forwarded, logits)
		return
	}
	tokens := make([]int, 0, len(prompt)+len(forwarded))
	tokens = append(tokens, prompt...)
	tokens = append(tokens, forwarded...)
	path := "cpu"
	if p.backend != nil {
		path = "snapshot"
		snap, err := s.PrefixSnapshot()
		if err != nil {
			return
		}
		if ctx.Err() != nil || snap.Tokens != len(tokens) {
			snap.Close()
			return
		}
		if err := p.scopedTree.AdmitPrivateSnapshot(owner, tokens, snap, logits); err != nil {
			snap.Close()
			return
		}
	} else {
		if s.Cache == nil || s.Cache.Len() != len(tokens) {
			return
		}
		if err := s.SyncQwen35ResidentGDNStateToHost(); err != nil {
			return
		}
		if err := p.scopedTree.AdmitPrivate(owner, tokens, s.Cache, logits); err != nil {
			return
		}
	}
	if ctx.Err() != nil {
		return
	}
	h, err := p.scopedTree.BeginPrivateContinuation(owner, tokens)
	if err != nil || h == nil {
		return
	}
	obs(NativeContinuationReceipt{
		Owner:  owner,
		Path:   path,
		Tokens: len(tokens),
		Opaque: nativeContinuationOpaque(owner, p.modelID, path, h.Generation(), tokens),
		Handle: h,
	})
}
