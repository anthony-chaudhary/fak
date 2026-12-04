package modelengine

// nativesched_preempt.go — issue #31's live scheduler pressure path.
//
// NativeScheduler keeps this disabled until a host sets a positive MaxBlocks. That positive
// bound is the structural paged-KV dependency: without a paged block budget there is no page
// unit to reclaim, so the scheduler behaves exactly as it did before. When armed, the loop
// checks the running set at step boundaries and uses the configured victim rule (most-recent
// by default) until the live block estimate fits. Swap serializes the victim's real KV
// bytes through the model.PagedKV swap blob; recompute drops KV and re-prefills the
// prompt+generated tokens on readmit. In both modes the lane's token stream stays open
// and resumes after readmit.

import (
	"errors"
	"fmt"
	"math"
	"sort"
	"strconv"
	"strings"
	"time"

	"github.com/anthony-chaudhary/fak/internal/abi"
	"github.com/anthony-chaudhary/fak/internal/compute"
	"github.com/anthony-chaudhary/fak/internal/model"
	"github.com/anthony-chaudhary/fak/internal/modelperfobs"
)

const (
	nativePreemptVictimMostRecent     = "most-recent"
	nativePreemptVictimLowestPriority = "lowest-priority"
	nativePreemptVictimCostAware      = "cost-aware"
	nativeKVBMDefaultPinTTL           = time.Minute
)

// NativePreemptionMode selects how the scheduler releases a victim's KV under pressure.
type NativePreemptionMode uint8

const (
	// NativePreemptSwap snapshots the victim's KV into paged blocks, serializes those blocks
	// to host bytes, and restores them on readmit.
	NativePreemptSwap NativePreemptionMode = iota
	// NativePreemptRecompute drops the victim's KV and replays prompt+generated tokens on
	// readmit to rebuild the same cache state.
	NativePreemptRecompute
	// NativePreemptGPUDirectSwap executes zero-copy GPU Direct NVMe swap.
	NativePreemptGPUDirectSwap NativePreemptionMode = 2
)

// NativePreemptionVictimRule selects which running lane is swapped/recomputed when
// the native scheduler's paged-KV block budget is exceeded.
type NativePreemptionVictimRule uint8

const (
	// NativePreemptVictimMostRecent preserves the pre-#2239 behavior: preempt the newest
	// running lane first.
	NativePreemptVictimMostRecent NativePreemptionVictimRule = 0
	// NativePreemptVictimLowestPriority chooses the largest submit priority,
	// then the latest arrival. Lower priority values are more important.
	NativePreemptVictimLowestPriority NativePreemptionVictimRule = 1
	// NativePreemptVictimCostAware uses compute.PickEvictionVictim over scheduler-local
	// KVBM hints. Metric code 1 is already used by the gateway preemptor for
	// lowest-priority, so native cost-aware is exported as 2.
	NativePreemptVictimCostAware NativePreemptionVictimRule = 2
)

func (r NativePreemptionVictimRule) String() string {
	switch r {
	case NativePreemptVictimLowestPriority:
		return nativePreemptVictimLowestPriority
	case NativePreemptVictimCostAware:
		return nativePreemptVictimCostAware
	default:
		return nativePreemptVictimMostRecent
	}
}

// NativePreemptionPolicy arms the scheduler's paged-KV block pressure path.
type NativePreemptionPolicy struct {
	Mode        NativePreemptionMode
	VictimRule  NativePreemptionVictimRule
	MaxBlocks   int // <=0 disables preemption; positive means a paged-KV block budget exists
	BlockTokens int // tokens per paged-KV block; <=0 defaults to 16
	// DemoteBeforeDrop enables consulting PlanKVDemotion so a span spills to host rather than drops
	// when the tier's restore cost undercuts full re-prefill (#3414, epic #2236).
	DemoteBeforeDrop       bool
	TierRestoreCostPerByte float64
	RecomputeCostPerToken  float64
	// UsageLedgerPath is the declared, reversible JSONL target for Qwen hybrid
	// swap codec invocations. Empty disables the writer without a default path.
	UsageLedgerPath  string
	GPUDirectSwapper *model.Qwen38GPUDirectSwapper
}

// NativePreemptionStats is the scheduler-local cumulative preemption witness.
type NativePreemptionStats struct {
	HostSwapBytes          int64 // retained serialized backing storage; not process RSS
	HostSwapLimitBytes     int64 // zero means unlimited
	HostSwapRefusals       int64
	PreemptedLogitsBytes   int64 // separate from the serialized-KV bound
	Running                int
	UsedBlocks             int
	SwappedOut             int
	MaxBlocks              int
	MaxPreemptRounds       int64
	Preemptions            int64
	SwapPreemptions        int64
	RecomputeCount         int64
	SwapBytes              int64
	Readmitted             int64
	SwapRestoredBytes      int64
	GPUDirectSwaps         int64
	GPUDirectBytes         int64
	GPUDirectRestored      int64
	GPUDirectStagingCopies int // strictly 0
	PagedMisuseReleases    int64
	VictimReason           string
	VictimRule             NativePreemptionVictimRule
	CostAwareVictims       int64
	PinnedSkipped          int64
	ExpiredPins            int64
	LastVictimCost         float64
	LastVictimTokens       int
	LastVictimBlocks       int
	LastVictimHits         int
	LastCandidates         int
	LastPinned             int
	LastExpiredPins        int
}

// SetKVPreemptionPolicy configures the scheduler's opt-in paged-KV preemption path. It is
// intended to be set before first Admit; changing it live is safe but only affects future loop
// iterations.
func (s *NativeScheduler) SetKVPreemptionPolicy(p NativePreemptionPolicy) {
	if p.BlockTokens <= 0 {
		p.BlockTokens = 16
	}
	switch p.Mode {
	case NativePreemptSwap, NativePreemptRecompute, NativePreemptGPUDirectSwap:
	default:
		p.Mode = NativePreemptSwap
	}
	switch p.VictimRule {
	case NativePreemptVictimMostRecent, NativePreemptVictimLowestPriority, NativePreemptVictimCostAware:
	default:
		p.VictimRule = NativePreemptVictimMostRecent
	}
	s.mu.Lock()
	s.preemption = p
	s.mu.Unlock()
	s.signal()
}

// ErrNativeHostSwapCapacity reports a selected swap that cannot fit the explicit
// host-KV retention bound. Like other preemption errors it ends that request;
// it does not silently select recompute or promise a later retry.
var ErrNativeHostSwapCapacity = errors.New("modelengine: native host swap byte capacity exhausted")

// SetKVHostSwapByteLimit configures the ordinary engine's scheduler. Zero keeps
// unlimited retention. A negative value or live shrink below current ownership
// is refused without changing the old limit.
func (e *Engine) SetKVHostSwapByteLimit(limit int64) error {
	if e == nil || limit < 0 {
		return fmt.Errorf("modelengine: invalid native host swap byte limit %d", limit)
	}
	return e.nativeScheduler().SetKVHostSwapByteLimit(limit)
}

func (s *NativeScheduler) SetKVHostSwapByteLimit(limit int64) error {
	if s == nil || limit < 0 {
		return fmt.Errorf("modelengine: invalid native host swap byte limit %d", limit)
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	held, _ := s.hostSwapUsageLocked()
	if limit > 0 && held > limit {
		return fmt.Errorf("%w: retained=%d limit=%d", ErrNativeHostSwapCapacity, held, limit)
	}
	s.hostSwapLimitBytes = limit
	return nil
}

func nativeHostByteSum(total, count int64) int64 {
	if count < 0 || total > math.MaxInt64-count {
		return math.MaxInt64
	}
	return total + count
}

// Ownership is the queued lane's backing slice, not a duplicate mutable ledger.
// The scheduler mutex serializes reservation, serialization and publication;
// removal/clear on readmit, failure or cancellation releases the same owner.
func (s *NativeScheduler) hostSwapUsageLocked() (blobs, logits int64) {
	for _, lane := range s.preempted {
		if lane == nil {
			continue
		}
		blobs = nativeHostByteSum(blobs, int64(cap(lane.hostKV)))
		n := int64(cap(lane.savedLogits))
		if n > math.MaxInt64/4 {
			logits = math.MaxInt64
		} else {
			logits = nativeHostByteSum(logits, n*4)
		}
	}
	return blobs, logits
}

// KVPreemptionStats returns a point-in-time view of the scheduler's pressure path.
func (s *NativeScheduler) KVPreemptionStats() NativePreemptionStats {
	s.mu.Lock()
	defer s.mu.Unlock()
	st := s.preemptStats
	st.Running = s.runningKVLanesLocked()
	st.UsedBlocks = s.usedKVBlocksLocked()
	st.SwappedOut = len(s.preempted)
	st.MaxBlocks = s.preemption.MaxBlocks
	st.HostSwapBytes, st.PreemptedLogitsBytes = s.hostSwapUsageLocked()
	st.HostSwapLimitBytes = s.hostSwapLimitBytes
	st.MaxPreemptRounds = s.maxPreemptRoundsLocked()
	st.VictimRule = s.preemption.VictimRule
	return st
}

func (s *NativeScheduler) runningKVLanesLocked() int {
	n := 0
	for _, ln := range s.lanes {
		if ln != nil && !ln.terminal && ln.sess != nil {
			n++
		}
	}
	return n
}

// WriteKVPreemptionMetrics renders the live native scheduler's #31 counters in the same
// fak_sched_preempt_* family the gateway preemptor exposes, so /metrics reports the actual
// scheduler preemptions when fak serve attaches this scheduler as the metric writer.
func (s *NativeScheduler) WriteKVPreemptionMetrics(b *strings.Builder) {
	if s == nil || b == nil {
		return
	}
	writeNativePreemptionMetrics(b, s.KVPreemptionStats())
}

func writeNativePreemptionMetrics(b *strings.Builder, st NativePreemptionStats) {
	const p = "fak_sched_preempt_"
	writeNativeHelpType(b, p+"host_swap_bytes", "Retained serialized host-KV backing bytes; excludes logits, staging and RSS overhead.", "gauge")
	fmt.Fprintf(b, "%shost_swap_bytes %d\n", p, st.HostSwapBytes)
	writeNativeHelpType(b, p+"host_swap_limit_bytes", "Explicit serialized host-KV retention limit (0 = unlimited).", "gauge")
	fmt.Fprintf(b, "%shost_swap_limit_bytes %d\n", p, st.HostSwapLimitBytes)
	writeNativeHelpType(b, p+"saved_logits_bytes", "Retained preempted-lane logit backing bytes, outside the host-KV limit.", "gauge")
	fmt.Fprintf(b, "%ssaved_logits_bytes %d\n", p, st.PreemptedLogitsBytes)
	writeNativeCounter(b, p+"host_swap_refused_total", "Host swaps refused before staging because the retained-byte limit cannot fit.", st.HostSwapRefusals)
	writeNativeHelpType(b, p+"running", "Sequences currently running (holding KV blocks) under the preemptor.", "gauge")
	fmt.Fprintf(b, "%srunning %d\n", p, st.Running)
	writeNativeHelpType(b, p+"used_blocks", "KV blocks currently held by the running set.", "gauge")
	fmt.Fprintf(b, "%sused_blocks %d\n", p, st.UsedBlocks)
	writeNativeHelpType(b, p+"max_blocks", "Configured paged-KV block capacity (0 = no paged pool; preemption disarmed).", "gauge")
	fmt.Fprintf(b, "%smax_blocks %d\n", p, st.MaxBlocks)
	writeNativeHelpType(b, p+"swapped_out", "Sequences currently swapped/awaiting readmit (preempted).", "gauge")
	fmt.Fprintf(b, "%sswapped_out %d\n", p, st.SwappedOut)
	writeNativeHelpType(b, p+"victim_rule", "Active victim-selection rule (0=most-recent, 1=lowest-priority, 2=cost-aware).", "gauge")
	fmt.Fprintf(b, "%svictim_rule %d\n", p, nativePreemptVictimRuleCode(st.VictimRule, st.VictimReason))
	writeNativeHelpType(b, p+"last_candidates", "Candidate lanes considered by the last victim-selection pass.", "gauge")
	fmt.Fprintf(b, "%slast_candidates %d\n", p, st.LastCandidates)
	writeNativeHelpType(b, p+"last_pinned", "Pinned candidate lanes skipped by the last victim-selection pass.", "gauge")
	fmt.Fprintf(b, "%slast_pinned %d\n", p, st.LastPinned)
	writeNativeHelpType(b, p+"last_expired_pins", "Pinned candidate lanes whose TTL had expired in the last victim-selection pass.", "gauge")
	fmt.Fprintf(b, "%slast_expired_pins %d\n", p, st.LastExpiredPins)
	writeNativeHelpType(b, p+"last_victim_cost", "Cost-aware score of the last selected victim; 0 when no cost-aware victim has been selected.", "gauge")
	fmt.Fprintf(b, "%slast_victim_cost %g\n", p, st.LastVictimCost)
	writeNativeHelpType(b, p+"max_wait_rounds", "Oldest current victim's age in readmit rounds (starvation visibility).", "gauge")
	fmt.Fprintf(b, "%smax_wait_rounds %d\n", p, st.MaxPreemptRounds)
	writeNativeCounter(b, p+"total", "Sequences preempted under KV-block exhaustion.", st.Preemptions)
	writeNativeCounter(b, p+"cost_aware_total", "Sequences preempted by the cost-aware KVBM victim picker.", st.CostAwareVictims)
	writeNativeCounter(b, p+"pinned_skipped_total", "Pinned lanes skipped by the cost-aware KVBM victim picker.", st.PinnedSkipped)
	writeNativeCounter(b, p+"pin_expired_total", "Pinned lanes whose KVBM pin TTL had expired when considered by the cost-aware victim picker.", st.ExpiredPins)
	writeNativeCounter(b, p+"swap_total", "Preemptions taken via KV swap-to-host.", st.SwapPreemptions)
	writeNativeCounter(b, p+"recompute_total", "Preemptions taken via drop-and-recompute.", st.RecomputeCount)
	writeNativeCounter(b, p+"gpudirect_swap_total", "Preemptions taken via GPU Direct NVMe swap.", st.GPUDirectSwaps)
	writeNativeCounter(b, p+"swap_bytes_total", "KV bytes swapped out to host DRAM.", st.SwapBytes)
	writeNativeCounter(b, p+"gpudirect_bytes_total", "KV bytes swapped out via GPU Direct NVMe.", st.GPUDirectBytes)
	writeNativeCounter(b, p+"readmitted_total", "Preempted sequences readmitted to the running set.", st.Readmitted)
	writeNativeCounter(b, p+"swap_restored_bytes_total", "KV bytes restored from host DRAM on readmit.", st.SwapRestoredBytes)
	writeNativeCounter(b, p+"gpudirect_restored_bytes_total", "KV bytes restored via GPU Direct NVMe on readmit.", st.GPUDirectRestored)
	writeNativeCounter(b, p+"paged_misuse_releases_total", "Ignored paged-KV releases of a free or out-of-range block on the swap path.", st.PagedMisuseReleases)
	writeNativeHelpType(b, p+"gpudirect_staging_copies", "Host DRAM staging bounce copies incurred by GPU Direct (strictly 0).", "gauge")
	fmt.Fprintf(b, "%sgpudirect_staging_copies %d\n", p, st.GPUDirectStagingCopies)
}

func writeNativeHelpType(b *strings.Builder, name, help, typ string) {
	fmt.Fprintf(b, "# HELP %s %s\n# TYPE %s %s\n", name, help, name, typ)
}

func writeNativeCounter(b *strings.Builder, name, help string, v int64) {
	writeNativeHelpType(b, name, help, "counter")
	fmt.Fprintf(b, "%s %d\n", name, v)
}

func nativePreemptVictimRuleCode(rule NativePreemptionVictimRule, reason string) int {
	switch rule {
	case NativePreemptVictimLowestPriority:
		return int(NativePreemptVictimLowestPriority)
	case NativePreemptVictimCostAware:
		return int(NativePreemptVictimCostAware)
	case NativePreemptVictimMostRecent:
		return 0
	}
	switch reason {
	case "", nativePreemptVictimMostRecent:
		return int(NativePreemptVictimMostRecent)
	case nativePreemptVictimLowestPriority:
		return int(NativePreemptVictimLowestPriority)
	case nativePreemptVictimCostAware:
		return int(NativePreemptVictimCostAware)
	default:
		return -1
	}
}

func (s *NativeScheduler) maxPreemptRoundsLocked() int64 {
	var oldest int64
	for _, ln := range s.preempted {
		if w := s.preemptRound - ln.preemptRound; w > oldest {
			oldest = w
		}
	}
	return oldest
}

func (s *NativeScheduler) preemptionEnabledLocked() bool {
	return s.preemption.MaxBlocks > 0
}

func (s *NativeScheduler) blockTokensLocked() int {
	if s.preemption.BlockTokens > 0 {
		return s.preemption.BlockTokens
	}
	return 16
}

func (s *NativeScheduler) laneKVBlocksLocked(ln *schedLane) int {
	if ln == nil {
		return 0
	}
	tokens := ln.promptLen + ln.emitted
	if ln.sess != nil && ln.sess.Cache != nil && ln.sess.Cache.Len() > tokens {
		tokens = ln.sess.Cache.Len()
	}
	if tokens <= 0 {
		return 0
	}
	bt := s.blockTokensLocked()
	return (tokens + bt - 1) / bt
}

func (s *NativeScheduler) usedKVBlocksLocked() int {
	used := 0
	for _, ln := range s.lanes {
		if !ln.terminal {
			used += s.laneKVBlocksLocked(ln)
		}
	}
	return used
}

func (s *NativeScheduler) dropCanceledPreemptedLocked() {
	if len(s.preempted) == 0 {
		return
	}
	kept := s.preempted[:0]
	for _, ln := range s.preempted {
		if ln.ctx.Err() != nil {
			if ln.gpuDirectKV != nil && s.preemption.GPUDirectSwapper != nil {
				s.preemption.GPUDirectSwapper.FreeDescriptor(ln.gpuDirectKV)
			}
			ln.gpuDirectKV = nil
			ln.hostKV = nil
			ln.savedLogits = nil
			ln.finish(nil, ln.ctx.Err())
			continue
		}
		kept = append(kept, ln)
	}
	clear(s.preempted[len(kept):])
	s.preempted = kept
}

func (s *NativeScheduler) readmitPreemptedLocked() {
	if !s.preemptionEnabledLocked() || len(s.preempted) == 0 {
		return
	}
	s.preemptRound++
	sort.SliceStable(s.preempted, func(i, j int) bool {
		if s.preempted[i].preemptRound != s.preempted[j].preemptRound {
			return s.preempted[i].preemptRound < s.preempted[j].preemptRound
		}
		return s.preempted[i].seqNo < s.preempted[j].seqNo
	})

	kept := s.preempted[:0]
	blocked := false
	for _, ln := range s.preempted {
		need := s.laneKVBlocksLocked(ln)
		maxRun := s.effectiveMaxRunningLocked()
		if blocked || (maxRun > 0 && len(s.lanes) >= maxRun) {
			blocked = true
			kept = append(kept, ln)
			continue
		}
		used := s.usedKVBlocksLocked()
		if used > 0 && used+need > s.preemption.MaxBlocks {
			blocked = true
			kept = append(kept, ln)
			continue
		}
		if err := s.restorePreemptedLaneLocked(ln); err != nil {
			if ln.gpuDirectKV != nil && s.preemption.GPUDirectSwapper != nil {
				s.preemption.GPUDirectSwapper.FreeDescriptor(ln.gpuDirectKV)
			}
			ln.gpuDirectKV = nil
			ln.hostKV = nil
			ln.savedLogits = nil
			ln.finish(nil, err)
			continue
		}
		s.lanes = append(s.lanes, ln)
		s.preemptStats.Readmitted++
	}
	s.preempted = append([]*schedLane(nil), kept...)
}

func (s *NativeScheduler) restorePreemptedLaneLocked(ln *schedLane) error {
	if ln.gpuDirectKV != nil || ln.preemptMode == NativePreemptGPUDirectSwap {
		if s.preemption.GPUDirectSwapper == nil {
			return fmt.Errorf("modelengine: cannot restore gpudirect swap without GPUDirectSwapper")
		}
		cache, err := s.preemption.GPUDirectSwapper.SwapInDirect(ln.gpuDirectKV)
		if err != nil {
			return err
		}
		candidate := s.sessionFromCache(cache, ln.q4k)
		history := make([]int, 0, len(ln.prompt)+len(ln.gen))
		history = append(history, ln.prompt...)
		history = append(history, ln.gen...)
		if _, err := candidate.RestoreTokenLineage(history); err != nil {
			candidate.Close()
			return fmt.Errorf("modelengine: restore gpudirect swap token lineage: %w", err)
		}
		ln.sess = candidate
		ln.logits = copyF32(ln.savedLogits)
		s.preemptStats.GPUDirectRestored += int64(ln.gpuDirectKV.TotalBytes())
		s.preemption.GPUDirectSwapper.FreeDescriptor(ln.gpuDirectKV)
		ln.gpuDirectKV = nil
		ln.savedLogits = nil
		ln.hostKV = nil
		return nil
	}

	switch ln.preemptMode {
	case NativePreemptRecompute:
		sess := s.newLaneSession(ln.q4k, NativeSessionRestored)
		history := make([]int, 0, len(ln.prompt)+len(ln.gen))
		history = append(history, ln.prompt...)
		history = append(history, ln.gen...)
		var replayWall time.Duration
		ln.logits = copyF32(RunWithOp(s.coupler, OpPrefill, func() []float32 {
			started := time.Now()
			logits := sess.Prefill(history)
			replayWall = time.Since(started)
			return logits
		}))
		ln.sess = sess
		if len(ln.logits) > 0 && ln.preemptedResidentTokens > 0 && replayWall > 0 {
			ln.preemptReplay.count++
			ln.preemptReplay.replayedTokens += len(history)
			ln.preemptReplay.residentTokens += min(ln.preemptedResidentTokens, len(history))
			ln.preemptReplay.wall += replayWall
		}
		ln.preemptedResidentTokens = 0
	case NativePreemptSwap:
		var cache *model.KVCache
		qwenHybrid := s.m.Cfg.IsQwen35Hybrid()
		if qwenHybrid {
			var err error
			cache, err = model.QwenHybridKVCacheFromHost(s.m.Cfg, ln.hostKV)
			if err != nil {
				_ = s.recordQwenSwapUsage(modelperfobs.QwenSwapDirectionIn, modelperfobs.QwenSwapOutcomeError, modelperfobs.QwenSwapResultRefused, len(ln.hostKV))
				return err
			}
		} else {
			pool := model.NewPagedKVPoolWithRaw(s.m.Cfg, s.blockTokensLocked())
			defer s.accruePagedMisuseLocked(pool)
			seq, err := pool.RestoreFromHost(ln.hostKV)
			if err != nil {
				return err
			}
			var reads model.PagedReadWindow
			cache, reads = seq.ToKVCacheWithPageReads(s.m.Cfg)
			ln.restoreReads.add(reads)
			seq.Free()
		}
		candidate := s.sessionFromCache(cache, ln.q4k)
		if qwenHybrid {
			history := make([]int, 0, len(ln.prompt)+len(ln.gen))
			history = append(history, ln.prompt...)
			history = append(history, ln.gen...)
			if _, err := candidate.RestoreTokenLineage(history); err != nil {
				candidate.Close()
				operationErr := fmt.Errorf("modelengine: restore Qwen swap token lineage: %w", err)
				_ = s.recordQwenSwapUsage(modelperfobs.QwenSwapDirectionIn, modelperfobs.QwenSwapOutcomeSuccess, modelperfobs.QwenSwapResultRefused, len(ln.hostKV))
				return operationErr
			}
			_ = s.recordQwenSwapUsage(modelperfobs.QwenSwapDirectionIn, modelperfobs.QwenSwapOutcomeSuccess, modelperfobs.QwenSwapResultCommitted, len(ln.hostKV))
		}
		ln.sess = candidate
		ln.logits = copyF32(ln.savedLogits)
		s.preemptStats.SwapRestoredBytes += int64(len(ln.hostKV))
	default:
		return fmt.Errorf("modelengine: unknown native preemption mode %d", ln.preemptMode)
	}
	ln.hostKV = nil
	ln.savedLogits = nil
	return nil
}

type nativePreemptReplayObservation struct {
	count          int
	replayedTokens int
	residentTokens int
	wall           time.Duration
}

func (o nativePreemptReplayObservation) addResultMetadata(res *abi.Result) {
	if o.count == 0 || res == nil || res.Status != abi.StatusOK {
		return
	}
	if res.Meta == nil {
		res.Meta = make(map[string]string, 4)
	}
	res.Meta["kv_recompute_replays"] = strconv.Itoa(o.count)
	res.Meta["kv_recompute_input_tokens"] = strconv.Itoa(o.replayedTokens)
	res.Meta["kv_recompute_resident_tokens"] = strconv.Itoa(o.residentTokens)
	res.Meta["kv_recompute_wall_ns"] = strconv.FormatInt(o.wall.Nanoseconds(), 10)
}

func (s *NativeScheduler) enforcePreemptionLocked() {
	if !s.preemptionEnabledLocked() {
		return
	}
	for s.usedKVBlocksLocked() > s.preemption.MaxBlocks {
		idx := s.preemptibleLaneLocked()
		if idx < 0 {
			return
		}
		ln := s.lanes[idx]
		if err := s.preemptLaneLocked(ln); err != nil {
			ln.finish(nil, err)
		}
		s.lanes = append(s.lanes[:idx], s.lanes[idx+1:]...)
	}
}

func (s *NativeScheduler) preemptibleLaneLocked() int {
	switch s.preemption.VictimRule {
	case NativePreemptVictimLowestPriority:
		return s.lowestPriorityPreemptibleLaneLocked()
	case NativePreemptVictimCostAware:
		return s.costAwarePreemptibleLaneLocked()
	default:
		return s.mostRecentPreemptibleLaneLocked()
	}
}

// lowestPriorityPreemptibleLaneLocked adapts vLLM's max(priority, arrival_time)
// victim rule (vllm/v1/core/sched/scheduler.py:735-741@975dca5, Apache-2.0).
// Only resident decode lanes outside model execution are eligible; an active
// KVBM pin protects a lane regardless of its submitted priority.
func (s *NativeScheduler) lowestPriorityPreemptibleLaneLocked() int {
	if len(s.lanes) <= 1 {
		return -1
	}
	best := -1
	now := time.Now()
	for i, ln := range s.lanes {
		if ln == nil || ln.terminal || ln.ctx.Err() != nil || ln.sess == nil ||
			ln.state != schedLaneDecode || ln.inflightSess != nil || ln.sess == ln.statsSess || ln.kvPinActive(now) {
			continue
		}
		if best < 0 || ln.priority > s.lanes[best].priority ||
			(ln.priority == s.lanes[best].priority && (ln.seqNo > s.lanes[best].seqNo ||
				(ln.seqNo == s.lanes[best].seqNo && ln.tool < s.lanes[best].tool))) {
			best = i
		}
	}
	return best
}

func (s *NativeScheduler) mostRecentPreemptibleLaneLocked() int {
	if len(s.lanes) <= 1 {
		return -1
	}
	best := -1
	var bestSeq int64
	for i, ln := range s.lanes {
		if ln == nil || ln.terminal || ln.ctx.Err() != nil || ln.sess == nil {
			continue
		}
		if best < 0 || ln.seqNo > bestSeq || (ln.seqNo == bestSeq && ln.tool < s.lanes[best].tool) {
			best = i
			bestSeq = ln.seqNo
		}
	}
	return best
}

func (s *NativeScheduler) costAwarePreemptibleLaneLocked() int {
	if len(s.lanes) <= 1 {
		return -1
	}
	spans := make([]compute.KVSpanStats, 0, len(s.lanes))
	laneIndexes := make([]int, 0, len(s.lanes))
	pinned, expired := 0, 0
	now := time.Now()
	for i, ln := range s.lanes {
		stats, ok := s.laneKVCostStatsLockedAt(ln, now)
		if !ok {
			continue
		}
		if stats.Pinned {
			pinned++
		} else if ln.kvPinExpired(now) {
			expired++
		}
		spans = append(spans, stats)
		laneIndexes = append(laneIndexes, i)
	}
	s.preemptStats.LastCandidates = len(spans)
	s.preemptStats.LastPinned = pinned
	s.preemptStats.LastExpiredPins = expired
	s.preemptStats.PinnedSkipped += int64(pinned)
	s.preemptStats.ExpiredPins += int64(expired)
	victim := compute.PickEvictionVictim(spans)
	if victim < 0 {
		return -1
	}
	stats := spans[victim]
	s.preemptStats.LastVictimCost = compute.KVEvictionCost(stats)
	s.preemptStats.LastVictimTokens = stats.Tokens
	s.preemptStats.LastVictimBlocks = blocksFromStats(stats, s.blockTokensLocked())
	s.preemptStats.LastVictimHits = stats.Hits
	return laneIndexes[victim]
}

func (s *NativeScheduler) laneKVCostStatsLockedAt(ln *schedLane, now time.Time) (compute.KVSpanStats, bool) {
	if ln == nil || ln.terminal || ln.ctx.Err() != nil || ln.sess == nil {
		return compute.KVSpanStats{}, false
	}
	tokens := ln.promptLen + ln.emitted
	if ln.sess.Cache != nil && ln.sess.Cache.Len() > tokens {
		tokens = ln.sess.Cache.Len()
	}
	if tokens <= 0 {
		return compute.KVSpanStats{}, false
	}
	blocks := (tokens + s.blockTokensLocked() - 1) / s.blockTokensLocked()
	return compute.KVSpanStats{
		Tokens:   tokens,
		Bytes:    int64(blocks * s.blockTokensLocked()),
		Hits:     ln.kvReuseHits,
		LastUsed: uint64(ln.seqNo),
		Pinned:   ln.kvPinActive(now),
	}, true
}

func (ln *schedLane) kvPinActive(now time.Time) bool {
	if ln == nil || !ln.kvPinned {
		return false
	}
	if ln.kvPinUntil.IsZero() {
		return true
	}
	return now.Before(ln.kvPinUntil)
}

func (ln *schedLane) kvPinExpired(now time.Time) bool {
	return ln != nil && ln.kvPinned && !ln.kvPinUntil.IsZero() && !now.Before(ln.kvPinUntil)
}

func blocksFromStats(stats compute.KVSpanStats, blockTokens int) int {
	if blockTokens <= 0 || stats.Tokens <= 0 {
		return 0
	}
	return (stats.Tokens + blockTokens - 1) / blockTokens
}

// nativeSwapBeatsRecompute compares the exact serialized CPU-swap extent with
// the work the recompute arm would actually replay. Comparing per replay token
// avoids overflowing a total-cost multiplication. Unknown, empty, non-finite,
// or non-positive inputs keep recompute; equality also keeps recompute.
func nativeSwapBeatsRecompute(serializedBytes, replayTokens int, tierRestoreCostPerByte, recomputeCostPerToken float64) bool {
	if serializedBytes < 0 || replayTokens <= 0 ||
		!nativePositiveFinite(tierRestoreCostPerByte) || !nativePositiveFinite(recomputeCostPerToken) {
		return false
	}
	restoreCostPerToken := float64(serializedBytes) / float64(replayTokens) * tierRestoreCostPerByte
	return nativePositiveFinite(restoreCostPerToken) && restoreCostPerToken < recomputeCostPerToken
}

func nativePositiveFinite(v float64) bool {
	return v > 0 && !math.IsNaN(v) && !math.IsInf(v, 0)
}

func (s *NativeScheduler) preemptLaneLocked(ln *schedLane) error {
	mode := s.preemption.Mode
	adaptive := mode == NativePreemptRecompute && s.preemption.DemoteBeforeDrop && s.preemption.GPUDirectSwapper == nil &&
		nativePositiveFinite(s.preemption.TierRestoreCostPerByte) && nativePositiveFinite(s.preemption.RecomputeCostPerToken)
	boundedHostSwap := s.preemption.GPUDirectSwapper == nil && s.hostSwapLimitBytes > 0 && (mode == NativePreemptSwap || adaptive)
	hostExtent := 0
	var hostExtentErr error
	if adaptive || boundedHostSwap {
		if ln == nil || ln.sess == nil || ln.sess.Cache == nil {
			hostExtentErr = fmt.Errorf("modelengine: cannot size preempt lane without resident KV")
		} else {
			hostExtent, hostExtentErr = model.KVCacheHostSwapBytes(ln.sess.Cache, s.blockTokensLocked())
		}
	}
	// Adaptive policy starts from recompute. Explicit swap remains forced, and
	// GPU Direct retains its existing descriptor path rather than being priced
	// as the CPU host codec.
	if adaptive && hostExtentErr == nil {
		if nativeSwapBeatsRecompute(
			hostExtent, len(ln.prompt)+len(ln.gen),
			s.preemption.TierRestoreCostPerByte, s.preemption.RecomputeCostPerToken,
		) {
			mode = NativePreemptSwap
		}
	}
	// Adapt vLLM CPUOffloadingManager.prepare_store's capacity-before-allocation
	// rule (bd5bbce6e45e09dbd07ac3e8c394626c059078f7, Apache-2.0).
	// The existing scheduler mutex is the synchronous reservation. A refused
	// store owns nothing and leaves this resident lane intact for error retirement.
	if mode == NativePreemptSwap && boundedHostSwap {
		if hostExtentErr != nil {
			return hostExtentErr
		}
		held, _ := s.hostSwapUsageLocked()
		want := int64(hostExtent)
		if want > s.hostSwapLimitBytes || held > s.hostSwapLimitBytes-want {
			s.preemptStats.HostSwapRefusals++
			if adaptive {
				mode = NativePreemptRecompute
			} else {
				return fmt.Errorf("%w: retained=%d requested=%d limit=%d", ErrNativeHostSwapCapacity, held, want, s.hostSwapLimitBytes)
			}
		}
	}
	ln.preemptMode = mode
	ln.preemptRound = s.preemptRound
	ln.savedLogits = copyF32(ln.logits)
	s.preemptStats.Preemptions++
	s.preemptStats.VictimReason = s.preemption.VictimRule.String()
	if s.preemption.VictimRule == NativePreemptVictimCostAware {
		s.preemptStats.CostAwareVictims++
	}
	switch mode {
	case NativePreemptRecompute:
		s.preemptStats.RecomputeCount++
		if ln.emitted > 0 && ln.sess != nil && ln.sess.Cache != nil {
			ln.preemptedResidentTokens = ln.sess.Cache.Len()
		}
	case NativePreemptGPUDirectSwap:
		if ln.sess == nil || ln.sess.Cache == nil {
			return fmt.Errorf("modelengine: cannot gpudirect swap preempt lane without resident KV")
		}
		if s.preemption.GPUDirectSwapper != nil {
			desc, err := s.preemption.GPUDirectSwapper.SwapOutDirect(ln.sess.Cache, fmt.Sprintf("lane-%d", ln.seqNo))
			if err != nil {
				return err
			}
			ln.gpuDirectKV = desc
			ln.hostKV = nil
			s.preemptStats.GPUDirectSwaps++
			s.preemptStats.GPUDirectBytes += int64(desc.TotalBytes())
		} else {
			return fmt.Errorf("modelengine: gpudirect swapper is nil")
		}
	case NativePreemptSwap:
		if ln.sess == nil || ln.sess.Cache == nil {
			return fmt.Errorf("modelengine: cannot swap preempt lane without resident KV")
		}
		if s.preemption.GPUDirectSwapper != nil {
			desc, err := s.preemption.GPUDirectSwapper.SwapOutDirect(ln.sess.Cache, fmt.Sprintf("lane-%d", ln.seqNo))
			if err != nil {
				return err
			}
			ln.gpuDirectKV = desc
			ln.hostKV = nil
			s.preemptStats.GPUDirectSwaps++
			s.preemptStats.GPUDirectBytes += int64(desc.TotalBytes())
		} else {
			var blob []byte
			var err error
			qwenHybrid := s.m.Cfg.IsQwen35Hybrid()
			if qwenHybrid {
				blob, err = model.QwenHybridKVCacheToHost(ln.sess.Cache, s.blockTokensLocked())
			} else {
				pool := model.NewPagedKVPoolWithRaw(s.m.Cfg, s.blockTokensLocked())
				defer s.accruePagedMisuseLocked(pool)
				seq, pageErr := model.KVCacheToPaged(pool, ln.sess.Cache)
				if pageErr != nil {
					return pageErr
				}
				blob, err = seq.SwapToHost()
				seq.Free()
			}
			if err != nil {
				if qwenHybrid {
					_ = s.recordQwenSwapUsage(modelperfobs.QwenSwapDirectionOut, modelperfobs.QwenSwapOutcomeError, modelperfobs.QwenSwapResultRefused, 0)
				}
				return err
			}
			// Both codecs allocate an exact-sized owned slice. Refuse a future
			// codec drift rather than charging len while retaining a larger cap.
			if s.hostSwapLimitBytes > 0 && (len(blob) != hostExtent || cap(blob) != hostExtent) {
				return fmt.Errorf("modelengine: host swap extent changed: planned=%d len=%d cap=%d", hostExtent, len(blob), cap(blob))
			}
			ln.hostKV = blob
			if qwenHybrid {
				_ = s.recordQwenSwapUsage(modelperfobs.QwenSwapDirectionOut, modelperfobs.QwenSwapOutcomeSuccess, modelperfobs.QwenSwapResultCommitted, len(blob))
			}
			s.preemptStats.SwapPreemptions++
			s.preemptStats.SwapBytes += int64(len(blob))
		}
	default:
		return fmt.Errorf("modelengine: unknown native preemption mode %d", s.preemption.Mode)
	}
	// Snapshot/recompute state now owns readmission. Retire the old holder
	// through the scheduler so its radix prefix lease is released as well.
	s.closeLaneSession(ln.sess)
	ln.sess = nil
	s.preempted = append(s.preempted, ln)
	return nil
}

func (s *NativeScheduler) accruePagedMisuseLocked(pool *model.PagedKVPool) {
	s.preemptStats.PagedMisuseReleases += int64(pool.MisuseReleases())
}

func (s *NativeScheduler) recordQwenSwapUsage(direction, outcome, result string, bytes int) error {
	return modelperfobs.AppendQwenSwapUsage(s.preemption.UsageLedgerPath, modelperfobs.QwenSwapUsageRow{
		Schema: modelperfobs.QwenSwapUsageSchema, ObservedAt: time.Now().UTC(), Version: modelperfobs.QwenSwapCodecVersion,
		Direction: direction, Outcome: outcome, Result: result, Bytes: int64(bytes),
	})
}

func (s *NativeScheduler) newLaneSession(q4k bool, lifecycle NativeSessionLifecycle) *model.Session {
	sess := s.m.NewSession()
	if q4k {
		sess.Quant = false
		sess.Q4K = true
		sess.MetalQ4K = s.metalQ4K
		sess.Q4KGateUpOutputSlab = s.q4kGateUpOutputSlab
	}
	if s.sessionProfiler != nil {
		sess.PhaseProfiler = s.sessionProfiler(lifecycle)
	}
	// Read without mu: this path may already hold it (restorePreemptedLaneLocked),
	// and the decorator is fixed before the first Admit, like sessionProfiler.
	if decorator := s.sessionDecorator; decorator != nil {
		decorator(sess)
	}
	return sess
}

func nativeKVBMHintsFromMeta(meta map[string]string) (reuseHits int, pinned bool, pinUntil time.Time) {
	return nativeKVBMHintsFromMetaAt(meta, time.Now())
}

func nativeKVBMHintsFromMetaAt(meta map[string]string, now time.Time) (reuseHits int, pinned bool, pinUntil time.Time) {
	reuseHits = nonNegativeMetaInt(meta, "kv_reuse_hits", "kv.reuse_hits")
	pinned = metaBool(meta, "kv_pin", "kv.pin", "kv_preempt_pin", "kv.preempt_pin")
	if !pinned {
		return reuseHits, false, time.Time{}
	}
	ttl := nativeKVBMDefaultPinTTL
	if ttlMS := nonNegativeMetaInt(meta, "kv_pin_ttl_ms", "kv.pin_ttl_ms", "kv_preempt_pin_ttl_ms", "kv.preempt_pin_ttl_ms"); ttlMS > 0 {
		ttl = time.Duration(ttlMS) * time.Millisecond
	}
	pinUntil = now.Add(ttl)
	return reuseHits, pinned, pinUntil
}

func nonNegativeMetaInt(meta map[string]string, keys ...string) int {
	for _, key := range keys {
		if raw, ok := meta[key]; ok {
			n, err := strconv.Atoi(strings.TrimSpace(raw))
			if err == nil && n > 0 {
				return n
			}
			return 0
		}
	}
	return 0
}

func metaBool(meta map[string]string, keys ...string) bool {
	for _, key := range keys {
		raw, ok := meta[key]
		if !ok {
			continue
		}
		switch strings.ToLower(strings.TrimSpace(raw)) {
		case "1", "t", "true", "y", "yes", "pin", "pinned":
			return true
		default:
			return false
		}
	}
	return false
}

func (s *NativeScheduler) sessionFromCache(cache *model.KVCache, q4k bool) *model.Session {
	sess := &model.Session{M: s.m, Cache: cache}
	if q4k {
		sess.Quant = false
		sess.Q4K = true
		sess.MetalQ4K = s.metalQ4K
		sess.Q4KGateUpOutputSlab = s.q4kGateUpOutputSlab
	}
	if s.sessionProfiler != nil {
		sess.PhaseProfiler = s.sessionProfiler(NativeSessionRestored)
	}
	return sess
}
