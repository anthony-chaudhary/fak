package engine

import (
	"fmt"
	"math"
	"math/bits"
	"sync/atomic"
	"time"

	"github.com/anthony-chaudhary/fak/internal/model"
)

// PrefixCacheStats returns the recurrent prefix-cache telemetry and whether the
// cache is enabled for this batcher.
func (cb *ContinuousBatcher) PrefixCacheStats() (RecurrentPrefixCacheStats, bool) {
	cb.mu.Lock()
	cache := cb.prefixCache
	cb.mu.Unlock()
	if cache == nil {
		return RecurrentPrefixCacheStats{}, false
	}
	return cache.Stats(), true
}

// PrefixCacheLen returns the number of retained conversation boundaries, or 0
// when the cache is disabled.
func (cb *ContinuousBatcher) PrefixCacheLen() int {
	cb.mu.Lock()
	cache := cb.prefixCache
	cb.mu.Unlock()
	if cache == nil {
		return 0
	}
	return cache.Len()
}

// Submit enqueues a subagent request into an available slot or waiting queue.
func (cb *ContinuousBatcher) Submit(req *SubagentRequest) (string, error) {
	return cb.submitWithOptions(req, nil, -1)
}

// TryAdmit atomically admits req into an empty slot only when slot capacity and
// MaxKVCacheBytes allow immediate execution; otherwise it fails closed without
// queueing into waitingQueue or mutating batcher counters.
func (cb *ContinuousBatcher) TryAdmit(req *SubagentRequest) (string, error) {
	return cb.submitWithOptions(req, nil, 0)
}

// SubmitBounded behaves like TryAdmit when capacity is available immediately, and
// otherwise queues req only while len(waitingQueue) < maxWaiting and active+queued
// KV reservations stay within MaxKVCacheBytes. A request whose own KV demand
// exceeds MaxKVCacheBytes is refused immediately with ErrBatcherKVOverBudget.
func (cb *ContinuousBatcher) SubmitBounded(req *SubagentRequest, maxWaiting int) (string, error) {
	if maxWaiting < 0 {
		maxWaiting = 0
	}
	return cb.submitWithOptions(req, nil, maxWaiting)
}

// submit lets the owning driver reserve IDs until their handles are drained.
// A non-nil reserved set also retires an accepted ID's old completed lookup;
// public Submit keeps its standalone historical-lookup behavior.
func (cb *ContinuousBatcher) submit(req *SubagentRequest, reserved map[string]struct{}) (string, error) {
	return cb.submitWithOptions(req, reserved, -1)
}

func (cb *ContinuousBatcher) submitWithOptions(req *SubagentRequest, reserved map[string]struct{}, maxWaiting int) (string, error) {
	if req == nil {
		return "", ErrNilRequest
	}
	if req.TargetTokens <= 0 {
		if req.ExecutionDepth > 0 || req.RecurrentLoops > 0 {
			req.TargetTokens = req.effectiveDepth()
		} else {
			return "", ErrInvalidTargetTokens
		}
	}

	cb.mu.Lock()
	defer cb.mu.Unlock()

	if cb.closed {
		return "", ErrBatcherClosed
	}

	sessionID := req.SessionID
	if sessionID != "" {
		if _, exists := reserved[sessionID]; exists {
			return "", ErrSessionAlreadyExists
		}
		if cb.hasPendingSessionLocked(sessionID) {
			return "", ErrSessionAlreadyExists
		}
	}

	// Look for an available empty slot.
	emptyIdx := -1
	for i, slot := range cb.slots {
		if slot.State == SlotStateEmpty {
			emptyIdx = i
			break
		}
	}

	reqBytes := cb.RequiredKVCacheBytes(req)
	if cb.cfg.MaxKVCacheBytes > 0 && reqBytes > cb.cfg.MaxKVCacheBytes {
		return "", ErrBatcherKVOverBudget
	}
	curKV := cb.currentKVCacheBytesLocked()
	kvFitsImmediate := cb.cfg.MaxKVCacheBytes <= 0 || (reqBytes <= cb.cfg.MaxKVCacheBytes && curKV <= cb.cfg.MaxKVCacheBytes-reqBytes)
	canAdmit := emptyIdx != -1 && cb.waitingLenLocked() == 0 && kvFitsImmediate

	if !canAdmit && maxWaiting >= 0 {
		if maxWaiting == 0 {
			if !kvFitsImmediate {
				return "", ErrBatcherKVOverBudget
			}
			return "", ErrBatcherSlotsFull
		}
		if cb.waitingLenLocked() >= maxWaiting {
			return "", ErrBatcherSlotsFull
		}
		if cb.cfg.MaxKVCacheBytes > 0 {
			queuedKV := cb.queuedKVCacheBytesLocked()
			if queuedKV > cb.cfg.MaxKVCacheBytes-curKV || reqBytes > cb.cfg.MaxKVCacheBytes-curKV-queuedKV {
				return "", ErrBatcherKVOverBudget
			}
		}
	}

	if sessionID == "" {
		for {
			id := atomic.AddUint64(&cb.seqCounter, 1)
			sessionID = fmt.Sprintf("subagent-%d", id)
			if _, exists := reserved[sessionID]; exists {
				continue
			}
			if !cb.hasPendingSessionLocked(sessionID) {
				break
			}
		}
		req.SessionID = sessionID
	}

	if reserved != nil {
		// All rejection checks have passed. A queued replacement must not
		// resolve to its predecessor's closed slot while awaiting promotion.
		delete(cb.completedMap, sessionID)
	}

	// Assign the stable submission-order identity only once the request is known
	// to be accepted (past the duplicate-session rejections) and before any
	// queueing decision, so a rejected duplicate does not burn a sequence number
	// while the decode-residency roster (M2) still orders by true submission time
	// even for requests that wait behind capacity.
	cb.uidSeq++
	req.SubmissionSeq = cb.uidSeq

	if canAdmit {
		cb.initSlot(emptyIdx, req)
	} else {
		cb.waitingQueue = append(cb.waitingQueue, req)
	}

	return sessionID, nil
}

func (cb *ContinuousBatcher) hasPendingSession(sessionID string) bool {
	cb.mu.Lock()
	defer cb.mu.Unlock()
	return cb.hasPendingSessionLocked(sessionID)
}

func (cb *ContinuousBatcher) hasPendingSessionLocked(sessionID string) bool {
	if slot := cb.sessionMap[sessionID]; slot != nil && slot.State != SlotStateFinished {
		return true
	}
	for _, req := range cb.waitingSliceLocked() {
		if req.SessionID == sessionID {
			return true
		}
	}
	return false
}

func (cb *ContinuousBatcher) initSlot(index int, req *SubagentRequest) *Slot {
	reqKVBytes := cb.RequiredKVCacheBytes(req)
	depth := req.effectiveDepth()
	targetCap := req.TargetTokens
	if depth > 1 && depth > targetCap {
		targetCap = depth
	}
	slot := &Slot{
		Index:             index,
		SessionID:         req.SessionID,
		State:             SlotStateActiveDecode,
		Request:           req,
		PromptTokens:      append([]int(nil), req.PromptTokens...),
		GeneratedTokens:   make([]int, 0, targetCap),
		TargetTokens:      req.TargetTokens,
		ExecutionDepth:    depth,
		KVCacheStationary: true,
		KVCacheBytes:      reqKVBytes,
		SubmissionSeq:     req.SubmissionSeq,
		AdmittedAt:        time.Now(),
		tokenCh:           make(chan int, targetCap+16),
		doneCh:            make(chan struct{}),
	}

	// GDN recurrent prefix reuse (hybrid models only). model.PrefixSnapshot is the
	// only safe reuse unit for a Gated DeltaNet fold: the linear recurrence is an
	// irreversible fold over the whole prefix, so a whole-prefix boundary captured
	// at the token position that produced it — and carrying the full linear state
	// via KVCache.Clone → linear.clone() plus softmax KV — is the sole
	// mathematically valid reuse unit. Lookup is a take: on a hit ownership of the
	// snapshot transfers here and we prefill only req.PromptTokens[reused:].
	var (
		reused       int
		restored     bool
		restoredSess *model.Session
	)
	if cb.prefixCache != nil && cb.cfg.Model != nil && len(req.PromptTokens) > 0 {
		if matched, snap, hit := cb.prefixCache.Lookup(req.SessionID, req.PromptTokens); hit {
			// Reuse is intentionally host-only: a device session would need a
			// matching Backend, or Restore refuses closed→miss.
			sess := &model.Session{
				M:     cb.cfg.Model,
				Cache: model.NewKVCache(cb.cfg.Model.Cfg),
			}
			if err := snap.Restore(sess); err != nil {
				// A failed restore is a miss, not a hit: release the snapshot and
				// fall back to a full fresh-session prefill.
				snap.Close()
			} else {
				reused = matched
				restored = true
				restoredSess = sess
				// Once-only admission accounting: report this reuse on the next
				// emitted step, not on every step the slot stays resident.
				cb.pendingPrefixHits++
				cb.pendingPrefixReuseTokens += reused
			}
		}
	}

	// A prompt remainder that does not fit one prefill budget takes the chunked path even
	// when the caller did not ask for it: the eager branch below runs the whole remaining
	// prompt through Prefill while cb.mu is held, so concurrent arrivals queue behind each
	// other's prompt forward instead of interleaving. Gating on the remainder keeps short
	// prompts on the single-step eager admit, where deferring would only add a step.
	remainder := len(req.PromptTokens) - reused
	if cb.cfg.PrefillBudget > 0 && remainder > 0 && (remainder > cb.cfg.PrefillBudget || req.ChunkedPrefill) {
		// Budgeted chunked prefill: defer activation. The slot consumes its prompt
		// copy in budget-sized chunks across PREFILL steps, then transitions to
		// SlotStateActiveDecode. Upstream mini-sglang prefill.py:65-151 treats an
		// over-budget prompt as resumable chunks; the in-repo precedent is
		// internal/modelengine/nativesched_prefill.go (PrefillNoLogits for
		// intermediate chunks, Prefill for the final chunk). When a real model is
		// configured the session is built here exactly as the eager branch does,
		// and its KV cache is advanced in lockstep with PrefillPos so no consumed
		// token is ever re-prefilled.
		slot.State = SlotStatePrefilling
		slot.PendingPrompt = append([]int(nil), req.PromptTokens...)
		slot.PrefillPos = 0
		slot.LastToken = 0
		if cb.cfg.Model != nil {
			if restored {
				// The restored session already holds the recurrent fold for the
				// first `reused` tokens; PendingPrompt stays the full prompt so the
				// existing PREFILL arm consumes only the suffix via
				// PendingPrompt[PrefillPos:...].
				slot.sess = restoredSess
				slot.PrefillPos = reused
			} else {
				slot.sess = &model.Session{
					M:     cb.cfg.Model,
					Cache: model.NewKVCache(cb.cfg.Model.Cfg),
				}
			}
		}
		if restored {
			slot.PrefixHits = 1
			slot.PrefixMatchedTokens = reused
		}
		cb.slots[index] = slot
		cb.sessionMap[req.SessionID] = slot
		return slot
	}

	if cb.cfg.Model != nil {
		sess := restoredSess
		if sess == nil {
			sess = &model.Session{
				M:     cb.cfg.Model,
				Cache: model.NewKVCache(cb.cfg.Model.Cfg),
			}
		}
		if len(req.PromptTokens) > 0 {
			if restored && reused >= len(req.PromptTokens) {
				// Strict extend guarantees a remaining suffix, but guard the
				// impossible case rather than call Prefill with an empty slice.
				slot.LastToken = req.PromptTokens[len(req.PromptTokens)-1]
			} else {
				logits := sess.Prefill(req.PromptTokens[reused:])
				slot.LastToken = argmax(logits)
			}
		} else {
			slot.LastToken = 1
		}
		slot.sess = sess
		if restored {
			slot.PrefixHits = 1
			slot.PrefixMatchedTokens = reused
		}
		// Store the boundary this prompt produced so a later turn can extend it.
		cb.retainPrefixLocked(slot)
	} else {
		if len(req.PromptTokens) > 0 {
			slot.LastToken = req.PromptTokens[len(req.PromptTokens)-1]
		} else {
			slot.LastToken = 42 + slot.Index*31
		}
	}

	cb.slots[index] = slot
	cb.sessionMap[req.SessionID] = slot
	return slot
}

// WaitingQueueLength returns number of requests waiting for an open slot.
func (cb *ContinuousBatcher) WaitingQueueLength() int {
	cb.mu.Lock()
	defer cb.mu.Unlock()
	return cb.waitingLenLocked()
}

func (cb *ContinuousBatcher) waitingLenLocked() int {
	return len(cb.waitingQueue) - cb.waitingHead
}

func (cb *ContinuousBatcher) waitingSliceLocked() []*SubagentRequest {
	return cb.waitingQueue[cb.waitingHead:]
}

func (cb *ContinuousBatcher) compactWaitingLocked() {
	if cb.waitingHead == 0 {
		return
	}
	rem := len(cb.waitingQueue) - cb.waitingHead
	if rem == 0 {
		if cap(cb.waitingQueue) > 256 {
			cb.waitingQueue = nil
		} else {
			cb.waitingQueue = cb.waitingQueue[:0]
		}
		cb.waitingHead = 0
		return
	}
	if cb.waitingHead >= 64 && cb.waitingHead*2 >= len(cb.waitingQueue) {
		copy(cb.waitingQueue, cb.waitingQueue[cb.waitingHead:])
		clear(cb.waitingQueue[rem:])
		cb.waitingQueue = cb.waitingQueue[:rem]
		cb.waitingHead = 0
	}
}

// RequiredKVCacheBytes calculates the required KV cache footprint for a request:
// (len(PromptTokens) + TargetTokens) * KVBytesPerToken * ExecutionDepth, or, when
// the model declares a LoopedBlock, KVBytesPerToken scaled by
// LayerVisits(depth)/PhysicalLayers so only the looped block pays per pass.
func (cb *ContinuousBatcher) RequiredKVCacheBytes(req *SubagentRequest) int64 {
	if req == nil {
		return 0
	}
	depth := int64(req.effectiveDepth())
	bpt := req.KVBytesPerToken
	if bpt <= 0 {
		bpt = cb.cfg.KVBytesPerToken
	}
	if bpt <= 0 {
		bpt = 1024
	}
	targetTokens := int64(req.TargetTokens)
	if targetTokens <= 0 || (depth > 1 && targetTokens < depth) {
		targetTokens = depth
	}
	tokens, ok := checkedAddInt64(int64(len(req.PromptTokens)), targetTokens)
	if !ok {
		return math.MaxInt64
	}
	tb, ok := checkedMulInt64(tokens, bpt)
	if !ok {
		return math.MaxInt64
	}
	if shape := cb.cfg.LoopedBlock; shape.Declared() {
		loopVisits, ok := checkedMulInt64(depth, int64(shape.LoopLayers))
		if !ok {
			return math.MaxInt64
		}
		visits, ok := checkedAdd3Int64(int64(shape.PreludeLayers), int64(shape.CodaLayers), loopVisits)
		if !ok {
			return math.MaxInt64
		}
		return mulDivSatInt64(tb, visits, int64(shape.PhysicalLayers()))
	}
	total, ok := checkedMulInt64(tb, depth)
	if !ok {
		return math.MaxInt64
	}
	return total
}

func mulDivSatInt64(a, b, div int64) int64 {
	if a <= 0 || b <= 0 || div <= 0 {
		return 0
	}
	if scaled, ok := checkedMulInt64(a, b); ok {
		return scaled / div
	}
	hi, lo := bits.Mul64(uint64(a), uint64(b))
	if hi >= uint64(div) {
		return math.MaxInt64
	}
	q, _ := bits.Div64(hi, lo, uint64(div))
	if q > math.MaxInt64 {
		return math.MaxInt64
	}
	return int64(q)
}

// CurrentKVCacheBytes returns the total KV cache memory footprint in bytes allocated across active and yielded slots.
func (cb *ContinuousBatcher) CurrentKVCacheBytes() int64 {
	cb.mu.Lock()
	defer cb.mu.Unlock()
	return cb.currentKVCacheBytesLocked()
}

// MaxKVCacheBytes returns the configured maximum KV cache memory capacity in bytes (0 = unconstrained).
func (cb *ContinuousBatcher) MaxKVCacheBytes() int64 {
	return cb.cfg.MaxKVCacheBytes
}

func (cb *ContinuousBatcher) currentKVCacheBytesLocked() int64 {
	var total int64
	for _, s := range cb.slots {
		if s.State == SlotStatePrefilling || s.State == SlotStateActiveDecode || s.State == SlotStateYieldedIO {
			sum, ok := checkedAddInt64(total, s.KVCacheBytes)
			if !ok {
				return math.MaxInt64
			}
			total = sum
		}
	}
	return total
}

func (cb *ContinuousBatcher) queuedKVCacheBytesLocked() int64 {
	var total int64
	for _, q := range cb.waitingSliceLocked() {
		sum, ok := checkedAddInt64(total, cb.RequiredKVCacheBytes(q))
		if !ok {
			return math.MaxInt64
		}
		total = sum
	}
	return total
}

// LoadSnapshot returns a point-in-time view of slot occupancy, waiting queue,
// and KV cache reservations for fail-closed admission and multi-replica routing.
func (cb *ContinuousBatcher) LoadSnapshot() BatcherLoadSnapshot {
	cb.mu.Lock()
	defer cb.mu.Unlock()

	snap := BatcherLoadSnapshot{
		MaxSlots:        len(cb.slots),
		WaitingCount:    cb.waitingLenLocked(),
		MaxKVCacheBytes: cb.cfg.MaxKVCacheBytes,
	}
	for _, s := range cb.slots {
		s.mu.Lock()
		st := s.State
		kv := s.KVCacheBytes
		s.mu.Unlock()
		switch st {
		case SlotStateEmpty:
			snap.EmptySlots++
		case SlotStateActiveDecode:
			snap.ActiveSlots++
			snap.CurrentKVCacheBytes += kv
		case SlotStatePrefilling:
			snap.PrefillingSlots++
			snap.CurrentKVCacheBytes += kv
		case SlotStateYieldedIO:
			snap.YieldedSlots++
			snap.CurrentKVCacheBytes += kv
		case SlotStateFinished:
			// Finished slots awaiting retirement hold no live reservation.
		default:
		}
	}
	snap.QueuedKVCacheBytes = cb.queuedKVCacheBytesLocked()
	return snap
}

func (cb *ContinuousBatcher) tryPromoteWaitingLocked() []string {
	if cb.closed {
		cb.waitingQueue = nil
		cb.waitingHead = 0
		return nil
	}
	if cb.waitingHead >= len(cb.waitingQueue) {
		return nil
	}

	checkKV := cb.cfg.MaxKVCacheBytes > 0
	var curKV int64
	if checkKV {
		curKV = cb.currentKVCacheBytesLocked()
	}

	var promoted []string
	slotIdx := 0
	for cb.waitingHead < len(cb.waitingQueue) {
		for slotIdx < len(cb.slots) && cb.slots[slotIdx].State != SlotStateEmpty {
			slotIdx++
		}
		if slotIdx >= len(cb.slots) {
			break
		}

		req := cb.waitingQueue[cb.waitingHead]
		if checkKV {
			reqBytes := cb.RequiredKVCacheBytes(req)
			if reqBytes > cb.cfg.MaxKVCacheBytes || curKV > cb.cfg.MaxKVCacheBytes-reqBytes {
				break
			}
			if sum, ok := checkedAddInt64(curKV, reqBytes); ok {
				curKV = sum
			} else {
				curKV = math.MaxInt64
			}
		}

		cb.waitingQueue[cb.waitingHead] = nil
		cb.waitingHead++
		cb.initSlot(slotIdx, req)
		slotIdx++
		promoted = append(promoted, req.SessionID)
	}
	cb.compactWaitingLocked()
	return promoted
}

// WaitingQueue returns a shallow copy of the pending subagent requests in the waiting queue.
func (cb *ContinuousBatcher) WaitingQueue() []*SubagentRequest {
	cb.mu.Lock()
	defer cb.mu.Unlock()
	waiting := cb.waitingSliceLocked()
	res := make([]*SubagentRequest, len(waiting))
	copy(res, waiting)
	return res
}
