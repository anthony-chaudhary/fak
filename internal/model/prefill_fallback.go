package model

import (
	"errors"
	"fmt"
	"regexp"
	"sort"
	"sync"
	"sync/atomic"
)

var ErrPrefillReplayFallback = errors.New("model: device-only execution refuses scalar token-replay prefill")

const PrefillFallbackOtherReason = "other"

const maxPrefillFallbackReasons = 32

var prefillFallbackReasonName = regexp.MustCompile(`^[a-z][a-z0-9-]{0,63}$`)

var prefillFallbacks struct {
	mu       sync.RWMutex
	byReason map[string]*atomic.Uint64
}

// PrefillFallbackCount is one decline reason's cumulative count.
type PrefillFallbackCount struct {
	Reason string
	Count  uint64
}

func DeclarePrefillFallbackReason(reason string) { prefillFallbackCounter(reason) }

func CountPrefillFallback(reason string) { prefillFallbackCounter(reason).Add(1) }

func prefillFallbackCounter(reason string) *atomic.Uint64 {
	if !prefillFallbackReasonName.MatchString(reason) {
		reason = PrefillFallbackOtherReason
	}
	prefillFallbacks.mu.RLock()
	c := prefillFallbacks.byReason[reason]
	prefillFallbacks.mu.RUnlock()
	if c != nil {
		return c
	}
	prefillFallbacks.mu.Lock()
	defer prefillFallbacks.mu.Unlock()
	if prefillFallbacks.byReason == nil {
		prefillFallbacks.byReason = make(map[string]*atomic.Uint64)
	}
	if c = prefillFallbacks.byReason[reason]; c != nil {
		return c
	}
	if len(prefillFallbacks.byReason) >= maxPrefillFallbackReasons {
		reason = PrefillFallbackOtherReason
		if c = prefillFallbacks.byReason[reason]; c != nil {
			return c
		}
	}
	c = new(atomic.Uint64)
	prefillFallbacks.byReason[reason] = c
	return c
}

var observePrefillFallback = func(reason string) { CountPrefillFallback(reason) }

func (s *Session) notePrefillFallback(status Qwen35SequencePrefillRouteStatus) {
	observePrefillFallback(status.DeclineReason)
	if s == nil || s.executionPolicy != ExecutionPolicyDeviceOnly || s.hostPathBypass != "" {
		return
	}
	s.refuseHostFallbackCause(
		"prefill "+Qwen35SequencePrefillFallbackPath,
		fmt.Errorf("%w: %s", ErrPrefillReplayFallback, status.DeclineReason),
	)
}

// PrefillFallbackCounts returns every declared or fired reason, sorted by reason.
func PrefillFallbackCounts() []PrefillFallbackCount {
	prefillFallbacks.mu.RLock()
	out := make([]PrefillFallbackCount, 0, len(prefillFallbacks.byReason))
	for reason, c := range prefillFallbacks.byReason {
		out = append(out, PrefillFallbackCount{Reason: reason, Count: c.Load()})
	}
	prefillFallbacks.mu.RUnlock()
	sort.Slice(out, func(i, j int) bool { return out[i].Reason < out[j].Reason })
	return out
}
