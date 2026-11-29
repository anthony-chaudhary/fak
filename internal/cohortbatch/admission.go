package cohortbatch

import (
	"fmt"
	"strings"
	"time"
)

// Admission collects a cohort while arrivals keep coming within Gap of each
// other, bounded by MaxWait from the start of collection. A fixed short window
// closes before concurrent HTTP clients finish parsing, tokenizing, and
// templating, splitting one burst into several narrow cohorts.
const (
	DefaultGap                   = 4 * time.Millisecond
	DefaultMaxWait               = 25 * time.Millisecond
	MaxDuration                  = 100 * time.Millisecond
	DefaultHoLBackfillMax        = 2
	DefaultInitialDecodeHeadroom = 512
)

// Clock is injected so admission timing is testable without real sleeps.
type Clock interface {
	Now() time.Time
	// After arms a one-shot timer; stop releases it early.
	After(d time.Duration) (c <-chan time.Time, stop func())
}

// RealClock is the wall-clock Clock implementation backed by the time package.
type RealClock struct{}

func (RealClock) Now() time.Time { return time.Now() }

func (RealClock) After(d time.Duration) (<-chan time.Time, func()) {
	t := time.NewTimer(d)
	return t.C, func() { t.Stop() }
}

// AdmissionConfig controls adaptive burst coalescing for a cohort scheduler.
type AdmissionConfig struct {
	Gap      time.Duration
	MaxWait  time.Duration
	MaxWidth int
	Clock    Clock
}

func (c AdmissionConfig) normalized() AdmissionConfig {
	if c.Clock == nil {
		c.Clock = RealClock{}
	}
	if c.MaxWidth <= 0 {
		c.MaxWidth = 1
	}
	return c
}

// ParseDurationBounded parses val as a Go duration in (0, maxDur], returning
// def when val is empty after trimming whitespace.
func ParseDurationBounded(name, val string, def, maxDur time.Duration) (time.Duration, error) {
	v := strings.TrimSpace(val)
	if v == "" {
		return def, nil
	}
	d, err := time.ParseDuration(v)
	if err != nil || d <= 0 || d > maxDur {
		return 0, fmt.Errorf("%s=%q must be a duration in (0, %s]", name, val, maxDur)
	}
	return d, nil
}

// InitialReservePositions returns the initial KV position reservation for a
// request with promptLen prompt tokens and hard cap maxTokens under headroom.
// When headroom <= 0 or maxTokens <= headroom, it reserves promptLen + maxTokens.
func InitialReservePositions(promptLen, maxTokens, headroom int) int {
	if headroom <= 0 || maxTokens <= headroom {
		return promptLen + maxTokens
	}
	return promptLen + headroom
}

// Collect grows a cohort from first until the queue goes quiet for cfg.Gap,
// the cohort reaches cfg.MaxWidth, cfg.MaxWait elapses since collection began,
// or queue closes. The deadline starts at collection, not arrival: requests
// queued behind a previous cohort are already waiting and must still be
// gathered. Items for which live returns false are discarded without taking a
// slot; a nil slice means no live item was collected.
func Collect[T any](cfg AdmissionConfig, first T, queue <-chan T, live func(T) bool) []T {
	cfg = cfg.normalized()
	if live != nil && !live(first) {
		return nil
	}
	group := []T{first}
	deadline := cfg.Clock.Now().Add(cfg.MaxWait)
	for len(group) < cfg.MaxWidth {
		select {
		case r, ok := <-queue:
			if !ok {
				return group
			}
			if live == nil || live(r) {
				group = append(group, r)
			}
			continue
		default:
		}
		wait := min(cfg.Gap, deadline.Sub(cfg.Clock.Now()))
		if wait <= 0 {
			break
		}
		fire, stop := cfg.Clock.After(wait)
		select {
		case r, ok := <-queue:
			stop()
			if !ok {
				return group
			}
			if live == nil || live(r) {
				group = append(group, r)
			}
		case <-fire:
			return group
		}
	}
	return group
}

// WaitBurst waits adaptively for concurrent arrivals on slice/mutex-buffered
// coalescers: while readyCount() < cfg.MaxWidth and notify signals new
// arrivals within cfg.Gap, it extends collection up to cfg.MaxWait from the
// call start. When cfg.Gap <= 0 or cfg.MaxWait <= 0, it returns immediately.
func WaitBurst(cfg AdmissionConfig, notify <-chan struct{}, readyCount func() int) {
	if cfg.Gap <= 0 || cfg.MaxWait <= 0 || readyCount == nil {
		return
	}
	cfg = cfg.normalized()
	deadline := cfg.Clock.Now().Add(cfg.MaxWait)
	for readyCount() < cfg.MaxWidth {
		wait := min(cfg.Gap, deadline.Sub(cfg.Clock.Now()))
		if wait <= 0 {
			return
		}
		fire, stop := cfg.Clock.After(wait)
		select {
		case _, ok := <-notify:
			stop()
			if !ok {
				return
			}
		case <-fire:
			return
		}
	}
}
