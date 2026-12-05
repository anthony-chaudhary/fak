package gateway

import (
	"fmt"
	"strings"
	"sync"
	"time"

	"github.com/anthony-chaudhary/fak/internal/ratelimit"
)

const defaultPrincipalCeiling = 1024

type allotmentClass uint8

const (
	allotmentUnidentified allotmentClass = iota
	// allotmentNamed is one authenticated principal's own allotment.
	allotmentNamed
	allotmentOverflow
)

// allotmentKey identifies one allotment in the book. id is set only for allotmentNamed.
type allotmentKey struct {
	class allotmentClass
	id    string
}

func (k allotmentKey) subject() string {
	switch k.class {
	case allotmentNamed:
		return fmt.Sprintf("principal %q", k.id)
	case allotmentOverflow:
		return "shared overflow principal"
	default:
		return "unidentified caller"
	}
}

type PrincipalTokenRates struct {
	mu           sync.Mutex
	perPrincipal TokenRatePolicy
	ceiling      int
	// now is the injectable clock handed to every allotment gate this book creates.
	now   func() time.Time
	book  map[allotmentKey]*TokenRateGate
	named int
	sheds map[string]uint64
}

func NewPrincipalTokenRates(perPrincipal TokenRatePolicy, ceiling int) *PrincipalTokenRates {
	if perPrincipal.Window <= 0 {
		perPrincipal.Window = defaultTokenRateWindow
	}
	if ceiling <= 0 {
		ceiling = defaultPrincipalCeiling
	}
	return &PrincipalTokenRates{
		perPrincipal: perPrincipal,
		ceiling:      ceiling,
		now:          time.Now,
		book:         map[allotmentKey]*TokenRateGate{},
		sheds:        map[string]uint64{},
	}
}

func (b *PrincipalTokenRates) Admit(principal string, estimate ratelimit.TokenUsage) (*TokenReservation, error) {
	if b == nil {
		return nil, nil
	}
	b.mu.Lock()
	defer b.mu.Unlock()
	key, g := b.allotmentForLocked(principal)
	res, err := g.Admit(estimate)
	if err != nil {
		b.sheds[key.subject()]++
	}
	return res, err
}

func (b *PrincipalTokenRates) ShedCounts() map[string]uint64 {
	if b == nil {
		return map[string]uint64{}
	}
	b.mu.Lock()
	defer b.mu.Unlock()
	out := make(map[string]uint64, len(b.sheds))
	for s, n := range b.sheds {
		if n > 0 {
			out[s] = n
		}
	}
	return out
}

func (b *PrincipalTokenRates) AllotmentCounts() (named, total int) {
	if b == nil {
		return 0, 0
	}
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.named, len(b.book)
}

func (b *PrincipalTokenRates) SnapshotFor(principal string) TokenRateSnapshot {
	if b == nil {
		return TokenRateSnapshot{}
	}
	b.mu.Lock()
	g := b.book[keyForPrincipal(principal)]
	b.mu.Unlock()
	if g == nil {
		return TokenRateSnapshot{}
	}
	return g.Snapshot()
}

func keyForPrincipal(principal string) allotmentKey {
	if p := strings.TrimSpace(principal); p != "" {
		return allotmentKey{class: allotmentNamed, id: p}
	}
	return allotmentKey{class: allotmentUnidentified}
}

func (b *PrincipalTokenRates) allotmentForLocked(principal string) (allotmentKey, *TokenRateGate) {
	key := keyForPrincipal(principal)
	if g := b.book[key]; g != nil {
		return key, g
	}
	if key.class == allotmentNamed && b.named >= b.ceiling {
		b.sweepIdleLocked()
		if b.named >= b.ceiling {
			key = allotmentKey{class: allotmentOverflow}
			if g := b.book[key]; g != nil {
				return key, g
			}
		}
	}
	g := NewTokenRateGate(b.perPrincipal)
	g.now = b.now
	g.windowStart = b.now()
	g.subject = key.subject()
	b.book[key] = g
	if key.class == allotmentNamed {
		b.named++
	}
	return key, g
}

func (b *PrincipalTokenRates) sweepIdleLocked() {
	for k, g := range b.book {
		if k.class != allotmentNamed || !g.idle() {
			continue
		}
		delete(b.book, k)
		b.named--
	}
}

func (s *Server) SetPrincipalTokenRates(b *PrincipalTokenRates) {
	if s == nil {
		return
	}
	s.admissionMu.Lock()
	s.principalTokenRates = b
	s.admissionMu.Unlock()
}
