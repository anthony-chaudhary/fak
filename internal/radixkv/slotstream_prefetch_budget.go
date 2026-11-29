package radixkv

import "sync"

// IOClass distinguishes demand-critical reads from speculative forecasts.
type IOClass int

const (
	IODemand IOClass = iota
	IOSpeculative
)

// IOTicket represents a queued or active read ticket.
type IOTicket struct {
	Key        string
	Class      IOClass
	TouchesLRU bool // forecasts never touch CLOCK/pins until promoted to demand
}

// PrefetchIOBudget enforces demand-over-speculative IO lane budgets with ticket
// promotion and guarantees that speculative forecasts never mutate CLOCK/pin state.
type PrefetchIOBudget struct {
	mu           sync.Mutex
	maxInFlight  int
	specReserve  int // slots reserved exclusively for demand (never used by speculative)
	activeDemand int
	activeSpec   int
	tickets      map[string]*IOTicket
}

// NewPrefetchIOBudget creates an IO lane budget with maxInFlight total slots and
// demandReserve slots held back from speculative forecasts.
func NewPrefetchIOBudget(maxInFlight, demandReserve int) *PrefetchIOBudget {
	if maxInFlight < 1 {
		maxInFlight = 1
	}
	if demandReserve < 0 {
		demandReserve = 0
	}
	if demandReserve >= maxInFlight {
		demandReserve = maxInFlight - 1
	}
	return &PrefetchIOBudget{
		maxInFlight: maxInFlight,
		specReserve: demandReserve,
		tickets:     make(map[string]*IOTicket),
	}
}

// Admit attempts to admit a ticket for key under class. If key is already in
// flight as IOSpeculative and a demand request arrives, it promotes the ticket
// to IODemand with TouchesLRU=true without consuming a second IO slot.
func (b *PrefetchIOBudget) Admit(key string, class IOClass) (*IOTicket, bool) {
	b.mu.Lock()
	defer b.mu.Unlock()
	if existing, ok := b.tickets[key]; ok {
		if class == IODemand && existing.Class == IOSpeculative {
			existing.Class = IODemand
			existing.TouchesLRU = true
			b.activeSpec--
			b.activeDemand++
		}
		cp := *existing
		return &cp, true
	}

	used := b.activeDemand + b.activeSpec
	if class == IOSpeculative {
		if used >= b.maxInFlight-b.specReserve {
			return nil, false
		}
		b.activeSpec++
		t := &IOTicket{Key: key, Class: IOSpeculative, TouchesLRU: false}
		b.tickets[key] = t
		cp := *t
		return &cp, true
	}

	if used >= b.maxInFlight {
		return nil, false
	}
	b.activeDemand++
	t := &IOTicket{Key: key, Class: IODemand, TouchesLRU: true}
	b.tickets[key] = t
	cp := *t
	return &cp, true
}

// Complete releases an in-flight ticket's slot.
func (b *PrefetchIOBudget) Complete(key string) {
	b.mu.Lock()
	defer b.mu.Unlock()
	t, ok := b.tickets[key]
	if !ok {
		return
	}
	delete(b.tickets, key)
	if t.Class == IODemand {
		b.activeDemand--
	} else {
		b.activeSpec--
	}
}
