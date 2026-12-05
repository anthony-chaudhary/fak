package gateway

import (
	"sort"
	"strconv"
	"strings"
	"sync"
)

type FleetMembershipMetrics struct {
	mu     sync.Mutex
	counts map[membershipCounterKey]uint64
}

type membershipCounterKey struct {
	worker string
	kind   MembershipKind
	health WorkerHealth
}

func NewFleetMembershipMetrics() *FleetMembershipMetrics {
	return &FleetMembershipMetrics{counts: make(map[membershipCounterKey]uint64)}
}

func (fm *FleetMembershipMetrics) Ingest(m *FleetMembership) {
	if fm == nil || m == nil {
		return
	}
	fm.IngestEvents(m.DrainEvents())
}

func (fm *FleetMembershipMetrics) IngestEvents(events []MembershipEvent) {
	if fm == nil || len(events) == 0 {
		return
	}
	fm.mu.Lock()
	defer fm.mu.Unlock()
	if fm.counts == nil {
		fm.counts = make(map[membershipCounterKey]uint64)
	}
	for _, ev := range events {
		key := membershipCounterKey{worker: ev.WorkerID, kind: ev.Kind}
		if ev.Kind == EventHealthChanged {
			key.health = ev.To
		}
		fm.counts[key]++
	}
}

func (fm *FleetMembershipMetrics) Render(b *strings.Builder, snap []WorkerStatus) {
	if fm == nil || b == nil {
		return
	}
	fm.renderTransitions(b)
	renderWorkerGauges(b, snap)
}

func (fm *FleetMembershipMetrics) Publish(b *strings.Builder, m *FleetMembership) {
	if fm == nil || b == nil || m == nil {
		return
	}
	fm.Ingest(m)
	fm.Render(b, m.Snapshot())
}

func (fm *FleetMembershipMetrics) renderTransitions(b *strings.Builder) {
	fm.mu.Lock()
	keys := make([]membershipCounterKey, 0, len(fm.counts))
	for k := range fm.counts {
		keys = append(keys, k)
	}
	vals := make([]uint64, len(keys))
	sort.Slice(keys, func(i, j int) bool {
		if keys[i].worker != keys[j].worker {
			return keys[i].worker < keys[j].worker
		}
		if keys[i].kind != keys[j].kind {
			return keys[i].kind < keys[j].kind
		}
		return keys[i].health < keys[j].health
	})
	for i, k := range keys {
		vals[i] = fm.counts[k]
	}
	fm.mu.Unlock()

	writeHelpType(b, "fak_gateway_fleet_membership_transitions_total",
		"Worker membership/health/drain/failover transitions the live fleet loop recorded since process start, by kind (and entered health state for a health_changed transition), per worker.",
		"counter")
	for i, k := range keys {
		if k.kind == EventHealthChanged {
			b.WriteString("fak_gateway_fleet_membership_transitions_total{worker=\"")
			b.WriteString(promQuote(k.worker))
			b.WriteString("\",kind=\"")
			b.WriteString(promQuote(string(k.kind)))
			b.WriteString("\",health=\"")
			b.WriteString(promQuote(string(k.health)))
			b.WriteString("\"} ")
		} else {
			b.WriteString("fak_gateway_fleet_membership_transitions_total{worker=\"")
			b.WriteString(promQuote(k.worker))
			b.WriteString("\",kind=\"")
			b.WriteString(promQuote(string(k.kind)))
			b.WriteString("\"} ")
		}
		writeUint(b, vals[i])
	}
}

func renderWorkerGauges(b *strings.Builder, snap []WorkerStatus) {
	writeHelpType(b, "fak_gateway_fleet_worker_health",
		"Current per-worker health as the live fleet loop sees it (value 1 on the line for the worker's current state).",
		"gauge")
	for _, w := range snap {
		b.WriteString("fak_gateway_fleet_worker_health{worker=\"")
		b.WriteString(promQuote(w.Spec.ID))
		b.WriteString("\",role=\"")
		b.WriteString(promQuote(string(w.Spec.Role)))
		b.WriteString("\",engine=\"")
		b.WriteString(promQuote(string(w.Spec.Engine)))
		b.WriteString("\",health=\"")
		b.WriteString(promQuote(string(w.Health)))
		b.WriteString("\"} 1\n")
	}

	writeWorkerGauge(b, "fak_gateway_fleet_worker_admissible",
		"Whether the router may place NEW work on the worker (1 when healthy and not draining, else 0).",
		snap, func(b *strings.Builder, w WorkerStatus) {
			writeBool(b, w.Health == HealthHealthy && !w.Draining)
		})

	writeWorkerGauge(b, "fak_gateway_fleet_worker_draining",
		"Whether the worker is draining (1) — the router routes no new work to it while in-flight requests finish.",
		snap, func(b *strings.Builder, w WorkerStatus) { writeBool(b, w.Draining) })

	writeWorkerGauge(b, "fak_gateway_fleet_worker_inflight",
		"In-flight requests acquired against the worker (drain waits for this to reach zero before removal).",
		snap, func(b *strings.Builder, w WorkerStatus) { writeInt(b, w.Inflight) })

	writeWorkerGauge(b, "fak_gateway_fleet_worker_booked_output_blocks",
		"Anticipated decode-output blocks currently booked against the worker by live route reservations.",
		snap, func(b *strings.Builder, w WorkerStatus) { writeInt(b, w.BookedOutputBlocks) })
}

func writeWorkerGauge(b *strings.Builder, name, help string, snap []WorkerStatus, value func(*strings.Builder, WorkerStatus)) {
	writeHelpType(b, name, help, "gauge")
	for _, w := range snap {
		b.WriteString(name)
		b.WriteString("{worker=\"")
		b.WriteString(promQuote(w.Spec.ID))
		b.WriteString("\"} ")
		value(b, w)
	}
}

func (s *Server) SetFleetMembership(m *FleetMembership) {
	if s == nil {
		return
	}
	s.fleetMu.Lock()
	s.fleet = m
	if m != nil && s.fleetMetrics == nil {
		s.fleetMetrics = NewFleetMembershipMetrics()
	}
	s.fleetMu.Unlock()
}

func (s *Server) writeFleetMembershipMetrics(b *strings.Builder) {
	if s == nil || b == nil {
		return
	}
	s.fleetMu.Lock()
	fleet := s.fleet
	fm := s.fleetMetrics
	s.fleetMu.Unlock()
	if fleet == nil || fm == nil {
		return
	}
	fm.Publish(b, fleet)
}

func writeUint(b *strings.Builder, n uint64) {
	b.WriteString(strconv.FormatUint(n, 10))
	b.WriteByte('\n')
}

func writeInt(b *strings.Builder, n int) {
	b.WriteString(strconv.Itoa(n))
	b.WriteByte('\n')
}

func writeBool(b *strings.Builder, v bool) {
	if v {
		b.WriteString("1\n")
		return
	}
	b.WriteString("0\n")
}
