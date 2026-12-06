package gateway

import (
	"context"
	"sync"
	"time"

	"github.com/anthony-chaudhary/fak/internal/vdso"
)

const defaultFeedCap = 1024

type CoherenceEvent struct {
	Kind       string   `json:"kind"`              // "mutation" | "revocation"
	Seq        uint64   `json:"seq"`               // shared coherence-bus sequence (the cursor)
	Tool       string   `json:"tool,omitempty"`    // mutation: the write-shaped tool
	Tags       []string `json:"tags,omitempty"`    // mutation: the invalidation scope
	Witness    string   `json:"witness,omitempty"` // revocation: the refuted witness
	Evicted    int      `json:"evicted,omitempty"` // revocation: entries stranded
	WorldVer   uint64   `json:"world_ver"`         // consistency clock at the event
	TrustEpoch uint64   `json:"trust_epoch"`       // integrity clock at the event
	principal  string
}

type coherenceFeed struct {
	mu      sync.Mutex
	ring    []CoherenceEvent // chronological; oldest at front
	cap     int
	cancels []func()
}

func newCoherenceFeed(capacity int) *coherenceFeed {
	if capacity <= 0 {
		capacity = defaultFeedCap
	}
	f := &coherenceFeed{cap: capacity}
	f.cancels = append(f.cancels,
		vdso.Default.Subscribe(func(m vdso.Mutation) {
			f.add(CoherenceEvent{Kind: "mutation", Seq: m.Seq, Tool: m.Tool, Tags: m.Tags,
				WorldVer: m.WorldVer, TrustEpoch: vdso.Default.TrustEpoch(), principal: m.Principal})
		}),
		vdso.Default.SubscribeRevocations(func(rv vdso.Revocation) {
			f.add(CoherenceEvent{Kind: "revocation", Seq: rv.Seq, Witness: rv.Witness,
				Evicted: rv.Evicted, WorldVer: vdso.Default.WorldVersion(), TrustEpoch: rv.TrustEpoch})
		}),
	)
	return f
}

func appendRingCapped[T any](ring []T, ev T, capacity int) []T {
	ring = append(ring, ev)
	if capacity > 0 && len(ring) > capacity {
		ring = ring[len(ring)-capacity:] // drop the oldest
	}
	return ring
}

func (f *coherenceFeed) add(ev CoherenceEvent) {
	f.mu.Lock()
	f.ring = appendRingCapped(f.ring, ev, f.cap)
	f.mu.Unlock()
}

func (f *coherenceFeed) drain(principal string, sinceSeq uint64) ([]CoherenceEvent, uint64) {
	f.mu.Lock()
	defer f.mu.Unlock()
	out := make([]CoherenceEvent, 0, len(f.ring))
	cursor := sinceSeq
	for _, ev := range f.ring {
		if ev.Seq > sinceSeq && visibleTo(ev, principal) {
			out = append(out, ev)
		}
		if ev.Seq > cursor {
			cursor = ev.Seq
		}
	}
	return out, cursor
}

func visibleTo(ev CoherenceEvent, principal string) bool {
	return principal == "" || ev.principal == "" || ev.principal == principal
}

func (f *coherenceFeed) close() {
	f.mu.Lock()
	cancels := f.cancels
	f.cancels = nil
	f.mu.Unlock()
	for _, c := range cancels {
		c()
	}
}

func (s *Server) changes(principal string, sinceSeq uint64) ([]CoherenceEvent, uint64) {
	return s.feed.drain(principal, sinceSeq)
}

func (s *Server) revoke(witness string) (evicted int, trustEpoch uint64) {
	evicted = vdso.Default.Revoke(witness)
	return evicted, vdso.Default.TrustEpoch()
}

func (s *Server) Close() {
	if s == nil {
		return
	}
	if s.otlp != nil {
		ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		_ = s.otlp.close(ctx)
		cancel()
	}
	if s.orgAudit != nil {
		ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		_ = s.orgAudit.Close(ctx)
		cancel()
	}
	if s.feed != nil {
		s.feed.close()
	}
	if s.liveIntegrity != nil {
		s.liveIntegrity.Close()
	}
	if s.cacheStream != nil {
		vdso.Default.SetCacheEventSink(nil)
	}
	s.closeWatcherEventBus()
	if s.metrics != nil {
		s.metrics.requestOutcomes.close()
	}
	s.kvEvictorMu.Lock()
	ev := s.kvEvictor
	s.kvEvictor = nil
	s.kvEvictorMu.Unlock()
	if ev != nil {
		ev.Stop()
	}
	_ = s.ClosePhaseLedger()
	s.DisarmToolprocReuse()
	serverControlManagers.Delete(s)
	sessionClientRuntimes.Delete(s)
}
