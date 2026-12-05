package gateway

import (
	"strings"
)

type KVPreemptionMetricWriter interface {
	WriteKVPreemptionMetrics(*strings.Builder)
}

func (s *Server) SetKVPreemptor(c KVPreemptionMetricWriter) {
	s.SetKVPreemptionMetrics(c)
}

func (s *Server) SetKVPreemptionMetrics(c KVPreemptionMetricWriter) {
	if s == nil {
		return
	}
	s.preemptionMu.Lock()
	s.preemptionMetrics = c
	s.preemptionMu.Unlock()
}

func (c *KVPreemptor) WriteKVPreemptionMetrics(b *strings.Builder) {
	if c == nil || b == nil {
		return
	}
	c.WriteMetrics(b)
}

func (s *Server) writePreemptionMetrics(b *strings.Builder) {
	if s == nil || b == nil {
		return
	}
	s.preemptionMu.RLock()
	c := s.preemptionMetrics
	s.preemptionMu.RUnlock()
	if c == nil {
		return
	}
	c.WriteKVPreemptionMetrics(b)
}
