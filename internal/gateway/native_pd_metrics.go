package gateway

import "strings"

type NativePDMetricsProvider interface {
	Metrics() string
}

func (s *Server) SetNativePDMetrics(p NativePDMetricsProvider) {
	if s == nil {
		return
	}
	s.nativePDMu.Lock()
	s.nativePDMetrics = p
	s.nativePDMu.Unlock()
}

func (s *Server) writeNativePDMetrics(b *strings.Builder) {
	if s == nil || b == nil {
		return
	}
	s.nativePDMu.RLock()
	p := s.nativePDMetrics
	s.nativePDMu.RUnlock()
	if p == nil {
		return
	}
	text := p.Metrics()
	if text == "" {
		return
	}
	b.WriteString(text)
	if !strings.HasSuffix(text, "\n") {
		b.WriteByte('\n')
	}
}
