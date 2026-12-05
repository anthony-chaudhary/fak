package gateway

import (
	"strings"
)

func (s *Server) SetHarnessMetricsProvider(fn func() string) {
	s.withMetricsLocked(func(m *gatewayMetrics) { m.harnessProvider = fn })
}

func (m *gatewayMetrics) writeHarnessMetrics(b *strings.Builder) {
	m.writeProvidedFamily(b, func(m *gatewayMetrics) func() string { return m.harnessProvider })
}
