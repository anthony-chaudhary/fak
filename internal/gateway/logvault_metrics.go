package gateway

import "strings"

func (s *Server) SetLogvaultMetricsProvider(fn func() string) {
	s.withMetricsLocked(func(m *gatewayMetrics) { m.logvaultProvider = fn })
}

func (m *gatewayMetrics) writeLogvaultMetrics(b *strings.Builder) {
	m.writeProvidedFamily(b, func(m *gatewayMetrics) func() string { return m.logvaultProvider })
}
