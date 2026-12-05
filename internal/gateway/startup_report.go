package gateway

func (s *Server) SetStartupReport(text string) {
	if s == nil || s.startup == nil {
		return
	}
	s.startup.mu.Lock()
	s.startup.report = text
	s.startup.mu.Unlock()
}

func (s *Server) StartupReport() string {
	return s.startupReportText()
}

func (s *Server) startupReportText() string {
	if s == nil || s.startup == nil {
		return ""
	}
	s.startup.mu.Lock()
	defer s.startup.mu.Unlock()
	return s.startup.report
}
