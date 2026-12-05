package gateway

type SessionFleet struct {
	Verdict string `json:"verdict,omitempty"`
	// Machines is how many boxes published a snapshot the fold saw.
	Machines          int                   `json:"machines"`
	Stale             int                   `json:"stale,omitempty"`
	Action            int                   `json:"action,omitempty"`
	Sessions          int                   `json:"sessions,omitempty"`
	AuthBlocked       int                   `json:"auth_blocked,omitempty"`
	ThrottledSeats    int                   `json:"throttled_seats,omitempty"`
	HealthySeats      int                   `json:"healthy_seats,omitempty"`
	SeatCapacity      int                   `json:"seat_capacity,omitempty"`
	ResumeBacklog     int                   `json:"resume_backlog,omitempty"`
	HostLoad          float64               `json:"host_load,omitempty"`
	VersionMismatches int                   `json:"version_mismatches,omitempty"`
	Rows              []SessionFleetMachine `json:"rows,omitempty"`
}

type SessionFleetMachine struct {
	ID       string  `json:"id"`
	State    string  `json:"state,omitempty"`
	AgeMin   float64 `json:"age_min,omitempty"`
	Sessions int     `json:"sessions,omitempty"`
	Version  string  `json:"version,omitempty"`
}

func (s *Server) SetSessionFleetProvider(fn func() (SessionFleet, bool)) {
	if s == nil {
		return
	}
	s.sessionFleetMu.Lock()
	s.sessionFleetProvider = fn
	s.sessionFleetMu.Unlock()
}

func (s *Server) SessionFleetProviderInstalled() bool {
	if s == nil {
		return false
	}
	s.sessionFleetMu.Lock()
	defer s.sessionFleetMu.Unlock()
	return s.sessionFleetProvider != nil
}

func (s *Server) SessionFleetSnapshot() (SessionFleet, bool) {
	return s.sessionFleet()
}

func (s *Server) sessionFleet() (SessionFleet, bool) {
	if s == nil {
		return SessionFleet{}, false
	}
	s.sessionFleetMu.Lock()
	fn := s.sessionFleetProvider
	s.sessionFleetMu.Unlock()
	if fn == nil {
		return SessionFleet{}, false
	}
	f, ok := fn()
	if !ok || f.Machines == 0 {
		return SessionFleet{}, false
	}
	return f, true
}
