package gateway

import (
	"sync"

	"github.com/anthony-chaudhary/fak/internal/agent"
)

type midflightRuns struct {
	mu   sync.Mutex
	runs map[string]*agent.MidflightVerbs
}

func (m *midflightRuns) register(trace string) (*agent.MidflightVerbs, func()) {
	if trace == "" {
		return nil, func() {}
	}
	v := agent.NewMidflightVerbs()
	m.mu.Lock()
	if m.runs == nil {
		m.runs = map[string]*agent.MidflightVerbs{}
	}
	m.runs[trace] = v
	m.mu.Unlock()
	return v, func() {
		m.mu.Lock()
		if m.runs[trace] == v {
			delete(m.runs, trace)
		}
		m.mu.Unlock()
	}
}

func (m *midflightRuns) lookup(trace string) *agent.MidflightVerbs {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.runs[trace]
}

func (s *Server) midflightRunOption(reqTrace string) (agent.RunOption, func()) {
	v, release := s.midflight.register(reqTrace)
	return agent.WithMidflightVerbs(v), release
}
