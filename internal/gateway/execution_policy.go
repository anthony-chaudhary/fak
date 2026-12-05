package gateway

import "slices"

type ExecutionPolicyReport struct {
	Policy    string   `json:"policy"`
	Model     string   `json:"model,omitempty"`
	Dedicated bool     `json:"dedicated"`
	Bypassed  []string `json:"bypassed"`
}

func (s *Server) SetExecutionPolicy(r *ExecutionPolicyReport) {
	if s == nil {
		return
	}
	if r != nil {
		c := *r
		c.Bypassed = slices.Clone(r.Bypassed)
		if c.Bypassed == nil {
			c.Bypassed = []string{}
		}
		r = &c
	}
	s.executionPolicy.Store(r)
}
