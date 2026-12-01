package gateway

import (
	"sort"
	"strings"
)

// recordDeferredToolDefinitions remembers which tools one trace deferred and logs the
// names the first time each is deferred on that trace. The transform repeats the same
// cold set every turn, so this logs a session's cold set once, not per request.
func (s *Server) recordDeferredToolDefinitions(trace string, names []string) {
	if s == nil || trace == "" || len(names) == 0 {
		return
	}
	s.deferredToolDefsMu.Lock()
	if s.deferredToolDefs == nil {
		s.deferredToolDefs = map[string]map[string]struct{}{}
	}
	if len(s.deferredToolDefs) >= maxResetHealthSessions {
		for k := range s.deferredToolDefs {
			delete(s.deferredToolDefs, k)
			delete(s.notedDeferredToolProposals, k)
			break
		}
	}
	set := s.deferredToolDefs[trace]
	if set == nil {
		set = map[string]struct{}{}
		s.deferredToolDefs[trace] = set
	}
	var fresh []string
	for _, name := range names {
		name = strings.TrimSpace(name)
		if name == "" {
			continue
		}
		if _, seen := set[name]; seen {
			continue
		}
		set[name] = struct{}{}
		fresh = append(fresh, name)
	}
	s.deferredToolDefsMu.Unlock()
	if len(fresh) > 0 && s.logf != nil {
		sort.Strings(fresh)
		s.logf("gateway: deferred cold tools trace=%s n=%d tools=%s", trace, len(fresh), strings.Join(fresh, ","))
	}
}

// observeDeferredToolProposal counts, once per trace/tool, a model call to a tool this
// trace deferred. The call is legal (tool search loaded it), but it shows the run
// needed a tool the hot set left out.
func (s *Server) observeDeferredToolProposal(trace, tool string) {
	tool = strings.TrimSpace(tool)
	if s == nil || trace == "" || tool == "" {
		return
	}
	fresh := false
	s.deferredToolDefsMu.Lock()
	if _, deferred := s.deferredToolDefs[trace][tool]; deferred {
		if s.notedDeferredToolProposals == nil {
			s.notedDeferredToolProposals = map[string]map[string]struct{}{}
		}
		seen := s.notedDeferredToolProposals[trace]
		if seen == nil {
			seen = map[string]struct{}{}
			s.notedDeferredToolProposals[trace] = seen
		}
		if _, already := seen[tool]; !already {
			seen[tool] = struct{}{}
			fresh = true
		}
	}
	s.deferredToolDefsMu.Unlock()
	if !fresh {
		return
	}
	s.metrics.observeToolDeferProposal()
	if s.logf != nil {
		s.logf("gateway: deferred tool proposed trace=%s tool=%s (hot set lacks a tool this run used)", trace, tool)
	}
}
