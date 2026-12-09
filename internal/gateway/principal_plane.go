package gateway

import (
	"crypto/rand"
	"encoding/hex"
	"net/http"
	"strings"
	"time"
)

func principalRank(p Principal) int {
	switch p {
	case PrincipalHuman:
		return 5
	case PrincipalSelfModel:
		return 4
	case PrincipalPeerAgent:
		return 3
	case PrincipalTimer:
		return 2
	case PrincipalNetworkTool:
		return 1
	default:
		return 0
	}
}

func transportPrincipalFloor(path string) Principal {
	if strings.HasPrefix(path, "/a2a/") {
		return PrincipalPeerAgent
	}
	return PrincipalHuman
}

func kernelPrincipal(r *http.Request) Principal {
	if r == nil {
		return PrincipalUnknown
	}
	floor := PrincipalHuman
	if r.URL != nil {
		floor = transportPrincipalFloor(r.URL.Path)
	}
	claimed := classifyPrincipal(r.Header.Get(inboundPrincipalHeader))
	if principalRank(claimed) < principalRank(floor) {
		return claimed
	}
	return floor
}

func controlVerbConsumesAuthority(verb string) bool {
	switch strings.ToLower(strings.TrimSpace(verb)) {
	case "run", "budget", "wall", "throughput", "pause", "resume", "stop", "redirect", "add-constraint":
		return true
	}
	return false
}

func stampedSteerPrincipal(p Principal, claimed string) string {
	if p.IsHuman() {
		return claimed
	}
	return string(p)
}

const leaseIDPrefix = "lease_"

const (
	ReasonLeaseUnknown = "LEASE_UNKNOWN"
	ReasonLeaseExpired = "LEASE_EXPIRED"
)

const maxSessionLeases = maxCtxRestoreSessions

type sessionLease struct {
	Name    string
	Expires time.Time
}

func (s *Server) mintSessionLease(name string, ttl time.Duration) (string, error) {
	b := make([]byte, 16)
	if _, err := rand.Read(b); err != nil {
		return "", err
	}
	id := leaseIDPrefix + hex.EncodeToString(b)
	s.leaseMu.Lock()
	defer s.leaseMu.Unlock()
	if s.sessionLeases == nil {
		s.sessionLeases = make(map[string]sessionLease)
	}
	if len(s.sessionLeases) >= maxSessionLeases {
		s.sessionLeases = make(map[string]sessionLease) // generational reset, like traceOwner
	}
	s.sessionLeases[id] = sessionLease{Name: name, Expires: time.Now().Add(ttl)}
	return id, nil
}

func isLeaseAddressed(target string) bool {
	return strings.HasPrefix(strings.TrimSpace(target), leaseIDPrefix)
}

func (s *Server) resolveLeaseTarget(target string, now time.Time) (name, reason string, ok bool) {
	target = strings.TrimSpace(target)
	if !isLeaseAddressed(target) {
		return target, "", true
	}
	s.leaseMu.RLock()
	lease, found := s.sessionLeases[target]
	s.leaseMu.RUnlock()
	if !found {
		return "", ReasonLeaseUnknown, false
	}
	if !now.Before(lease.Expires) {
		return "", ReasonLeaseExpired, false
	}
	return lease.Name, "", true
}

const maxControlPlaneEvents = 1024

type ControlPlaneEvent struct {
	TraceID   string    `json:"trace_id"`
	Verb      string    `json:"verb"`
	Principal Principal `json:"principal"`
	Refused   bool      `json:"refused,omitempty"`
	Reason    string    `json:"reason,omitempty"`
}

func (s *Server) journalControlPrincipal(ev ControlPlaneEvent) {
	if s == nil {
		return
	}
	if ev.Principal == "" {
		ev.Principal = PrincipalUnknown
	}
	s.controlPlaneMu.Lock()
	defer s.controlPlaneMu.Unlock()
	s.controlPlaneLog = append(s.controlPlaneLog, ev)
	if len(s.controlPlaneLog) > maxControlPlaneEvents {
		s.controlPlaneLog = append(s.controlPlaneLog[:0:0], s.controlPlaneLog[len(s.controlPlaneLog)-maxControlPlaneEvents:]...)
	}
}

// controlPlaneEvents returns a copy of the journaled control-plane events, oldest first.
func (s *Server) controlPlaneEvents() []ControlPlaneEvent {
	if s == nil {
		return nil
	}
	s.controlPlaneMu.Lock()
	defer s.controlPlaneMu.Unlock()
	return append([]ControlPlaneEvent(nil), s.controlPlaneLog...)
}

func (s *Server) refusedPrincipalAttempts() int {
	n := 0
	for _, ev := range s.controlPlaneEvents() {
		if ev.Refused && ev.Reason == ReasonPrincipalNotHuman {
			n++
		}
	}
	return n
}
