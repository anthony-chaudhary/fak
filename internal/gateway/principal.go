package gateway

import (
	"encoding/json"
	"strings"

	"github.com/anthony-chaudhary/fak/internal/agent"
)

// Principal is the closed set of inbound-event authority labels the kernel assigns.
type Principal string

const (
	// PrincipalHuman is the only label that may consume user authority.
	PrincipalHuman Principal = "human"
	// PrincipalSelfModel is the agent's own model turn (self-issued, not a human act).
	PrincipalSelfModel Principal = "self-model"
	// PrincipalPeerAgent is an A2A / peer-agent relayed message.
	PrincipalPeerAgent Principal = "peer-agent"
	// PrincipalTimer is a scheduled / cron-driven turn.
	PrincipalTimer Principal = "timer"
	// PrincipalNetworkTool is an inbound network tool / webhook delivery.
	PrincipalNetworkTool Principal = "network-tool"
	PrincipalUnknown     Principal = "unknown"
)

const inboundPrincipalHeader = "X-Fak-Principal-Class"

const ReasonPrincipalNotHuman = "PRINCIPAL_NOT_HUMAN"

func (p Principal) IsHuman() bool { return p == PrincipalHuman }

func classifyPrincipal(raw string) Principal {
	switch strings.ToLower(strings.TrimSpace(raw)) {
	case "":
		return PrincipalHuman
	case string(PrincipalHuman):
		return PrincipalHuman
	case string(PrincipalSelfModel), "self", "model":
		return PrincipalSelfModel
	case string(PrincipalPeerAgent), "peer", "a2a":
		return PrincipalPeerAgent
	case string(PrincipalTimer), "cron", "schedule", "scheduled":
		return PrincipalTimer
	case string(PrincipalNetworkTool), "webhook", "network":
		return PrincipalNetworkTool
	default:
		return PrincipalUnknown
	}
}

type principalAuthorityRefusal struct {
	Tool      string
	Principal Principal
	Reason    string
}

func gateInboundAuthority(p Principal, calls []agent.ToolCall) ([]agent.ToolCall, []principalAuthorityRefusal) {
	if p.IsHuman() || len(calls) == 0 {
		return calls, nil
	}
	var refusals []principalAuthorityRefusal
	out := make([]agent.ToolCall, len(calls))
	copy(out, calls)
	for i := range out {
		stripped, did := stripConfirmationArgs(out[i].Function.Arguments)
		if !did {
			continue
		}
		out[i].Function.Arguments = stripped
		refusals = append(refusals, principalAuthorityRefusal{
			Tool:      out[i].Function.Name,
			Principal: p,
			Reason:    ReasonPrincipalNotHuman,
		})
	}
	return out, refusals
}

func stripConfirmationArgs(raw string) (string, bool) {
	if strings.TrimSpace(raw) == "" {
		return raw, false
	}
	var m map[string]json.RawMessage
	if err := json.Unmarshal([]byte(raw), &m); err != nil {
		return raw, false
	}
	stripped := false
	for k := range m {
		if isConfirmationArgKey(k) {
			delete(m, k)
			stripped = true
		}
	}
	if !stripped {
		return raw, false
	}
	b, err := json.Marshal(m)
	if err != nil {
		return raw, false
	}
	return string(b), true
}

func isConfirmationArgKey(k string) bool {
	switch strings.ToLower(k) {
	case "_fak_confirm", "_fak_confirm_token", "confirm_token", "confirmation_token":
		return true
	}
	return false
}

func (s *Server) bindTracePrincipal(trace string, p Principal) {
	if s == nil || strings.TrimSpace(trace) == "" {
		return
	}
	s.tracePrincipalMu.Lock()
	defer s.tracePrincipalMu.Unlock()
	if s.tracePrincipal == nil {
		s.tracePrincipal = make(map[string]Principal)
	}
	if len(s.tracePrincipal) >= maxCtxRestoreSessions {
		if _, ok := s.tracePrincipal[trace]; !ok {
			s.tracePrincipal = make(map[string]Principal) // generational reset, like traceOwner
		}
	}
	s.tracePrincipal[trace] = p
}

func (s *Server) tracePrincipalOf(trace string) Principal {
	if s == nil {
		return PrincipalHuman
	}
	s.tracePrincipalMu.RLock()
	defer s.tracePrincipalMu.RUnlock()
	if p, ok := s.tracePrincipal[trace]; ok {
		return p
	}
	return PrincipalHuman
}
