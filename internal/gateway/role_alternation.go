package gateway

import (
	"strconv"
	"strings"

	"github.com/anthony-chaudhary/fak/internal/agent"
)

type AlternationFlawKind string

const (
	FlawSameRoleStacked      AlternationFlawKind = "SAME_ROLE_STACKED"
	FlawSyntheticUserMidTurn AlternationFlawKind = "SYNTHETIC_USER_MID_TURN"
	FlawSystemNotAtHead      AlternationFlawKind = "SYSTEM_NOT_AT_HEAD"
)

type AlternationFlaw struct {
	// Kind is the stable violation token.
	Kind AlternationFlawKind
	// Index is the position of the OFFENDING message in the array as supplied.
	Index int
	// Role is the offending message's role.
	Role string
	// Detail is a one-line human-readable account of the violation.
	Detail string
}

// RoleAlternationVerdict is the adjudication result for one message array.
type RoleAlternationVerdict struct {
	// OK is true when the array is well-formed and may go to the provider as-is.
	OK bool
	// Flaws lists every violation found, in array order. Empty when OK.
	Flaws      []AlternationFlaw
	Repairable bool
}

func CheckRoleAlternation(msgs []agent.Message) RoleAlternationVerdict {
	var flaws []AlternationFlaw
	pending := 0
	for i, m := range msgs {
		switch m.Role {
		case agent.RoleSystem:
			if i != 0 {
				flaws = append(flaws, AlternationFlaw{
					Kind: FlawSystemNotAtHead, Index: i, Role: m.Role,
					Detail: "system message at index " + strconv.Itoa(i) + " rebuilds the prompt head mid-conversation",
				})
			}
		case agent.RoleAssistant:
			if i > 0 && msgs[i-1].Role == agent.RoleAssistant {
				flaws = append(flaws, sameRoleStackedFlaw(i, m.Role, "assistant"))
			}
			pending = len(m.ToolCalls)
		case agent.RoleTool:
			if pending > 0 {
				pending--
			}
		case agent.RoleUser:
			if pending > 0 {
				flaws = append(flaws, AlternationFlaw{
					Kind: FlawSyntheticUserMidTurn, Index: i, Role: m.Role,
					Detail: "user message at index " + strconv.Itoa(i) + " is spliced into an open tool exchange (" + strconv.Itoa(pending) + " result(s) still owed)",
				})
			} else if i > 0 && msgs[i-1].Role == agent.RoleUser {
				flaws = append(flaws, sameRoleStackedFlaw(i, m.Role, "user"))
			}
		}
	}
	return RoleAlternationVerdict{OK: len(flaws) == 0, Flaws: flaws}
}

func sameRoleStackedFlaw(i int, role, noun string) AlternationFlaw {
	return AlternationFlaw{
		Kind: FlawSameRoleStacked, Index: i, Role: role,
		Detail: noun + " message at index " + strconv.Itoa(i) + " follows another " + noun + " message",
	}
}

func RepairRoleAlternation(msgs []agent.Message) ([]agent.Message, RoleAlternationVerdict) {
	verdict := CheckRoleAlternation(msgs)
	original := append([]agent.Message(nil), msgs...)
	if verdict.OK {
		verdict.Repairable = true
		return original, verdict
	}
	repaired := mergeStackedRoles(dropSplicedUserTurns(msgs))
	verdict.Repairable = CheckRoleAlternation(repaired).OK
	if !verdict.Repairable {
		return original, verdict
	}
	return repaired, verdict
}

func dropSplicedUserTurns(msgs []agent.Message) []agent.Message {
	out := make([]agent.Message, 0, len(msgs))
	pending := 0
	for _, m := range msgs {
		switch m.Role {
		case agent.RoleAssistant:
			pending = len(m.ToolCalls)
		case agent.RoleTool:
			if pending > 0 {
				pending--
			}
		case agent.RoleUser:
			if pending > 0 {
				continue // spliced mid-exchange: not the operator's turn.
			}
		}
		out = append(out, m)
	}
	return out
}

func mergeStackedRoles(msgs []agent.Message) []agent.Message {
	out := make([]agent.Message, 0, len(msgs))
	for _, m := range msgs {
		if n := len(out); n > 0 {
			prev := &out[n-1]
			if prev.Role == m.Role && (m.Role == agent.RoleUser || m.Role == agent.RoleAssistant) && foldable(*prev) && foldable(m) {
				prev.Content = joinTurnContent(prev.Content, m.Content)
				prev.ContentWasStructured = prev.ContentWasStructured || m.ContentWasStructured
				continue
			}
		}
		out = append(out, m)
	}
	return out
}

func foldable(m agent.Message) bool {
	return len(m.ToolCalls) == 0 &&
		m.FunctionCall == nil &&
		m.ToolCallID == "" &&
		m.Name == "" &&
		m.Thinking == "" &&
		m.ThinkingSignature == "" &&
		len(m.RedactedThinking) == 0 &&
		m.ReasoningContent == ""
}

func joinTurnContent(a, b string) string {
	if strings.TrimSpace(a) == "" {
		return b
	}
	if strings.TrimSpace(b) == "" {
		return a
	}
	return a + "\n\n" + b
}

type TurnOrigin int

const (
	OriginInteractive TurnOrigin = iota
	OriginHarness
)

// String renders the origin as the token an operator surface or witness prints.
func (o TurnOrigin) String() string {
	if o == OriginHarness {
		return "harness"
	}
	return "interactive"
}

type TaggedTurn struct {
	// Message is the turn itself.
	Message agent.Message
	Origin  TurnOrigin
}

// InteractiveTurn tags a message as part of the operator's own conversation.
func InteractiveTurn(m agent.Message) TaggedTurn {
	return TaggedTurn{Message: m, Origin: OriginInteractive}
}

func HarnessTurn(m agent.Message) TaggedTurn {
	return TaggedTurn{Message: m, Origin: OriginHarness}
}

func (t TaggedTurn) Persistable() bool { return t.Origin == OriginInteractive }

func PersistableTurns(turns []TaggedTurn) []agent.Message {
	out := make([]agent.Message, 0, len(turns))
	for _, t := range turns {
		if t.Persistable() {
			out = append(out, t.Message)
		}
	}
	return out
}
