package ctxmmu

import (
	"regexp"
	"strings"

	"github.com/anthony-chaudhary/fak/internal/abi"
)

const (
	DurabilityKey     = "durability"
	DurabilityTurn    = "turn"    // true only this turn; the fail-closed default
	DurabilitySession = "session" // true for this session
	DurabilityBounded = "bounded" // true until a caller-supplied expiry
	DurabilityDurable = "durable" // true across sessions until revised — the only promotable class
)

const (
	ExpiryPolicyTurn     = "turn_end"
	ExpiryPolicySession  = "session_end"
	ExpiryPolicyRequired = "requires_expiry"
	ExpiryPolicyNone     = "none"
)

// DurabilityPolicy is the renderable context-ledger policy for a fact's truth duration.
type DurabilityPolicy struct {
	Class          string `json:"class"`
	ExpiryPolicy   string `json:"expiry_policy"`
	RequiresExpiry bool   `json:"requires_expiry,omitempty"`
}

// NormalizeDurabilityClass maps unknown durability tags to the fail-closed turn class.
func NormalizeDurabilityClass(class string) string {
	switch class {
	case DurabilityTurn, DurabilitySession, DurabilityBounded, DurabilityDurable:
		return class
	default:
		return DurabilityTurn
	}
}

// PolicyForDurability maps a durability class to its deterministic expiry policy.
func PolicyForDurability(class string) DurabilityPolicy {
	class = NormalizeDurabilityClass(class)
	switch class {
	case DurabilitySession:
		return DurabilityPolicy{Class: class, ExpiryPolicy: ExpiryPolicySession}
	case DurabilityBounded:
		return DurabilityPolicy{Class: class, ExpiryPolicy: ExpiryPolicyRequired, RequiresExpiry: true}
	case DurabilityDurable:
		return DurabilityPolicy{Class: class, ExpiryPolicy: ExpiryPolicyNone}
	default:
		return DurabilityPolicy{Class: DurabilityTurn, ExpiryPolicy: ExpiryPolicyTurn}
	}
}

// DurabilityLabel renders the compact ledger label a context fact can carry.
func DurabilityLabel(class string) string {
	p := PolicyForDurability(class)
	return "durability=" + p.Class + " expiry=" + p.ExpiryPolicy
}

var (
	durableFrame = regexp.MustCompile(`(?i)\b(prefers?|preferred|preference|i always|i usually|i normally|we (?:use|prefer)|my (?:name|role|title|pronouns?|timezone|tz|email|handle|username|nickname|birthday|address|favou?rite \w+) is)\b`)
	// sessionFrame: explicit session-scoped frames => session.
	sessionFrame = regexp.MustCompile(`(?i)(\bthis session\b|\bthis branch\b|\bworking on\b|\btoday'?s task\b|\bcurrent task\b|\bfor now\b)`)
	// turnFrame: punctual/progressive deictics + bare clock times => turn.
	turnFrame = regexp.MustCompile(`(?i)(\bright now\b|\bcurrently\b|\btoday\b|\bat the moment\b|\bas of now\b|\bit is now\b|\b\d{1,2}\s*(?:am|pm)\b|\b\d{1,2}:\d{2}\b|o'?clock)`)
)

func isReadFileTool(tool string) bool {
	t := strings.ToLower(strings.TrimSpace(tool))
	if idx := strings.LastIndex(t, "__"); idx >= 0 {
		t = t[idx+2:]
	}
	t = strings.TrimPrefix(t, "functions.")
	switch t {
	case "read", "fak_read", "read_file", "readfile", "get_file":
		return true
	default:
		return false
	}
}

func isReadFileCall(c *abi.ToolCall, r *abi.Result) bool {
	if r != nil && r.Meta != nil {
		switch r.Meta["engine"] {
		case "fakread", "codetools.read":
			return true
		}
	}
	if c != nil {
		switch c.Engine {
		case "fakread", "codetools.read":
			return true
		}
		if isReadFileTool(c.Tool) {
			return true
		}
	}
	return false
}

type outputToolClass uint8

const (
	outputToolOther outputToolClass = iota
	outputToolRead
	outputToolSearchExec
)

func isSearchExecTool(tool string) bool {
	t := strings.ToLower(strings.TrimSpace(tool))
	if idx := strings.LastIndex(t, "__"); idx >= 0 {
		t = t[idx+2:]
	}
	t = strings.TrimPrefix(t, "functions.")
	t = strings.TrimPrefix(t, "codetools.")
	switch t {
	case "bash", "powershell", "pwsh", "shell", "exec", "exec_command", "shell_command", "run_terminal_cmd", "rg", "ripgrep", "grep":
		return true
	default:
		return false
	}
}

func classifyOutputTool(c *abi.ToolCall, r *abi.Result) outputToolClass {
	if isReadFileCall(c, r) {
		return outputToolRead
	}
	if c != nil && (isSearchExecTool(c.Tool) || isSearchExecTool(c.Engine)) {
		return outputToolSearchExec
	}
	if r != nil && isSearchExecTool(r.Meta["engine"]) {
		return outputToolSearchExec
	}
	return outputToolOther
}

// oversizeThresholdForClass is the single tool-class to page-out limit mapping.
func oversizeThresholdForClass(class outputToolClass) int {
	switch class {
	case outputToolRead:
		return envPositiveInt("FAK_READ_OVERSIZE_BYTES", ReadOversizeBytes)
	case outputToolSearchExec:
		return SearchExecOversizeBytes
	default:
		return OversizeBytes
	}
}

func (m *MMU) oversizeThreshold(c *abi.ToolCall, r *abi.Result) int {
	return oversizeThresholdForClass(classifyOutputTool(c, r))
}

func classifyDurability(c *abi.ToolCall, body []byte) string {
	_ = c // reserved: a future tool prior (a clock/now source is inherently turn-class)
	switch {
	case durableFrame.Match(body):
		return DurabilityDurable
	case sessionFrame.Match(body):
		return DurabilitySession
	case turnFrame.Match(body):
		return DurabilityTurn
	default:
		return DurabilityTurn
	}
}

func ClassifyText(role, content string) string {
	_ = role // reserved: a future prior may weight by author; rung 1 is text-only
	return classifyDurability(nil, []byte(content))
}
