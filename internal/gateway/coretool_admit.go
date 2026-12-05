package gateway

import (
	"fmt"
	"sort"
	"strings"
)

const ReasonMCPCatalogCovers = "MCP_CATALOG_COVERS"

type ProposedCoreTool struct {
	Name            string
	Capability      string
	DestructiveHint bool
	OpenWorldHint   bool
}

type CoreToolAdmissionError struct {
	Reason    string   // ReasonMCPCatalogCovers
	Proposed  string   // the proposed tool name
	Sidesteps []string // existing MCP catalog tools that already reach the capability
	Shared    []string // the significant capability tokens the refusal rests on
}

func (e *CoreToolAdmissionError) Error() string {
	return fmt.Sprintf(
		"%s: the proposed core tool %q would ship on EVERY API call, but its capability (%s) is already reachable through the MCP catalog via %s. "+
			"Rung 5 of the Footprint Ladder prefers the existing MCP surface over growing the always-sent core floor (rung 6) — route through the catalog tool "+
			"instead of adding a new core-schema entry, or, if the capability is genuinely distinct, name the token that makes it distinct.",
		e.Reason, e.Proposed, strings.Join(e.Shared, ", "), strings.Join(e.Sidesteps, ", "))
}

func AdmitCoreTool(p ProposedCoreTool) error {
	return admitCoreToolAgainst(p, catalogCapabilities())
}

type catalogCapability struct {
	name   string
	tokens map[string]bool
}

func catalogCapabilities() []catalogCapability {
	descs := toolDescriptors()
	caps := make([]catalogCapability, 0, len(descs))
	for _, td := range descs {
		name, _ := td["name"].(string)
		if strings.TrimSpace(name) == "" {
			continue
		}
		caps = append(caps, catalogCapability{name: name, tokens: significantTokens(name)})
	}
	return caps
}

func admitCoreToolAgainst(p ProposedCoreTool, catalog []catalogCapability) error {
	proposed := significantTokens(p.Name)
	for t := range significantTokens(p.Capability) {
		proposed[t] = true
	}
	if len(proposed) == 0 {
		return nil // no capability signature to match — cannot claim the catalog covers it
	}

	var sidesteps []string
	shared := map[string]bool{}
	for _, c := range catalog {
		if !catalogCovers(proposed, c.tokens) {
			continue
		}
		sidesteps = append(sidesteps, c.name)
		for t := range sharedTokens(proposed, c.tokens) {
			shared[t] = true
		}
	}
	if len(sidesteps) == 0 {
		return nil
	}
	sort.Strings(sidesteps)
	return &CoreToolAdmissionError{
		Reason:    ReasonMCPCatalogCovers,
		Proposed:  p.Name,
		Sidesteps: sidesteps,
		Shared:    tokenSlice(shared),
	}
}

func catalogCovers(proposed, catalog map[string]bool) bool {
	if subsetOf(proposed, catalog) {
		if len(proposed) == len(catalog) {
			return true // equal sets: the same capability by name
		}
		return hasDistinctive(proposed) // shared set is the proposal's
	}
	if subsetOf(catalog, proposed) {
		return hasDistinctive(catalog) // shared set is the catalog tool's
	}
	return false
}

func hasDistinctive(tokens map[string]bool) bool {
	for t := range tokens {
		if !genericToken[t] {
			return true
		}
	}
	return false
}

func sharedTokens(proposed, catalog map[string]bool) map[string]bool {
	out := map[string]bool{}
	for t := range proposed {
		if catalog[t] {
			out[t] = true
		}
	}
	return out
}

// subsetOf reports whether every token in a is present in b.
func subsetOf(a, b map[string]bool) bool {
	for t := range a {
		if !b[t] {
			return false
		}
	}
	return true
}

var genericToken = map[string]bool{
	"get": true, "list": true, "read": true, "run": true, "show": true,
	"search": true, "fetch": true, "query": true, "view": true, "call": true,
	"use": true, "make": true, "check": true,
}

var stopword = map[string]bool{
	"fak": true, "mcp": true,
	"a": true, "an": true, "the": true, "to": true, "of": true, "for": true,
	"and": true, "or": true, "by": true, "on": true, "in": true, "with": true,
	"is": true, "it": true, "this": true, "that": true, "its": true,
}

func significantTokens(s string) map[string]bool {
	out := map[string]bool{}
	for _, tok := range strings.FieldsFunc(strings.ToLower(s), func(r rune) bool {
		return !(r >= 'a' && r <= 'z' || r >= '0' && r <= '9')
	}) {
		if stopword[tok] || len(tok) <= 1 {
			continue
		}
		out[tok] = true
	}
	return out
}

// tokenSlice is the sorted slice form of a token set, for stable error messages.
func tokenSlice(m map[string]bool) []string {
	out := make([]string, 0, len(m))
	for t := range m {
		out = append(out, t)
	}
	sort.Strings(out)
	return out
}

var CoreToolsPalette = []MCPToolDescriptor{
	{
		Name:            "read",
		Description:     "Read file contents without modifying the workspace",
		DestructiveHint: false,
		OpenWorldHint:   false,
	},
	{
		Name:            "write",
		Description:     "Write or overwrite file contents in the workspace",
		DestructiveHint: true,
		OpenWorldHint:   false,
	},
	{
		Name:            "edit",
		Description:     "Apply exact string replacements in existing files",
		DestructiveHint: true,
		OpenWorldHint:   false,
	},
	{
		Name:            "bash",
		Description:     "Execute arbitrary shell commands in persistent session",
		DestructiveHint: true,
		OpenWorldHint:   true,
	},
	{
		Name:            "exec",
		Description:     "Execute arbitrary command in the host environment",
		DestructiveHint: true,
		OpenWorldHint:   true,
	},
	{
		Name:            "web_fetch",
		Description:     "Fetch content from a remote URL over the network",
		DestructiveHint: false,
		OpenWorldHint:   true,
	},
	{
		Name:            "fetch",
		Description:     "Fetch network resource",
		DestructiveHint: false,
		OpenWorldHint:   true,
	},
	{
		Name:            "fak_syscall",
		Description:     "Adjudicate and execute tool call through fak kernel",
		DestructiveHint: true,
		OpenWorldHint:   true,
	},
	{
		Name:            remoteMaintenanceTool,
		Description:     "Execute one operator-approved remote maintenance profile through the native kernel",
		DestructiveHint: true,
		OpenWorldHint:   true,
	},
	{
		Name:            "fak_admit",
		Description:     "Admit out-of-band tool results into context",
		DestructiveHint: true,
		OpenWorldHint:   false,
	},
	{
		Name:            "fak_revoke",
		Description:     "Evict and refute world-state witness",
		DestructiveHint: true,
		OpenWorldHint:   false,
	},
	{
		Name:            "fak_context_change",
		Description:     "Request a persisted recall context change (refused until an act-bound lease is available)",
		DestructiveHint: true,
		OpenWorldHint:   false,
	},
	{
		Name:            "fak_session_reset",
		Description:     "Reset and rearm session carryover window",
		DestructiveHint: true,
		OpenWorldHint:   false,
	},
	{
		Name:            "fak_memory_run",
		Description:     "Run memory query with applied mutations",
		DestructiveHint: true,
		OpenWorldHint:   false,
	},
	{
		Name:            "fak_read",
		Description:     "Read files with verified-fresh cache reuse",
		DestructiveHint: false,
		OpenWorldHint:   false,
	},
	{
		Name:            "fak_adjudicate",
		Description:     "Adjudicate proposed tool call without executing",
		DestructiveHint: false,
		OpenWorldHint:   false,
	},
	{
		Name:            "fak_tools_search",
		Description:     "Search and retrieve tool schemas",
		DestructiveHint: false,
		OpenWorldHint:   false,
	},
	{
		Name:            "fak_hil_probe",
		Description:     "Probe and report physical hardware accelerator capabilities",
		DestructiveHint: false,
		OpenWorldHint:   false,
	},
	{
		Name:            "fak_hil_microdose",
		Description:     "Execute sub-second physical silicon micro-dose probes",
		DestructiveHint: false,
		OpenWorldHint:   false,
	},
	{
		Name:            "fak_hil_audit_comparison",
		Description:     "Audit head-to-head performance comparison against hardware discipline",
		DestructiveHint: false,
		OpenWorldHint:   false,
	},
}

// LookupCoreTool finds a core tool in CoreToolsPalette by name.
func LookupCoreTool(name string) (MCPToolDescriptor, bool) {
	for _, tool := range CoreToolsPalette {
		if tool.Name == name {
			return tool, true
		}
	}
	return MCPToolDescriptor{}, false
}

// CoreToolsPaletteProposed returns the core tools palette mapped to []ProposedCoreTool.
func CoreToolsPaletteProposed() []ProposedCoreTool {
	out := make([]ProposedCoreTool, 0, len(CoreToolsPalette))
	for _, tool := range CoreToolsPalette {
		out = append(out, ProposedCoreTool{
			Name:            tool.Name,
			Capability:      tool.Description,
			DestructiveHint: tool.DestructiveHint,
			OpenWorldHint:   tool.OpenWorldHint,
		})
	}
	return out
}
