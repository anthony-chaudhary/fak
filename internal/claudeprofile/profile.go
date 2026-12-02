// Package claudeprofile decides the permission posture a launcher gives a
// Claude Code child process, and records that posture for the operator.
//
// Claude Code merges settings layers (managed, CLI flags, local, project,
// user) and resolves deny before ask before allow. A launcher that relocates
// CLAUDE_CONFIG_DIR silently drops the operator's user rules; combined with
// bypassPermissions that is a widening, so this package carries the operator's
// deny and ask rules forward and refuses bypass unless someone asked for it.
package claudeprofile

import (
	"slices"
	"sort"
	"strings"
)

// Permission modes a profile may request. ModeInherit leaves the mode to the
// settings layers.
const (
	ModeInherit     = ""
	ModeDefault     = "default"
	ModeAcceptEdits = "acceptEdits"
	ModePlan        = "plan"
	ModeDontAsk     = "dontAsk"
	ModeBypass      = "bypassPermissions"
)

// Profile is one permission posture. Allow and Deny hold Claude Code rules
// ("Tool" or "Tool(specifier)"). Required names tools the launch cannot do
// without; preflight reports them when the effective policy removes them.
// SettingSources nil keeps Claude's default layers; a non-nil empty slice
// renders --setting-sources "" (no file layers).
type Profile struct {
	Name           string
	Mode           string
	Allow          []string
	Deny           []string
	Required       []string
	SettingSources []string

	bypassReason string
}

// WithBypass returns p switched to bypassPermissions. The reason is the
// operator's recorded opt-in and is printed in the report; an empty reason
// leaves the plan refused by preflight.
func (p Profile) WithBypass(reason string) Profile {
	p = p.clone()
	p.Mode = ModeBypass
	p.bypassReason = strings.TrimSpace(reason)
	return p
}

func (p Profile) clone() Profile {
	p.Allow = slices.Clone(p.Allow)
	p.Deny = slices.Clone(p.Deny)
	p.Required = slices.Clone(p.Required)
	if p.SettingSources != nil {
		p.SettingSources = slices.Clone(p.SettingSources)
	}
	return p
}

// evalAgentAllow is the explicit tool set for headless eval and worker runs
// under dontAsk, where anything not listed is denied without a prompt.
var evalAgentAllow = []string{
	"Workflow",
	"Agent",
	// Monitor is the wait primitive Claude uses instead of a bare sleep; without
	// it a parent running a background Workflow has no permitted way to wait.
	"Monitor",
	"Read(./**)",
	"Edit(./**)",
	"Write(./**)",
	"Glob",
	"Grep",
	"Bash(ls:*)",
	"Bash(cat:*)",
	"Bash(grep:*)",
	"Bash(head:*)",
	"Bash(wc:*)",
	"Bash(go test:*)",
	"Bash(go build:*)",
	"Bash(go vet:*)",
	"Bash(go version)",
	"Bash(gofmt:*)",
}

// EvalAgent is the headless eval posture: dontAsk over an explicit allow list,
// with no file layers so host settings cannot skew one arm against another.
// Deny and ask rules from the dropped layers are still carried by Resolve.
func EvalAgent() Profile {
	return Profile{
		Name:           "eval-agent",
		Mode:           ModeDontAsk,
		Allow:          slices.Clone(evalAgentAllow),
		Required:       []string{"Workflow", "Agent"},
		SettingSources: []string{},
	}
}

// Worker is the headless fleet-worker posture: acceptEdits on top of every
// settings layer, so the operator's and project's denials apply natively.
func Worker() Profile {
	allow := slices.Clone(evalAgentAllow)
	allow = append(allow, "Bash(git status:*)", "Bash(git diff:*)", "Bash(git log:*)")
	return Profile{
		Name:     "worker",
		Mode:     ModeAcceptEdits,
		Allow:    allow,
		Required: []string{"Agent"},
	}
}

// Interactive adds nothing: the operator's own settings decide everything.
func Interactive() Profile {
	return Profile{Name: "interactive", Mode: ModeInherit}
}

var profiles = map[string]func() Profile{
	"eval-agent":  EvalAgent,
	"worker":      Worker,
	"interactive": Interactive,
}

// Lookup returns the named profile. "bypass" is deliberately not a named
// profile: bypass is reachable only through WithBypass with a recorded reason.
func Lookup(name string) (Profile, bool) {
	f, ok := profiles[strings.TrimSpace(name)]
	if !ok {
		return Profile{}, false
	}
	return f(), true
}

// Names lists the named profiles in sorted order.
func Names() []string {
	out := make([]string, 0, len(profiles))
	for name := range profiles {
		out = append(out, name)
	}
	sort.Strings(out)
	return out
}
