package claudeprofile

import (
	"encoding/json"
	"errors"
	"fmt"
	"slices"
	"strings"
)

// Severity orders preflight findings.
type Severity string

const (
	Info  Severity = "info"
	Warn  Severity = "warn"
	Error Severity = "error"
)

// Finding is one observation about the effective policy.
type Finding struct {
	Severity Severity
	Code     string
	Detail   string
}

// sourcedRule remembers which layer a rule came from, for the report.
type sourcedRule struct {
	Source Source
	Rule   string
}

// Plan is a profile resolved against the settings layers of one launch.
type Plan struct {
	Profile  Profile
	Layers   []Layer
	Mode     string
	ModeFrom Source
	Findings []Finding

	allow, deny, ask []sourcedRule
	carriedDeny      []sourcedRule
	carriedAsk       []sourcedRule
	carriedFrom      []Source
}

// Resolve loads env's layers and resolves p against them.
func Resolve(p Profile, env Env) Plan {
	layers, findings := LoadLayers(env)
	plan := ResolveLayers(p, layers)
	plan.Findings = append(findings, plan.Findings...)
	return plan
}

// ResolveLayers resolves p against already-loaded layers and runs preflight.
//
// A layer the child does not load (excluded, or outside the profile's
// SettingSources) contributes no allow rules and no defaultMode. Its deny and
// ask rules are carried into the child's inline --settings, so a narrowing the
// operator wrote still holds after the layer is dropped.
func ResolveLayers(p Profile, layers []Layer) Plan {
	plan := Plan{Profile: p.clone(), Layers: layers, Mode: p.Mode, ModeFrom: SourceProfile}
	for _, r := range p.Allow {
		plan.allow = append(plan.allow, sourcedRule{SourceProfile, r})
	}
	for _, r := range p.Deny {
		plan.deny = append(plan.deny, sourcedRule{SourceProfile, r})
	}
	for _, l := range layers {
		if !l.Excluded && plan.active(l.Source) {
			plan.allow = appendRules(plan.allow, l.Source, l.Allow)
			plan.deny = appendRules(plan.deny, l.Source, l.Deny)
			plan.ask = appendRules(plan.ask, l.Source, l.Ask)
			continue
		}
		if len(l.Deny)+len(l.Ask) > 0 && !slices.Contains(plan.carriedFrom, l.Source) {
			plan.carriedFrom = append(plan.carriedFrom, l.Source)
		}
		plan.carriedDeny = appendRules(plan.carriedDeny, l.Source, l.Deny)
		plan.carriedAsk = appendRules(plan.carriedAsk, l.Source, l.Ask)
	}
	plan.deny = append(plan.deny, plan.carriedDeny...)
	plan.ask = append(plan.ask, plan.carriedAsk...)
	if plan.Mode == ModeInherit {
		plan.Mode, plan.ModeFrom = ModeDefault, ""
		for _, src := range []Source{SourceManaged, SourceLocal, SourceProject, SourceUser} {
			if m := plan.layerMode(src); m != "" {
				plan.Mode, plan.ModeFrom = m, src
				break
			}
		}
	}
	plan.Findings = plan.preflight()
	return plan
}

func appendRules(dst []sourcedRule, src Source, rules []string) []sourcedRule {
	for _, r := range rules {
		if strings.TrimSpace(r) != "" {
			dst = append(dst, sourcedRule{src, r})
		}
	}
	return dst
}

// active reports whether the child loads the layer src. Managed settings are
// always loaded; the others follow the profile's SettingSources.
func (pl Plan) active(src Source) bool {
	if src == SourceManaged || pl.Profile.SettingSources == nil {
		return true
	}
	return slices.Contains(pl.Profile.SettingSources, string(src))
}

func (pl Plan) layerMode(src Source) string {
	for _, l := range pl.Layers {
		if l.Source == src && !l.Excluded && pl.active(src) && l.DefaultMode != "" {
			return l.DefaultMode
		}
	}
	return ""
}

func matchTool(rules []sourcedRule, tool string) (sourcedRule, bool) {
	for _, r := range rules {
		if parseRule(r.Rule).coversTool(tool) {
			return r, true
		}
	}
	return sourcedRule{}, false
}

// Allowed reports whether tool runs without a prompt under the effective
// policy. A false is a tool a headless run loses (dontAsk) or stalls on.
func (pl Plan) Allowed(tool string) bool {
	if _, denied := matchTool(pl.deny, tool); denied {
		return false
	}
	if _, asked := matchTool(pl.ask, tool); asked {
		return false
	}
	if pl.Mode == ModeBypass {
		return true
	}
	_, allowed := matchTool(pl.allow, tool)
	return allowed
}

func (pl Plan) preflight() []Finding {
	var out []Finding
	add := func(sev Severity, code, format string, args ...any) {
		out = append(out, Finding{Severity: sev, Code: code, Detail: fmt.Sprintf(format, args...)})
	}
	if pl.Profile.Mode == ModeBypass {
		if pl.Profile.bypassReason == "" {
			add(Error, "bypass_without_opt_in", "bypassPermissions needs %s=%s and %s=<why> (profile %s)", EnvProfile, ProfileBypass, EnvBypassReason, pl.Profile.Name)
		} else {
			add(Warn, "bypass_opt_in", "bypassPermissions widened by explicit opt-in: %s", pl.Profile.bypassReason)
		}
	}
	if pl.Mode == ModeBypass {
		// Checked across every layer, excluded ones too: dropping a layer with
		// --setting-sources must not drop its ban on bypass.
		for _, l := range pl.Layers {
			if l.DisableBypass {
				add(Error, "bypass_disabled_by_policy", "%s settings %s disable bypassPermissions", l.Source, l.Path)
			}
		}
	}
	for _, tool := range pl.Profile.Required {
		if r, ok := matchTool(pl.deny, tool); ok {
			add(Error, "required_denied", "required tool %s denied by %s rule %q", tool, r.Source, r.Rule)
			continue
		}
		if pl.Mode != ModeDontAsk {
			continue
		}
		if r, ok := matchTool(pl.ask, tool); ok {
			add(Error, "required_auto_denied", "required tool %s needs approval (%s ask rule %q) and dontAsk denies it", tool, r.Source, r.Rule)
			continue
		}
		if _, ok := matchTool(pl.allow, tool); !ok {
			add(Error, "required_auto_denied", "required tool %s matches no allow rule and dontAsk denies it", tool)
		}
	}
	for _, a := range pl.Profile.Allow {
		ar := parseRule(a)
		for _, d := range pl.deny {
			if d.Source != SourceProfile && parseRule(d.Rule).coversRule(ar) {
				add(Info, "narrowed", "profile allow %q overridden by %s deny %q", a, d.Source, d.Rule)
				break
			}
		}
	}
	if len(pl.carriedFrom) > 0 {
		add(Info, "carried", "carried %d deny and %d ask rule(s) from excluded %s settings", len(pl.carriedDeny), len(pl.carriedAsk), joinSources(pl.carriedFrom))
	}
	if pl.Profile.Mode == ModeInherit && pl.ModeFrom != "" {
		add(Info, "mode_inherited", "mode %s inherited from %s settings", pl.Mode, pl.ModeFrom)
	}
	// A repo file is committed by whoever edits the repo, not by the operator
	// running the launch, so it cannot opt the launch into bypass.
	if pl.Mode == ModeBypass && (pl.ModeFrom == SourceProject || pl.ModeFrom == SourceLocal) {
		add(Error, "bypass_from_repo_layer", "%s settings set defaultMode bypassPermissions; only the operator's user or managed settings, an explicit flag, or an explicit profile may", pl.ModeFrom)
	}
	return out
}

func joinSources(srcs []Source) string {
	parts := make([]string, len(srcs))
	for i, s := range srcs {
		parts[i] = string(s)
	}
	return strings.Join(parts, ",")
}

// Err joins every Error finding, or returns nil. A launcher must not start the
// child when Err is non-nil.
func (pl Plan) Err() error {
	var errs []error
	for _, f := range pl.Findings {
		if f.Severity == Error {
			errs = append(errs, fmt.Errorf("claude permissions %s: %s", f.Code, f.Detail))
		}
	}
	return errors.Join(errs...)
}

// Args renders the profile as CLI flags: --permission-mode when the profile
// sets a mode, --setting-sources when it narrows the layers.
func (pl Plan) Args() []string {
	var args []string
	if pl.Profile.Mode != ModeInherit {
		args = append(args, "--permission-mode", pl.Profile.Mode)
	}
	if pl.Profile.SettingSources != nil {
		args = append(args, "--setting-sources", strings.Join(pl.Profile.SettingSources, ","))
	}
	return args
}

// Permissions renders the "permissions" block of the inline --settings JSON:
// the profile's allow, deny and ask, plus the deny and ask rules carried from
// excluded layers. Allow rules from excluded layers are never carried, so an
// isolated child cannot be widened by the operator's own allow list.
func (pl Plan) Permissions() map[string]any {
	perms := map[string]any{}
	if len(pl.Profile.Allow) > 0 {
		perms["allow"] = slices.Clone(pl.Profile.Allow)
	}
	deny := slices.Clone(pl.Profile.Deny)
	for _, r := range pl.carriedDeny {
		if !slices.Contains(deny, r.Rule) {
			deny = append(deny, r.Rule)
		}
	}
	if len(deny) > 0 {
		perms["deny"] = deny
	}
	var ask []string
	for _, r := range pl.carriedAsk {
		if !slices.Contains(ask, r.Rule) {
			ask = append(ask, r.Rule)
		}
	}
	if len(ask) > 0 {
		perms["ask"] = ask
	}
	return perms
}

// CLIArgs is Args plus an inline --settings JSON carrying Permissions. A
// launcher that already passes --settings must merge into that JSON instead of
// appending a second flag, because Claude Code reads only one.
func (pl Plan) CLIArgs() []string {
	args := pl.Args()
	perms := pl.Permissions()
	if len(perms) == 0 {
		return args
	}
	// Marshalling this map of strings cannot fail. Dropping the block on error
	// would silently drop denials, so refuse loudly instead.
	raw, err := json.Marshal(map[string]any{"permissions": perms})
	if err != nil {
		panic(fmt.Sprintf("claudeprofile: marshal permissions: %v", err))
	}
	return append(args, "--settings", string(raw))
}

// Bypass reports whether the effective mode is bypassPermissions, including a
// mode inherited from the operator's own settings. A mode inherited from the
// project or local layer never counts: the repo cannot opt itself into bypass.
func (pl Plan) Bypass() bool {
	return pl.Mode == ModeBypass && pl.ModeFrom != SourceProject && pl.ModeFrom != SourceLocal
}

// Banner is the one-line effective-permission summary for the launch log.
func (pl Plan) Banner() string {
	sources := "default"
	if pl.Profile.SettingSources != nil {
		sources = strings.Join(pl.Profile.SettingSources, ",")
		if sources == "" {
			sources = "none"
		}
	}
	mode := pl.Mode
	if pl.ModeFrom != "" && pl.ModeFrom != SourceProfile {
		mode += "(" + string(pl.ModeFrom) + ")"
	}
	counts := map[Severity]int{}
	for _, f := range pl.Findings {
		counts[f.Severity]++
	}
	status := "ok"
	if counts[Error] > 0 {
		status = fmt.Sprintf("error(%d)", counts[Error])
	} else if counts[Warn] > 0 {
		status = fmt.Sprintf("warn(%d)", counts[Warn])
	}
	required := strings.Join(pl.Profile.Required, ",")
	if required == "" {
		required = "none"
	}
	return fmt.Sprintf("claude permissions: profile=%s mode=%s sources=%s allow=%d deny=%d carried=%d/%d required=%s preflight=%s",
		pl.Profile.Name, mode, sources, len(pl.allow), len(pl.deny), len(pl.carriedDeny), len(pl.carriedAsk), required, status)
}

// Report is Banner followed by one line per finding. It is the record a
// launcher writes to stderr on every launch.
func (pl Plan) Report() string {
	var b strings.Builder
	b.WriteString(pl.Banner())
	for _, f := range pl.Findings {
		fmt.Fprintf(&b, "\nclaude permissions: %s %s: %s", f.Severity, f.Code, f.Detail)
	}
	return b.String()
}
