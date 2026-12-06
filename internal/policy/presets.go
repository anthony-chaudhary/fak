package policy

import (
	"bytes"
	"embed"
	"fmt"
	"maps"
	"os"
	"regexp"
	"slices"
	"sync"

	"github.com/anthony-chaudhary/fak/internal/adjudicator"
)

// The least-agency preset ladder (issue #3276).
//
// Forrester's AEGIS framing of "least agency" bounds the DECISIONS an agent may
// take, not merely the data it may touch; Gartner's companion guidance is that
// uniform governance across autonomy levels is itself a failure mode. fak
// default-denies with no policy, which is the right floor but the wrong first
// step: authoring a manifest from scratch is the price of the first policy
// decision. These four presets are that ladder, pre-authored and witnessed —
// an adopter names a rung and dials up as trust grows.
//
// The rungs, in ascending order of WRITE / side-effect agency:
//
//	read-only      observe and plan; no writes, no side effects
//	propose-only   may draft (diff/plan); apply, push, and deploy are refused
//	bounded-write  may write inside a declared region; nothing outside it
//	autonomous     the broad loop; still floored by the self-modify rung
//
// The ladder orders the CONSEQUENCE a rung may cause, and it is not a superset
// chain over permitted tool NAMES. propose-only alone admits the planning family
// (ExitPlanMode, diff_infra, plan_deploy, validate_terraform, and the describe_ /
// dryrun_ prefixes); the two rungs above it DEFAULT_DENY those names while
// permitting strictly higher-consequence writes. So a rung is not a superset of
// the rung below — the set of permitted names is a lattice, and only the
// write/side-effect axis is totally ordered. TestPresetLadderWidensTheWriteAxis
// witnesses the axis that IS ordered; whether the upper rungs should also inherit
// the planning family is a live design question, not an accident this comment
// papers over.
//
// Each rung is a real fak-policy/v1 manifest, embedded in the binary and loaded
// through the SAME ParseRuntime path as any on-disk --policy file, so a preset
// gets no validation exemption: unknown fields are refused, and every deny cites
// the closed refusal vocabulary. TestLeastAgencyPresetsRoundTrip is the
// can't-rot gate.
//
// What a rung IS and IS NOT. A preset encodes the capability floor — which tool
// NAMES and ARGUMENT VALUES the agent may invoke. It is a permissions floor, not
// a detection guarantee. The load-bearing refusals are the structural ones
// (DEFAULT_DENY for any unlisted tool; the in-kernel self-modify rung, which
// decides on shape, not text). See examples/presets/README.md.
//
// Honest reduction, named rather than hidden: `bounded-write` confines writes to
// a STATIC region glob, because arg_rules.allow_glob is static manifest text.
// fak-policy/v1 has no per-session dynamic lease token an arg rule can bind to,
// so the tier's witnessed boundary is "refuses an out-of-REGION write", not
// "refuses an out-of-LEASE write". Binding the glob to a live lease at dispatch
// would touch the adjudicator/session layer; it is tracked separately.

//go:embed presets/*.json
var presetFS embed.FS

// Built-in least-agency preset names, in ascending order of permitted agency.
const (
	PresetReadOnly     = "read-only"
	PresetProposeOnly  = "propose-only"
	PresetBoundedWrite = "bounded-write"
	PresetAutonomous   = "autonomous"
)

// presetLadder defines the ascending write-agency order:
// upgrading a tier is the one-line change of naming the next rung.
var presetLadder = []string{
	PresetReadOnly,
	PresetProposeOnly,
	PresetBoundedWrite,
	PresetAutonomous,
}

const presetValidRungsStr = PresetReadOnly + ", " + PresetProposeOnly + ", " + PresetBoundedWrite + ", " + PresetAutonomous

type cachedPreset struct {
	manifest []byte
	rt       Runtime
	err      error
}

var (
	presetCacheOnce sync.Once
	presetCache     map[string]cachedPreset
)

func initPresetCache() {
	presetCacheOnce.Do(func() {
		presetCache = make(map[string]cachedPreset, len(presetLadder))
		for _, rung := range presetLadder {
			b, err := presetFS.ReadFile("presets/" + rung + ".json")
			if err != nil {
				presetCache[rung] = cachedPreset{
					err: fmt.Errorf("policy: preset %q is a ladder rung but has no embedded manifest: %w", rung, err),
				}
				continue
			}
			rt, err := ParseRuntime(b)
			if err != nil {
				presetCache[rung] = cachedPreset{
					manifest: b,
					err:      fmt.Errorf("policy preset %q: %w", rung, err),
				}
				continue
			}
			presetCache[rung] = cachedPreset{
				manifest: b,
				rt:       rt,
			}
		}
	})
}

func cloneAdjudicatorPolicy(p adjudicator.Policy) adjudicator.Policy {
	if p.Allow != nil {
		p.Allow = maps.Clone(p.Allow)
	}
	if p.AllowPrefix != nil {
		p.AllowPrefix = slices.Clone(p.AllowPrefix)
	}
	if p.Deny != nil {
		p.Deny = maps.Clone(p.Deny)
	}
	if p.SelfModifyGlobs != nil {
		p.SelfModifyGlobs = slices.Clone(p.SelfModifyGlobs)
	}
	if p.BlockedPathGlobs != nil {
		p.BlockedPathGlobs = slices.Clone(p.BlockedPathGlobs)
	}
	if p.RedactFields != nil {
		p.RedactFields = slices.Clone(p.RedactFields)
	}
	if p.ArgPredicates != nil {
		p.ArgPredicates = slices.Clone(p.ArgPredicates)
	}
	if p.Profile != nil {
		prof := *p.Profile
		p.Profile = &prof
	}
	if p.Complain != nil {
		p.Complain = maps.Clone(p.Complain)
	}
	if p.AdvisoryReasons != nil {
		p.AdvisoryReasons = maps.Clone(p.AdvisoryReasons)
	}
	if p.OperatorApprovals != nil {
		p.OperatorApprovals = maps.Clone(p.OperatorApprovals)
	}
	if p.SecretPatterns != nil {
		p.SecretPatterns = append([]*regexp.Regexp(nil), p.SecretPatterns...)
	}
	if p.InlineEval != nil {
		p.InlineEval = slices.Clone(p.InlineEval)
	}
	if p.EgressExtraDenyHosts != nil {
		p.EgressExtraDenyHosts = slices.Clone(p.EgressExtraDenyHosts)
	}
	if p.ResearchEgressAllowHosts != nil {
		p.ResearchEgressAllowHosts = slices.Clone(p.ResearchEgressAllowHosts)
	}
	if p.EgressBlockHosts != nil {
		p.EgressBlockHosts = slices.Clone(p.EgressBlockHosts)
	}
	if p.EgressAllowHosts != nil {
		p.EgressAllowHosts = slices.Clone(p.EgressAllowHosts)
	}
	if p.EgressBlockLists != nil {
		p.EgressBlockLists = slices.Clone(p.EgressBlockLists)
	}
	if p.TestLanes != nil {
		p.TestLanes = slices.Clone(p.TestLanes)
	}
	if p.ExemptLanes != nil {
		p.ExemptLanes = slices.Clone(p.ExemptLanes)
	}
	return p
}

func cloneRuntime(rt Runtime) Runtime {
	rt.Adjudicator = cloneAdjudicatorPolicy(rt.Adjudicator)
	if rt.Sources != nil {
		rt.Sources = maps.Clone(rt.Sources)
	}
	if rt.SafeSinks != nil {
		rt.SafeSinks = slices.Clone(rt.SafeSinks)
	}
	if rt.AuthorizeRules != nil {
		rt.AuthorizeRules = slices.Clone(rt.AuthorizeRules)
	}
	if rt.RateLimit != nil {
		rl := *rt.RateLimit
		rt.RateLimit = &rl
	}
	if rt.Isolation != nil {
		iso := *rt.Isolation
		rt.Isolation = &iso
	}
	if rt.ToolRuntime != nil {
		tr := *rt.ToolRuntime
		rt.ToolRuntime = &tr
	}
	if rt.InheritedCapabilities != nil {
		ic := *rt.InheritedCapabilities
		rt.InheritedCapabilities = &ic
	}
	if rt.SubagentDepth != nil {
		sd := *rt.SubagentDepth
		rt.SubagentDepth = &sd
	}
	if rt.GatedSinks != nil {
		rt.GatedSinks = maps.Clone(rt.GatedSinks)
	}
	return rt
}

// isLadderRung reports whether name is one of the four reviewed rungs.
func isLadderRung(name string) bool {
	for _, rung := range presetLadder {
		if rung == name {
			return true
		}
	}
	return false
}

// PresetNames returns the built-in preset names in ascending write-agency order.
// The returned slice is a copy — a caller cannot reorder the ladder in place.
func PresetNames() []string {
	out := make([]string, len(presetLadder))
	copy(out, presetLadder)
	return out
}

// PresetManifest returns the raw embedded fak-policy/v1 manifest bytes for a
// named preset. An unknown name fails loud and names the valid rungs: a refusal
// is a redirect, not a dead end.
//
// Ladder membership is checked BEFORE the embedded read, and that order is the
// security property. `go:embed presets/*.json` ships every JSON file in the
// directory, but only the four ladder rungs are round-tripped and tier-witnessed
// by the tests. Reading by raw filename would let an unreviewed manifest dropped
// into presets/ — say a wide-open one — load through LoadPreset and be enforced
// as a capability floor without a single test ever having graded it. The gate,
// plus TestEmbeddedPresetsAreExactlyTheLadder, makes that unreachable from both
// ends: a file with no rung cannot be named, and a file with no rung fails CI.
func PresetManifest(name string) ([]byte, error) {
	if !isLadderRung(name) {
		return nil, fmt.Errorf("policy: unknown preset %q; valid rungs (ascending write agency): %s",
			name, presetValidRungsStr)
	}
	initPresetCache()
	entry, ok := presetCache[name]
	if !ok || entry.manifest == nil {
		if entry.err != nil {
			return nil, entry.err
		}
		return nil, fmt.Errorf("policy: preset %q is a ladder rung but has no embedded manifest", name)
	}
	return bytes.Clone(entry.manifest), nil
}

// LoadPreset resolves a built-in least-agency preset by name into the full
// boot-time policy set, applying the same validation as any on-disk manifest.
// Callers wanting only the name-level capability floor take rt.Adjudicator, as
// Load does.
func LoadPreset(name string) (Runtime, error) {
	if !isLadderRung(name) {
		return Runtime{}, fmt.Errorf("policy: unknown preset %q; valid rungs (ascending write agency): %s",
			name, presetValidRungsStr)
	}
	if os.Getenv(AdvisoryEnv) != "" || os.Getenv(AutoRepairEnv) != "" || os.Getenv("FAK_POLICY_PERM_RULESET") != "" {
		b, err := PresetManifest(name)
		if err != nil {
			return Runtime{}, err
		}
		rt, err := ParseRuntime(b)
		if err != nil {
			return Runtime{}, fmt.Errorf("policy preset %q: %w", name, err)
		}
		return rt, nil
	}
	initPresetCache()
	entry, ok := presetCache[name]
	if !ok {
		return Runtime{}, fmt.Errorf("policy: preset %q is a ladder rung but has no embedded manifest", name)
	}
	if entry.err != nil {
		return Runtime{}, entry.err
	}
	return cloneRuntime(entry.rt), nil
}
