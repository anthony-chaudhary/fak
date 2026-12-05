package model

import (
	"fmt"
	"strconv"
	"strings"

	"github.com/anthony-chaudhary/fak/internal/compute"
	"github.com/anthony-chaudhary/fak/internal/mixedprecision"
)

type Level uint8

const (
	LevelF32  Level = iota // 0 widest
	LevelF16               // 1
	LevelBF16              // 2
	LevelFP8               // 3
	LevelQ8_0              // 4
	LevelQ4_K              // 5
	LevelQ4_0              // 6
	LevelFP4               // 7
	LevelI4                // 8 narrowest
)

const LevelKVUnknown Level = 255

var levelTags = [...]string{
	LevelF32:  "f32",
	LevelF16:  "f16",
	LevelBF16: "bf16",
	LevelFP8:  "fp8",
	LevelQ8_0: "q8_0",
	LevelQ4_K: "q4_k",
	LevelQ4_0: "q4_0",
	LevelFP4:  "fp4",
	LevelI4:   "i4",
}

var levelAliases = map[string]Level{
	"fp32": LevelF32,
	"fp16": LevelF16,
	"int8": LevelFP8,
	"int4": LevelFP4,
	"nf4":  LevelFP4,
}

func (l Level) String() string {
	if l == LevelKVUnknown {
		return "kv-unknown"
	}
	if int(l) < len(levelTags) {
		return levelTags[l]
	}
	return "level?"
}

func (l Level) known() bool { return int(l) < len(levelTags) }

func (l Level) Dtype() (compute.Dtype, bool) {
	switch l {
	case LevelF32:
		return compute.F32, true
	case LevelF16:
		return compute.F16, true
	case LevelBF16:
		return compute.BF16, true
	case LevelFP8:
		return compute.FP8, true
	case LevelQ8_0:
		return compute.Q8_0, true
	case LevelQ4_K:
		return compute.Q4_K, true
	case LevelQ4_0:
		return compute.I4, true
	case LevelFP4:
		return compute.FP4, true
	case LevelI4:
		return compute.I4, true
	default:
		return 0, false
	}
}

func ParseLevel(s string) (Level, error) {
	tag := strings.ToLower(strings.TrimSpace(s))
	if tag == "" {
		return LevelF32, fmt.Errorf("model: empty precision level tag")
	}
	for l, t := range levelTags {
		if t == tag {
			return Level(l), nil
		}
	}
	if l, ok := levelAliases[tag]; ok {
		return l, nil
	}
	return LevelF32, fmt.Errorf("model: unknown precision level %q", s)
}

type Role string

const (
	RoleWeight          Role = "weight"
	RoleRoutedExpertUp  Role = "routed-expert-up"
	RoleRoutedExpertDow Role = "routed-expert-down"
	RoleSharedExpert    Role = "shared-expert"
	RoleKVK             Role = "kv-k"
	RoleKVV             Role = "kv-v"
	RoleKVKRaw          Role = "kv-k-raw"
	RoleEngram          Role = "engram"
	RoleHead            Role = "head"
	RoleDraft           Role = "draft"
	RoleTarget          Role = "target"
)

var allRoles = []Role{
	RoleWeight,
	RoleRoutedExpertUp,
	RoleRoutedExpertDow,
	RoleSharedExpert,
	RoleKVK,
	RoleKVV,
	RoleKVKRaw,
	RoleEngram,
	RoleHead,
	RoleDraft,
	RoleTarget,
}

func (r Role) Valid() bool {
	for _, known := range allRoles {
		if r == known {
			return true
		}
	}
	return false
}

func ParseRole(s string) (Role, error) {
	tag := Role(strings.ToLower(strings.TrimSpace(s)))
	if tag.Valid() {
		return tag, nil
	}
	return "", fmt.Errorf("model: unknown precision role %q", s)
}

func AllRoles() []Role {
	out := make([]Role, len(allRoles))
	copy(out, allRoles)
	return out
}

// Phase is the pass phase.
type Phase uint8

const (
	PhasePrefill Phase = iota
	PhaseDecode
)

// String renders the phase as "prefill" | "decode" | "phase?".
func (p Phase) String() string {
	switch p {
	case PhasePrefill:
		return "prefill"
	case PhaseDecode:
		return "decode"
	default:
		return "phase?"
	}
}

func ParsePhase(s string) (Phase, error) {
	switch strings.ToLower(strings.TrimSpace(s)) {
	case "prefill":
		return PhasePrefill, nil
	case "decode":
		return PhaseDecode, nil
	default:
		return PhasePrefill, fmt.Errorf("model: unknown precision phase %q", s)
	}
}

// Point is one decision site.
type Point struct {
	Layer int
	Role  Role
	Phase Phase
}

// String renders a point compactly for a receipt line.
func (p Point) String() string {
	return fmt.Sprintf("layer=%d role=%s phase=%s", p.Layer, p.Role, p.Phase)
}

type reasoner interface {
	refusalReason(p Point) string
}

type Schedule interface {
	// LevelAt is the raw decision for p.
	LevelAt(p Point) Level
	LevelFor(p Point) (Level, bool)
}

// Source names where a level decision came from.
type Source string

const (
	SourceDefault        Source = "default"
	SourceMixedPrecision Source = "mixedprecision"
	SourceKVPrecision    Source = "kvprecision"
	SourceExplicit       Source = "explicit"
)

// Resolved is one recorded level decision.
type Resolved struct {
	Point  Point
	Level  Level
	Reason string
	Source Source
}

func (r Resolved) String() string {
	src := r.Source
	if src == "" {
		src = SourceDefault
	}
	if r.Reason == "" {
		return fmt.Sprintf("%s level=%s source=%s", r.Point, r.Level, src)
	}
	return fmt.Sprintf("%s level=%s source=%s reason=%s", r.Point, r.Level, src, r.Reason)
}

type LevelReceipt struct {
	Resolved []Resolved
	Refused  []Resolved
}

// Record appends an admitted decision.
func (r *LevelReceipt) Record(res Resolved) {
	if r == nil {
		return
	}
	r.Resolved = append(r.Resolved, res)
}

func (r *LevelReceipt) Refuse(res Resolved) {
	if r == nil {
		return
	}
	r.Refused = append(r.Refused, res)
}

func (r *LevelReceipt) Levels() []Level {
	if r == nil {
		return nil
	}
	seen := make(map[Level]bool, len(r.Resolved))
	out := make([]Level, 0, len(r.Resolved))
	for _, res := range r.Resolved {
		if !seen[res.Level] {
			seen[res.Level] = true
			out = append(out, res.Level)
		}
	}
	return out
}

// DistinctLevels is the count of distinct admitted levels.
func (r *LevelReceipt) DistinctLevels() int {
	if r == nil {
		return 0
	}
	return len(r.Levels())
}

type uniformSchedule struct{ level Level }

// UniformSchedule returns a total Schedule answering `level` at every Point.
func UniformSchedule(level Level) Schedule { return uniformSchedule{level: level} }

func (s uniformSchedule) LevelAt(Point) Level { return s.level }

func (s uniformSchedule) LevelFor(p Point) (Level, bool) {
	if !s.level.known() {
		return s.level, false
	}
	if !p.Role.Valid() {
		return s.level, false
	}
	return s.level, true
}

func (s uniformSchedule) refusalReason(p Point) string {
	if !s.level.known() {
		return fmt.Sprintf("model: uniform schedule level %d is out of enum", uint8(s.level))
	}
	return fmt.Sprintf("model: uniform schedule rejects unknown role %q", string(p.Role))
}

type staticSchedule struct {
	levels  map[Point]Level
	refusal Level
}

func StaticSchedule(m map[Point]Level) Schedule {
	levels := make(map[Point]Level, len(m))
	for p, l := range m {
		levels[p] = l
	}
	refusal := LevelF32
	for _, l := range levels {
		if l.known() {
			refusal = l
			break
		}
	}
	return staticSchedule{levels: levels, refusal: refusal}
}

func (s staticSchedule) LevelAt(p Point) Level { return s.levels[p] }

func (s staticSchedule) LevelFor(p Point) (Level, bool) {
	if !p.Role.Valid() {
		return s.refusal, false
	}
	l, ok := s.levels[p]
	if !ok {
		return LevelF32, false
	}
	if !l.known() {
		return l, false
	}
	return l, true
}

func (s staticSchedule) refusalReason(p Point) string {
	l, ok := s.levels[p]
	if !ok {
		return fmt.Sprintf("model: static schedule has no level for %s", p)
	}
	if !p.Role.Valid() {
		return fmt.Sprintf("model: static schedule rejects unknown role %q at %s", string(p.Role), p)
	}
	return fmt.Sprintf("model: static schedule holds out-of-enum level %d for %s", uint8(l), p)
}

type assignmentSchedule struct {
	levels  map[Point]Level
	reasons map[Point]string
}

func ScheduleFromAssignments(assignments []mixedprecision.Assignment, roleOf func(module string) (Role, bool)) Schedule {
	levels := make(map[Point]Level, len(assignments))
	reasons := make(map[Point]string, len(assignments))
	if roleOf == nil {
		return assignmentSchedule{levels: levels, reasons: reasons}
	}
	for _, a := range assignments {
		role, ok := roleOf(a.Module)
		if !ok || !role.Valid() {
			continue
		}
		layer, ok := layerOfModule(a.Module)
		if !ok {
			continue
		}
		level, err := ParseLevel(a.Precision)
		mapped := err == nil
		for _, phase := range []Phase{PhasePrefill, PhaseDecode} {
			p := Point{Layer: layer, Role: role, Phase: phase}
			if mapped {
				levels[p] = level
				delete(reasons, p)
				continue
			}
			reasons[p] = fmt.Sprintf(
				"model: mixedprecision precision %q on module %q has no level", a.Precision, a.Module)
		}
	}
	return assignmentSchedule{levels: levels, reasons: reasons}
}

func layerOfModule(module string) (int, bool) {
	parts := strings.FieldsFunc(strings.ToLower(module), func(r rune) bool {
		return r == '.' || r == '/' || r == '_' || r == '-'
	})
	markers := map[string]bool{"layer": true, "layers": true, "blk": true, "block": true, "blocks": true, "h": true}
	best := -1
	for i, part := range parts {
		n, err := strconv.Atoi(part)
		if err != nil {
			continue
		}
		best = n
		if i > 0 && markers[parts[i-1]] {
			return n, true
		}
	}
	if best >= 0 {
		return best, true
	}
	return 0, false
}

func (s assignmentSchedule) LevelAt(p Point) Level { return s.levels[p] }

func (s assignmentSchedule) LevelFor(p Point) (Level, bool) {
	if !p.Role.Valid() {
		return LevelF32, false
	}
	if l, ok := s.levels[p]; ok && l.known() {
		return l, true
	}
	return LevelF32, false
}

func (s assignmentSchedule) refusalReason(p Point) string {
	if r, ok := s.reasons[p]; ok {
		return r
	}
	return fmt.Sprintf("model: no mixedprecision assignment covers %s", p)
}

type kvSchedule struct {
	kv       compute.KVPrecision
	fallback Level
}

func ScheduleKVPrecision(kv compute.KVPrecision, fallback Level) Schedule {
	return kvSchedule{kv: kv, fallback: fallback}
}

func kvLevel(kv compute.KVPrecision) (Level, bool) {
	switch kv {
	case compute.KVPrecisionF32:
		return LevelF32, true
	case compute.KVPrecisionQ8:
		return LevelQ8_0, true
	default:
		return LevelKVUnknown, false
	}
}

func (s kvSchedule) LevelAt(p Point) Level {
	if isKVRole(p.Role) {
		if l, ok := kvLevel(s.kv); ok {
			return l
		}
		return LevelKVUnknown
	}
	return s.fallback
}

func (s kvSchedule) LevelFor(p Point) (Level, bool) {
	if !p.Role.Valid() {
		return s.LevelAt(p), false
	}
	if isKVRole(p.Role) {
		// An unknown KV tier refuses even though LevelAt has no better answer to give.
		return kvLevel(s.kv)
	}
	l := s.fallback
	if !l.known() {
		return l, false
	}
	return l, true
}

func (s kvSchedule) refusalReason(p Point) string {
	if !p.Role.Valid() {
		return fmt.Sprintf("model: kvprecision schedule rejects unknown role %q", string(p.Role))
	}
	if isKVRole(p.Role) {
		if _, ok := kvLevel(s.kv); !ok {
			return fmt.Sprintf("model: kvprecision schedule rejects unknown KV tier %d at %s", uint8(s.kv), p)
		}
	}
	return fmt.Sprintf("model: kvprecision schedule fallback level %d is out of enum at %s", uint8(s.fallback), p)
}

// isKVRole reports whether a role is one of the three cache rows the KV tier governs.
func isKVRole(r Role) bool {
	switch r {
	case RoleKVK, RoleKVV, RoleKVKRaw:
		return true
	default:
		return false
	}
}

func scheduleReason(s Schedule, p Point) string {
	if r, ok := s.(reasoner); ok {
		return r.refusalReason(p)
	}
	return ""
}
