package agent

import (
	"context"
	"encoding/hex"
	"encoding/json"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/anthony-chaudhary/fak/internal/abi"
	"github.com/anthony-chaudhary/fak/internal/codetools"
)

// codeReadObservations owns the optimistic-concurrency versions learned by one
// RunArm. It deliberately captures the armed toolset and keeps no process-global
// version state, so a parent, child, or later run must perform its own Read.
type codeReadObservations struct {
	tools    *codetools.Toolset
	versions map[string]string
}

func newCodeReadObservations() *codeReadObservations {
	tools := armedCodeTools.Load()
	if tools == nil {
		return nil
	}
	return &codeReadObservations{tools: tools, versions: make(map[string]string)}
}

func (o *codeReadObservations) bind(tool, rawArgs string) string {
	if o == nil || o.tools == nil {
		return rawArgs
	}
	key, ok := o.tools.MutationObservationKey(tool, []byte(rawArgs))
	if !ok {
		return rawArgs
	}
	version, ok := o.versions[key]
	if !ok {
		return rawArgs
	}
	bound, ok := codetools.BindObservedVersion(tool, []byte(rawArgs), version)
	if !ok {
		return rawArgs
	}
	return string(bound)
}

func (o *codeReadObservations) commit(tool, rawArgs, content string, failed, denied bool) {
	if o == nil || o.tools == nil {
		return
	}
	switch tool {
	case codetools.ToolRead:
		if failed || denied {
			return
		}
		var result struct {
			FilePath string `json:"file_path"`
			Version  string `json:"version"`
			Files    []struct {
				FilePath string `json:"file_path"`
				Version  string `json:"version"`
			} `json:"files"`
		}
		if json.Unmarshal([]byte(content), &result) != nil {
			return
		}
		if len(result.Files) > 0 {
			for _, f := range result.Files {
				if !isFullFileVersion(f.Version) {
					continue
				}
				if key, ok := o.tools.ReadObservationKey(f.FilePath); ok {
					o.versions[key] = f.Version
				}
			}
			return
		}
		if !isFullFileVersion(result.Version) {
			return
		}
		key, ok := o.tools.ReadObservationKey(result.FilePath)
		if ok {
			o.versions[key] = result.Version
		}
	case codetools.ToolWrite, codetools.ToolEdit:
		key, ok := o.tools.MutationObservationKey(tool, []byte(rawArgs))
		if !ok {
			return
		}
		// A successful mutation creates a new version that was not observed by Read.
		// A stale refusal proves this observation can no longer authorize a retry.
		if (!failed && !denied) || strings.Contains(content, codetools.CodeStaleVersion) {
			delete(o.versions, key)
		}
	}
}

func isFullFileVersion(version string) bool {
	if !strings.HasPrefix(version, "fv1:") || len(version) != len("fv1:")+64 {
		return false
	}
	_, err := hex.DecodeString(strings.TrimPrefix(version, "fv1:"))
	return err == nil
}

// codetools.go — arming the kernel-mediated coding filesystem tools (Read/Write/Edit/Grep/Glob) on the
// owned loop (#6703, child of #6658).
//
// The loop's built-in catalog is the deterministic mock fixture and its only real
// filesystem engine is readengine.go's read-only `fak_read` MCP miss path. So an operator
// asking the native harness to perform a coding task had nothing to dispatch. This file
// is the seam that changes: it binds internal/codetools' engines + adjudicator rung into
// the process registries and teaches Configure()'s policy to admit the configured coding
// tools, so a coding tool proposed by the model crosses the SAME k.Syscall boundary as
// every other tool call — adjudicated, counted, journaled, and dispatched to a registered
// engine.
//
// WHY A GATE RATHER THAN A DIRECT REGISTRATION. abi.RegisterAdjudicator APPENDS, so
// arming twice would stack two rungs that both decide every call. codeToolGate is
// registered once per registry and holds the live toolset behind an atomic pointer, so
// re-arming (a second run, a test, a re-Configure) swaps the toolset instead of growing
// the chain. Unarmed, the gate defers on every call and the loop is byte-for-byte the
// historical loop.

// codeToolRank places the gate before the rank-100 monitor (adjudicator.Default) so it
// can pin abi.ToolCall.Engine while that rung still has the final say on the call, and
// after the cheap shape rungs (grammar 5, ratelimit 8, preflight 10) that should get to
// refuse a malformed call before a filesystem path is ever canonicalized.
const codeToolRank = 20

// codeToolGate is the single registered adjudicator link for the coding tools. It
// owns no policy itself: it forwards to whichever Toolset is currently armed.
type codeToolGate struct{}

var (
	// armedCodeTools is the live toolset, or nil when the coding tools are not armed.
	armedCodeTools atomic.Pointer[codetools.Toolset]
	// Serialize the presence check and registration so concurrent arming cannot
	// append duplicate gates, including after a test clears the ABI registry.
	codeToolGateMu sync.Mutex
)

func ensureCodeToolGate() {
	codeToolGateMu.Lock()
	defer codeToolGateMu.Unlock()
	for _, rung := range abi.Adjudicators() {
		if _, ok := rung.(codeToolGate); ok {
			return
		}
	}
	// A process-lifetime sync.Once cannot restore a gate after ResetForTest.
	// Re-arm the same routing/policy gate at its canonical rank, never a substitute.
	abi.RegisterAdjudicator(codeToolRank, codeToolGate{})
}

// Caps advertises no optional capabilities.
func (codeToolGate) Caps() []abi.Capability { return nil }

// Adjudicate forwards to the armed toolset's rung, or defers when nothing is armed —
// which is what keeps installing this gate from changing any verdict on a loop that never
// asked for the coding tools.
func (codeToolGate) Adjudicate(ctx context.Context, c *abi.ToolCall) abi.Verdict {
	ts := armedCodeTools.Load()
	if ts == nil {
		return abi.Verdict{Kind: abi.VerdictDefer, By: codetools.RungName}
	}
	if c.Tool == ToolSkill {
		if armedSkills.Load() == nil {
			return abi.Verdict{Kind: abi.VerdictDefer, By: codetools.RungName}
		}
		c.Engine = SkillDriverID
		return abi.Verdict{Kind: abi.VerdictAllow, By: codetools.RungName}
	}
	return ts.Adjudicate(ctx, c)
}

// ArmCodeTools builds a codetools Toolset confined to root (empty => the process cwd),
// registers its engines, installs the gate once, and returns the planner-facing catalog
// in the loop's ToolDef shape.
//
// Call it BEFORE the run: Configure() reads the armed state to widen the loop's
// adjudicator policy, and Configure runs at the start of every fak-arm RunArm.
func ArmCodeTools(root string) ([]ToolDef, error) {
	return armCodeTools(root, false)
}

// ArmFocusedCodeTools uses the same kernel catalog with Bash narrowed to focused tests
// and diff/status inspection for browser-operated coding sessions.
func ArmFocusedCodeTools(root string) ([]ToolDef, error) {
	return armCodeTools(root, true)
}

// ArmCodeToolsWithSkills arms coding tools and discovers skills in root plus extraDirs.
func ArmCodeToolsWithSkills(root string, focused bool, extraDirs ...string) ([]ToolDef, error) {
	return armCodeToolsFull(root, focused, false, true, nil, extraDirs...)
}

func armCodeTools(root string, focused bool) ([]ToolDef, error) {
	return armCodeToolsFull(root, focused, false, true, nil)
}

// CodeToolsOptions configures coding tools and skills arming.
type CodeToolsOptions struct {
	Root                 string
	Focused              bool
	ExactCommandsOnly    bool
	EnableSkills         bool
	SkillsDir            string
	ExtraDirs            []string
	EnableContextControl bool
	ExactAllowedCommands []string
	MaxCommandTime       time.Duration
	EnableQuestion       bool
	QuestionResolver     QuestionResolver
}

// ArmCodeToolsWithOptions arms coding tools with optional fine-grained skills control.
func ArmCodeToolsWithOptions(opts CodeToolsOptions) ([]ToolDef, error) {
	var extraDirs []string
	if opts.SkillsDir != "" {
		extraDirs = append(extraDirs, opts.SkillsDir)
	}
	extraDirs = append(extraDirs, opts.ExtraDirs...)
	defs, err := armCodeToolsFullWithMaxCommandTime(opts.Root, opts.Focused, opts.ExactCommandsOnly, opts.EnableSkills, opts.ExactAllowedCommands, opts.MaxCommandTime, extraDirs...)
	if err != nil {
		return nil, err
	}
	if opts.EnableContextControl {
		ccDefs, err := ArmContextControl()
		if err != nil {
			return nil, err
		}
		defs = append(defs, ccDefs...)
	}
	if opts.EnableQuestion {
		r := opts.QuestionResolver
		if r == nil {
			r = &FallbackResolver{}
		}
		ArmQuestionTool(r)
		defs = append(defs, QuestionToolCatalog()...)
	}
	return defs, nil
}

func armCodeToolsFull(root string, focused, exactCommandsOnly, enableSkills bool, exactAllowedCommands []string, extraDirs ...string) ([]ToolDef, error) {
	return armCodeToolsFullWithMaxCommandTime(root, focused, exactCommandsOnly, enableSkills, exactAllowedCommands, 0, extraDirs...)
}

func armCodeToolsFullWithMaxCommandTime(root string, focused, exactCommandsOnly, enableSkills bool, exactAllowedCommands []string, maxCommandTime time.Duration, extraDirs ...string) ([]ToolDef, error) {
	limits := codetools.DefaultLimits()
	if maxCommandTime != 0 {
		limits.MaxCommandTime = maxCommandTime
	}
	ts, err := codetools.New(codetools.Config{
		Root:                 root,
		FocusedCommands:      focused,
		ExactCommandsOnly:    exactCommandsOnly,
		ExactAllowedCommands: exactAllowedCommands,
		Limits:               limits,
	})
	if err != nil {
		return nil, err
	}
	ts.RegisterEngines()
	RegisterSkillDriver()
	if prev := armedCodeTools.Swap(ts); prev != nil {
		prev.Close()
	}

	if enableSkills {
		reg, err := DiscoverSkills(root, extraDirs...)
		if err != nil {
			reg = NewSkillRegistry()
		}
		armedSkills.Store(reg)
	} else {
		armedSkills.Store(nil)
	}

	ensureCodeToolGate()
	return CodeToolCatalog(), nil
}

// DisarmCodeTools drops the armed toolset, restoring the historical loop. The gate stays
// registered but defers, so nothing has to be unregistered from a frozen registry.
func DisarmCodeTools() {
	if ts := armedCodeTools.Swap(nil); ts != nil {
		ts.Close()
	}
	armedSkills.Store(nil)
	DisarmContextControl()
	DisarmQuestionTool()
}

// CodeToolCatalog renders the coding tools as loop ToolDefs. Empty when unarmed, so
// a caller can splice it into a catalog unconditionally.
func CodeToolCatalog() []ToolDef {
	if armedCodeTools.Load() == nil {
		if armedQuestion.Load() != nil {
			return QuestionToolCatalog()
		}
		return nil
	}
	defs := codetools.Catalog()
	out := make([]ToolDef, 0, len(defs)+3)
	for _, d := range defs {
		out = append(out, ToolDef{Type: "function", Function: ToolDefFunction{
			Name:        d.Name,
			Description: d.Description,
			Parameters:  d.Parameters,
		}})
	}
	if reg := armedSkills.Load(); reg != nil {
		out = append(out, reg.ToolDef())
	}
	if armedContextControl.Load() != nil {
		out = append(out, ContextControlCatalog()...)
	}
	if armedQuestion.Load() != nil {
		out = append(out, QuestionToolCatalog()...)
	}
	return out
}

// codeToolMeta returns the vDSO scope meta for a coding tool, or nil when the tool is not
// one. Sourcing it from codetools.CallMeta rather than the loop's own readOnlyTools table
// is what keeps the catalog's read-only bit and the cache key from drifting apart: one
// source of truth for "does this tool mutate", consulted by both.
func codeToolMeta(tool string) map[string]string {
	if tool == ToolQuestion && armedQuestion.Load() != nil {
		if m, ok := questionMeta(tool); ok {
			return m
		}
	}
	if armedCodeTools.Load() == nil {
		return nil
	}
	if tool == ToolSkill {
		return map[string]string{
			"readOnlyHint":   "true",
			"idempotentHint": "true",
		}
	}
	if tool == ToolContextControl {
		if m, ok := contextControlMeta(tool); ok {
			return m
		}
	}
	for _, d := range codetools.Catalog() {
		if d.Name == tool {
			return codetools.CallMeta(tool, "")
		}
	}
	return nil
}

// codeToolAllow returns the tool names the armed toolset admits, for Configure() to fold
// into the loop's adjudicator policy. Empty when unarmed.
func codeToolAllow() []string {
	if armedCodeTools.Load() == nil {
		if armedQuestion.Load() != nil {
			return []string{ToolQuestion}
		}
		return nil
	}
	names := make([]string, 0, len(codetools.Catalog())+3)
	for _, d := range codetools.Catalog() {
		names = append(names, d.Name)
	}
	if armedSkills.Load() != nil {
		names = append(names, ToolSkill)
	}
	if armedContextControl.Load() != nil {
		names = append(names, ToolContextControl)
	}
	if armedQuestion.Load() != nil {
		names = append(names, ToolQuestion)
	}
	return names
}
