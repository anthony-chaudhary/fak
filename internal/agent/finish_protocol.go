package agent

import (
	"encoding/json"
	"fmt"
	"regexp"
	"strings"
	"sync"

	"github.com/anthony-chaudhary/fak/internal/abi"
	"github.com/anthony-chaudhary/fak/internal/codetools"
)

// finish_protocol.go — the finish protocol for the native code-agent path (WithFinishProtocol).
//
// A coding run that spends its turn budget on tool calls must still end with a usable
// answer, and the model must not end a run it has not verified. The protocol adds:
//   - a turn-budget note, once, when the remaining turns reach max(3, maxTurns*15/100);
//   - a one-shot verify-before-finish continuation after a successful edit with no
//     verification and at least two turns left;
//   - a no-tools synthesis turn for an empty final (and at the turn cap), with a
//     deterministic run summary when that turn still yields no text;
//   - a refusal of unknown tool names that lists the run's catalog;
//   - an identical-call short circuit for Grep and Glob between mutations.
//
// Every rule is behind the option. Unset, the loop is byte-for-byte the historical loop.

const (
	// finishSynthesisNudge is the content-free request for the final answer.
	finishSynthesisNudge = "Give the final answer now, in plain text, with no tool calls: what you changed, what you verified and its result, and anything left undone."
	// finishVerifyNudge is the one-shot continuation before finishing unverified work.
	finishVerifyNudge = "Before finishing: build or test the changed packages, grep for duplicate declarations or leftover copies of moved or relocated code, fix any problem, then give the final answer in plain text."
	// finishDedupeContent is the short result for an identical read-only call.
	finishDedupeContent = "identical call already answered earlier in this run; result unchanged"

	finishRecentResults = 3
	finishSnippetChars  = 160
	finishMinBudgetNote = 3
)

// WithFinishProtocol enables the native code-agent finish protocol for this run. The CLI
// enables it on the --native code-tools path; library callers opt in explicitly.
func WithFinishProtocol(enabled bool) RunOption {
	return func(c *runConfig) { c.finishProtocol = enabled }
}

// finishState is the per-run protocol state. A nil *finishState is the disabled protocol:
// every method is nil-safe and reports "nothing to do".
type finishState struct {
	mu           sync.Mutex
	budgetNoted  bool
	pacingNoted  bool
	mutated      bool // a successful mutation happened in this run
	shell        bool // a shell command that may have written files ran (any exit status); its paths are untracked
	verified     bool // a verification call ran after the last mutation
	verifyNudged bool // the one-shot verify continuation was already spent
	changed      []string
	recent       []string
	readOnly     map[string]string // identical-call cache for Grep/Glob, cleared by any call that is not Read, Grep, or Glob
}

func newFinishState(enabled bool) *finishState {
	if !enabled {
		return nil
	}
	return &finishState{readOnly: make(map[string]string)}
}

// finishBudgetThreshold is the remaining-turn count that triggers the budget note: 15% of
// the cap, never fewer than finishMinBudgetNote turns, so a finish-and-verify fits in it.
func finishBudgetThreshold(maxTurns int) int {
	if t := maxTurns * 15 / 100; t > finishMinBudgetNote {
		return t
	}
	return finishMinBudgetNote
}

func (f *finishState) pacingNote(turn, maxTurns int) (string, bool) {
	if f == nil || maxTurns <= 0 {
		return "", false
	}
	f.mu.Lock()
	defer f.mu.Unlock()
	if f.pacingNoted || f.mutated {
		return "", false
	}
	remaining := maxTurns - turn
	if turn < maxTurns/2 || remaining <= finishBudgetThreshold(maxTurns) {
		return "", false
	}
	f.pacingNoted = true
	return fmt.Sprintf("Pacing check: %d of %d turns used with no file edits yet. Stop exploring and make your minimal edit now, then run a quick test.", turn, maxTurns), true
}

// budgetNote returns the one-time budget note once the turn about to run is within the
// threshold of the last turn. turn is the zero-based index of the upcoming turn.
func (f *finishState) budgetNote(turn, maxTurns int) (string, bool) {
	if f == nil || maxTurns <= 0 {
		return "", false
	}
	f.mu.Lock()
	defer f.mu.Unlock()
	if f.budgetNoted {
		return "", false
	}
	remaining := maxTurns - turn
	if remaining > finishBudgetThreshold(maxTurns) {
		return "", false
	}
	f.budgetNoted = true
	if !f.mutated && remaining >= 3 {
		return fmt.Sprintf("Turn budget: %d model turns remain and no files have been edited yet. Make your minimal edit and run a quick test now, then give the final answer.", remaining), true
	}
	return fmt.Sprintf("Turn budget: %d model turns remain. Stop starting new work, verify what you changed, and give the final answer now with no tool calls.", remaining), true
}

// verifyNote returns the one-shot verify-before-finish continuation when the run mutated
// files without a later verification and at least two turns remain after this one.
func (f *finishState) verifyNote(turnsAfter int) (string, bool) {
	if f == nil {
		return "", false
	}
	f.mu.Lock()
	defer f.mu.Unlock()
	if !f.mutated || f.verified || f.verifyNudged || turnsAfter < 2 {
		return "", false
	}
	f.verifyNudged = true
	return finishVerifyNudge, true
}

// observe records one finished tool call: mutations, verification, the identical-call cache,
// and the material for the deterministic fallback summary.
func (f *finishState) observe(tool, rawArgs, content string, success, bashOffered bool) {
	if f == nil || content == finishDedupeContent {
		return
	}
	f.mu.Lock()
	defer f.mu.Unlock()
	f.recent = append(f.recent, tool+": "+snippet(content))
	if len(f.recent) > finishRecentResults {
		f.recent = f.recent[len(f.recent)-finishRecentResults:]
	}
	if !readOnlyTool(tool) {
		// Any call outside the read-only set can change files, successful or not, so it
		// ends the identical-call cache. This covers apply_patch and any shell shape.
		f.readOnly = make(map[string]string)
	}
	switch tool {
	case codetools.ToolWrite, codetools.ToolEdit:
		if success {
			f.recordMutation()
			f.noteChanged(targetPath(rawArgs))
		}
	case codetools.ToolApplyPatch:
		if success {
			f.recordMutation()
			for _, p := range patchTargets(rawArgs) {
				f.noteChanged(p)
			}
		}
	case codetools.ToolBash:
		if bashReadOnly(rawArgs) {
			// A failing check (a red go test or vet) is not verification: only a passing
			// read-only call clears the verify-before-finish nudge.
			if success {
				f.verified = true
			}
			break
		}
		// A shell command that may write files is untracked, and it counts even when it
		// exits nonzero: a partial write before a failure still changed files.
		f.shell = true
		f.verified = false
		if success {
			f.mutated = true
		}
	case codetools.ToolGrep:
		if !bashOffered && success {
			f.verified = true
		}
	}
	if success && (tool == codetools.ToolGrep || tool == codetools.ToolGlob) {
		f.readOnly[readOnlyKey(tool, rawArgs)] = content
	}
}

// answerDuplicate reports whether an identical Grep or Glob already ran since the last
// mutation. On a hit it writes the short result into *content and returns true.
func (f *finishState) answerDuplicate(tool, rawArgs string, content *string) bool {
	if f == nil || (tool != codetools.ToolGrep && tool != codetools.ToolGlob) {
		return false
	}
	f.mu.Lock()
	defer f.mu.Unlock()
	if _, ok := f.readOnly[readOnlyKey(tool, rawArgs)]; !ok {
		return false
	}
	*content = finishDedupeContent
	return true
}

// fallbackSummary is the deterministic final answer for a run whose model produced no text.
// It is built only from what the run did, so it never claims more than the receipts show.
func (f *finishState) fallbackSummary() string {
	var b strings.Builder
	b.WriteString("The run ended without a final answer from the model. Summary built from the run:\n")
	f.mu.Lock()
	defer f.mu.Unlock()
	if !f.mutated && !f.shell {
		b.WriteString("- No files were written or edited.\n")
	}
	if len(f.changed) > 0 {
		b.WriteString("- Files written or edited: " + strings.Join(f.changed, ", ") + "\n")
	}
	if f.shell {
		b.WriteString("- Shell commands may have changed files; those paths were not tracked individually.\n")
	}
	if f.mutated && len(f.changed) == 0 && !f.shell {
		b.WriteString("- Files were written or edited, but their paths were not recorded.\n")
	}
	if (f.mutated || f.shell) && !f.verified {
		b.WriteString("- The last edit was not verified by a later tool call.\n")
	}
	if len(f.recent) == 0 {
		b.WriteString("- No tool results were recorded.\n")
	}
	for _, line := range f.recent {
		b.WriteString("- Last tool result, " + line + "\n")
	}
	return strings.TrimRight(b.String(), "\n")
}

func (f *finishState) noteChanged(path string) {
	if path == "" {
		return
	}
	for _, p := range f.changed {
		if p == path {
			return
		}
	}
	f.changed = append(f.changed, path)
}

// unknownToolReceipt is the refusal for a call outside the run's catalog. It lists the
// names the model may call, so the next turn can use one of them.
func unknownToolReceipt(tool string, tools []ToolDef) string {
	names := make([]string, 0, len(tools))
	for _, t := range tools {
		names = append(names, t.Function.Name)
	}
	return ToolReceipt{
		Status:      ToolResultError,
		Reason:      "UNKNOWN_TOOL",
		Disposition: "RETRYABLE",
		Fix:         "call only the available tools: " + strings.Join(names, ", "),
		Detail:      fmt.Sprintf("tool %q is not in this run's catalog; no tool was executed", tool),
	}.JSON()
}

// finishSucceeded reports whether a finished call changed or read state without a refusal,
// denial, or tool error.
func finishSucceeded(isErr bool, verdict *abi.Verdict, evVerdict, content string) bool {
	if verdict != nil && verdict.Kind == abi.VerdictDeny {
		return false
	}
	return !isToolResultFailure(isErr, evVerdict, content)
}

// builtinToolNames is the name set of the built-in ToolCatalog, built once.
var builtinToolNames struct {
	once  sync.Once
	names map[string]bool
}

// isBuiltinToolName reports whether a name belongs to the built-in tool catalog. The finish
// protocol refuses only names that are not built-in: a built-in tool that this run did not
// advertise still dispatches as it always has, so the refusal targets genuinely unknown names.
func isBuiltinToolName(name string) bool {
	builtinToolNames.once.Do(func() {
		builtinToolNames.names = make(map[string]bool)
		for _, t := range ToolCatalog() {
			builtinToolNames.names[t.Function.Name] = true
		}
	})
	return builtinToolNames.names[name]
}

// readOnlyTool reports whether a tool only reads state. Every other tool can change files.
func readOnlyTool(tool string) bool {
	return tool == codetools.ToolRead || tool == codetools.ToolGrep || tool == codetools.ToolGlob
}

// bashReadOnlyCommands are the leading command words whose segments write nothing by
// themselves. Redirects, command substitution, and the in-place or output flags checked in
// bashSegmentReadOnly are the ways those words write.
var bashReadOnlyCommands = map[string]bool{
	"cat": true, "head": true, "tail": true, "ls": true, "rg": true, "grep": true,
	"wc": true, "sort": true, "uniq": true, "diff": true, "cmp": true, "stat": true,
	"file": true, "pwd": true, "echo": true, "printf": true, "true": true, "false": true,
	"test": true, "[": true, "sed": true, "find": true, "git": true, "go": true,
}

// gitReadOnlyVerbs and goReadOnlyVerbs are the subcommands that never write the tree.
// go build is excluded: a single main package writes its binary into the working directory.
var (
	gitReadOnlyVerbs = map[string]bool{"status": true, "diff": true, "log": true, "show": true, "rev-parse": true, "ls-files": true, "grep": true, "blame": true, "describe": true}
	goReadOnlyVerbs  = map[string]bool{"test": true, "vet": true, "list": true, "version": true, "env": true, "doc": true}
)

// bashReadOnly is a conservative check that a shell command cannot write files. Anything
// not provably read-only is treated as a possible write: a false positive only asks for one
// extra verification and an untracked-paths note, so it errs toward mutation.
func bashReadOnly(rawArgs string) bool {
	cmd := bashCommand(rawArgs)
	// Discarding redirects are read-only; any other redirect, or command substitution, is not.
	for _, safe := range []string{"2>&1", "2>/dev/null", ">/dev/null", "&>/dev/null"} {
		cmd = strings.ReplaceAll(cmd, safe, " ")
	}
	if strings.ContainsAny(cmd, ">`") || strings.Contains(cmd, "$(") || strings.Contains(cmd, "<(") {
		return false
	}
	for _, seg := range bashSegmentSplit.Split(cmd, -1) {
		if !bashSegmentReadOnly(strings.Fields(seg)) {
			return false
		}
	}
	return true
}

// bashSegmentSplit breaks a command line into its simple commands.
var bashSegmentSplit = regexp.MustCompile(`\|\||&&|[;|&\n]`)

func bashSegmentReadOnly(words []string) bool {
	if len(words) == 0 {
		return true
	}
	cmd := words[0]
	if strings.Contains(cmd, "=") || !bashReadOnlyCommands[cmd] {
		// A leading assignment or an unlisted command could write.
		return false
	}
	args := words[1:]
	switch cmd {
	case "git":
		if len(args) == 0 || !gitReadOnlyVerbs[args[0]] {
			return false
		}
		for _, a := range args {
			if strings.HasPrefix(a, "--output") {
				return false // git diff --output=FILE writes FILE
			}
		}
		return true
	case "go":
		if len(args) == 0 || !goReadOnlyVerbs[args[0]] {
			return false
		}
		for _, a := range args {
			if a == "-o" || a == "-c" || a == "-w" || a == "-u" || strings.HasPrefix(a, "-coverprofile") || strings.HasPrefix(a, "-cpuprofile") || strings.HasPrefix(a, "-memprofile") {
				return false // -w and -u are go env writes
			}
		}
		return true
	case "sed":
		for _, a := range args {
			switch {
			case strings.HasPrefix(a, "--"):
				if strings.HasPrefix(a, "--in-place") || strings.HasPrefix(a, "--file") {
					return false
				}
			case strings.HasPrefix(a, "-"):
				if strings.ContainsAny(a[1:], "if") {
					return false // in-place edit (-i, -ni) or script file (-f)
				}
			case strings.ContainsAny(a, "wW"):
				// A w/W command writes a named file. Any operand with w or W is treated as
				// a possible script, which errs toward mutation.
				return false
			}
		}
		return true
	case "sort":
		for _, a := range args {
			if a == "-o" || strings.HasPrefix(a, "--output") || shortFlagHas(a, 'o') {
				return false // sort -o FILE writes FILE
			}
		}
		return true
	case "uniq":
		// uniq [OPTION]... [INPUT [OUTPUT]]: a second operand is the output file.
		positional := 0
		for _, a := range args {
			if !strings.HasPrefix(a, "-") {
				positional++
			}
		}
		return positional <= 1
	case "find":
		for _, a := range args {
			switch a {
			case "-delete", "-exec", "-execdir", "-ok", "-okdir", "-fprint", "-fprint0", "-fls", "-fprintf":
				return false
			}
		}
		return true
	}
	return true
}

// shortFlagHas reports whether a is a short-option cluster (-abc) that includes letter.
func shortFlagHas(a string, letter byte) bool {
	return len(a) > 1 && a[0] == '-' && a[1] != '-' && strings.IndexByte(a[1:], letter) >= 0
}

// patchTargets lists the files an apply_patch call names, read from each "--- " header and
// the "+++ " header that follows it. A patch whose headers cannot be read yields none, and
// the caller then records only that a write happened.
func patchTargets(rawArgs string) []string {
	var args struct {
		Patch string `json:"patch"`
	}
	if json.Unmarshal([]byte(rawArgs), &args) != nil {
		return nil
	}
	lines := strings.Split(args.Patch, "\n")
	var out []string
	for i := 0; i+1 < len(lines); i++ {
		if !strings.HasPrefix(lines[i], "--- ") || !strings.HasPrefix(lines[i+1], "+++ ") {
			continue
		}
		p := strings.TrimSpace(strings.TrimPrefix(lines[i+1], "+++ "))
		if idx := strings.IndexByte(p, '\t'); idx >= 0 {
			p = strings.TrimSpace(p[:idx])
		}
		if p == "/dev/null" || p == "dev/null" {
			continue
		}
		p = strings.TrimPrefix(strings.TrimPrefix(p, "b/"), "a/")
		if p != "" {
			out = append(out, p)
		}
	}
	return out
}

func (f *finishState) recordMutation() {
	f.mutated = true
	f.verified = false
}

func bashCommand(rawArgs string) string {
	var args map[string]any
	if json.Unmarshal([]byte(rawArgs), &args) == nil {
		if cmd, ok := args["command"].(string); ok {
			return cmd
		}
	}
	return rawArgs
}

func targetPath(rawArgs string) string {
	var args map[string]any
	if json.Unmarshal([]byte(rawArgs), &args) != nil {
		return ""
	}
	for _, key := range []string{"file_path", "path"} {
		if p, ok := args[key].(string); ok {
			return p
		}
	}
	return ""
}

func readOnlyKey(tool, rawArgs string) string {
	return tool + "\x00" + rawArgs
}

func snippet(content string) string {
	s := strings.Join(strings.Fields(content), " ")
	if len(s) > finishSnippetChars {
		return s[:finishSnippetChars] + "..."
	}
	return s
}
