package agent

import (
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/codetools"
)

// finishScriptPlanner replays scripted completions in order and records every request it
// receives. Once the script is spent it answers with a plain final text turn.
type finishScriptPlanner struct {
	script []*Completion
	seen   [][]Message
	tools  [][]ToolDef
}

func (p *finishScriptPlanner) Model() string { return "finish-test-model" }

func (p *finishScriptPlanner) Complete(_ context.Context, msgs []Message, tools []ToolDef, _ ...SampleOpt) (*Completion, error) {
	p.seen = append(p.seen, append([]Message(nil), msgs...))
	p.tools = append(p.tools, tools)
	if len(p.script) == 0 {
		return finishText("default final answer"), nil
	}
	c := p.script[0]
	p.script = p.script[1:]
	return c, nil
}

func finishCall(id, name, args string) ToolCall {
	return ToolCall{ID: id, Type: "function", Function: Func{Name: name, Arguments: args}}
}

func finishTurn(calls ...ToolCall) *Completion {
	return &Completion{Message: Message{Role: RoleAssistant, ToolCalls: calls}, FinishReason: "tool_calls"}
}

func finishText(content string) *Completion {
	return &Completion{Message: Message{Role: RoleAssistant, Content: content}, FinishReason: "stop"}
}

func finishGetUser(id string) *Completion {
	return finishTurn(finishCall("call_"+id, toolGetUser, `{"user_id":"`+id+`"}`))
}

// finishCountMessages counts request messages whose content contains needle.
func finishCountMessages(msgs []Message, needle string) int {
	n := 0
	for _, m := range msgs {
		if strings.Contains(m.Content, needle) {
			n++
		}
	}
	return n
}

func TestFinishProtocolCapSynthesizesFinalAnswer(t *testing.T) {
	p := &finishScriptPlanner{script: []*Completion{
		finishGetUser("u1"), finishGetUser("u2"), finishGetUser("u3"),
		finishText("Summary: no files changed."),
	}}
	var log []traceEvent
	m, err := RunArm(context.Background(), p, "task", false, 3, &log, WithFinishProtocol(true), WithGracefulDrain(true))
	if err != nil {
		t.Fatalf("RunArm: %v", err)
	}
	if m.FinalAnswer != "Summary: no files changed." {
		t.Fatalf("FinalAnswer = %q", m.FinalAnswer)
	}
	if !m.HitTurnCap || !m.GracefulDrained || !m.SynthesizedFinalTurn {
		t.Fatalf("HitTurnCap=%v GracefulDrained=%v SynthesizedFinalTurn=%v, want all true", m.HitTurnCap, m.GracefulDrained, m.SynthesizedFinalTurn)
	}
	if m.FallbackFinalAnswer {
		t.Fatalf("FallbackFinalAnswer = true, want false when the model synthesized an answer")
	}
	if len(p.tools) != 4 || len(p.tools[3]) != 0 {
		t.Fatalf("synthesis call must carry no tools; calls=%d last tools=%d", len(p.tools), len(p.tools[len(p.tools)-1]))
	}
	last := p.seen[3]
	if finishCountMessages(last, finishSynthesisNudge) != 1 {
		t.Fatalf("synthesis request lacks the final-answer nudge")
	}
}

func TestFinishProtocolCapFallsBackWhenSynthesisEmpty(t *testing.T) {
	p := &finishScriptPlanner{script: []*Completion{
		finishGetUser("u1"), finishGetUser("u2"),
		{Message: Message{Role: RoleAssistant, ReasoningContent: "still thinking"}, FinishReason: "stop"},
	}}
	var log []traceEvent
	m, err := RunArm(context.Background(), p, "task", false, 2, &log, WithFinishProtocol(true), WithGracefulDrain(true))
	if err != nil {
		t.Fatalf("RunArm returned error %v; the finish protocol must still produce an answer", err)
	}
	if m.FinalAnswer == "" {
		t.Fatalf("FinalAnswer is empty; stdout must never be empty")
	}
	if !strings.Contains(m.FinalAnswer, "Summary built from the run") || !strings.Contains(m.FinalAnswer, toolGetUser) {
		t.Fatalf("fallback summary does not describe the run: %q", m.FinalAnswer)
	}
	if !m.FallbackFinalAnswer || m.SynthesizedFinalTurn {
		t.Fatalf("FallbackFinalAnswer=%v SynthesizedFinalTurn=%v, want true/false", m.FallbackFinalAnswer, m.SynthesizedFinalTurn)
	}
	if !m.HitTurnCap {
		t.Fatalf("HitTurnCap = false; the receipt must still show the cap")
	}
}

func TestFinishProtocolEmptyFinalGetsSynthesis(t *testing.T) {
	p := &finishScriptPlanner{script: []*Completion{
		finishText(""),
		finishText("Nothing needed changing."),
	}}
	var log []traceEvent
	m, err := RunArm(context.Background(), p, "task", false, 5, &log, WithFinishProtocol(true))
	if err != nil {
		t.Fatalf("RunArm: %v", err)
	}
	if m.FinalAnswer != "Nothing needed changing." {
		t.Fatalf("FinalAnswer = %q, want the synthesized answer", m.FinalAnswer)
	}
	if len(p.seen) != 2 {
		t.Fatalf("planner calls = %d, want 2 (empty final, then one synthesis)", len(p.seen))
	}
	if len(p.tools[1]) != 0 {
		t.Fatalf("synthesis turn must have no tools, got %d", len(p.tools[1]))
	}
	if m.HitTurnCap {
		t.Fatalf("HitTurnCap = true on a run that ended before the cap")
	}
}

func TestFinishProtocolDisabledKeepsEmptyFinal(t *testing.T) {
	p := &finishScriptPlanner{script: []*Completion{finishText("")}}
	var log []traceEvent
	m, err := RunArm(context.Background(), p, "task", false, 5, &log)
	if err != nil {
		t.Fatalf("RunArm: %v", err)
	}
	if m.FinalAnswer != "" || len(p.seen) != 1 {
		t.Fatalf("historical loop changed: FinalAnswer=%q calls=%d", m.FinalAnswer, len(p.seen))
	}
}

func TestFinishProtocolBudgetNoteOnce(t *testing.T) {
	// maxTurns=10: the threshold is max(3, 10/10)=3, so the note belongs to the request
	// made when 3 turns remain, which is turn index 7.
	script := make([]*Completion, 0, 10)
	for i := 0; i < 9; i++ {
		script = append(script, finishGetUser("u"))
	}
	script = append(script, finishText("done"))
	p := &finishScriptPlanner{script: script}
	var log []traceEvent
	if _, err := RunArm(context.Background(), p, "task", false, 10, &log, WithFinishProtocol(true)); err != nil {
		t.Fatalf("RunArm: %v", err)
	}
	firstAt := -1
	for i, msgs := range p.seen {
		if finishCountMessages(msgs, "Turn budget:") > 0 {
			if firstAt < 0 {
				firstAt = i
			}
		}
	}
	if firstAt != 7 {
		t.Fatalf("budget note first appeared at request %d, want 7", firstAt)
	}
	final := p.seen[len(p.seen)-1]
	if n := finishCountMessages(final, "Turn budget:"); n != 1 {
		t.Fatalf("budget note appears %d times in the final request, want exactly 1", n)
	}
	if !strings.Contains(finishNoteText(final, "Turn budget:"), "3 model turns remain") {
		t.Fatalf("budget note does not state the remaining turns: %q", finishNoteText(final, "Turn budget:"))
	}
}

func finishNoteText(msgs []Message, needle string) string {
	for _, m := range msgs {
		if strings.Contains(m.Content, needle) {
			return m.Content
		}
	}
	return ""
}

func TestFinishProtocolVerifyBeforeFinish(t *testing.T) {
	root := t.TempDir()
	catalog, err := ArmCodeTools(root)
	if err != nil {
		t.Fatalf("ArmCodeTools: %v", err)
	}
	t.Cleanup(DisarmCodeTools)
	write := `{"file_path":"notes.txt","content":"hello","mode":"create"}`
	p := &finishScriptPlanner{script: []*Completion{
		finishTurn(finishCall("w1", codetools.ToolWrite, write)),
		finishText("Wrote notes.txt."),
		finishTurn(finishCall("b1", codetools.ToolBash, `{"command":"echo verified","cwd":"."}`)),
		finishText("Wrote notes.txt and verified it."),
	}}
	var log []traceEvent
	m, err := RunArm(context.Background(), p, "task", true, 6, &log, WithToolCatalog(catalog), WithFinishProtocol(true))
	if err != nil {
		t.Fatalf("RunArm: %v", err)
	}
	if body, rerr := os.ReadFile(filepath.Join(root, "notes.txt")); rerr != nil || string(body) != "hello" {
		for _, ev := range log {
			t.Logf("trace tool=%s verdict=%s by=%s note=%s", ev.Tool, ev.Verdict, ev.By, ev.Note)
		}
		for _, m := range p.seen[1] {
			if m.Role == RoleTool {
				t.Logf("tool message: %s", m.Content)
			}
		}
		t.Fatalf("Write did not land: body=%q err=%v", body, rerr)
	}
	if len(p.seen) != 4 {
		t.Fatalf("planner calls = %d, want 4 (write, refused finish, bash, final)", len(p.seen))
	}
	if finishCountMessages(p.seen[2], finishVerifyNudge) != 1 {
		t.Fatalf("the unverified finish did not receive the verify-before-finish continuation")
	}
	if m.FinalAnswer != "Wrote notes.txt and verified it." {
		t.Fatalf("FinalAnswer = %q", m.FinalAnswer)
	}
}

func TestFinishStateVerifyNoteOnlyAfterUnverifiedMutation(t *testing.T) {
	f := newFinishState(true)
	if _, ok := f.verifyNote(5); ok {
		t.Fatalf("verify note fired with no mutation")
	}
	f.observe(codetools.ToolWrite, `{"file_path":"a.go","content":"x"}`, `{"status":"ok"}`, true, true)
	if _, ok := f.verifyNote(1); ok {
		t.Fatalf("verify note fired with fewer than two turns remaining")
	}
	if _, ok := f.verifyNote(4); !ok {
		t.Fatalf("verify note did not fire after an unverified mutation")
	}
	if _, ok := f.verifyNote(4); ok {
		t.Fatalf("verify note fired twice in one run")
	}

	g := newFinishState(true)
	g.observe(codetools.ToolEdit, `{"file_path":"a.go"}`, `ok`, true, true)
	g.observe(codetools.ToolBash, `{"command":"go test ./..."}`, `ok`, true, true)
	if _, ok := g.verifyNote(4); ok {
		t.Fatalf("verify note fired although a verification ran after the mutation")
	}

	h := newFinishState(true)
	h.observe(codetools.ToolWrite, `{"file_path":"a.go"}`, `{"status":"ERROR"}`, false, true)
	if _, ok := h.verifyNote(4); ok {
		t.Fatalf("a failed write counted as a mutation")
	}
}

func TestFinishStateIdenticalReadOnlyCallShortCircuits(t *testing.T) {
	f := newFinishState(true)
	args := `{"pattern":"func Greet","path":"."}`
	var content string
	if f.answerDuplicate(codetools.ToolGrep, args, &content) {
		t.Fatalf("first call reported as a duplicate")
	}
	f.observe(codetools.ToolGrep, args, "greet/greet.go:3: func Greet", true, true)
	if !f.answerDuplicate(codetools.ToolGrep, args, &content) || content != finishDedupeContent {
		t.Fatalf("identical Grep not short-circuited: content=%q", content)
	}
	if f.answerDuplicate(codetools.ToolGrep, `{"pattern":"other"}`, &content) {
		t.Fatalf("a different Grep was short-circuited")
	}
	f.observe(codetools.ToolWrite, `{"file_path":"a.go","content":"x"}`, `{"status":"ok"}`, true, true)
	if f.answerDuplicate(codetools.ToolGrep, args, &content) {
		t.Fatalf("a mutation did not clear the identical-call cache")
	}
}

func TestFinishProtocolUnknownToolListsCatalog(t *testing.T) {
	p := &finishScriptPlanner{script: []*Completion{
		finishTurn(finishCall("x1", "fak-commentref", `{}`)),
		finishText("Used a real tool instead."),
	}}
	var log []traceEvent
	if _, err := RunArm(context.Background(), p, "task", false, 5, &log, WithFinishProtocol(true)); err != nil {
		t.Fatalf("RunArm: %v", err)
	}
	if len(p.seen) < 2 {
		t.Fatalf("planner calls = %d", len(p.seen))
	}
	var result string
	for _, m := range p.seen[1] {
		if m.Role == RoleTool && m.ToolCallID == "x1" {
			result = m.Content
		}
	}
	if !strings.Contains(result, "UNKNOWN_TOOL") || !strings.Contains(result, toolGetUser) {
		t.Fatalf("unknown-tool result does not list the catalog: %q", result)
	}
}

func TestFinishProtocolDispatchesEveryCallInTurn(t *testing.T) {
	p := &finishScriptPlanner{script: []*Completion{
		finishTurn(
			finishCall("a", toolGetUser, `{"user_id":"u1"}`),
			finishCall("b", toolGetUser, `{"user_id":"u2"}`),
			finishCall("c", toolGetUser, `{"user_id":"u3"}`),
		),
		finishText("all three looked up"),
	}}
	var log []traceEvent
	if _, err := RunArm(context.Background(), p, "task", false, 5, &log, WithFinishProtocol(true)); err != nil {
		t.Fatalf("RunArm: %v", err)
	}
	answered := map[string]bool{}
	for _, m := range p.seen[1] {
		if m.Role == RoleTool {
			answered[m.ToolCallID] = true
		}
	}
	for _, id := range []string{"a", "b", "c"} {
		if !answered[id] {
			t.Fatalf("tool call %q of the turn was not dispatched; answered=%v", id, answered)
		}
	}
}

func TestFinishProtocolCodeAgentPromptIsShortProtocol(t *testing.T) {
	lines := strings.Split(strings.TrimSpace(codeAgentFinishSystemPrompt), "\n")
	if len(lines) > 15 {
		t.Fatalf("codeAgentFinishSystemPrompt has %d lines, want at most 15", len(lines))
	}
	for _, want := range []string{"ONE turn", "Read(file_paths=[...])", "Read a file before you edit", "delete the original", "small, targeted Edit hunks", "Verify before finishing", "plain-text answer", "Native Go only", ".py", "never single-quote go test -run", "0 prose comments in *_test.go", "Never weaken or rewrite existing test assertions", "TEST_TAMPER_REFUSED", "// fak-test:justify", "// fak-test:runtime"} {
		if !strings.Contains(codeAgentFinishSystemPrompt, want) {
			t.Fatalf("codeAgentFinishSystemPrompt missing protocol rule %q", want)
		}
	}
}

func TestFinishProtocolSeedsFinishPromptOnlyWhenEnabled(t *testing.T) {
	tools := []ToolDef{{Function: ToolDefFunction{Name: "Read"}}}
	off := resolveRunConfig([]RunOption{WithToolCatalog(tools)}).seedSystemPrompt()
	if !strings.Contains(off, jsonBody(CodeAgentSystemPrompt)) || strings.Contains(off, jsonBody(codeAgentFinishSystemPrompt)) {
		t.Fatalf("default caller must keep the historical standing prompt: %q", off)
	}
	on := resolveRunConfig([]RunOption{WithToolCatalog(tools), WithFinishProtocol(true)}).seedSystemPrompt()
	if !strings.Contains(on, jsonBody(codeAgentFinishSystemPrompt)) {
		t.Fatalf("finish protocol must seed the protocol prompt: %q", on)
	}
}

func TestFinishFailedReadOnlyCheckDoesNotVerify(t *testing.T) {
	f := newFinishState(true)
	f.observe(codetools.ToolEdit, `{"file_path":"x.go"}`, "ok", true, true)
	f.observe(codetools.ToolBash, `{"command":"go test ./..."}`, "FAIL", false, true)
	if _, ok := f.verifyNote(5); !ok {
		t.Fatal("a failed go test counted as verification; the verify-before-finish nudge must still fire")
	}
	g := newFinishState(true)
	g.observe(codetools.ToolEdit, `{"file_path":"x.go"}`, "ok", true, true)
	g.observe(codetools.ToolBash, `{"command":"go test ./..."}`, "ok", true, true)
	if _, ok := g.verifyNote(5); ok {
		t.Fatal("a passing go test must clear the verify-before-finish nudge")
	}
}

func TestFinishBashReadOnlyDetector(t *testing.T) {
	cases := map[string]bool{
		`{"command":"go test ./internal/agent/... 2>&1"}`: true,
		`{"command":"go vet ./internal/agent"}`:           true,
		`{"command":"cat a.go | grep -n Greet"}`:          true,
		`{"command":"sed -i s/a/b/ f.go"}`:                false,
		`{"command":"echo hi > f.txt"}`:                   false,
		`{"command":"mv old.go new.go"}`:                  false,
		`{"command":"rm -f stale.go"}`:                    false,
		`{"command":"gofmt -w greet/greet.go"}`:           false,
		`{"command":"go build ./cmd/fak"}`:                false,
		`{"command":"find . -name x -delete"}`:            false,
		`{"command":"echo $(rm -f a.go)"}`:                false,
		`{"command":"sed --in-place s/a/b/ f.go"}`:        false,
		`{"command":"sed -i.bak s/a/b/ f.go"}`:            false,
		`{"command":"sed -n 'w out.txt' f.go"}`:           false,
		`{"command":"sort -o out.txt in.txt"}`:            false,
		`{"command":"sort --output=out.txt in.txt"}`:      false,
		`{"command":"uniq in.txt out.txt"}`:               false,
		`{"command":"git diff --output=patch.txt"}`:       false,
		`{"command":"go env -w GOFLAGS=-mod=mod"}`:        false,
		`{"command":"sort in.txt"}`:                       true,
		`{"command":"uniq in.txt"}`:                       true,
		`{"command":"git diff HEAD"}`:                     true,
		`{"command":"sed -n 1,5p greet.go"}`:              true,
	}
	for args, want := range cases {
		if got := bashReadOnly(args); got != want {
			t.Fatalf("bashReadOnly(%s) = %v, want %v", args, got, want)
		}
	}
}

func TestFinishFallbackSummaryNamesApplyPatchTargets(t *testing.T) {
	f := newFinishState(true)
	patch := "--- a/greet/greet.go\n+++ b/greet/greet.go\n@@ -1 +1 @@\n-x\n+y\n"
	args, _ := json.Marshal(map[string]string{"patch": patch})
	f.observe(codetools.ToolApplyPatch, string(args), `{"status":"ok"}`, true, true)
	summary := f.fallbackSummary()
	if strings.Contains(summary, "No files were written or edited") {
		t.Fatalf("fallback summary denies writes after apply_patch: %q", summary)
	}
	if !strings.Contains(summary, "Files written or edited: greet/greet.go") {
		t.Fatalf("fallback summary does not name the patched file: %q", summary)
	}
	if _, ok := f.verifyNote(4); !ok {
		t.Fatalf("verify note did not fire after apply_patch")
	}
}

func TestFinishGrepCacheClearedByApplyPatch(t *testing.T) {
	f := newFinishState(true)
	args := `{"pattern":"func Greet","path":"."}`
	var content string
	f.observe(codetools.ToolGrep, args, "greet/greet.go:3: func Greet", true, true)
	patch := "--- a/greet/greet.go\n+++ b/greet/greet.go\n@@ -1 +1 @@\n-x\n+y\n"
	pargs, _ := json.Marshal(map[string]string{"patch": patch})
	f.observe(codetools.ToolApplyPatch, string(pargs), `{"status":"ok"}`, true, true)
	if f.answerDuplicate(codetools.ToolGrep, args, &content) {
		t.Fatalf("identical Grep answered from cache after apply_patch changed files")
	}
}

func TestFinishBashWriteCountsEvenWhenFailed(t *testing.T) {
	f := newFinishState(true)
	f.observe(codetools.ToolBash, `{"command":"sed -i s/a/b/ f.go"}`, "exit 1", false, true)
	summary := f.fallbackSummary()
	if strings.Contains(summary, "No files were written or edited") {
		t.Fatalf("a failed in-place sed was reported as no write: %q", summary)
	}
	if !strings.Contains(summary, "Shell commands may have changed files") {
		t.Fatalf("a failed in-place sed did not name the shell write: %q", summary)
	}
}

func TestFinishBashGofmtCountsAsMutation(t *testing.T) {
	f := newFinishState(true)
	f.observe(codetools.ToolBash, `{"command":"gofmt -w greet/greet.go"}`, "", true, true)
	if _, ok := f.verifyNote(4); !ok {
		t.Fatalf("verify note did not fire after a successful gofmt -w")
	}
}

func TestFinishBashGrepCacheClearedByAnyBashCall(t *testing.T) {
	f := newFinishState(true)
	args := `{"pattern":"func Greet","path":"."}`
	var content string
	f.observe(codetools.ToolGrep, args, "greet/greet.go:3: func Greet", true, true)
	if !f.answerDuplicate(codetools.ToolGrep, args, &content) {
		t.Fatalf("identical Grep not short-circuited before the Bash call")
	}
	// gofmt -w is a write the narrow mutation regex does not recognise; the cache must still end.
	f.observe(codetools.ToolBash, `{"command":"gofmt -w greet/greet.go"}`, "", true, true)
	if f.answerDuplicate(codetools.ToolGrep, args, &content) {
		t.Fatalf("identical Grep answered from cache after a Bash call that may have rewritten files")
	}
}

func TestFinishFallbackSummaryNamesUntrackedShellMutation(t *testing.T) {
	f := newFinishState(true)
	f.observe(codetools.ToolBash, `{"command":"echo hi > made.txt"}`, "", true, true)
	summary := f.fallbackSummary()
	if strings.Contains(summary, "No files were written or edited") {
		t.Fatalf("fallback summary denies writes after a shell mutation: %q", summary)
	}
	if !strings.Contains(summary, "Shell commands may have changed files") {
		t.Fatalf("fallback summary does not name the shell mutation: %q", summary)
	}
}

func TestFinishProtocolCapFallbackNamesShellMutation(t *testing.T) {
	root := t.TempDir()
	catalog, err := ArmCodeTools(root)
	if err != nil {
		t.Fatalf("ArmCodeTools: %v", err)
	}
	t.Cleanup(DisarmCodeTools)
	p := &finishScriptPlanner{script: []*Completion{
		finishTurn(finishCall("b1", codetools.ToolBash, `{"command":"echo hi > made.txt","cwd":"."}`)),
		finishText(""), finishText(""), finishText(""),
	}}
	var log []traceEvent
	m, err := RunArm(context.Background(), p, "task", true, 8, &log, WithToolCatalog(catalog), WithFinishProtocol(true))
	if err != nil {
		t.Fatalf("RunArm: %v", err)
	}
	if !m.FallbackFinalAnswer {
		t.Fatalf("FallbackFinalAnswer = false; the empty run should end on the deterministic summary")
	}
	if strings.Contains(m.FinalAnswer, "No files were written or edited") {
		t.Fatalf("receipt denies writes although a shell command wrote a file: %q", m.FinalAnswer)
	}
	if !strings.Contains(m.FinalAnswer, "Shell commands may have changed files") {
		t.Fatalf("fallback summary does not name the shell mutation: %q", m.FinalAnswer)
	}
}

func TestFinishPacingNoteUnmutatedAtHalfBudget(t *testing.T) {
	f := newFinishState(true)
	for turn := 0; turn < 15; turn++ {
		if note, ok := f.pacingNote(turn, 30); ok {
			t.Fatalf("pacingNote fired early at turn %d: %q", turn, note)
		}
	}
	note, ok := f.pacingNote(15, 30)
	if !ok {
		t.Fatalf("pacingNote did not fire at turn 15/30")
	}
	if !strings.Contains(note, "Pacing check:") || !strings.Contains(note, "minimal edit") {
		t.Fatalf("unexpected pacingNote text: %q", note)
	}
	if note2, ok2 := f.pacingNote(16, 30); ok2 {
		t.Fatalf("pacingNote fired a second time: %q", note2)
	}
}

func TestFinishPacingNoteSuppressedWhenMutatedOrSmallCap(t *testing.T) {
	mutated := newFinishState(true)
	mutated.observe(codetools.ToolWrite, `{"file_path":"a.go","content":"x"}`, "ok", true, true)
	if note, ok := mutated.pacingNote(15, 30); ok {
		t.Fatalf("pacingNote fired after mutation: %q", note)
	}

	small := newFinishState(true)
	if note, ok := small.pacingNote(3, 6); ok {
		t.Fatalf("pacingNote fired inside budget threshold at 3/6: %q", note)
	}

	var nilState *finishState
	if note, ok := nilState.pacingNote(15, 30); ok {
		t.Fatalf("nil finishState emitted pacingNote: %q", note)
	}
}

func TestFinishProtocolPacingNudgeInRunArm(t *testing.T) {
	script := make([]*Completion, 0, 10)
	for i := 0; i < 9; i++ {
		script = append(script, finishGetUser("u"))
	}
	script = append(script, finishText("done"))
	p := &finishScriptPlanner{script: script}
	var log []traceEvent
	if _, err := RunArm(context.Background(), p, "task", false, 10, &log, WithFinishProtocol(true)); err != nil {
		t.Fatalf("RunArm: %v", err)
	}
	firstAt := -1
	for i, msgs := range p.seen {
		if finishCountMessages(msgs, "Pacing check:") > 0 {
			firstAt = i
			break
		}
	}
	if firstAt != 5 {
		t.Fatalf("pacing note first appeared at request %d, want 5", firstAt)
	}
	final := p.seen[len(p.seen)-1]
	if n := finishCountMessages(final, "Pacing check:"); n != 1 {
		t.Fatalf("pacing note appears %d times in final request, want 1", n)
	}
}

func TestFinishBudgetNoteMutationAware(t *testing.T) {
	unmutated := newFinishState(true)
	note, ok := unmutated.budgetNote(26, 30)
	if !ok {
		t.Fatalf("budgetNote did not fire at 26/30")
	}
	if !strings.Contains(note, "no files have been edited yet") || !strings.Contains(note, "minimal edit") {
		t.Fatalf("unmutated budgetNote did not urge minimal edit: %q", note)
	}
	if strings.Contains(note, "Stop starting new work") {
		t.Fatalf("unmutated budgetNote told model to stop with no tool calls: %q", note)
	}

	mutated := newFinishState(true)
	mutated.observe(codetools.ToolEdit, `{"file_path":"a.go"}`, "ok", true, true)
	note, ok = mutated.budgetNote(26, 30)
	if !ok {
		t.Fatalf("mutated budgetNote did not fire at 26/30")
	}
	if !strings.Contains(note, "Stop starting new work") || !strings.Contains(note, "no tool calls") {
		t.Fatalf("mutated budgetNote did not urge wrap-up: %q", note)
	}

	late := newFinishState(true)
	note, ok = late.budgetNote(28, 30)
	if !ok {
		t.Fatalf("late unmutated budgetNote did not fire at 28/30")
	}
	if !strings.Contains(note, "Stop starting new work") {
		t.Fatalf("budgetNote with remaining < 3 should urge final answer: %q", note)
	}
}
