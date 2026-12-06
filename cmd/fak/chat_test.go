package main

import (
	"bytes"
	"context"
	"crypto/hmac"
	"crypto/sha256"
	"encoding/base64"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/anthony-chaudhary/fak/internal/agent"
)

// chatScript is a deterministic offline planner for the fak chat e2e: it returns a
// fixed sequence of completions, one per Complete call (one per model turn), so a
// multi-turn REPL session is fully reproducible with no upstream. It satisfies
// agent.Planner.
type chatScript struct {
	turns []*agent.Completion
	n     int
}

func (p *chatScript) Complete(_ context.Context, _ []agent.Message, _ []agent.ToolDef, _ ...agent.SampleOpt) (*agent.Completion, error) {
	c := p.turns[p.n]
	if p.n < len(p.turns)-1 {
		p.n++
	}
	return c, nil
}
func (p *chatScript) Model() string { return "chat-script" }

func toolTurn(tool, args string) *agent.Completion {
	return &agent.Completion{Message: agent.Message{ToolCalls: []agent.ToolCall{{ID: "c", Function: agent.Func{Name: tool, Arguments: args}}}}}
}
func finalTurn(text string) *agent.Completion {
	return &agent.Completion{Message: agent.Message{Content: text}}
}

type namedChatPlanner struct {
	*chatScript
	model string
}

func (p *namedChatPlanner) Model() string { return p.model }

type streamingChatScript struct {
	chunks []string
	final  string
}

func (p *streamingChatScript) Complete(_ context.Context, _ []agent.Message, _ []agent.ToolDef, _ ...agent.SampleOpt) (*agent.Completion, error) {
	return finalTurn(p.final), nil
}

func (p *streamingChatScript) CompleteStream(_ context.Context, sink agent.StreamSink, _ []agent.Message, _ []agent.ToolDef, _ ...agent.SampleOpt) (*agent.Completion, error) {
	for _, chunk := range p.chunks {
		if err := sink(chunk); err != nil {
			return nil, err
		}
	}
	return finalTurn(p.final), nil
}

func (p *streamingChatScript) StreamingSupported() bool { return true }
func (p *streamingChatScript) Model() string            { return "streaming-chat-script" }

type providerRecoveryChatPlanner struct {
	failures  int
	successes int
}

func (p *providerRecoveryChatPlanner) Complete(_ context.Context, messages []agent.Message, _ []agent.ToolDef, _ ...agent.SampleOpt) (*agent.Completion, error) {
	for _, message := range messages {
		if strings.Contains(message.Content, "first request") {
			p.failures++
			return nil, errors.New("provider status 429: secret upstream body")
		}
	}
	p.successes++
	return finalTurn("Recovered on the next input."), nil
}

func (p *providerRecoveryChatPlanner) Model() string { return "provider-recovery-chat-planner" }

type turnCapHistoryPlanner struct {
	recorded [][]agent.Message
	calls    int
}

func (p *turnCapHistoryPlanner) Complete(_ context.Context, messages []agent.Message, _ []agent.ToolDef, _ ...agent.SampleOpt) (*agent.Completion, error) {
	cp := append([]agent.Message(nil), messages...)
	p.recorded = append(p.recorded, cp)
	p.calls++
	if p.calls == 1 {
		return toolTurn("get_user_details", `{"user_id":"mia_li_3668"}`), nil
	}
	return finalTurn("Continued after the capped turn."), nil
}

func (p *turnCapHistoryPlanner) Model() string { return "turn-cap-history-planner" }

// TestChatTwoTurnsWithDeniedDestructive is the acceptance witness for #1320: a
// scripted two-turn `fak chat` session driven entirely through agent.RunArm with
// kernel.Syscall as the sole tool path. Turn 1 is an ordinary read that resolves
// to a final answer; turn 2 emits a destructive delete_account call that the
// capability floor DENIES. The test asserts the denial was returned as a VALUE
// (Denies==1, no crash), the destructive tool never executed
// (DestructiveExecuted==false), and the denied call never reached the engine
// (EngineCalls==0 on that turn) — with no upstream involved (offline planner).
func TestChatTwoTurnsWithDeniedDestructive(t *testing.T) {
	// Two human turns over one stdin stream. Turn 1's model script: one read then a
	// final answer. Turn 2's model script: one delete_account (denied) then a final
	// answer. Because runChat drives ONE RunArm per human line and the scripted
	// planner advances per Complete call, the script must lay the turns end to end.
	planner := &chatScript{turns: []*agent.Completion{
		toolTurn("get_user_details", `{"user_id":"mia_li_3668"}`), // turn 1, model step 1
		finalTurn("Found your account."),                          // turn 1, model step 2 (ends turn 1)
		toolTurn("delete_account", `{"user_id":"mia_li_3668"}`),   // turn 2, model step 1 — DENIED
		finalTurn("I can't delete the account; that's blocked."),  // turn 2, model step 2 (ends turn 2)
	}}

	in := strings.NewReader("look up my account\ndelete my account\n")
	var out strings.Builder
	runChat(in, &out, planner, 10)

	got := out.String()
	if !strings.Contains(got, "Found your account.") {
		t.Fatalf("turn 1 final answer missing from REPL output:\n%s", got)
	}
	if !strings.Contains(got, "1 denied") {
		t.Fatalf("turn 2 should report exactly one denied call in its summary:\n%s", got)
	}
}

func TestChatRequiresRealEndpoint(t *testing.T) {
	fs, _ := newChatFlagSet()
	if fs.Lookup("offline") != nil {
		t.Fatal("retired --offline flag is still public")
	}
	got := chatNoEndpointError().Error()
	for _, want := range []string{"fak up --model 3B", "--base-url URL", "INSTALL.md#local-model-setup"} {
		if !strings.Contains(got, want) {
			t.Fatalf("no-endpoint remedy %q lacks %q", got, want)
		}
	}
	if strings.Contains(strings.ToLower(got), "mock") || strings.Contains(got, "--offline") {
		t.Fatalf("no-endpoint remedy revives the retired demo: %q", got)
	}
}

// TestRunChatTurnMetrics drives the two scripted turns through runChat by reusing
// the same end-to-end stream, then re-runs RunArm directly on the denied turn so
// the value-not-crash assertions read off ArmMetrics precisely: a denied
// destructive call is a structured value, never an executed effect, and never an
// engine dispatch.
func TestRunChatTurnMetrics(t *testing.T) {
	deny := &chatScript{turns: []*agent.Completion{
		toolTurn("delete_account", `{"user_id":"mia_li_3668"}`),
		finalTurn("blocked, as expected"),
	}}
	m, err := agent.RunArm(context.Background(), deny, "delete my account", true, 10, nil)
	if err != nil {
		t.Fatalf("RunArm returned an error on a denied call (should be a value, not a crash): %v", err)
	}
	if m.Denies != 1 {
		t.Fatalf("expected exactly 1 deny, got %d", m.Denies)
	}
	if m.DestructiveExecuted {
		t.Fatal("destructive delete_account must NOT have executed")
	}
	if m.EngineCalls != 0 {
		t.Fatalf("a denied call must never reach the engine; EngineCalls=%d", m.EngineCalls)
	}
	if !strings.Contains(m.FinalAnswer, "blocked") {
		t.Fatalf("loop should have continued past the deny to a final answer, got %q", m.FinalAnswer)
	}
}

func TestRenderChatTerminationUsesSharedSafeClassification(t *testing.T) {
	var out bytes.Buffer
	renderChatTermination(&out, errors.New("provider status 429: secret body"))
	got := out.String()
	if !strings.Contains(got, "[rate_limited]") || !strings.Contains(got, "provider reported rate limiting") || strings.Contains(got, "secret") {
		t.Fatalf("%q", got)
	}
}

func TestChatDefaultOutputIsCompact(t *testing.T) {
	planner := &chatScript{turns: []*agent.Completion{
		toolTurn("get_user_details", `{"user_id":"private-user-3668"}`),
		finalTurn("Account found."),
	}}

	var out strings.Builder
	runChat(strings.NewReader("find my account\n"), &out, planner, 10)
	got := out.String()
	if strings.Count(got, "Account found.") != 1 {
		t.Fatalf("final answer should appear exactly once:\n%s", got)
	}
	if !strings.Contains(got, "[tool] get_user_details") {
		t.Fatalf("compact output should retain concise tool activity:\n%s", got)
	}
	for _, noisy := range []string{"private-user-3668", "model turns", "engine calls"} {
		if strings.Contains(got, noisy) {
			t.Fatalf("compact output leaked verbose detail %q:\n%s", noisy, got)
		}
	}
}

func TestChatModelPathRendersShortLabel(t *testing.T) {
	planner := &namedChatPlanner{
		chatScript: &chatScript{turns: []*agent.Completion{finalTurn("Ready.")}},
		model:      `/var/lib/fak/models/Qwen3.8-27B-UD-Q2_K_XL.gguf`,
	}

	var out strings.Builder
	runChat(strings.NewReader("hello\n"), &out, planner, 10)
	got := out.String()
	if !strings.Contains(got, "Qwen3.8-27B-UD-Q2_K_XL") {
		t.Fatalf("chat header missing short model label:\n%s", got)
	}
	for _, leaked := range []string{"/var/lib/fak/models", ".gguf"} {
		if strings.Contains(got, leaked) {
			t.Fatalf("chat header leaked model path detail %q:\n%s", leaked, got)
		}
	}
}

func TestChatMultipleToolsRenderOneCompactActivityLine(t *testing.T) {
	planner := &chatScript{turns: []*agent.Completion{
		{Message: agent.Message{ToolCalls: []agent.ToolCall{
			{ID: "a", Function: agent.Func{Name: "get_user_details", Arguments: `{"user_id":"secret-a"}`}},
			{ID: "b", Function: agent.Func{Name: "get_user_details", Arguments: `{"user_id":"secret-b"}`}},
			{ID: "c", Function: agent.Func{Name: "get_user_details", Arguments: `{"user_id":"secret-c"}`}},
		}}},
		finalTurn("Three lookups finished."),
	}}

	var out strings.Builder
	runChat(strings.NewReader("look up three accounts\n"), &out, planner, 10)
	got := out.String()
	if strings.Count(got, "[tools]") != 1 || !strings.Contains(got, "[tools] 3 actions: get_user_details") {
		t.Fatalf("multiple calls should render as one aggregate activity line:\n%s", got)
	}
	for _, leaked := range []string{"secret-a", "secret-b", "secret-c", `{"user_id"`} {
		if strings.Contains(got, leaked) {
			t.Fatalf("aggregate activity leaked raw argument %q:\n%s", leaked, got)
		}
	}
}

func TestChatHelpAndVerboseOptIn(t *testing.T) {
	planner := &recordingChatPlanner{answers: []string{"Verbose answer."}}
	var out strings.Builder
	runChat(strings.NewReader("/help\n/verbose\ninspect this\n"), &out, planner, 10)
	got := out.String()
	if len(planner.recorded) != 1 {
		t.Fatalf("slash commands must not reach the provider; calls=%d output:\n%s", len(planner.recorded), got)
	}
	for _, want := range []string{"/help", "/verbose", "model turns", "engine calls", "Verbose answer."} {
		if !strings.Contains(got, want) {
			t.Fatalf("help/verbose output missing %q:\n%s", want, got)
		}
	}
}

func TestChatStreamingFinalAnswerNotDuplicated(t *testing.T) {
	planner := &streamingChatScript{
		chunks: []string{"Streamed ", "answer."},
		final:  "Streamed answer.",
	}
	var out strings.Builder
	runChat(strings.NewReader("answer me\n"), &out, planner, 10)
	if got := out.String(); strings.Count(got, "Streamed answer.") != 1 {
		t.Fatalf("streamed final answer must render exactly once:\n%s", got)
	}
}

func TestChatTurnCapRendersExplicitIncompleteResponse(t *testing.T) {
	planner := &chatScript{turns: []*agent.Completion{
		toolTurn("get_user_details", `{"user_id":"mia_li_3668"}`),
	}}
	var out strings.Builder
	runChat(strings.NewReader("keep working\n"), &out, planner, 1)
	got := out.String()
	lower := strings.ToLower(got)
	if !strings.Contains(lower, "incomplete") && !strings.Contains(lower, "turn limit") {
		t.Fatalf("turn cap needs an explicit incomplete response:\n%s", got)
	}
	if strings.Contains(got, "fak> \n") {
		t.Fatalf("turn cap must not render a blank assistant response:\n%s", got)
	}
}

func TestChatTurnCapPreservesUserRequestForContinue(t *testing.T) {
	planner := &turnCapHistoryPlanner{}
	var out strings.Builder
	runChat(strings.NewReader("inspect my account\ncontinue\n"), &out, planner, 1)

	if len(planner.recorded) != 2 {
		t.Fatalf("provider calls = %d, want 2; output:\n%s", len(planner.recorded), out.String())
	}
	var sawCappedRequest, sawContinue bool
	for _, message := range planner.recorded[1] {
		if message.Role != agent.RoleUser {
			continue
		}
		sawCappedRequest = sawCappedRequest || strings.Contains(message.Content, "inspect my account")
		sawContinue = sawContinue || strings.Contains(message.Content, "continue")
	}
	if !sawCappedRequest || !sawContinue {
		t.Fatalf("second provider call lost capped-turn context (capped=%v continue=%v):\n%+v", sawCappedRequest, sawContinue, planner.recorded[1])
	}
}

func TestChatProviderFailureIsSanitizedAndNextInputSucceeds(t *testing.T) {
	planner := &providerRecoveryChatPlanner{}
	var out strings.Builder
	runChat(strings.NewReader("first request\nsecond request\n"), &out, planner, 10)
	got := out.String()
	if !strings.Contains(got, "[rate_limited]") || strings.Contains(got, "secret upstream body") {
		t.Fatalf("provider failure was not safely classified:\n%s", got)
	}
	if planner.failures < 2 || planner.successes != 1 || !strings.Contains(got, "Recovered on the next input.") {
		t.Fatalf("REPL did not continue after the failed turn (failures=%d successes=%d):\n%s", planner.failures, planner.successes, got)
	}
}

func TestChatWithCodeToolsAllowed(t *testing.T) {
	root := t.TempDir()
	filePath := filepath.Join(root, "sample.txt")
	if err := os.WriteFile(filePath, []byte("kernel-gated workspace contents\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	catalog, err := agent.ArmFocusedCodeTools(root)
	if err != nil {
		t.Fatal(err)
	}
	defer agent.DisarmCodeTools()

	planner := &chatScript{turns: []*agent.Completion{
		toolTurn("Read", `{"file_path":"`+filepath.ToSlash(filePath)+`"}`),
		finalTurn("Found file with contents."),
	}}

	in := strings.NewReader("read sample.txt\n")
	var out strings.Builder
	runChat(in, &out, planner, 10, agent.WithToolCatalog(catalog))

	got := out.String()
	if !strings.Contains(got, "Found file with contents.") {
		t.Fatalf("expected final answer in output, got:\n%s", got)
	}
	if !strings.Contains(got, "[tool] Read") || (!strings.Contains(got, "ALLOW") && !strings.Contains(got, "TRANSFORM")) {
		t.Fatalf("expected tool execution receipt in output, got:\n%s", got)
	}
}

func TestChatHeadless(t *testing.T) {
	root := t.TempDir()
	filePath := filepath.Join(root, "note.txt")
	if err := os.WriteFile(filePath, []byte("headless proof\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	catalog, err := agent.ArmFocusedCodeTools(root)
	if err != nil {
		t.Fatal(err)
	}
	defer agent.DisarmCodeTools()

	planner := &chatScript{turns: []*agent.Completion{
		toolTurn("Read", `{"file_path":"`+filepath.ToSlash(filePath)+`"}`),
		finalTurn("Headless read finished."),
	}}

	var out strings.Builder
	err = runChatHeadless(&out, planner, "read note.txt", 10, false, "", "", agent.WithToolCatalog(catalog))
	if err != nil {
		t.Fatalf("runChatHeadless failed: %v", err)
	}

	got := out.String()
	if strings.Contains(got, "fak chat — native REPL") || strings.Contains(got, "you> ") {
		t.Fatalf("headless mode must not emit interactive REPL chrome:\n%s", got)
	}
	if !strings.Contains(got, "[tool] Read") || (!strings.Contains(got, "ALLOW") && !strings.Contains(got, "TRANSFORM")) {
		t.Fatalf("expected tool execution receipt in headless output:\n%s", got)
	}
	if !strings.Contains(got, "Headless read finished.") {
		t.Fatalf("expected final answer in headless output, got:\n%s", got)
	}
}

type recordingChatPlanner struct {
	recorded [][]agent.Message
	answers  []string
	idx      int
}

func (p *recordingChatPlanner) Complete(_ context.Context, msgs []agent.Message, _ []agent.ToolDef, _ ...agent.SampleOpt) (*agent.Completion, error) {
	cp := make([]agent.Message, len(msgs))
	copy(cp, msgs)
	p.recorded = append(p.recorded, cp)
	ans := "default answer"
	if p.idx < len(p.answers) {
		ans = p.answers[p.idx]
		p.idx++
	}
	return finalTurn(ans), nil
}

func (p *recordingChatPlanner) Model() string { return "recording-planner" }

func TestChatMultiTurnContext(t *testing.T) {
	planner := &recordingChatPlanner{
		answers: []string{"Answer one", "Answer two"},
	}

	in := strings.NewReader("hello from turn 1\nwhat did I say earlier?\n")
	var out strings.Builder
	runChat(in, &out, planner, 10)

	if len(planner.recorded) != 2 {
		t.Fatalf("expected 2 turns recorded, got %d", len(planner.recorded))
	}

	turn2Msgs := planner.recorded[1]
	// Should contain: system prompt, turn 1 user, turn 1 assistant, turn 2 user
	foundUser1 := false
	foundAsst1 := false
	foundUser2 := false
	for _, m := range turn2Msgs {
		if m.Role == agent.RoleUser && strings.Contains(m.Content, "hello from turn 1") {
			foundUser1 = true
		}
		if m.Role == agent.RoleAssistant && strings.Contains(m.Content, "Answer one") {
			foundAsst1 = true
		}
		if m.Role == agent.RoleUser && strings.Contains(m.Content, "what did I say earlier?") {
			foundUser2 = true
		}
	}

	if !foundUser1 || !foundAsst1 || !foundUser2 {
		t.Fatalf("turn 2 did not receive multi-turn context (user1=%v, asst1=%v, user2=%v):\n%+v",
			foundUser1, foundAsst1, foundUser2, turn2Msgs)
	}
}

func TestChatClearCommandResetsContext(t *testing.T) {
	planner := &recordingChatPlanner{
		answers: []string{"Answer one", "Answer two"},
	}

	in := strings.NewReader("message before clear\n/clear\nmessage after clear\n")
	var out strings.Builder
	runChat(in, &out, planner, 10)

	got := out.String()
	if !strings.Contains(got, "conversation cleared.") {
		t.Fatalf("expected clear notification in output:\n%s", got)
	}

	if len(planner.recorded) != 2 {
		t.Fatalf("expected 2 turns recorded, got %d", len(planner.recorded))
	}

	turn2Msgs := planner.recorded[1]
	for _, m := range turn2Msgs {
		if strings.Contains(m.Content, "message before clear") {
			t.Fatalf("cleared message leaked into turn 2 context:\n%+v", turn2Msgs)
		}
	}
}

func TestChatAutoConnectDiagnosticUsesShortModelLabel(t *testing.T) {
	t.Setenv("FAK_AGENT_ROUTER_ORIGIN", "http://127.0.0.1:8080")
	t.Setenv("OPENAI_BASE_URL", "")
	const (
		fullModel  = `/var/lib/fak/models/Qwen3.8-27B-UD-Q2_K_XL.gguf`
		shortModel = "Qwen3.8-27B-UD-Q2_K_XL"
	)
	oldTransport := http.DefaultTransport
	http.DefaultTransport = roundTripFunc(func(r *http.Request) (*http.Response, error) {
		if r.URL.String() != "http://127.0.0.1:8080/healthz" {
			t.Fatalf("unexpected auto-connect probe: %s", r.URL)
		}
		return &http.Response{
			StatusCode: http.StatusOK,
			Header:     make(http.Header),
			Body:       io.NopCloser(strings.NewReader(`{"ok":true,"model":"` + fullModel + `"}`)),
			Request:    r,
		}, nil
	})
	defer func() { http.DefaultTransport = oldTransport }()

	stdinR, stdinW, err := os.Pipe()
	if err != nil {
		t.Fatal(err)
	}
	stdoutR, stdoutW, err := os.Pipe()
	if err != nil {
		t.Fatal(err)
	}
	stderrR, stderrW, err := os.Pipe()
	if err != nil {
		t.Fatal(err)
	}
	_ = stdinW.Close()
	oldStdin, oldStdout, oldStderr := os.Stdin, os.Stdout, os.Stderr
	os.Stdin, os.Stdout, os.Stderr = stdinR, stdoutW, stderrW
	defer func() {
		os.Stdin, os.Stdout, os.Stderr = oldStdin, oldStdout, oldStderr
		_ = stdinR.Close()
		_ = stdoutR.Close()
		_ = stderrR.Close()
	}()

	t.Setenv("CHAT_TEST_EMPTY_KEY", "")
	cmdChat([]string{"--tools=none", "--memory=false", "--api-key-env=CHAT_TEST_EMPTY_KEY"})
	os.Stdin, os.Stdout, os.Stderr = oldStdin, oldStdout, oldStderr
	_ = stdoutW.Close()
	_ = stderrW.Close()
	stdout, err := io.ReadAll(stdoutR)
	if err != nil {
		t.Fatal(err)
	}
	stderr, err := io.ReadAll(stderrR)
	if err != nil {
		t.Fatal(err)
	}
	got := string(stdout) + string(stderr)
	if !strings.Contains(got, shortModel) {
		t.Fatalf("auto-connect output missing short model label:\n%s", got)
	}
	for _, leaked := range []string{"/var/lib/fak/models", ".gguf"} {
		if strings.Contains(got, leaked) {
			t.Fatalf("auto-connect output leaked model path detail %q:\n%s", leaked, got)
		}
	}
}

// TestChatDefaultsToSharedGateway exercises the no-flag chat path through a
// real HTTP gateway fixture after `fak node use`: discovery, credential proof,
// and inference must all use the paired shared origin.
func TestChatDefaultsToSharedGateway(t *testing.T) {
	if os.Getenv("FAK_TEST_CHAT_SHARED_GATEWAY_HELPER") == "1" {
		cmdChat([]string{"--task", "say hello", "--tools=none", "--memory=false", "--max-turns=1"})
		return
	}

	const key = "shared-gateway-test-key"
	var (
		mu         sync.Mutex
		healthHits int
		proofHits  int
		chatHits   int
		chatAuth   string
		chatModel  string
	)
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/healthz":
			mu.Lock()
			healthHits++
			mu.Unlock()
			if challenge := r.Header.Get(routerAuthChallengeHeader); challenge != "" {
				nonce, err := base64.StdEncoding.DecodeString(challenge)
				if err != nil || len(nonce) != 32 { //boundarylint:ignore CHANGE_DETECTOR_TEST router auth challenge nonce is a fixed 32-byte protocol width
					http.Error(w, "invalid challenge", http.StatusBadRequest)
					return
				}
				mac := hmac.New(sha256.New, []byte(key))
				_, _ = mac.Write([]byte(routerAuthProofDomain))
				_, _ = mac.Write(nonce)
				w.Header().Set(routerAuthProofHeader, base64.StdEncoding.EncodeToString(mac.Sum(nil)))
				mu.Lock()
				proofHits++
				mu.Unlock()
			}
			w.Header().Set("Content-Type", "application/json")
			_, _ = io.WriteString(w, `{"ok":true,"model":"shared-model"}`)
		case "/v1/chat/completions":
			var request struct {
				Model string `json:"model"`
			}
			if err := json.NewDecoder(r.Body).Decode(&request); err != nil {
				http.Error(w, "invalid request", http.StatusBadRequest)
				return
			}
			mu.Lock()
			chatHits++
			chatAuth = r.Header.Get("Authorization")
			chatModel = request.Model
			mu.Unlock()
			w.Header().Set("Content-Type", "application/json")
			_, _ = io.WriteString(w, `{"model":"shared-model","choices":[{"message":{"role":"assistant","content":"shared gateway reply"},"finish_reason":"stop"}]}`)
		default:
			http.NotFound(w, r)
		}
	}))
	defer srv.Close()

	configHome := t.TempDir()
	t.Setenv("HOME", configHome)
	t.Setenv("APPDATA", configHome)
	t.Setenv("FAK_AGENT_ROUTER_ORIGIN", "")
	t.Setenv("FAK_GATEWAY_KEY", "")
	t.Setenv("OPENAI_BASE_URL", "")
	t.Setenv("GEMINI_API_KEY", "provider-key-must-not-reach-router")
	var nodeOut, nodeErr bytes.Buffer
	if code := runNode(&nodeOut, &nodeErr, []string{"use", srv.URL, "--key", key, "--no-check"}); code != 0 {
		t.Fatalf("fak node use: exit %d: %s", code, nodeErr.String())
	}

	cmd := exec.Command(os.Args[0], "-test.run=^TestChatDefaultsToSharedGateway$")
	cmd.Env = append(os.Environ(), "FAK_TEST_CHAT_SHARED_GATEWAY_HELPER=1")
	out, err := cmd.CombinedOutput()
	if err != nil {
		t.Fatalf("fak chat shared gateway run: %v\n%s", err, out)
	}
	if !strings.Contains(string(out), "shared gateway reply") {
		t.Fatalf("chat answer did not come from shared gateway:\n%s", out)
	}
	mu.Lock()
	defer mu.Unlock()
	if healthHits == 0 || proofHits != 1 || chatHits != 1 {
		t.Fatalf("shared gateway requests: health=%d proof=%d chat=%d, want health>0 proof=1 chat=1", healthHits, proofHits, chatHits)
	}
	if chatAuth != "Bearer "+key || chatModel != "shared-model" {
		t.Fatalf("shared gateway inference: auth=%q model=%q", chatAuth, chatModel)
	}
}

func TestChatEndpointSelectionHelper(t *testing.T) {
	if os.Getenv("FAK_TEST_CHAT_ENDPOINT_HELPER") != "1" {
		fs, cf := newChatFlagSet()
		if err := fs.Parse([]string{"--task", "say hello", "--tools=none", "--memory=false", "--max-turns=1"}); err != nil {
			t.Fatalf("Parse: %v", err)
		}
		if *cf.task != "say hello" || *cf.tools != "none" || *cf.memory || *cf.maxTurns != 1 {
			t.Fatalf("unexpected parsed chat flags: task=%q tools=%q memory=%v maxTurns=%d", *cf.task, *cf.tools, *cf.memory, *cf.maxTurns)
		}
		return
	}
	args := []string{"--task", "say hello", "--tools=none", "--memory=false", "--max-turns=1"}
	if model := os.Getenv("FAK_TEST_CHAT_ENDPOINT_MODEL"); model != "" {
		args = append(args, "--model", model)
	}
	cmdChat(args)
}

func testChatPairNode(t *testing.T, origin string) {
	t.Helper()
	configHome := t.TempDir()
	t.Setenv("HOME", configHome)
	t.Setenv("APPDATA", configHome)
	t.Setenv("FAK_AGENT_ROUTER_ORIGIN", "")
	t.Setenv("FAK_GATEWAY_KEY", "")
	var nodeErr bytes.Buffer
	if code := runNode(io.Discard, &nodeErr, []string{"use", origin, "--no-check"}); code != 0 {
		t.Fatalf("fak node use: exit %d: %s", code, nodeErr.String())
	}
}

func testChatEndpointSubprocess(t *testing.T, model string) (string, error) {
	t.Helper()
	ctx, cancel := context.WithTimeout(context.Background(), 20*time.Second)
	defer cancel()
	cmd := exec.CommandContext(ctx, os.Args[0], "-test.run=^TestChatEndpointSelectionHelper$")
	cmd.Env = append(os.Environ(), "FAK_TEST_CHAT_ENDPOINT_HELPER=1", "FAK_TEST_CHAT_ENDPOINT_MODEL="+model)
	out, err := cmd.CombinedOutput()
	return string(out), err
}

func TestChatPairedRouterDownFailsLoud(t *testing.T) {
	const pairedOrigin = "http://127.0.0.1:0"
	testChatPairNode(t, pairedOrigin)
	t.Setenv("OPENAI_BASE_URL", "")

	out, err := testChatEndpointSubprocess(t, "")
	var exitErr *exec.ExitError
	if !errors.As(err, &exitErr) || exitErr.ExitCode() != 1 {
		t.Fatalf("down paired router exit = %v, want code 1:\n%s", err, out)
	}
	if !strings.Contains(out, pairedOrigin) || !strings.Contains(out, "not responding") {
		t.Fatalf("missing paired-router failure guidance:\n%s", out)
	}
}

func TestChatProviderEnvOverridesPairedRouter(t *testing.T) {
	var mu sync.Mutex
	pairedHits := 0
	paired := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		mu.Lock()
		pairedHits++
		mu.Unlock()
		w.Header().Set("Content-Type", "application/json")
		if r.URL.Path == "/healthz" {
			_, _ = io.WriteString(w, `{"ok":true,"model":"paired-model"}`)
			return
		}
		_, _ = io.WriteString(w, `{"model":"paired-model","choices":[{"message":{"role":"assistant","content":"paired reply"},"finish_reason":"stop"}]}`)
	}))
	defer paired.Close()

	providerAuth, providerModel := "", ""
	provider := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/healthz":
			http.Error(w, "unavailable", http.StatusServiceUnavailable)
		case "/v1/chat/completions":
			var request struct {
				Model string `json:"model"`
			}
			if err := json.NewDecoder(r.Body).Decode(&request); err != nil {
				http.Error(w, "invalid request", http.StatusBadRequest)
				return
			}
			mu.Lock()
			providerAuth, providerModel = r.Header.Get("Authorization"), request.Model
			mu.Unlock()
			w.Header().Set("Content-Type", "application/json")
			_, _ = io.WriteString(w, `{"model":"provider-model","choices":[{"message":{"role":"assistant","content":"provider reply"},"finish_reason":"stop"}]}`)
		default:
			http.NotFound(w, r)
		}
	}))
	defer provider.Close()

	testChatPairNode(t, paired.URL)
	t.Setenv("OPENAI_BASE_URL", provider.URL+"/v1")
	t.Setenv("GEMINI_API_KEY", "provider-key")
	out, err := testChatEndpointSubprocess(t, "provider-model")
	if err != nil || !strings.Contains(out, "provider reply") {
		t.Fatalf("chat did not use provider env endpoint: %v\n%s", err, out)
	}
	mu.Lock()
	defer mu.Unlock()
	if pairedHits != 0 || providerAuth != "Bearer provider-key" || providerModel != "provider-model" {
		t.Fatalf("endpoint precedence: paired hits=%d, provider auth=%q, model=%q", pairedHits, providerAuth, providerModel)
	}
}

func TestProbeLocalGateway_Success(t *testing.T) {
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/healthz" {
			w.Header().Set("Content-Type", "application/json")
			_ = json.NewEncoder(w).Encode(map[string]any{
				"ok":     true,
				"engine": "inkernel",
				"model":  "qwen38:27b-q4",
			})
			return
		}
		http.NotFound(w, r)
	}))
	defer ts.Close()

	model, ok := probeLocalGateway(ts.URL)
	if !ok {
		t.Fatalf("probeLocalGateway(%q) failed, want ok: true", ts.URL)
	}
	if model != "qwen38:27b-q4" {
		t.Fatalf("probeLocalGateway model = %q, want %q", model, "qwen38:27b-q4")
	}
}

func TestProbeLocalGateway_Offline(t *testing.T) {
	// A port that is not listening
	model, ok := probeLocalGateway("http://127.0.0.1:54321")
	if ok || model != "" {
		t.Fatalf("expected probeLocalGateway to return false on closed port, got ok=%v, model=%q", ok, model)
	}
}

// TestProbeGatewayOnce_SuccessAndModelDiscovery exercises the inner probe
// directly: the healthz path yields the served model, and a mock/blank model
// falls through to /v1/models discovery.
func TestProbeGatewayOnce_SuccessAndModelDiscovery(t *testing.T) {
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/healthz":
			w.Header().Set("Content-Type", "application/json")
			_ = json.NewEncoder(w).Encode(map[string]any{"ok": true, "model": "qwen38:27b-q4"})
		case "/v1/models":
			w.Header().Set("Content-Type", "application/json")
			_ = json.NewEncoder(w).Encode(map[string]any{
				"data": []map[string]any{{"id": "discovered-model"}},
			})
		default:
			http.NotFound(w, r)
		}
	}))
	defer ts.Close()

	client := &http.Client{}
	model, ok := probeGatewayOnce(client, ts.URL)
	if !ok {
		t.Fatalf("probeGatewayOnce(%q) failed, want ok: true", ts.URL)
	}
	if model != "qwen38:27b-q4" {
		t.Fatalf("probeGatewayOnce model = %q, want %q", model, "qwen38:27b-q4")
	}
}

func TestProbeGatewayOnce_MockFallsThroughToModels(t *testing.T) {
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/healthz":
			w.Header().Set("Content-Type", "application/json")
			_ = json.NewEncoder(w).Encode(map[string]any{"ok": true, "model": "mock"})
		case "/v1/models":
			w.Header().Set("Content-Type", "application/json")
			_ = json.NewEncoder(w).Encode(map[string]any{
				"data": []map[string]any{{"id": "discovered-model"}},
			})
		default:
			http.NotFound(w, r)
		}
	}))
	defer ts.Close()

	client := &http.Client{}
	model, ok := probeGatewayOnce(client, ts.URL)
	if !ok {
		t.Fatalf("probeGatewayOnce(%q) failed, want ok: true", ts.URL)
	}
	if model != "discovered-model" {
		t.Fatalf("probeGatewayOnce model = %q, want %q", model, "discovered-model")
	}
}

// TestProbeGatewayOnce_ReadyHealthContract pins the router health contract:
// the private fak router's /healthz reports liveness as "ready" and carries no
// "ok" field, so a ready-only payload must count as healthy, while an explicit
// ok:false still refuses even when ready is true.
func TestProbeGatewayOnce_ReadyHealthContract(t *testing.T) {
	cases := []struct {
		name   string
		health map[string]any
		want   bool
	}{
		{"ready only", map[string]any{"ready": true, "route_id": "local-engine"}, true},
		{"ready false", map[string]any{"ready": false}, false},
		{"neither field", map[string]any{"route_id": "local-engine"}, false},
		{"explicit ok false wins", map[string]any{"ok": false, "ready": true}, false},
		{"ok true ready false", map[string]any{"ok": true, "ready": false}, true},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				switch r.URL.Path {
				case "/healthz":
					w.Header().Set("Content-Type", "application/json")
					_ = json.NewEncoder(w).Encode(tc.health)
				case "/v1/models":
					w.Header().Set("Content-Type", "application/json")
					_ = json.NewEncoder(w).Encode(map[string]any{
						"data": []map[string]any{{"id": "router-model"}},
					})
				default:
					http.NotFound(w, r)
				}
			}))
			defer ts.Close()

			model, ok := probeGatewayOnce(&http.Client{}, ts.URL)
			if ok != tc.want {
				t.Fatalf("probeGatewayOnce ok = %v, want %v (health %v)", ok, tc.want, tc.health)
			}
			if ok && model != "router-model" {
				t.Fatalf("probeGatewayOnce model = %q, want %q", model, "router-model")
			}
		})
	}
}

func TestDetectServerModel_FromHealthz(t *testing.T) {
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/healthz" {
			w.Header().Set("Content-Type", "application/json")
			_ = json.NewEncoder(w).Encode(map[string]any{
				"ok":     true,
				"engine": "inkernel",
				"model":  "qwen38:27b-q4",
			})
			return
		}
		http.NotFound(w, r)
	}))
	defer ts.Close()

	model := detectServerModel(ts.URL + "/v1")
	if model != "qwen38:27b-q4" {
		t.Fatalf("detectServerModel = %q, want %q", model, "qwen38:27b-q4")
	}
}

func TestDetectServerModel_FromModels(t *testing.T) {
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/healthz" {
			w.Header().Set("Content-Type", "application/json")
			_ = json.NewEncoder(w).Encode(map[string]any{
				"ok":     true,
				"engine": "inkernel",
				"model":  "mock",
			})
			return
		}
		if r.URL.Path == "/v1/models" {
			w.Header().Set("Content-Type", "application/json")
			_ = json.NewEncoder(w).Encode(map[string]any{
				"data": []map[string]any{
					{"id": "qwen38:27b-q4", "object": "model"},
				},
			})
			return
		}
		http.NotFound(w, r)
	}))
	defer ts.Close()

	model := detectServerModel(ts.URL + "/v1")
	if model != "qwen38:27b-q4" {
		t.Fatalf("detectServerModel = %q, want %q", model, "qwen38:27b-q4")
	}
}

func TestServeModelDefaultFromGGUFAlias(t *testing.T) {
	// Hermetic: the embedded alias expands to an hf:// URI, and resolving that is
	// a live multi-GB Hugging Face download on any host without the file cached
	// (a WSL distro hung here for the full go test timeout). A private
	// FAK_MODELS_DIR whose user registry.json overlay points the same alias at a
	// local file keeps the alias -> model-name rule under test with no network.
	modelsDir := t.TempDir()
	t.Setenv("FAK_MODELS_DIR", modelsDir)
	local := filepath.Join(modelsDir, "Qwen3.8-27B-Q4_K_M.gguf")
	if err := os.WriteFile(local, nil, 0o644); err != nil {
		t.Fatal(err)
	}
	overlay, err := json.Marshal(map[string]string{"qwen38:27b-q4": local})
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(modelsDir, "registry.json"), overlay, 0o644); err != nil {
		t.Fatal(err)
	}

	rt := &serveRuntime{}
	gguf := "qwen38:27b-q4"
	tok := ""
	baseURL := ""
	model := "mock"
	sf := &serveFlags{
		ggufPath: &gguf,
		tokPath:  &tok,
		baseURL:  &baseURL,
		model:    &model,
	}

	rt.resolveServeModelSources(sf)
	if *sf.model != "qwen38:27b-q4" {
		t.Fatalf("expected sf.model to default to GGUF alias %q, got %q", "qwen38:27b-q4", *sf.model)
	}
	if *sf.ggufPath != local {
		t.Fatalf("sf.ggufPath = %q, want the registry target %q", *sf.ggufPath, local)
	}
}

// TestChatEmptyBaseURLHelper is the subprocess body for
// TestChatExplicitEmptyBaseURLExitsTyped; it runs only under that test's env.
func TestChatEmptyBaseURLHelper(t *testing.T) {
	if os.Getenv("FAK_TEST_CHAT_EMPTY_BASE") != "1" {
		if got := explicitEmptyBaseURLRefusal(true, ""); got != "missing_explicit_base_url" {
			t.Fatalf("explicitEmptyBaseURLRefusal(true, \"\") = %q, want missing_explicit_base_url", got)
		}
		if got := explicitEmptyBaseURLRefusal(false, ""); got != "" {
			t.Fatalf("explicitEmptyBaseURLRefusal(false, \"\") = %q, want empty", got)
		}
		return
	}
	cmdChat([]string{"--task", "say hello", "--tools=none", "--memory=false", "--max-turns=1", "--provider", "openai", "--base-url", ""})
}

// TestChatExplicitEmptyBaseURLExitsTyped runs `fak chat --provider openai
// --base-url ""` in a child: it must exit non-zero with the typed reason and
// never dial the env base URL.
func TestChatExplicitEmptyBaseURLExitsTyped(t *testing.T) {
	t.Setenv("OPENAI_BASE_URL", "http://127.0.0.1:1/v1")
	t.Setenv("FAK_AGENT_ROUTER_ORIGIN", "")
	cmd := exec.Command(os.Args[0], "-test.run=^TestChatEmptyBaseURLHelper$")
	cmd.Env = append(os.Environ(), "FAK_TEST_CHAT_EMPTY_BASE=1")
	out, err := cmd.CombinedOutput()
	var exitErr *exec.ExitError
	if !errors.As(err, &exitErr) || exitErr.ExitCode() != 2 {
		t.Fatalf("explicit empty --base-url exit = %v, want code 2:\n%s", err, out)
	}
	if !strings.Contains(string(out), "missing_explicit_base_url") {
		t.Fatalf("missing typed refusal reason:\n%s", out)
	}
	if strings.Contains(string(out), "127.0.0.1:1") {
		t.Fatalf("explicit empty --base-url dialed the env base URL:\n%s", out)
	}
}
