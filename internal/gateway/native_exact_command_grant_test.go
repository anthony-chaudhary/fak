package gateway

import (
	"bytes"
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"runtime"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/anthony-chaudhary/fak/internal/abi"
	"github.com/anthony-chaudhary/fak/internal/agent"
	"github.com/anthony-chaudhary/fak/internal/codetools"
)

type nativeExactCommandPlanner struct {
	commands        []string
	results         []string
	seenToolResults int
}

func (*nativeExactCommandPlanner) Model() string { return "native-exact-command-test" }

func (p *nativeExactCommandPlanner) Complete(_ context.Context, messages []agent.Message, _ []agent.ToolDef, _ ...agent.SampleOpt) (*agent.Completion, error) {
	var toolResults []string
	for _, message := range messages {
		if message.Role == agent.RoleTool {
			toolResults = append(toolResults, message.Content)
		}
	}
	if len(toolResults) > p.seenToolResults {
		p.results = append(p.results, toolResults[p.seenToolResults:]...)
		p.seenToolResults = len(toolResults)
	}
	if len(p.results) == len(p.commands) {
		return &agent.Completion{Message: agent.Message{Role: agent.RoleAssistant, Content: "done"}, FinishReason: "stop"}, nil
	}
	args, err := json.Marshal(codetools.BashArgs{Command: p.commands[len(p.results)]})
	if err != nil {
		return nil, err
	}
	return nativeCallTurn("bash-"+string(rune('a'+len(p.results))), codetools.ToolBash, string(args), 8), nil
}

func runNativeExactCommands(t *testing.T, cfg Config, commands ...string) ([]string, string) {
	t.Helper()
	agent.Configure()
	abi.RegisterRegionBackend(inlineBackend{})
	cfg.EngineID = "localtools"
	cfg.Model = "test-model"
	cfg.VDSO = true
	cfg.Native = true
	cfg.NativeMaxTurns = len(commands) + 2
	if cfg.NativeCodeWorkspace == "" {
		cfg.NativeCodeWorkspace = t.TempDir()
	}

	planner := &nativeExactCommandPlanner{commands: commands}
	srv, err := New(cfg)
	if err != nil {
		t.Fatalf("New native gateway: %v", err)
	}
	t.Cleanup(srv.Close)
	srv.planner = planner

	healthReq := httptest.NewRequest(http.MethodGet, "/healthz", nil)
	healthRec := httptest.NewRecorder()
	srv.Handler().ServeHTTP(healthRec, healthReq)
	if healthRec.Code != http.StatusOK {
		t.Fatalf("health status=%d body=%s", healthRec.Code, healthRec.Body.String())
	}

	body, err := json.Marshal(map[string]any{
		"model":      "test-model",
		"max_tokens": 256,
		"messages":   []map[string]string{{"role": "user", "content": "run the requested checks"}},
	})
	if err != nil {
		t.Fatal(err)
	}
	req := httptest.NewRequest(http.MethodPost, "/v1/messages", bytes.NewReader(body))
	req.Header.Set("Content-Type", "application/json")
	rec := httptest.NewRecorder()
	srv.Handler().ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		raw, _ := io.ReadAll(rec.Result().Body)
		t.Fatalf("native messages status=%d body=%s", rec.Code, raw)
	}
	if len(planner.results) != len(commands) {
		t.Fatalf("native gateway executed %d/%d commands: %q", len(planner.results), len(commands), planner.results)
	}
	return planner.results, healthRec.Body.String()
}

func nativeBashCalls(t *testing.T, commands ...string) []agent.ToolCall {
	t.Helper()
	calls := make([]agent.ToolCall, 0, len(commands))
	for i, command := range commands {
		args, err := json.Marshal(codetools.BashArgs{Command: command})
		if err != nil {
			t.Fatal(err)
		}
		calls = append(calls, agent.ToolCall{
			ID:       "bash-proposal-" + string(rune('a'+i)),
			Function: agent.Func{Name: codetools.ToolBash, Arguments: string(args)},
		})
	}
	return calls
}

func newNativeExactCommandServer(t *testing.T, grants []string) *Server {
	t.Helper()
	agent.Configure()
	abi.RegisterRegionBackend(inlineBackend{})
	// Pin the legacy strict lease-admission posture explicitly: the zero-value
	// mode now resolves to open, which would admit the ungranted unknown-footprint
	// Bash calls these witnesses refuse.
	srv, err := New(Config{
		EngineID:                   "localtools",
		Model:                      "test-model",
		VDSO:                       true,
		Native:                     true,
		NativeCodeWorkspace:        t.TempDir(),
		NativeExactAllowedCommands: grants,
		WorkspaceAdmission:         string(WorkspaceAdmissionStrict),
	})
	if err != nil {
		t.Fatalf("New native gateway: %v", err)
	}
	t.Cleanup(srv.Close)
	return srv
}

// fak-test:runtime fast est=2s
func TestNativeExactCommandGrantChatAdjudication(t *testing.T) {
	const granted = "go version"
	const focusedDefault = "git status --short"

	defaultSrv := newNativeExactCommandServer(t, nil)
	defaultCtx, cancelDefault := context.WithTimeout(context.Background(), 2*time.Second)
	defer cancelDefault()
	defaultCalls := nativeBashCalls(t, granted, focusedDefault)
	kept, adjs, dropped, served, hits := defaultSrv.adjudicateProposedServed(defaultCtx,
		defaultCalls, "default-chat-proposal")
	// Positive read-only CLI proposals do not require a lease. An exact native
	// command grant must not be needed for, or widen, that existing read path.
	if len(kept) != 1 || kept[0] != defaultCalls[1] || dropped != 1 || served != "" || hits != 0 {
		t.Fatalf("default chat adjudication kept=%+v dropped=%d served=%q hits=%d, want only the positive read proposal retained", kept, dropped, served, hits)
	}
	if len(adjs) != 2 || adjs[0].Verdict.Reason != "DEFAULT_DENY" || adjs[0].Verdict.By != "lease-admission" || !adjs[1].Admitted {
		t.Fatalf("default chat adjudications=%+v, want ungranted command denied and positive read admitted", adjs)
	}

	grants := []string{granted}
	exactSrv := newNativeExactCommandServer(t, grants)
	grants[0] = granted + " && echo suffix"
	exactCtx, cancelExact := context.WithTimeout(context.Background(), 2*time.Second)
	defer cancelExact()
	kept, adjs, dropped, served, hits = exactSrv.adjudicateProposedServed(exactCtx,
		nativeBashCalls(t, granted, granted+" && echo suffix", "go env GOPATH", focusedDefault+" && echo suffix"), "granted-chat-proposal")
	if len(kept) != 0 || len(adjs) != 4 || dropped != 4 || served != "" || hits != 0 {
		t.Fatalf("chat proxy must remain fail-closed: kept=%+v dropped=%d served=%q hits=%d adjs=%+v", kept, dropped, served, hits, adjs)
	}
	for _, adj := range adjs {
		if adj.Verdict.Reason != "DEFAULT_DENY" || adj.Verdict.By != "lease-admission" {
			t.Fatalf("chat proxy denial=%+v, want lease-admission DEFAULT_DENY", adj.Verdict)
		}
	}
}

// fak-test:runtime fast est=5s
func TestNativeExactCommandGrantOwnedGateway(t *testing.T) {
	// go version is in the focused default allowlist, so the probe must be a
	// command the defaults do not admit.
	const granted = "go env GOPATH"

	defaults, _ := runNativeExactCommands(t, Config{}, granted, "git status --short")
	if !strings.Contains(defaults[0], string(codetools.CodeCommandDeny)) {
		t.Fatalf("default server admitted ungranted command: %s", defaults[0])
	}
	if strings.Contains(defaults[1], string(codetools.CodeCommandDeny)) {
		t.Fatalf("grant feature changed focused default: %s", defaults[1])
	}

	grants := []string{granted}
	cfg := Config{NativeExactAllowedCommands: grants}
	// New must retain its own immutable copy. Mutating the caller's Config after New
	// is witnessed behaviorally below: the original stays allowed and the mutation
	// does not become a new grant.
	agent.Configure()
	abi.RegisterRegionBackend(inlineBackend{})
	cfg.EngineID, cfg.Model, cfg.VDSO, cfg.Native = "localtools", "test-model", true, true
	cfg.NativeMaxTurns, cfg.NativeCodeWorkspace = 5, t.TempDir()
	planner := &nativeExactCommandPlanner{commands: []string{granted, granted + " && echo suffix", "go env GOROOT"}}
	srv, err := New(cfg)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(srv.Close)
	srv.planner = planner
	grants[0] = granted + " && echo suffix"

	body := []byte(`{"model":"test-model","max_tokens":256,"messages":[{"role":"user","content":"run checks"}]}`)
	rec := httptest.NewRecorder()
	srv.Handler().ServeHTTP(rec, httptest.NewRequest(http.MethodPost, "/v1/messages", bytes.NewReader(body)))
	if rec.Code != http.StatusOK || len(planner.results) != 3 {
		t.Fatalf("native owned loop status=%d results=%q body=%s", rec.Code, planner.results, rec.Body.String())
	}
	if strings.Contains(planner.results[0], string(codetools.CodeCommandDeny)) || !strings.Contains(planner.results[0], `"exit_code":0`) {
		t.Fatalf("exact server grant did not execute: %s", planner.results[0])
	}
	for i, result := range planner.results[1:] {
		if !strings.Contains(result, string(codetools.CodeCommandDeny)) {
			t.Fatalf("ungranted command %d escaped exact matching: %s", i, result)
		}
	}

	health := httptest.NewRecorder()
	srv.Handler().ServeHTTP(health, httptest.NewRequest(http.MethodGet, "/healthz", nil))
	if strings.Contains(health.Body.String(), granted) || strings.Contains(rec.Body.String(), granted) {
		t.Fatalf("exact grant leaked onto HTTP: health=%s response=%s", health.Body.String(), rec.Body.String())
	}
}

// fak-test:runtime fast est=3s
func TestNativeBashCommandTimeoutOwnedGateway(t *testing.T) {
	const bound = 20 * time.Millisecond
	command := quoteNativeTimeoutCommand(os.Args[0]) + " " + nativeTimeoutChildSelector

	results, _ := runNativeExactCommands(t, Config{
		NativeExactAllowedCommands: []string{command},
		NativeMaxCommandTime:       bound,
	}, command)
	if !strings.Contains(results[0], `"timed_out":true`) {
		t.Fatalf("server timeout did not reach owned Bash tool: %s", results[0])
	}
}

// nativeTimeoutChildSelector is the argv marker that identifies THIS test binary as
// the owned-Bash timeout child. The signal cannot travel in the environment: the
// code-tool Bash engine starts every child from the allowlisted minimal host env
// (internal/envchild, #14450), so a FAK_* variable the owner sets never reaches the
// child. A child that silently skipped its sleep would exit in single-digit
// milliseconds and the 20ms server ceiling would never fire on a fast host, which
// reports "no timeout" for a server that is in fact honouring its ceiling.
const nativeTimeoutChildSelector = "-test.run=TestNativeBashCommandTimeoutChild"

func quoteNativeTimeoutCommand(path string) string {
	if runtime.GOOS == "windows" {
		return `"` + strings.ReplaceAll(path, `"`, `""`) + `"`
	}
	return "'" + strings.ReplaceAll(path, "'", "'\"'\"'") + "'"
}

// fak-test:runtime fast est=2s
func TestNativeBashCommandTimeoutChild(t *testing.T) {
	if !slices.Contains(os.Args, nativeTimeoutChildSelector) {
		quoted := quoteNativeTimeoutCommand(`C:\tmp\my "test" bin`)
		if !strings.HasPrefix(nativeTimeoutChildSelector, "-test.run=") {
			t.Fatalf("unexpected selector %q", nativeTimeoutChildSelector)
		}
		if runtime.GOOS == "windows" && quoted != `"C:\tmp\my ""test"" bin"` {
			t.Fatalf("quoteNativeTimeoutCommand(windows) = %q", quoted)
		}
		if runtime.GOOS != "windows" && quoted != `'C:\tmp\my "test" bin'` {
			t.Fatalf("quoteNativeTimeoutCommand(unix) = %q", quoted)
		}
		return
	}
	// Stay alive well past the owner's ceiling so the kill is unambiguous even on a
	// loaded CI runner; the owner terminates this process at ~20ms, so the full
	// sleep only elapses if the ceiling failed to fire.
	time.Sleep(1 * time.Second)
}
