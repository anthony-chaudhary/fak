package agentbench

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/anthony-chaudhary/fak/internal/agentbench/taskfixture"
	"github.com/anthony-chaudhary/fak/internal/agentbench/taskrun"
)

// TestMain re-executes the test binary as the "current executable" the CLI
// shells out to: `bench agent ...` runs RunCLI and `ops run` is a fake guarded
// OpenCode that fixes the sealed task through OpenCode-shaped tool events.
func TestMain(m *testing.M) {
	if len(os.Args) >= 4 && os.Args[1] == "bench" && os.Args[2] == "agent" {
		os.Exit(RunCLI(context.Background(), os.Stdout, os.Stderr, os.Args[3:]))
	}
	if len(os.Args) >= 4 && os.Args[1] == "ops" && os.Args[2] == "run" {
		os.Exit(fakeGuardedOpenCode(os.Args[3:]))
	}
	os.Exit(m.Run())
}

func fakeGuardedOpenCode(args []string) int {
	flags := map[string]string{}
	for i := 0; i+1 < len(args); i += 2 {
		flags[strings.TrimPrefix(args[i], "--")] = args[i+1]
	}
	promptRaw, err := os.ReadFile(flags["prompt-file"])
	if err != nil {
		return 2
	}
	prompt := string(promptRaw)
	var f taskfixture.Fixture
	taskDirName := filepath.Base(filepath.Dir(flags["prompt-file"]))
	for _, c := range taskfixture.Cases(true) {
		if c.ID == taskDirName {
			f = c
		}
	}
	testCommand := prompt[strings.LastIndex(prompt, "\n")+1:]
	body, _ := json.Marshal(map[string]any{"model": flags["model"], "messages": []any{map[string]any{"role": "user", "content": "x"}}})
	resp, err := http.Post(flags["base-url"]+"/chat/completions", "application/json", bytes.NewReader(body))
	if err != nil {
		return 2
	}
	resp.Body.Close()
	target := filepath.Join(flags["workspace"], f.TargetFile)
	var numbered strings.Builder
	for i, l := range strings.Split(strings.TrimSuffix(f.BrokenSource, "\n"), "\n") {
		fmt.Fprintf(&numbered, "%05d| %s\n", i+1, l)
	}
	var fixedNumbered strings.Builder
	for i, l := range strings.Split(strings.TrimSuffix(f.FixedSource, "\n"), "\n") {
		fmt.Fprintf(&fixedNumbered, "%05d| %s\n", i+1, l)
	}
	emit := func(v map[string]any) { line, _ := json.Marshal(v); fmt.Println(string(line)) }
	tool := func(id, name string, input map[string]any, output string, exit *int) {
		state := map[string]any{"status": "completed", "input": input, "output": output}
		if exit != nil {
			state["metadata"] = map[string]any{"exit": *exit}
		}
		emit(map[string]any{"type": "tool_use", "part": map[string]any{"callID": id, "tool": name, "state": state}})
	}
	fail, pass := 1, 0
	tool("c1", "read", map[string]any{"filePath": target}, "<file>\n"+numbered.String()+"</file>", nil)
	tool("c2", "bash", map[string]any{"command": testCommand}, "FAIL", &fail)
	emit(map[string]any{"type": "step_finish", "part": map[string]any{"reason": "tool-calls"}})
	if os.Getenv("FAK_FAKE_NO_EDIT") == "" {
		if err := os.WriteFile(target, []byte(f.FixedSource), 0600); err != nil {
			return 2
		}
	}
	tool("c3", "write", map[string]any{"filePath": target, "content": f.FixedSource}, "ok", nil)
	tool("c4", "read", map[string]any{"filePath": target}, "<file>\n"+fixedNumbered.String()+"</file>", nil)
	tool("c5", "bash", map[string]any{"command": testCommand}, "ok", &pass)
	emit(map[string]any{"type": "step_finish", "part": map[string]any{"reason": "tool-calls"}})
	emit(map[string]any{"type": "step_finish", "part": map[string]any{"reason": "stop"}})
	receipt, _ := json.Marshal(map[string]any{"status": "succeeded", "exit_code": 0, "launch_identity": map[string]any{"run_id": "fake-" + f.ID, "guard_mode_effective": "enforce"}})
	_ = os.WriteFile(flags["receipt"], receipt, 0600)
	return 0
}

func writeManifest(t *testing.T) string {
	t.Helper()
	m, err := taskrun.BuildManifest(taskrun.FrozenTaskIDs())
	if err != nil {
		t.Fatal(err)
	}
	raw, _ := json.Marshal(m)
	path := filepath.Join(t.TempDir(), "six-task.json")
	if err := os.WriteFile(path, raw, 0600); err != nil {
		t.Fatal(err)
	}
	return path
}

// fak-test:runtime fast est=10ms lane=default
func TestTaskRunOpenCodeCLIRefusesBadInput(t *testing.T) {
	manifest := writeManifest(t)
	out := t.TempDir()
	base := []string{"task-run", "--harness", "opencode", "--manifest", manifest, "--endpoint", "http://h/v1", "--model", "m", "--out", out}
	for name, args := range map[string][]string{
		"native harness":    {"task-run", "--harness", "native", "--manifest", manifest, "--endpoint", "http://h/v1", "--model", "m", "--out", out},
		"missing manifest":  {"task-run", "--harness", "opencode", "--endpoint", "http://h/v1", "--model", "m", "--out", out},
		"concurrency 2":     append(append([]string(nil), base...), "--concurrency", "2"),
		"zero timeout":      append(append([]string(nil), base...), "--task-timeout", "0s"),
		"verify no receipt": {"task-run", "verify", "--manifest", manifest},
	} {
		if code := RunCLI(context.Background(), io.Discard, io.Discard, args); code != 2 {
			t.Fatalf("%s exited %d, want 2", name, code)
		}
	}
	bad := filepath.Join(t.TempDir(), "bad.json")
	_ = os.WriteFile(bad, []byte(`{"schema":"fak.agentbench.opencode-manifest.v1","tasks":[]}`), 0600)
	args := append([]string(nil), base...)
	args[4] = bad
	if code := RunCLI(context.Background(), io.Discard, io.Discard, args); code == 0 {
		t.Fatal("empty manifest accepted")
	}
}

func TestTaskRunOpenCodeCLI(t *testing.T) {
	if err := taskrun.SandboxAvailable(); err != nil {
		t.Skipf("OS sandbox physically unavailable: %v", err)
	}
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		fmt.Fprint(w, `{"model":"fixture-model","choices":[{"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}],"usage":{"prompt_tokens":8,"completion_tokens":2,"total_tokens":10}}`)
	}))
	defer upstream.Close()
	manifest := writeManifest(t)
	out := filepath.Join(t.TempDir(), "run")
	ctx, cancel := context.WithTimeout(context.Background(), 20*time.Minute)
	defer cancel()
	var stdout, stderr bytes.Buffer
	code := RunCLI(ctx, &stdout, &stderr, []string{"task-run", "--harness", "opencode", "--manifest", manifest, "--endpoint", upstream.URL, "--model", "fixture-model", "--out", out, "--concurrency", "1", "--task-timeout", "4m"})
	if code != 0 {
		t.Fatalf("task-run exit %d: %s", code, stderr.String())
	}
	var receipt taskrun.Receipt
	if err := json.Unmarshal(stdout.Bytes(), &receipt); err != nil {
		t.Fatal(err)
	}
	if want := len(taskrun.FrozenTaskIDs()); receipt.Harness != "opencode" || len(receipt.Tasks) != want || receipt.Aggregate.Accepted != want {
		t.Fatalf("receipt harness=%q tasks=%d accepted=%d", receipt.Harness, len(receipt.Tasks), receipt.Aggregate.Accepted)
	}
	receiptPath := filepath.Join(out, "receipt.json")
	stdout.Reset()
	stderr.Reset()
	if code := RunCLI(ctx, &stdout, &stderr, []string{"task-run", "verify", "--receipt", receiptPath, "--manifest", manifest}); code != 0 {
		t.Fatalf("verify exit %d: %s %s", code, stdout.String(), stderr.String())
	}
	// Substitute one stored candidate: verify must now fail closed.
	first := taskfixture.Cases(true)[0]
	candidate := filepath.Join(out, "retry-delay-base250", "candidate", first.TargetFile)
	if err := os.WriteFile(candidate, []byte(first.BrokenSource), 0600); err != nil {
		t.Fatal(err)
	}
	if code := RunCLI(ctx, io.Discard, io.Discard, []string{"task-run", "verify", "--receipt", receiptPath, "--manifest", manifest}); code == 0 {
		t.Fatal("verify passed after candidate substitution")
	}
}

// A run whose agent edits nothing must not be accepted and must exit nonzero.
func TestTaskRunOpenCodeCLINoEditFailsClosed(t *testing.T) {
	if err := taskrun.SandboxAvailable(); err != nil {
		t.Skipf("OS sandbox physically unavailable: %v", err)
	}
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		fmt.Fprint(w, `{"model":"fixture-model","choices":[{"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}],"usage":{"prompt_tokens":8,"completion_tokens":2,"total_tokens":10}}`)
	}))
	defer upstream.Close()
	t.Setenv("FAK_FAKE_NO_EDIT", "1")
	ctx, cancel := context.WithTimeout(context.Background(), 20*time.Minute)
	defer cancel()
	var stdout bytes.Buffer
	code := RunCLI(ctx, &stdout, io.Discard, []string{"task-run", "--harness", "opencode", "--manifest", writeManifest(t), "--endpoint", upstream.URL, "--model", "fixture-model", "--out", filepath.Join(t.TempDir(), "run"), "--task-timeout", "4m"})
	if code == 0 {
		t.Fatal("no-edit run exited 0")
	}
	var receipt taskrun.Receipt
	if err := json.Unmarshal(stdout.Bytes(), &receipt); err != nil || receipt.Aggregate.Accepted != 0 {
		t.Fatalf("accepted=%d err=%v", receipt.Aggregate.Accepted, err)
	}
}
