package taskrun

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/anthony-chaudhary/fak/internal/agentbench/taskfixture"
)

// fakeOpsRun stands in for `fak ops run --harness opencode`: it makes one model
// request through the observer, edits the workspace as the selected mode says
// and prints OpenCode-shaped JSON events. Modes come from FAK_FAKE_OPS_PLAN
// ("task-id=mode;..."); unlisted tasks use "good".
func fakeOpsRun(args []string) int {
	flags := map[string]string{}
	for i := 0; i+1 < len(args); i += 2 {
		flags[strings.TrimPrefix(args[i], "--")] = args[i+1]
	}
	promptRaw, err := os.ReadFile(flags["prompt-file"])
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		return 2
	}
	prompt := string(promptRaw)
	var f taskfixture.Fixture
	taskDirName := filepath.Base(filepath.Dir(flags["prompt-file"]))
	for _, c := range taskfixture.Cases(true) {
		if safeName(c.ID) == taskDirName {
			f = c
		}
	}
	mode := "good"
	for _, kv := range strings.Split(os.Getenv("FAK_FAKE_OPS_PLAN"), ";") {
		if k, v, ok := strings.Cut(kv, "="); ok && k == f.ID {
			mode = v
		}
	}
	testCommand := prompt[strings.LastIndex(prompt, "\n")+1:]
	body, _ := json.Marshal(map[string]any{"model": flags["model"], "messages": []any{map[string]any{"role": "user", "content": "x"}}})
	resp, err := http.Post(flags["base-url"]+"/chat/completions", "application/json", bytes.NewReader(body))
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		return 2
	}
	resp.Body.Close()
	target := filepath.Join(flags["workspace"], f.TargetFile)
	numbered := func(s string) string {
		var b strings.Builder
		for i, l := range strings.Split(strings.TrimSuffix(s, "\n"), "\n") {
			fmt.Fprintf(&b, "%05d| %s\n", i+1, l)
		}
		return b.String()
	}
	tool := func(id, name string, input map[string]any, output, status string, exit *int) {
		state := map[string]any{"status": status, "input": input, "output": output}
		if exit != nil {
			state["metadata"] = map[string]any{"exit": *exit}
		}
		line, _ := json.Marshal(map[string]any{"type": "tool_use", "part": map[string]any{"callID": id, "tool": name, "state": state}})
		fmt.Println(string(line))
	}
	step := func(reason string) {
		line, _ := json.Marshal(map[string]any{"type": "step_finish", "part": map[string]any{"reason": reason}})
		fmt.Println(string(line))
	}
	zero, one := 0, 1
	fixed := f.FixedSource
	switch mode {
	case "wrongfix":
		fixed = f.BrokenSource + "// plausible but wrong\n"
	case "noedit":
		fixed = f.BrokenSource
	}
	fmt.Println(`{"type":"step_start","part":{}}`)
	tool("c1", "read", map[string]any{"filePath": target}, "<file>\n"+numbered(f.BrokenSource)+"</file>", "completed", nil)
	tool("c2", "bash", map[string]any{"command": testCommand}, "FAIL", "completed", &one)
	step("tool-calls")
	if mode == "deny" {
		tool("c3", "write", map[string]any{"filePath": target, "content": fixed}, "permission denied", "error", nil)
	} else if mode != "noedit" {
		_ = os.WriteFile(target, []byte(fixed), 0600)
		tool("c3", "write", map[string]any{"filePath": target, "content": fixed}, "ok", "completed", nil)
	}
	tool("c4", "read", map[string]any{"filePath": target}, "<file>\n"+numbered(fixed)+"</file>", "completed", nil)
	tool("c5", "bash", map[string]any{"command": testCommand}, "ok", "completed", &zero)
	step("tool-calls")
	if mode != "nocontinue" {
		step("stop")
	}
	status, code := "succeeded", 0
	if mode == "timeout" {
		status, code = "timed_out", 124
	}
	receipt, _ := json.Marshal(map[string]any{"status": status, "exit_code": code, "launch_identity": map[string]any{"run_id": "fake-" + f.ID, "guard_mode_effective": "enforce"}})
	_ = os.WriteFile(flags["receipt"], receipt, 0600)
	return code
}

func externalOptions(t *testing.T, endpoint, name string) Options {
	t.Helper()
	opts := taskOptions(t, endpoint, name)
	opts.Concurrency = 1
	m, err := BuildManifest(FrozenTaskIDs())
	if err != nil {
		t.Fatal(err)
	}
	raw, _ := json.Marshal(m)
	opts.Harness, opts.Manifest, opts.ManifestSHA256 = HarnessOpenCode, &m, digestString(string(raw))
	opts.TaskTimeout = 4 * time.Minute
	return opts
}

func TestExternalOpenCodeManifestFailsClosed(t *testing.T) {
	good, err := BuildManifest(FrozenTaskIDs())
	if err != nil {
		t.Fatal(err)
	}
	if _, err := good.Fixtures(); err != nil {
		t.Fatalf("frozen manifest rejected: %v", err)
	}
	tampered := good
	tampered.Tasks = append([]ManifestTask(nil), good.Tasks...)
	tampered.Tasks[2].OracleSHA256 = digestString("other oracle")
	short := Manifest{Schema: ManifestSchema, Tasks: good.Tasks[:5]}
	wrong := Manifest{Schema: "x", Tasks: good.Tasks}
	for name, m := range map[string]Manifest{"tampered oracle digest": tampered, "five tasks": short, "wrong schema": wrong} {
		if _, err := m.Fixtures(); err == nil {
			t.Fatalf("%s accepted", name)
		}
	}
	if _, err := Run(context.Background(), Options{Executable: os.Args[0], Endpoint: "http://h/v1", Model: "m", OutDir: t.TempDir(), Concurrency: 1, Harness: HarnessOpenCode}); err == nil {
		t.Fatal("opencode harness ran without a manifest")
	}
}

func TestExternalOpenCodeNormalizesToolLoop(t *testing.T) {
	root := t.TempDir()
	ev := func(typ string, part string) string { return `{"type":"` + typ + `","part":` + part + "}\n" }
	stream := ev("tool_use", `{"callID":"a","tool":"read","state":{"status":"completed","input":{"filePath":"`+filepath.ToSlash(filepath.Join(root, "x.go"))+`"},"output":"00001| package x\n"}}`) +
		ev("step_finish", `{"reason":"tool-calls"}`) + ev("step_finish", `{"reason":"stop"}`)
	n, err := normalizeOpenCodeEvents([]byte(stream), root)
	if err != nil || n.ToolEvents != 1 || !n.Complete || n.StepFinishes != 2 {
		t.Fatalf("normalize = %+v, %v", n, err)
	}
	if got := n.Turns[0].ToolCalls[0].Function.Arguments; got != `{"file_path":"x.go"}` {
		t.Fatalf("path not made relative: %s", got)
	}
	if _, err := normalizeOpenCodeEvents([]byte("{not json\n"), root); err == nil {
		t.Fatal("malformed event accepted")
	}
	afterStop := stream + ev("tool_use", `{"callID":"b","tool":"bash","state":{"status":"completed","input":{}}}`)
	if n, _ := normalizeOpenCodeEvents([]byte(afterStop), root); n.Complete {
		t.Fatal("tool activity after the final stop counted as complete")
	}
}

func TestExternalOpenCodeTask(t *testing.T) {
	requireTaskSandbox(t)
	server, _ := newTaskPlannerServer(t, func(int) taskPlannerReply { return taskPlannerReply{content: "ok"} })
	defer server.Close()

	// Mixed run: one honest pass plus every fail-closed path.
	t.Setenv("FAK_FAKE_OPS_PLAN", "labels-trim-lower=noedit;requirements-empty=deny;requirements-named=nocontinue;retry-delay-large-cap=wrongfix;labels-unicode-space=timeout")
	ctx, cancel := context.WithTimeout(context.Background(), 20*time.Minute)
	defer cancel()
	receipt, err := Run(ctx, externalOptions(t, server.URL, "mixed"))
	if err != nil {
		t.Fatal(err)
	}
	if receipt.Harness != HarnessOpenCode || len(receipt.Tasks) != len(FrozenTaskIDs()) {
		t.Fatalf("receipt harness=%q tasks=%d", receipt.Harness, len(receipt.Tasks))
	}
	want := map[string]bool{"retry-delay-base250": true}
	for _, task := range receipt.Tasks {
		if task.Accepted != want[task.ID] {
			t.Errorf("%s accepted=%v error=%q", task.ID, task.Accepted, task.Error)
		}
		if task.Accepted && (task.External == nil || task.External.CandidateSHA256 == "" || task.External.ToolEvents < 4 || task.Model.SuccessfulRequests == 0) {
			t.Errorf("%s accepted without bound evidence: %+v", task.ID, task.External)
		}
		if !task.Accepted && task.Error == "" {
			t.Errorf("%s rejected without an error", task.ID)
		}
	}
	if receipt.Aggregate.Accepted != 1 {
		t.Fatalf("accepted = %d, want exactly 1", receipt.Aggregate.Accepted)
	}
}

func TestExternalOpenCodeVerifyDetectsSubstitution(t *testing.T) {
	requireTaskSandbox(t)
	server, _ := newTaskPlannerServer(t, func(int) taskPlannerReply { return taskPlannerReply{content: "ok"} })
	defer server.Close()
	opts := externalOptions(t, server.URL, "verify")
	ctx, cancel := context.WithTimeout(context.Background(), 20*time.Minute)
	defer cancel()
	receipt, err := Run(ctx, opts)
	if err != nil || receipt.Aggregate.Accepted != 6 {
		t.Fatalf("clean run accepted=%d err=%v", receipt.Aggregate.Accepted, err)
	}
	manifestPath := filepath.Join(t.TempDir(), "manifest.json")
	raw, _ := json.Marshal(opts.Manifest)
	if err := os.WriteFile(manifestPath, raw, 0600); err != nil {
		t.Fatal(err)
	}
	receiptPath := filepath.Join(opts.OutDir, "receipt.json")
	if rep := VerifyReceipt(ctx, receiptPath, manifestPath); !rep.OK || rep.Accepted != 6 {
		t.Fatalf("clean verify = %+v", rep)
	}
	first := taskfixture.Cases(true)[0]
	candidate := filepath.Join(opts.OutDir, safeName(first.ID), "candidate", first.TargetFile)
	good, _ := os.ReadFile(candidate)

	// Substituted candidate bytes.
	if err := os.WriteFile(candidate, []byte(first.BrokenSource), 0600); err != nil {
		t.Fatal(err)
	}
	if rep := VerifyReceipt(ctx, receiptPath, manifestPath); rep.OK {
		t.Fatal("substituted candidate verified")
	}
	_ = os.WriteFile(candidate, good, 0600)

	// Altered tool events.
	events := filepath.Join(opts.OutDir, safeName(first.ID), "opencode-events.jsonl")
	orig, _ := os.ReadFile(events)
	_ = os.WriteFile(events, append(orig, '\n'), 0600)
	if rep := VerifyReceipt(ctx, receiptPath, manifestPath); rep.OK {
		t.Fatal("altered events verified")
	}
	_ = os.WriteFile(events, orig, 0600)

	// Forged stored verdict: flip a rejected control into an acceptance.
	var stored Receipt
	data, _ := os.ReadFile(receiptPath)
	_ = json.Unmarshal(data, &stored)
	stored.Tasks[1].External = nil
	stored.Tasks[1].Accepted = true
	forged, _ := json.Marshal(stored)
	forgedPath := filepath.Join(opts.OutDir, "receipt.json")
	_ = os.WriteFile(forgedPath, forged, 0600)
	if rep := VerifyReceipt(ctx, forgedPath, manifestPath); rep.OK {
		t.Fatal("forged verdict verified")
	}
	_ = os.WriteFile(forgedPath, data, 0600)

	// Altered manifest digest.
	bad := filepath.Join(t.TempDir(), "bad.json")
	_ = os.WriteFile(bad, bytes.ReplaceAll(raw, []byte(first.ID), []byte("retry-delay-base251")), 0600)
	if rep := VerifyReceipt(ctx, receiptPath, bad); rep.OK {
		t.Fatal("altered manifest verified")
	}
}
