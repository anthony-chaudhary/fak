package taskrun

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"strings"
	"sync"
	"time"

	"github.com/anthony-chaudhary/fak/internal/agent"
	"github.com/anthony-chaudhary/fak/internal/agentbench/taskfixture"
	"github.com/anthony-chaudhary/fak/internal/codetools"
)

// HarnessOpenCode selects the guarded external OpenCode route (`ops run
// --harness opencode`) in place of the native task-child planner.
const HarnessOpenCode = "opencode"

const (
	// ManifestSchema names the frozen six-task input artifact.
	ManifestSchema = "fak.agentbench.opencode-manifest.v1"
	// ExternalEvidenceSchema names the per-task external evidence record.
	ExternalEvidenceSchema = "fak.agentbench.external-opencode.v1"

	maxExternalEvents   = 8 << 20
	maxExternalRequests = 96
	maxManifestBytes    = 1 << 20
	maxExternalTurns    = 64
)

// externalTaskIDs is the frozen pilot cohort over taskfixture.Cases(true).
var externalTaskIDs = []string{"retry-delay-base250", "labels-trim-lower", "requirements-empty", "requirements-named", "retry-delay-large-cap", "labels-unicode-space"}

// ManifestTask pins one existing fixture by digest. The manifest is an input
// artifact; it carries digests only, never task or oracle bytes.
type ManifestTask struct {
	ID                string `json:"id"`
	SourceSHA256      string `json:"source_sha256"`
	PromptSHA256      string `json:"prompt_sha256"`
	VisibleTestSHA256 string `json:"visible_test_sha256"`
	OracleSHA256      string `json:"oracle_sha256"`
}

// Manifest is the frozen six-task manifest.
type Manifest struct {
	Schema string         `json:"schema"`
	Tasks  []ManifestTask `json:"tasks"`
}

// ExternalEvidence binds one external trial's tool events, model requests and
// final candidate bytes to the same task identity.
type ExternalEvidence struct {
	Schema            string          `json:"schema"`
	TaskID            string          `json:"task_id"`
	RunID             string          `json:"run_id"`
	TrialRoot         string          `json:"trial_root"`
	Model             string          `json:"model"`
	TestCommand       string          `json:"test_command"`
	PromptSHA256      string          `json:"prompt_sha256"`
	OpsReceiptSHA256  string          `json:"ops_receipt_sha256"`
	EventsPath        string          `json:"events_path"`
	EventsSHA256      string          `json:"events_sha256"`
	ModelEventsSHA256 string          `json:"model_events_sha256"`
	CandidatePath     string          `json:"candidate_path"`
	CandidateSHA256   string          `json:"candidate_sha256"`
	ToolEvents        int             `json:"tool_events"`
	ErrorEvents       int             `json:"error_events"`
	StepFinishes      int             `json:"step_finishes"`
	Workflow          WorkflowReceipt `json:"workflow"`
}

// BuildManifest derives the digest manifest for ids from the existing fixtures.
func BuildManifest(ids []string) (Manifest, error) {
	m := Manifest{Schema: ManifestSchema}
	for _, id := range ids {
		f, ok := taskfixture.ByID(id)
		if !ok {
			return Manifest{}, fmt.Errorf("taskrun: unknown fixture %q", id)
		}
		m.Tasks = append(m.Tasks, manifestTaskFor(f))
	}
	return m, nil
}

// FrozenTaskIDs returns the pilot cohort ids in manifest order.
func FrozenTaskIDs() []string { return append([]string(nil), externalTaskIDs...) }

func manifestTaskFor(f taskfixture.Fixture) ManifestTask {
	return ManifestTask{ID: f.ID, SourceSHA256: digestString(f.BrokenSource), PromptSHA256: digestString(f.Prompt), VisibleTestSHA256: digestString(f.VisibleTest), OracleSHA256: digestString(f.OracleTest)}
}

// LoadManifest reads a bounded manifest file and returns it with the SHA-256
// of its raw bytes.
func LoadManifest(path string) (Manifest, string, error) {
	var m Manifest
	raw, err := readRegularBounded(path, maxManifestBytes)
	if err != nil {
		return m, "", fmt.Errorf("manifest: %w", err)
	}
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.DisallowUnknownFields()
	if err := dec.Decode(&m); err != nil {
		return Manifest{}, "", fmt.Errorf("manifest: %w", err)
	}
	return m, digestString(string(raw)), nil
}

// Fixtures resolves the manifest to existing fixtures. It fails closed unless
// the manifest names exactly the frozen six tasks and every pinned digest
// matches the compiled-in fixture bytes.
func (m Manifest) Fixtures() ([]taskfixture.Fixture, error) {
	if m.Schema != ManifestSchema {
		return nil, fmt.Errorf("manifest: schema %q, want %q", m.Schema, ManifestSchema)
	}
	if len(m.Tasks) != len(externalTaskIDs) {
		return nil, fmt.Errorf("manifest: %d tasks, want the frozen %d", len(m.Tasks), len(externalTaskIDs))
	}
	var out []taskfixture.Fixture
	for i, t := range m.Tasks {
		if t.ID != externalTaskIDs[i] {
			return nil, fmt.Errorf("manifest: task %d is %q, want %q", i, t.ID, externalTaskIDs[i])
		}
		f, ok := taskfixture.ByID(t.ID)
		if !ok {
			return nil, fmt.Errorf("manifest: unknown fixture %q", t.ID)
		}
		if want := manifestTaskFor(f); want != t {
			return nil, fmt.Errorf("manifest: task %s digests do not match the sealed fixture", t.ID)
		}
		out = append(out, f)
	}
	return out, nil
}

// visibleTestPrompt appends the visible-test instruction to the sealed prompt.
// The native child and the external adapter share it so prompt bytes agree.
func visibleTestPrompt(prompt, visibleTest, testCommand string) string {
	return prompt + "\n\nThe visible test below is immutable reference input outside the writable workspace:\n```go\n" + visibleTest + "```\n\nAfter editing the target source, run the required test with the Bash tool using this byte-exact command:\n" + testCommand
}

type opencodeEvent struct {
	Type string `json:"type"`
	Part struct {
		CallID string `json:"callID"`
		ID     string `json:"id"`
		Tool   string `json:"tool"`
		Reason string `json:"reason"`
		State  struct {
			Status   string          `json:"status"`
			Input    json.RawMessage `json:"input"`
			Output   json.RawMessage `json:"output"`
			Metadata struct {
				Exit *int `json:"exit"`
			} `json:"metadata"`
		} `json:"state"`
	} `json:"part"`
}

type normalizedRun struct {
	Turns        []PlannerTurn
	ToolEvents   int
	ErrorEvents  int
	StepFinishes int
	Complete     bool
}

var numberedLine = regexp.MustCompile(`^\s*\d+[|:→]\s?(.*)$`)

// normalizeOpenCodeEvents folds OpenCode's JSON event stream into planner
// turns so the public workflow checker judges the actual tool loop. Anything
// it cannot read is an error, never a pass.
func normalizeOpenCodeEvents(raw []byte, trialRoot string) (normalizedRun, error) {
	var n normalizedRun
	roots := []string{trialRoot}
	if real, err := filepath.EvalSymlinks(trialRoot); err == nil && real != trialRoot {
		roots = append(roots, real)
	}
	lastStop, toolAfterStop := false, false
	for _, line := range bytes.Split(raw, []byte("\n")) {
		line = bytes.TrimSpace(line)
		if len(line) == 0 || line[0] != '{' {
			continue
		}
		var ev opencodeEvent
		if err := json.Unmarshal(line, &ev); err != nil {
			return n, fmt.Errorf("malformed event line: %w", err)
		}
		switch ev.Type {
		case "error":
			n.ErrorEvents++
		case "step_finish":
			n.StepFinishes++
			lastStop, toolAfterStop = ev.Part.Reason == "stop", false
		case "tool_use":
			status := ev.Part.State.Status
			if status != "completed" && status != "error" {
				continue
			}
			if lastStop {
				toolAfterStop = true
			}
			id := ev.Part.CallID
			if id == "" {
				id = ev.Part.ID
			}
			if id == "" {
				return n, errors.New("tool event without call identity")
			}
			n.ToolEvents++
			if status == "error" {
				n.ErrorEvents++
			}
			name, args, result := mapOpenCodeTool(ev, roots)
			n.Turns = append(n.Turns, PlannerTurn{
				ToolCalls: []agent.ToolCall{{ID: id, Type: "function", Function: agent.Func{Name: name, Arguments: args}}},
				Messages:  []agent.Message{{Role: agent.RoleTool, ToolCallID: id, Content: result}},
			})
		}
	}
	n.Complete = lastStop && !toolAfterStop
	return n, nil
}

func rawText(raw json.RawMessage) string {
	var s string
	if json.Unmarshal(raw, &s) == nil {
		return s
	}
	return string(raw)
}

func mapOpenCodeTool(ev opencodeEvent, roots []string) (name, args, result string) {
	var in map[string]any
	_ = json.Unmarshal(ev.Part.State.Input, &in)
	str := func(keys ...string) string {
		for _, k := range keys {
			if v, ok := in[k].(string); ok {
				return v
			}
		}
		return ""
	}
	rel := func(p string) string {
		if filepath.IsAbs(p) {
			for _, root := range roots {
				if r, err := filepath.Rel(root, p); err == nil && !strings.HasPrefix(r, "..") {
					return filepath.ToSlash(r)
				}
			}
		}
		return p
	}
	out := rawText(ev.Part.State.Output)
	a := map[string]any{}
	switch strings.ToLower(ev.Part.Tool) {
	case "read":
		name, a["file_path"] = codetools.ToolRead, rel(str("filePath", "file_path"))
		var lines []string
		for _, l := range strings.Split(out, "\n") {
			if m := numberedLine.FindStringSubmatch(l); m != nil {
				lines = append(lines, m[1])
			}
		}
		if len(lines) > 0 {
			out = strings.Join(lines, "\n") + "\n"
		}
	case "write":
		name, a["file_path"], a["content"] = codetools.ToolWrite, rel(str("filePath", "file_path")), str("content")
	case "edit":
		name, a["file_path"], a["old_string"], a["new_string"] = codetools.ToolEdit, rel(str("filePath", "file_path")), str("oldString", "old_string"), str("newString", "new_string")
	case "bash":
		name, a["command"] = codetools.ToolBash, str("command")
	case "glob":
		name, a["pattern"] = codetools.ToolGlob, str("pattern")
	case "grep":
		name, a["pattern"] = codetools.ToolGrep, str("pattern")
	case "patch", "apply_patch":
		name = codetools.ToolApplyPatch
	default:
		name = ev.Part.Tool
	}
	encoded, _ := json.Marshal(a)
	res := map[string]any{"content": out}
	if ev.Part.State.Status == "error" {
		res = map[string]any{"error": out}
	}
	if ev.Part.State.Metadata.Exit != nil {
		res["exit_code"] = *ev.Part.State.Metadata.Exit
	}
	rb, _ := json.Marshal(res)
	return name, string(encoded), string(rb)
}

// externalToolMetrics reuses the native reducer, then accepts every tool the
// external harness executed as known: OpenCode owns its own catalog.
func externalToolMetrics(turns []PlannerTurn) ToolCallMetrics {
	m := reduceToolCalls(turns, nil, maxExternalTurns)
	m.UnknownTool = 0
	m.Invalid = m.InvalidJSON + m.SchemaInvalid
	m.Validity = ratio(m.Total-m.Invalid, m.Total)
	return m
}

type opsRunReceiptView struct {
	Status         string `json:"status"`
	ExitCode       int    `json:"exit_code"`
	LaunchIdentity struct {
		RunID              string `json:"run_id"`
		GuardModeEffective string `json:"guard_mode_effective"`
	} `json:"launch_identity"`
}

// externalTrial carries the per-task inputs runExternalOpenCode needs.
type externalTrial struct {
	taskDir, trial, testCommand string
}

// runExternalOpenCode runs one sealed task through the current executable's
// `ops run --harness opencode` route and decides acceptance from the trial
// filesystem plus the existing oracle, never from the agent's final text.
func runExternalOpenCode(ctx context.Context, opts Options, f taskfixture.Fixture, tr *TaskReceipt, observer *modelObserver, x externalTrial) {
	prompt := visibleTestPrompt(f.Prompt, f.VisibleTest, x.testCommand)
	promptPath := filepath.Join(x.taskDir, "prompt.txt")
	eventsPath := filepath.Join(x.taskDir, "opencode-events.jsonl")
	opsReceiptPath := filepath.Join(x.taskDir, "ops-receipt.json")
	if err := os.WriteFile(promptPath, []byte(prompt), 0600); err != nil {
		tr.Model, _ = observer.Close()
		tr.Error = err.Error()
		return
	}
	timeout := time.Second
	if dl, ok := ctx.Deadline(); ok {
		if left := time.Until(dl) - 15*time.Second; left > timeout {
			timeout = left
		}
	}
	args := []string{"ops", "run", "--harness", HarnessOpenCode, "--provider", "openai", "--model", opts.Model, "--base-url", observer.Endpoint(),
		"--prompt-file", promptPath, "--workspace", x.trial, "--receipt", opsReceiptPath, "--timeout", timeout.Round(time.Second).String(), "--auto"}
	if opts.Policy != "" {
		args = append(args, "--policy", opts.Policy)
	}
	if opts.OpenCodeBin != "" {
		args = append(args, "--opencode-bin", opts.OpenCodeBin)
	}
	events, stderrLog := &eventSink{}, &boundedWriter{}
	exit, runErr := runExternalProcess(ctx, opts.Executable, args, events, stderrLog)
	observation, observerErr := observer.Close()
	tr.Model = observation
	_ = os.WriteFile(filepath.Join(x.taskDir, "ops-stderr.log"), stderrLog.Bytes(), 0600)
	if err := os.WriteFile(eventsPath, events.Bytes(), 0600); err != nil {
		tr.Error = err.Error()
		return
	}
	if observerErr != nil {
		tr.Error = "model observer: " + observerErr.Error()
		return
	}
	if observation.LimitExceeded || observation.Requests == 0 || observation.ModelIdentityStatus != "matched" {
		tr.Error = "model request witness incomplete"
		return
	}
	if events.overflow {
		tr.Error = "external event stream exceeded bound"
		return
	}
	if runErr != nil || exit != 0 {
		tr.Error = fmt.Sprintf("guarded opencode exit %d: %v", exit, runErr)
		return
	}
	opsRaw, err := readRegularBounded(opsReceiptPath, 1<<20)
	if err != nil {
		tr.Error = "ops receipt: " + err.Error()
		return
	}
	var ops opsRunReceiptView
	if err := json.Unmarshal(opsRaw, &ops); err != nil || ops.Status != "succeeded" || ops.ExitCode != 0 || ops.LaunchIdentity.RunID == "" {
		tr.Error = "ops receipt does not show a succeeded run"
		return
	}
	if ops.LaunchIdentity.GuardModeEffective != "enforce" {
		tr.Error = "guard was not enforcing: " + ops.LaunchIdentity.GuardModeEffective
		return
	}
	norm, err := normalizeOpenCodeEvents(events.Bytes(), x.trial)
	if err != nil {
		tr.Error = "tool events: " + err.Error()
		return
	}
	tr.ToolCalls = externalToolMetrics(norm.Turns)
	tr.DeniedAttempts = norm.ErrorEvents
	tr.PlannerCalls = norm.StepFinishes
	if norm.ToolEvents == 0 || norm.StepFinishes < 2 || !norm.Complete {
		tr.Error = "tool-loop evidence incomplete (missing tool or continuation events)"
		return
	}
	if norm.ErrorEvents != 0 {
		tr.Error = "tool or access error events present"
		return
	}
	wf, wfErr := validateWorkflow(f, norm.Turns, x.testCommand)
	tr.Inspected, tr.Edited, tr.TestSucceeded = containsStep(wf.ObservedSteps, "inspect"), containsStep(wf.ObservedSteps, "edit"), containsStep(wf.ObservedSteps, "test_pass")
	if wfErr != nil {
		tr.Error = "workflow: " + wfErr.Error()
		return
	}
	changed, digest, err := validateCandidate(x.trial, f)
	if err != nil {
		tr.Error = err.Error()
		return
	}
	tr.DiffDigest = digest
	if !changed {
		tr.Error = "candidate source did not change"
		return
	}
	candidate, err := readRegularBounded(filepath.Join(x.trial, f.TargetFile), 1<<20)
	if err != nil {
		tr.Error = "candidate bytes: " + err.Error()
		return
	}
	candidatePath := filepath.Join(x.taskDir, "candidate", f.TargetFile)
	if err := os.MkdirAll(filepath.Dir(candidatePath), 0700); err != nil {
		tr.Error = "persist candidate: " + err.Error()
		return
	}
	if err := os.WriteFile(candidatePath, candidate, 0600); err != nil {
		tr.Error = "persist candidate: " + err.Error()
		return
	}
	passed, err := runOracle(ctx, f, string(candidate))
	if err != nil {
		tr.Error = "external verifier: " + err.Error()
		return
	}
	ev := ExternalEvidence{Schema: ExternalEvidenceSchema, TaskID: f.ID, RunID: ops.LaunchIdentity.RunID, TrialRoot: x.trial, Model: opts.Model, TestCommand: x.testCommand,
		PromptSHA256: digestString(prompt), OpsReceiptSHA256: digestString(string(opsRaw)),
		EventsPath: filepath.Base(eventsPath), EventsSHA256: digestString(string(events.Bytes())), ModelEventsSHA256: observation.EventsDigest,
		CandidatePath: filepath.ToSlash(filepath.Join("candidate", f.TargetFile)), CandidateSHA256: digestString(string(candidate)),
		ToolEvents: norm.ToolEvents, ErrorEvents: norm.ErrorEvents, StepFinishes: norm.StepFinishes, Workflow: wf}
	if err := writeJSON(filepath.Join(x.taskDir, "external.json"), ev); err != nil {
		tr.Error = "persist external evidence: " + err.Error()
		return
	}
	tr.External = &ev
	tr.ExternalPassed = passed
	tr.Passed, tr.Accepted = passed, passed
	if !passed {
		tr.Error = "external hidden verifier failed"
	}
	tr.Artifact = filepath.Join(x.taskDir, "task.json")
}

func containsStep(steps []string, want string) bool {
	for _, s := range steps {
		if s == want {
			return true
		}
	}
	return false
}

// runOracle seeds a fresh verify root with candidate bytes and runs the sealed
// oracle in the sandbox. Used by the trial and by offline verification.
func runOracle(ctx context.Context, f taskfixture.Fixture, candidate string) (bool, error) {
	root, err := privateScratch("agentbench-oracle-")
	if err != nil {
		return false, err
	}
	defer os.RemoveAll(root)
	verifyRoot, oracleRoot := filepath.Join(root, "verify"), filepath.Join(root, "oracle")
	for _, d := range []string{verifyRoot, oracleRoot} {
		if err := os.MkdirAll(d, 0700); err != nil {
			return false, err
		}
	}
	if err := os.WriteFile(filepath.Join(oracleRoot, "oracle_test.go"), []byte(f.OracleTest), 0600); err != nil {
		return false, err
	}
	if err := seedFixture(verifyRoot, f, candidate, true); err != nil {
		return false, err
	}
	r, err := runSandboxedTests(ctx, verifyRoot, oracleRoot, false)
	if err != nil {
		return false, err
	}
	return r.ExitCode == 0, nil
}

// eventSink is a bounded capture of the child's stdout.
type eventSink struct {
	mu       sync.Mutex
	b        bytes.Buffer
	overflow bool
}

func (s *eventSink) Write(p []byte) (int, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.b.Len()+len(p) > maxExternalEvents {
		s.overflow = true
		return len(p), nil
	}
	return s.b.Write(p)
}

func (s *eventSink) Bytes() []byte {
	s.mu.Lock()
	defer s.mu.Unlock()
	return append([]byte(nil), s.b.Bytes()...)
}

func runExternalProcess(ctx context.Context, exe string, args []string, stdout, stderr io.Writer) (int, error) {
	cmd := exec.Command(exe, args...)
	configureChildProcess(cmd)
	cmd.Stdout, cmd.Stderr = stdout, stderr
	if err := cmd.Start(); err != nil {
		return -1, err
	}
	done := make(chan error, 1)
	go func() { done <- cmd.Wait() }()
	select {
	case err := <-done:
		if err == nil {
			return 0, nil
		}
		var ee *exec.ExitError
		if errors.As(err, &ee) {
			return ee.ExitCode(), err
		}
		return -1, err
	case <-ctx.Done():
		killChildProcess(cmd)
		<-done
		return -1, ctx.Err()
	}
}

// VerifyReport is the offline verification verdict.
type VerifyReport struct {
	Schema   string             `json:"schema"`
	OK       bool               `json:"ok"`
	Accepted int                `json:"accepted"`
	Tasks    []VerifyTaskReport `json:"tasks"`
	Error    string             `json:"error,omitempty"`
}

type VerifyTaskReport struct {
	ID       string `json:"id"`
	OK       bool   `json:"ok"`
	Accepted bool   `json:"accepted"`
	Error    string `json:"error,omitempty"`
}

// VerifyReceipt re-reads the pinned manifest and the stored candidate and event
// artifacts, then re-executes the sealed oracle without any model. Stored
// verdicts are compared against the recomputed ones, never trusted.
func VerifyReceipt(ctx context.Context, receiptPath, manifestPath string) VerifyReport {
	rep := VerifyReport{Schema: "fak.agentbench.task-run-verify.v1"}
	fail := func(format string, a ...any) VerifyReport { rep.Error = fmt.Sprintf(format, a...); return rep }
	manifest, manifestDigest, err := LoadManifest(manifestPath)
	if err != nil {
		return fail("%v", err)
	}
	fixtures, err := manifest.Fixtures()
	if err != nil {
		return fail("%v", err)
	}
	raw, err := readRegularBounded(receiptPath, maxChildReceipt)
	if err != nil {
		return fail("receipt: %v", err)
	}
	var r Receipt
	if err := json.Unmarshal(raw, &r); err != nil {
		return fail("receipt: %v", err)
	}
	if r.Harness != HarnessOpenCode {
		return fail("receipt harness %q is not %s", r.Harness, HarnessOpenCode)
	}
	if r.ManifestSHA256 != manifestDigest {
		return fail("receipt manifest digest does not match the supplied manifest")
	}
	if len(r.Tasks) != len(fixtures) {
		return fail("receipt has %d tasks, manifest %d", len(r.Tasks), len(fixtures))
	}
	root := filepath.Dir(receiptPath)
	rep.OK = true
	for i, f := range fixtures {
		tr := r.Tasks[i]
		row := VerifyTaskReport{ID: f.ID, Accepted: tr.Accepted}
		row.Error = verifyTask(ctx, root, f, tr)
		row.OK = row.Error == ""
		if !row.OK {
			rep.OK = false
		} else if tr.Accepted {
			rep.Accepted++
		}
		rep.Tasks = append(rep.Tasks, row)
	}
	return rep
}

func verifyTask(ctx context.Context, root string, f taskfixture.Fixture, tr TaskReceipt) string {
	if tr.ID != f.ID {
		return fmt.Sprintf("receipt task %q is not manifest task %q", tr.ID, f.ID)
	}
	if tr.External == nil {
		if tr.Accepted || tr.Passed {
			return "accepted task has no external evidence"
		}
		return "" // an honest rejection recorded before the agent produced evidence
	}
	ev := *tr.External
	if ev.TaskID != f.ID || ev.Schema != ExternalEvidenceSchema {
		return "evidence is bound to a different task"
	}
	if tr.Model.EventsDigest == "" || ev.ModelEventsSHA256 != tr.Model.EventsDigest {
		return "model request identity is not bound to this trial"
	}
	taskDir := filepath.Join(root, safeName(f.ID))
	inside := func(rel string) (string, bool) {
		p := filepath.Join(taskDir, filepath.FromSlash(rel))
		r, err := filepath.Rel(taskDir, p)
		return p, err == nil && !strings.HasPrefix(r, "..")
	}
	eventsPath, ok1 := inside(ev.EventsPath)
	candidatePath, ok2 := inside(ev.CandidatePath)
	if !ok1 || !ok2 {
		return "evidence path escapes the task directory"
	}
	events, err := readRegularBounded(eventsPath, maxExternalEvents)
	if err != nil || digestString(string(events)) != ev.EventsSHA256 {
		return "tool event artifact missing or altered"
	}
	candidate, err := readRegularBounded(candidatePath, 1<<20)
	if err != nil || digestString(string(candidate)) != ev.CandidateSHA256 || digestString(string(candidate)) != tr.DiffDigest {
		return "candidate artifact missing, substituted or altered"
	}
	if err := validateCandidateSource(f.BrokenSource, string(candidate)); err != nil || string(candidate) == f.BrokenSource {
		return "candidate fails structural boundary"
	}
	if digestString(visibleTestPrompt(f.Prompt, f.VisibleTest, ev.TestCommand)) != ev.PromptSHA256 {
		return "prompt bytes do not match the sealed task"
	}
	norm, err := normalizeOpenCodeEvents(events, ev.TrialRoot)
	if err != nil || norm.ToolEvents == 0 || norm.StepFinishes < 2 || !norm.Complete || norm.ErrorEvents != 0 {
		return "tool-loop evidence incomplete on re-read"
	}
	if _, err := validateWorkflow(f, norm.Turns, ev.TestCommand); err != nil {
		return "workflow re-check failed: " + err.Error()
	}
	passed, err := runOracle(ctx, f, string(candidate))
	if err != nil {
		return "oracle re-execution: " + err.Error()
	}
	if passed != tr.Accepted || passed != tr.Passed || passed != tr.ExternalPassed {
		return "stored verdict disagrees with re-executed oracle"
	}
	return ""
}
