package main

import (
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"time"

	"github.com/anthony-chaudhary/fak/internal/orchestration"
	"github.com/anthony-chaudhary/fak/internal/syspromptmmu"
)

func cmdOrchestration(args []string) {
	os.Exit(runOrchestration(os.Stdout, os.Stderr, args))
}

func runOrchestration(stdout, stderr io.Writer, args []string) int {
	if len(args) > 0 && args[0] == "status" {
		return runOrchestrationStatus(stdout, stderr, args[1:])
	}
	if len(args) == 0 || args[0] != "plan" {
		fmt.Fprintln(stderr, "usage: fak orchestration plan --profile off|auto|fast|ultracode (--task FIXTURE [--task-text TEXT] | --task-text TEXT) [--json] [--strict] [--launch] [--max-wall DURATION] [--selfcheck]")
		return 2
	}
	fs := flag.NewFlagSet("orchestration plan", flag.ContinueOnError)
	fs.SetOutput(stderr)
	profile := fs.String("profile", "auto", "orchestration profile: off, auto, fast, or ultracode")
	outputProfile := fs.String("output-profile", agentDefaultOutputStyle, "fleet response profile")
	workProfile := fs.String("work-profile", agentDefaultWorkProfile, "fleet work profile")
	taskPath := fs.String("task", "", "versioned task fixture JSON")
	taskText := fs.String("task-text", "", "current task text (converted to a typed task without persisting prompt text)")
	strict := fs.Bool("strict", false, "reject any capability degradation")
	jsonOut := fs.Bool("json", false, "emit the stable resolution JSON")
	launch := fs.Bool("launch", false, "launch resolved ultracode workers or emit a typed direct-decline receipt")
	selfcheck := fs.Bool("selfcheck", false, "verify stable JSON round-trip without launching work")
	codexHome := fs.String("codex-home", "", "Codex home used for a session-linked invocation receipt")
	capset := fs.String("capabilities", "native", "harness fixture: native or unsupported")
	maxWorkers := orchestrationOptionalInt{}
	exactWorkers := orchestrationOptionalInt{}
	maxTokens := orchestrationOptionalInt64{}
	maxWall := fs.Duration("max-wall", defaultUltracodeWallBudget, "one parent wall deadline shared by launch staggering and all workers")
	attended := orchestrationOptionalBool{}
	workerModel := fs.String("worker-model", "", "explicit child worker model override")
	workerEffort := fs.String("worker-effort", "", "explicit child worker reasoning effort override")
	fs.Var(&maxWorkers, "max-workers", "operator worker cap")
	fs.Var(&exactWorkers, "exact-workers", "operator exact-width pin (stronger than adaptive selection)")
	fs.Var(&maxTokens, "max-tokens", "operator token cap")
	fs.Var(&attended, "attended", "operator interaction policy (true or false)")
	if err := fs.Parse(args[1:]); err != nil {
		return 2
	}
	normalizedTaskText := strings.TrimSpace(*taskText)
	profilesExplicit := profilesWereExplicit(fs)
	output := syspromptmmu.DescribeStyle(*outputProfile)
	if !output.Known {
		fmt.Fprintf(stderr, "fak orchestration plan: invalid --output-profile %q\n", *outputProfile)
		return 2
	}
	work := syspromptmmu.DescribeWorkProfile(*workProfile)
	if !work.Known {
		fmt.Fprintf(stderr, "fak orchestration plan: invalid --work-profile %q\n", *workProfile)
		return 2
	}
	profileSource := "shipped-default"
	if profilesExplicit {
		profileSource = "cli"
	}
	if (*taskPath == "" && normalizedTaskText == "") || fs.NArg() != 0 || (*launch && *selfcheck) {
		fmt.Fprintln(stderr, "fak orchestration plan: at least one of --task or --task-text is required, positional arguments are not accepted, and --launch conflicts with --selfcheck")
		return 2
	}
	if *launch && *maxWall <= 0 {
		fmt.Fprintln(stderr, "fak orchestration plan: --launch requires a positive --max-wall parent envelope")
		return 2
	}
	var task orchestration.TaskSpec
	var err error
	if *taskPath != "" {
		var data []byte
		data, err = os.ReadFile(*taskPath)
		if err != nil {
			fmt.Fprintf(stderr, "fak orchestration plan: read task: %v\n", err)
			return 1
		}
		task, err = orchestration.ParseTask(data)
	} else {
		task, err = orchestration.TaskFromText(normalizedTaskText)
	}
	if err != nil {
		fmt.Fprintf(stderr, "fak orchestration plan: %v\n", err)
		return 2
	}
	caps, err := orchestrationCapabilities(*capset)
	if err != nil {
		fmt.Fprintf(stderr, "fak orchestration plan: %v\n", err)
		return 2
	}
	req := orchestration.OrchestrationProfile{Name: orchestration.Profile(*profile), Strict: *strict}
	if maxWorkers.set {
		req.MaxWorkers = &maxWorkers.value
	}
	if exactWorkers.set {
		req.ExactWorkers = &exactWorkers.value
	}
	if maxTokens.set {
		req.MaxTokens = &maxTokens.value
	}
	if attended.set {
		req.Attended = &attended.value
	}
	resolved, err := orchestration.Resolve(req, task, caps)
	if err == nil {
		var code int
		code, err = applyOrchestrationWorkerOverrides(stderr, &resolved, task, normalizedTaskText, *workerModel, *workerEffort)
		if code != 0 {
			return code
		}
	}
	if err != nil {
		if errors.Is(err, orchestration.ErrStrictDegradation) {
			fmt.Fprintf(stderr, "fak orchestration plan: %v\n", err)
			return 3
		}
		fmt.Fprintf(stderr, "fak orchestration plan: %v\n", err)
		return 1
	}
	stable, err := orchestration.StableJSON(resolved)
	if err != nil {
		fmt.Fprintf(stderr, "fak orchestration plan: encode: %v\n", err)
		return 1
	}
	if *selfcheck {
		roundTrip, err := orchestration.ParseResolution(stable)
		if err != nil {
			fmt.Fprintf(stderr, "fak orchestration plan: selfcheck decode: %v\n", err)
			return 1
		}
		again, err := orchestration.StableJSON(roundTrip)
		if err != nil || string(stable) != string(again) {
			fmt.Fprintln(stderr, "fak orchestration plan: selfcheck unstable JSON")
			return 1
		}
		fmt.Fprintf(stderr, "SELFCHECK PASS schema=%s offline=true launched=0\n", resolved.Schema)
	}
	launchReceipt, code := persistAndLaunchOrchestration(stdout, stderr, &resolved, task, normalizedTaskText, *profile, output.Style, work.Profile, profileSource, *codexHome, *capset, *maxWall, *launch, *selfcheck, *jsonOut)
	if code != 0 {
		return code
	}
	if *jsonOut {
		if launchReceipt != nil {
			return encodeJSONOrFail(stdout, stderr, struct {
				Schema string                          `json:"schema"`
				Plan   orchestration.Resolution        `json:"plan"`
				Launch codexOrchestrationLaunchReceipt `json:"launch"`
			}{Schema: "fak.codex_orchestration_launch_result.v1", Plan: resolved, Launch: *launchReceipt}, "fak orchestration plan")
		}
		_, _ = stdout.Write(append(stable, '\n'))
		return 0
	}
	fmt.Fprintln(stdout, strings.Join(resolved.Resolved.Explanation, " "))
	for _, d := range resolved.Degradations {
		fmt.Fprintf(stdout, "DEGRADED %s: required=%s available=%s reason=%s\n", d.Capability, d.Required, d.Available, d.Reason)
	}
	return 0
}

func applyOrchestrationWorkerOverrides(stderr io.Writer, resolved *orchestration.Resolution, task orchestration.TaskSpec, normalizedTaskText, workerModel, workerEffort string) (int, error) {
	bindFastClaudeSpeed(resolved)
	if normalizedTaskText != "" {
		orchestration.RouteResolution(resolved, normalizedTaskText, guardCodexDefaultModelID)
	}
	envModel := strings.TrimSpace(os.Getenv("FAK_ORCHESTRATION_WORKER_MODEL"))
	envEffortRaw := strings.TrimSpace(os.Getenv("FAK_ORCHESTRATION_WORKER_EFFORT"))
	if envModel != "" && task.Pins.Model == "" && workerModel == "" {
		resolved.Resolved.SOLRoute.WorkerModel = envModel
		replaceOrchestrationOverride(resolved, "sol_route.worker_model", orchestrationRouteSourceEnvironment, envModel)
		if route := resolved.Resolved.AstraRoute; route != nil {
			route.Model = envModel
			route.Source = orchestrationRouteSourceEnvironment
		}
	}
	if envEffortRaw != "" && task.Pins.Effort == "" && workerEffort == "" {
		envEffort, valid := orchestrationWorkerEffort(envEffortRaw)
		if !valid {
			fmt.Fprintf(stderr, "fak orchestration plan: invalid FAK_ORCHESTRATION_WORKER_EFFORT %q\n", envEffortRaw)
			return 2, nil
		}
		if envEffort != "" {
			resolved.Resolved.SOLRoute.WorkerReasoningEffort = envEffort
			replaceOrchestrationOverride(resolved, "sol_route.worker_reasoning_effort", orchestrationRouteSourceEnvironment, envEffort)
			if route := resolved.Resolved.AstraRoute; route != nil {
				route.ReasoningEffort = envEffort
				route.ReasoningEffortSource = orchestrationRouteSourceEnvironment
			}
		}
	}
	if workerModel != "" {
		resolved.Resolved.SOLRoute.WorkerModel = workerModel
		replaceOrchestrationOverride(resolved, "sol_route.worker_model", orchestration.AstraRouteSourceOperatorPin, workerModel)
		if route := resolved.Resolved.AstraRoute; route != nil {
			route.Model = workerModel
			route.Source = orchestration.AstraRouteSourceOperatorPin
		}
	}
	if workerEffort != "" {
		effort, valid := orchestrationWorkerEffort(workerEffort)
		if !valid || effort == "" {
			fmt.Fprintf(stderr, "fak orchestration plan: invalid --worker-effort %q\n", workerEffort)
			return 2, nil
		}
		resolved.Resolved.SOLRoute.WorkerReasoningEffort = effort
		replaceOrchestrationOverride(resolved, "sol_route.worker_reasoning_effort", orchestration.AstraRouteSourceOperatorPin, effort)
		if route := resolved.Resolved.AstraRoute; route != nil {
			route.ReasoningEffort = effort
			route.ReasoningEffortSource = orchestration.AstraRouteSourceOperatorPin
		}
	}
	if route := resolved.Resolved.AstraRoute; route != nil {
		route.Selected = resolved.Resolved.Profile == orchestration.ProfileUltracode &&
			resolved.Resolved.Budget.MaxWorkers > 1 && orchestration.IsAstraModel(resolved.Resolved.SOLRoute.WorkerModel)
	}
	return 0, nil
}

func persistAndLaunchOrchestration(stdout, stderr io.Writer, resolved *orchestration.Resolution, task orchestration.TaskSpec, normalizedTaskText, profile, outputStyle, workProfile, profileSource, codexHome, capset string, maxWall time.Duration, launch, selfcheck, jsonOut bool) (*codexOrchestrationLaunchReceipt, int) {
	sessionID := strings.TrimSpace(os.Getenv("CODEX_THREAD_ID"))
	effectiveCodexHome := ""
	if sessionID != "" || launch {
		var err error
		effectiveCodexHome, err = resolvedCodexLoopHome(codexHome)
		if err != nil {
			fmt.Fprintf(stderr, "fak orchestration plan: resolve Codex artifact home: %v\n", err)
			return nil, 1
		}
		effectiveCodexHome, err = filepath.Abs(effectiveCodexHome)
		if err != nil {
			fmt.Fprintf(stderr, "fak orchestration plan: resolve Codex artifact home: %v\n", err)
			return nil, 1
		}
		effectiveCodexHome = filepath.Clean(effectiveCodexHome)
	}
	if launch {
		if orchestrationChildProcess() {
			fmt.Fprintln(stderr, "fak orchestration plan: nested --launch is refused; orchestration children must finish their assigned role within the parent wave budget")
			return nil, 2
		}
		if err := validateCodexOrchestrationArtifactHome(effectiveCodexHome); err != nil {
			fmt.Fprintf(stderr, "fak orchestration plan: %v\n", err)
			return nil, 1
		}
	}
	if sessionID != "" && !selfcheck {
		if err := writeCodexOrchestrationInvocationReceipt(effectiveCodexHome, codexOrchestrationInvocationReceipt{
			Schema: "fak.codex_orchestration_invocation.v1", SessionID: sessionID,
			InvokedAt: time.Now().UTC().Format(time.RFC3339Nano), TaskID: task.ID,
			Requested: resolved.Requested.Name, Resolved: resolved.Resolved.Profile,
			WorkClass: resolved.Resolved.WorkClass, MaxWorkers: resolved.Resolved.Budget.MaxWorkers,
		}); err != nil {
			fmt.Fprintf(stderr, "fak orchestration plan: persist Codex invocation receipt: %v\n", err)
			return nil, 1
		}
	}
	if !launch {
		return nil, 0
	}
	if sessionID == "" {
		fmt.Fprintln(stderr, "fak orchestration plan: --launch requires CODEX_THREAD_ID so the launch can join to the guarded first-turn witness")
		return nil, 2
	}
	capabilityProfile := "native"
	if capset == "unsupported" {
		capabilityProfile = "unsupported"
	}
	launchTaskText := orchestrationLaunchTaskText(task.FormalPacket, normalizedTaskText)
	launched, launchErr := launchCodexOrchestrationWorkersWithProfiles(effectiveCodexHome, sessionID, profile, capabilityProfile, launchTaskText, outputStyle, workProfile, profileSource, *resolved, maxWall)
	if launchErr != nil {
		fmt.Fprintf(stderr, "fak orchestration plan: %v\n", launchErr)
		return nil, 1
	}
	if resolved.Resolved.Width != nil {
		resolved.Resolved.Width.Realized = len(launched.Workers)
	}
	if !jsonOut {
		fmt.Fprintf(stdout, "launch=%s run_id=%s workers=%d decline=%s\n", launched.Status, launched.RunID, len(launched.Workers), launched.DeclineReason)
	}
	return &launched, 0
}

const orchestrationRouteSourceEnvironment = "environment"

func orchestrationWorkerEffort(raw string) (string, bool) {
	effort := strings.ToLower(strings.TrimSpace(raw))
	if effort == "" {
		return "", true
	}
	switch effort {
	case "low", "medium", "high", "xhigh":
		return effort, true
	default:
		return effort, false
	}
}

func replaceOrchestrationOverride(resolution *orchestration.Resolution, field, source string, value any) {
	overrides := resolution.Overrides[:0]
	for _, override := range resolution.Overrides {
		if override.Field != field {
			overrides = append(overrides, override)
		}
	}
	resolution.Overrides = append(overrides, orchestration.Provenance{Field: field, Source: source, Value: value})
}

func orchestrationFormalPacketTaskText(packet orchestration.FormalPacket) string {
	var text strings.Builder
	text.WriteString("Execute this typed formal packet exactly.\n")
	fmt.Fprintf(&text, "schema: %s\n", packet.Schema)
	text.WriteString("task_kinds:\n")
	for _, kind := range packet.TaskKinds {
		fmt.Fprintf(&text, "- %s\n", kind)
	}
	fmt.Fprintf(&text, "definitions_and_assumptions:\n%s\n", packet.DefinitionsAndAssumptions)
	fmt.Fprintf(&text, "exact_proposition:\n%s\n", packet.ExactProposition)
	fmt.Fprintf(&text, "required_output_form:\n%s\n", packet.RequiredOutputForm)
	fmt.Fprintf(&text, "deterministic_witness:\n%s\n", packet.DeterministicWitness)
	text.WriteString("surfaces:\n")
	for _, surface := range packet.Surfaces {
		fmt.Fprintf(&text, "- %s\n", surface)
	}
	return strings.TrimSpace(text.String())
}

func orchestrationLaunchTaskText(packet *orchestration.FormalPacket, assignment string) string {
	assignment = strings.TrimSpace(assignment)
	if packet == nil {
		return assignment
	}
	formal := orchestrationFormalPacketTaskText(*packet)
	if assignment == "" {
		return formal
	}
	return formal + "\n\nephemeral_assignment:\n" + assignment
}

type codexOrchestrationInvocationReceipt struct {
	Schema     string                  `json:"schema"`
	SessionID  string                  `json:"session_id"`
	InvokedAt  string                  `json:"invoked_at"`
	TaskID     string                  `json:"task_id"`
	Requested  orchestration.Profile   `json:"requested_profile"`
	Resolved   orchestration.Profile   `json:"resolved_profile"`
	WorkClass  orchestration.WorkClass `json:"work_class"`
	MaxWorkers int                     `json:"max_workers"`
}

func orchestrationChildProcess() bool {
	return strings.TrimSpace(os.Getenv(orchestrationChildEnv)) != ""
}

func codexOrchestrationInvocationReceiptPath(codexHome, sessionID string) (string, error) {
	return codexSessionArtifactPath(codexHome, sessionID, "fak-orchestration-invocations", "invalid Codex session id for orchestration receipt")
}

func writeCodexOrchestrationInvocationReceipt(codexHome string, receipt codexOrchestrationInvocationReceipt) error {
	path, err := codexOrchestrationInvocationReceiptPath(codexHome, receipt.SessionID)
	if err != nil {
		return err
	}
	if err := os.MkdirAll(filepath.Dir(path), 0o700); err != nil {
		return err
	}
	body, err := json.Marshal(receipt)
	if err != nil {
		return err
	}
	return os.WriteFile(path, append(body, '\n'), 0o600)
}

func readCodexOrchestrationInvocationReceipt(codexHome, sessionID string) (codexOrchestrationInvocationReceipt, bool) {
	path, err := codexOrchestrationInvocationReceiptPath(codexHome, sessionID)
	if err != nil {
		return codexOrchestrationInvocationReceipt{}, false
	}
	raw, err := os.ReadFile(path)
	if err != nil {
		return codexOrchestrationInvocationReceipt{}, false
	}
	var receipt codexOrchestrationInvocationReceipt
	ok := json.Unmarshal(raw, &receipt) == nil && receipt.Schema == "fak.codex_orchestration_invocation.v1" && receipt.SessionID == sessionID
	return receipt, ok
}

// bindFastClaudeSpeed compiles the portable fast control through the shipped
// Claude auto|fast|standard resolver rather than maintaining a second router.
// Realized remains unknown until the launch sidecar is read back.
func bindFastClaudeSpeed(resolution *orchestration.Resolution) {
	if resolution == nil || resolution.Resolved.Fast == nil {
		return
	}
	fast := resolution.Resolved.Fast
	for _, outcome := range fast.Outcomes {
		if outcome.Mechanism == "claude_speed" && outcome.Outcome == orchestration.SupportNative {
			if speed := resolveClaudeSpeed("claude", "latency", fast.Resolved.Speed, false); speed != "" {
				fast.Launched.Speed = speed
			}
			return
		}
	}
}

func orchestrationCapabilities(name string) (orchestration.HarnessCapabilities, error) {
	switch strings.ToLower(name) {
	case "native":
		return orchestration.HarnessCapabilities{
			Concurrency:        orchestration.SupportNative,
			TaskMessaging:      orchestration.SupportNative,
			Cancellation:       orchestration.SupportNative,
			Leases:             orchestration.SupportNative,
			IndependentWitness: orchestration.SupportNative,
			ClaudeSpeed:        orchestration.SupportNative,
		}, nil
	case "unsupported":
		return orchestration.HarnessCapabilities{}, nil
	default:
		return orchestration.HarnessCapabilities{}, fmt.Errorf("unknown capabilities fixture %q", name)
	}
}

type orchestrationOptionalInt struct {
	value int
	set   bool
}

func (v *orchestrationOptionalInt) String() string { return strconv.Itoa(v.value) }
func (v *orchestrationOptionalInt) Set(s string) error {
	n, err := strconv.Atoi(s)
	if err != nil {
		return err
	}
	v.value, v.set = n, true
	return nil
}

type orchestrationOptionalInt64 struct {
	value int64
	set   bool
}

func (v *orchestrationOptionalInt64) String() string { return strconv.FormatInt(v.value, 10) }
func (v *orchestrationOptionalInt64) Set(s string) error {
	n, err := strconv.ParseInt(s, 10, 64)
	if err != nil {
		return err
	}
	v.value, v.set = n, true
	return nil
}

type orchestrationOptionalBool struct {
	value bool
	set   bool
}

func (v *orchestrationOptionalBool) String() string   { return strconv.FormatBool(v.value) }
func (v *orchestrationOptionalBool) IsBoolFlag() bool { return true }
func (v *orchestrationOptionalBool) Set(s string) error {
	n, err := strconv.ParseBool(s)
	if err != nil {
		return err
	}
	v.value, v.set = n, true
	return nil
}

var _ json.Marshaler
