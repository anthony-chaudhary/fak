package main

import (
	"bytes"
	"context"
	"crypto/rand"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"os"
	"os/exec"
	"os/signal"
	"path/filepath"
	"runtime"
	"strings"
	"sync"
	"time"

	"github.com/anthony-chaudhary/fak/internal/agent"
	"github.com/anthony-chaudhary/fak/internal/childprocess"
	"github.com/anthony-chaudhary/fak/internal/processalive"
	"github.com/anthony-chaudhary/fak/internal/procguard"
	"github.com/anthony-chaudhary/fak/internal/sessionjournal"
	"github.com/anthony-chaudhary/fak/internal/windowgate"
)

// Receipts deliberately omit prompts, provider responses and credentials.
type opsRunReceipt struct {
	Schema             string                           `json:"schema"`
	Harness            string                           `json:"harness"`
	Workspace          string                           `json:"workspace"`
	LaunchIdentity     *opsRunLaunchIdentityReceipt     `json:"launch_identity,omitempty"`
	Status             string                           `json:"status"`
	ExitCode           int                              `json:"exit_code"`
	Started            time.Time                        `json:"started_at"`
	Finished           time.Time                        `json:"finished_at"`
	Lifecycle          []opsRunLifecycleRecord          `json:"lifecycle,omitempty"`
	InferencePreflight *opsRunInferencePreflightReceipt `json:"inference_preflight,omitempty"`
	ConfigPolicy       *opsRunConfigPolicyReceipt       `json:"config_policy,omitempty"`
}

const opsRunLaunchIdentitySchema = "fak.ops-run.launch-identity.v1"

type opsRunLaunchIdentityReceipt struct {
	Schema                          string `json:"schema"`
	RunID                           string `json:"run_id"`
	Harness                         string `json:"harness"`
	BinaryVersion                   string `json:"binary_version"`
	BinaryDigest                    string `json:"binary_digest"`
	WorkspaceDigest                 string `json:"workspace_digest"`
	ModelDigest                     string `json:"model_digest"`
	RouteDigest                     string `json:"route_digest"`
	EffectiveConfigDigest           string `json:"effective_config_digest"`
	SessionJournalSource            string `json:"session_journal_source"`
	SessionJournalDestinationDigest string `json:"session_journal_destination_digest"`
	PolicySource                    string `json:"policy_source"`
	PolicyDigest                    string `json:"policy_digest"`
	GuardRequested                  string `json:"guard_requested"`
	GuardEffective                  string `json:"guard_effective"`
	GuardEvidenceRef                string `json:"guard_evidence_ref"`
	GuardModeRequested              string `json:"guard_mode_requested"`
	GuardModeEffective              string `json:"guard_mode_effective"`
	InferenceGuard                  string `json:"inference_guard"`
	RepositoryProofHooks            string `json:"repository_proof_hooks"`
	NativeToolMediation             string `json:"native_tool_mediation"`
	OSIsolation                     string `json:"os_isolation"`
	InferenceProbeRef               string `json:"inference_probe_ref"`
	CapabilityEvidenceRef           string `json:"capability_evidence_ref"`
	Auto                            bool   `json:"auto"`
	Pure                            bool   `json:"pure"`
}

func opsRunDigest(parts ...string) string {
	sum := sha256.Sum256([]byte(strings.Join(parts, "\x00")))
	return "sha256:" + hex.EncodeToString(sum[:])
}

func opsRunFileDigest(path string) string {
	path = strings.TrimSpace(path)
	if path == "" {
		return "unknown"
	}
	resolved := path
	if candidate, err := exec.LookPath(path); err == nil {
		resolved = candidate
	}
	f, err := os.Open(resolved)
	if err != nil {
		return "unknown"
	}
	defer f.Close()
	h := sha256.New()
	if _, err := io.Copy(h, f); err != nil {
		return "unknown"
	}
	return "sha256:" + hex.EncodeToString(h.Sum(nil))
}

func newOpsRunLaunchIdentity(runID, harness, workspace, provider, baseURL, model, opencodeBin, encodedConfig, policy, guardMode string, auto, pure bool) opsRunLaunchIdentityReceipt {
	policySource, policyDigest := "builtin", "unknown"
	if strings.TrimSpace(policy) != "" {
		policySource, policyDigest = "flag", opsRunFileDigest(policy)
	}
	configDigest := "unknown"
	if encodedConfig != "" {
		configDigest = opsRunDigest(encodedConfig)
	}
	return opsRunLaunchIdentityReceipt{
		Schema:                          opsRunLaunchIdentitySchema,
		RunID:                           runID,
		Harness:                         harness,
		BinaryVersion:                   "unknown",
		BinaryDigest:                    opsRunFileDigest(opencodeBin),
		WorkspaceDigest:                 opsRunDigest(workspace),
		ModelDigest:                     opsRunDigest(model),
		RouteDigest:                     opsRunDigest(provider, baseURL, model),
		EffectiveConfigDigest:           configDigest,
		SessionJournalSource:            "platform_default",
		SessionJournalDestinationDigest: "unknown",
		PolicySource:                    policySource,
		PolicyDigest:                    policyDigest,
		GuardRequested:                  "fail_closed",
		GuardEffective:                  "unknown",
		GuardEvidenceRef:                "unknown",
		GuardModeRequested:              guardMode,
		GuardModeEffective:              "unknown",
		InferenceGuard:                  "unknown",
		RepositoryProofHooks:            "unknown",
		NativeToolMediation:             "unknown",
		OSIsolation:                     "unknown",
		InferenceProbeRef:               "unknown",
		CapabilityEvidenceRef:           "unknown",
		Auto:                            auto,
		Pure:                            pure,
	}
}

func opsRunBindSessionJournal(identity *opsRunLaunchIdentityReceipt, env []string, workspace string) {
	for _, item := range env {
		name, value, ok := strings.Cut(item, "=")
		if !ok || !strings.EqualFold(name, sessionjournal.EnvPath) {
			continue
		}
		path := strings.TrimSpace(value)
		if path == "" {
			return
		}
		identity.SessionJournalSource = "environment_override"
		binding := opsRunDigest(path, workspace)
		ambiguousWindowsPath := runtime.GOOS == "windows" && !filepath.IsAbs(path) && (filepath.VolumeName(path) != "" || os.IsPathSeparator(path[0]))
		if !ambiguousWindowsPath {
			destination := path
			if !filepath.IsAbs(destination) {
				destination = filepath.Join(workspace, destination)
			}
			if filepath.IsAbs(destination) {
				identity.SessionJournalDestinationDigest = opsRunDigest(filepath.Clean(destination))
				binding = identity.SessionJournalDestinationDigest
			}
		}
		identity.EffectiveConfigDigest = opsRunDigest(identity.EffectiveConfigDigest, sessionjournal.EnvPath, binding)
		return
	}
}

const (
	opsRunGuardModeOff     = "off"
	opsRunGuardModeEnforce = "enforce"
)

// qualifyOpsRunGuardMode resolves the requested Guard posture for a third-party
// Ops harness. The mode table is deterministic: absent resolves to off (a bounded
// direct child, so a baseline arm exists), "enforce" reuses the guarded runner,
// and every other value (audit-only, disabled, unknown) refuses before spawn.
// There is no enforce-to-off fallback.
func qualifyOpsRunGuardMode(raw string) (string, opsRunConfigPolicyReceipt) {
	requested := strings.ToLower(strings.TrimSpace(raw))
	if requested == "" {
		requested = opsRunGuardModeOff
	}
	receipt := opsRunConfigPolicyReceipt{
		Source: "--guard-mode",
		Digest: opsRunDigest(requested),
		Status: "qualified",
	}
	switch requested {
	case opsRunGuardModeOff, opsRunGuardModeEnforce:
		return requested, receipt
	case "audit", "audit-only", "disabled":
		receipt.Status, receipt.Reason = "refused", "unsupported_guard_mode"
	default:
		receipt.Status, receipt.Reason = "refused", "unknown_guard_mode"
	}
	return requested, receipt
}

// opsRunRefuseGuardOptionConflict turns a qualified policy into a refusal when
// Guard-only inputs accompany a direct (off) run, so they are never silently
// dropped.
func opsRunRefuseGuardOptionConflict(mode string, policy opsRunConfigPolicyReceipt, guardOnly ...string) opsRunConfigPolicyReceipt {
	if policy.Status != "qualified" || mode != opsRunGuardModeOff {
		return policy
	}
	for _, v := range guardOnly {
		if strings.TrimSpace(v) != "" {
			policy.Status, policy.Reason = "refused", "guard_option_requires_enforce"
			break
		}
	}
	return policy
}

// opsRunBindGuardMode records the effective posture once the launch is
// qualified and about to start exactly one child.
func opsRunBindGuardMode(identity *opsRunLaunchIdentityReceipt, mode string) {
	if identity == nil {
		return
	}
	identity.GuardModeEffective = mode
	if mode == opsRunGuardModeOff {
		identity.GuardRequested, identity.GuardEffective, identity.InferenceGuard = "off", "off", "off"
	}
}

func opsRunAddCapabilityEvidence(identity *opsRunLaunchIdentityReceipt, refs ...string) {
	if identity == nil {
		return
	}
	for _, ref := range refs {
		if strings.HasPrefix(ref, "sha256:") {
			identity.InferenceProbeRef = ref
		}
	}
}

type opsRunConfigPolicyReceipt struct {
	Source string `json:"source"`
	Digest string `json:"digest"`
	Status string `json:"status"`
	Reason string `json:"reason,omitempty"`
}

func qualifyOpsRunConfig(raw string, auto, pure bool) (map[string]any, opsRunConfigPolicyReceipt) {
	raw = strings.TrimSpace(raw)
	sum := sha256.Sum256([]byte(raw))
	receipt := opsRunConfigPolicyReceipt{
		Source: "OPENCODE_CONFIG_CONTENT",
		Digest: "sha256:" + hex.EncodeToString(sum[:]),
		Status: "qualified",
	}
	config := map[string]any{}
	if raw == "" {
		return config, receipt
	}
	var inherited map[string]any
	if err := json.Unmarshal([]byte(raw), &inherited); err != nil || inherited == nil {
		receipt.Status, receipt.Reason = "refused", "malformed_inherited_config"
		return nil, receipt
	}
	for key, value := range inherited {
		switch key {
		case "$schema", "theme", "keybinds":
			config[key] = value
		case "model", "small_model", "enabled_providers", "disabled_providers":
			// The explicit run route owns these values and replaces them below.
		case "permission":
			if auto || !opsRunApprovedPermission(value) {
				receipt.Status, receipt.Reason = "refused", "unapproved_permission"
				return nil, receipt
			}
		case "plugin":
			if pure {
				continue
			}
			if !opsRunApprovedPlugin(value) {
				receipt.Status, receipt.Reason = "refused", "unapproved_plugin"
				return nil, receipt
			}
		case "provider", "mcp", "tools", "command", "agent":
			receipt.Status, receipt.Reason = "refused", "unapproved_"+key
			return nil, receipt
		default:
			receipt.Status, receipt.Reason = "refused", "unknown_config_field"
			return nil, receipt
		}
	}
	return config, receipt
}

func opsRunApprovedPermission(value any) bool {
	permission, ok := value.(map[string]any)
	if !ok || permission["*"] != "deny" {
		return false
	}
	for key, verdict := range permission {
		if key == "*" {
			continue
		}
		if key != "read" || (verdict != "allow" && verdict != "deny") {
			return false
		}
	}
	return true
}

func opsRunApprovedPlugin(value any) bool {
	plugins, ok := value.([]any)
	return ok && len(plugins) == 1 && plugins[0] == "protection"
}

const (
	opsRunInferencePreflightSchema = "fak.ops-run.inference-preflight.v1"
	opsRunInferenceProbeTool       = "fak_inference_preflight"
	opsRunInferenceProbeTTL        = time.Minute
	opsRunInferenceProbeTimeout    = 5 * time.Second
	opsRunInferenceProbeMaxBytes   = 256 * 1024
)

type opsRunInferencePreflightReceipt struct {
	Schema               string `json:"schema"`
	ReceiptRef           string `json:"receipt_ref"`
	Status               string `json:"status"`
	Reason               string `json:"reason,omitempty"`
	RequestRef           string `json:"request_ref,omitempty"`
	ExpectedModel        string `json:"expected_model,omitempty"`
	ObservedModel        string `json:"observed_model,omitempty"`
	FinishReason         string `json:"finish_reason,omitempty"`
	ResponseDigest       string `json:"response_digest,omitempty"`
	CompletionTokenField string `json:"completion_token_field,omitempty"`
}

type opsRunInferenceProbeCacheEntry struct {
	RecordedAt time.Time
	Receipt    opsRunInferencePreflightReceipt
	Failure    string
}

var opsRunInferenceProbeCache = struct {
	sync.Mutex
	entries map[string]opsRunInferenceProbeCacheEntry
}{entries: make(map[string]opsRunInferenceProbeCacheEntry)}

func opsRunInferencePreflight(ctx context.Context, baseURL, model string, apiKeyEnv ...string) (opsRunInferencePreflightReceipt, error) {
	keyEnv := ""
	if len(apiKeyEnv) > 0 {
		keyEnv = apiKeyEnv[0]
	}
	return opsRunConfiguredInferencePreflight(ctx, baseURL, model, keyEnv, "", "", 1024)
}

func opsRunConfiguredInferencePreflight(ctx context.Context, baseURL, model, keyEnv, effort, tokenField string, maxTokens int) (opsRunInferencePreflightReceipt, error) {
	apiKey := ""
	if strings.TrimSpace(keyEnv) != "" {
		apiKey = os.Getenv(strings.TrimSpace(keyEnv))
		if strings.TrimSpace(apiKey) == "" {
			receipt := opsRunInferenceRefusal("openai", baseURL, model, "missing_explicit_api_key")
			return receipt, errors.New(receipt.Reason)
		}
	}
	return opsRunConfiguredInferencePreflightValue(ctx, baseURL, model, apiKey, effort, tokenField, maxTokens)
}

func opsRunInferencePreflightBearer(ctx context.Context, baseURL, model, bearer string) (opsRunInferencePreflightReceipt, error) {
	return opsRunConfiguredInferencePreflightValue(ctx, baseURL, model, bearer, "", "", 1024)
}

func opsRunConfiguredInferencePreflightValue(ctx context.Context, baseURL, model, apiKey, effort, tokenField string, maxTokens int) (opsRunInferencePreflightReceipt, error) {
	p := agent.NewHTTPPlanner(strings.TrimRight(strings.TrimSpace(baseURL), "/"), model, apiKey)
	p.MaxTokens = maxTokens
	p.CompletionTokenField = tokenField
	return opsRunPlannerInferencePreflight(ctx, p, effort)
}

func opsRunPlannerInferencePreflight(ctx context.Context, p *agent.HTTPPlanner, effort string) (opsRunInferencePreflightReceipt, error) {
	endpoint, err := url.Parse(p.BaseURL)
	if err != nil || (endpoint.Scheme != "http" && endpoint.Scheme != "https") || endpoint.Host == "" || endpoint.RawQuery != "" || endpoint.Fragment != "" {
		receipt := opsRunInferenceRefusal(string(p.Provider), p.BaseURL, p.ModelID, "invalid_endpoint")
		return receipt, errors.New(receipt.Reason)
	}
	requestCtx, cancel := context.WithTimeout(ctx, opsRunInferenceProbeTimeout)
	defer cancel()
	messages, tools, choice := opsRunInferenceProbeInput()
	req, release, err := p.PrepareRequest(requestCtx, messages, tools, true, agent.WithReasoningEffort(effort), agent.WithToolChoice(choice))
	if err != nil {
		receipt := opsRunInferenceRefusal(string(p.Provider), p.BaseURL, p.ModelID, "request_encoding")
		return receipt, errors.New(receipt.Reason)
	}
	defer release()
	defer req.Body.Close()
	replay, err := req.GetBody()
	if err != nil {
		receipt := opsRunInferenceRefusal(string(p.Provider), p.BaseURL, p.ModelID, "request_encoding")
		return receipt, errors.New(receipt.Reason)
	}
	var body any
	decoder := json.NewDecoder(replay)
	decoder.UseNumber()
	err = decoder.Decode(&body)
	_ = replay.Close()
	if err != nil {
		receipt := opsRunInferenceRefusal(string(p.Provider), p.BaseURL, p.ModelID, "request_encoding")
		return receipt, errors.New(receipt.Reason)
	}
	config, err := json.Marshal(struct {
		Provider agent.Provider
		Endpoint string
		Body     any
	}{p.Provider, req.URL.String(), body})
	if err != nil {
		receipt := opsRunInferenceRefusal(string(p.Provider), p.BaseURL, p.ModelID, "request_encoding")
		return receipt, errors.New(receipt.Reason)
	}
	configSum := sha256.Sum256(config)
	configKey := hex.EncodeToString(configSum[:])
	// Headers, including credentials, bind memory-only cache reuse and never receipts.
	headers, _ := json.Marshal(req.Header)
	authSum := sha256.Sum256(headers)
	cacheKey := configKey + "\x00" + hex.EncodeToString(authSum[:])
	opsRunInferenceProbeCache.Lock()
	defer opsRunInferenceProbeCache.Unlock()
	if cached, ok := opsRunInferenceProbeCache.entries[cacheKey]; ok && time.Since(cached.RecordedAt) < opsRunInferenceProbeTTL {
		if cached.Failure != "" {
			return cached.Receipt, errors.New(cached.Failure)
		}
		return cached.Receipt, nil
	}
	evidence := opsRunProbeInferenceRequest(req, p.ModelID)
	status := "qualified"
	if evidence.Reason != "" {
		status = "failed"
	}
	refSum := sha256.Sum256([]byte(opsRunInferencePreflightSchema + "\x00" + configKey + "\x00" + status + "\x00" + evidence.Reason + "\x00" + evidence.ResponseDigest))
	tokenField := p.CompletionTokenField
	if tokenField == "" {
		tokenField = "max_tokens"
	}
	receipt := opsRunInferencePreflightReceipt{
		Schema:     opsRunInferencePreflightSchema,
		ReceiptRef: "sha256:" + hex.EncodeToString(refSum[:]),
		Status:     status, Reason: evidence.Reason,
		RequestRef: "sha256:" + configKey, ExpectedModel: p.ModelID,
		ObservedModel: evidence.ObservedModel, FinishReason: evidence.FinishReason,
		ResponseDigest: evidence.ResponseDigest, CompletionTokenField: tokenField,
	}
	opsRunInferenceProbeCache.entries[cacheKey] = opsRunInferenceProbeCacheEntry{RecordedAt: time.Now().UTC(), Receipt: receipt, Failure: evidence.Reason}
	if evidence.Reason != "" {
		return receipt, errors.New(evidence.Reason)
	}
	return receipt, nil
}

func opsRunInferenceRefusal(provider, baseURL, model, reason string) opsRunInferencePreflightReceipt {
	return opsRunInferenceRefusalWithStatus(provider, baseURL, model, reason, "failed")
}

func opsRunInferenceRefusalWithStatus(provider, baseURL, model, reason, status string) opsRunInferencePreflightReceipt {
	configSum := sha256.Sum256([]byte(strings.TrimSpace(provider) + "\x00" + strings.TrimSpace(baseURL) + "\x00" + strings.TrimSpace(model)))
	refSum := sha256.Sum256([]byte(opsRunInferencePreflightSchema + "\x00" + hex.EncodeToString(configSum[:]) + "\x00" + status + "\x00" + reason))
	return opsRunInferencePreflightReceipt{
		Schema:     opsRunInferencePreflightSchema,
		ReceiptRef: "sha256:" + hex.EncodeToString(refSum[:]),
		Status:     status,
		Reason:     reason,
	}
}

func failOpsRunInferencePreflight(stderr io.Writer, receiptPath string, receipt opsRunReceipt, preflight opsRunInferencePreflightReceipt) int {
	receipt.InferencePreflight = &preflight
	receipt.Status = "failed"
	receipt.ExitCode = 1
	receipt.Finished = time.Now().UTC()
	if err := writeOpsRunReceipt(receiptPath, receipt); err != nil {
		fmt.Fprintf(stderr, "ops run: write receipt: %v\n", err)
		return 1
	}
	fmt.Fprintf(stderr, "ops run: inference preflight: %s\n", preflight.Reason)
	return 1
}

func opsRunInferenceProbeInput() ([]agent.Message, []agent.ToolDef, json.RawMessage) {
	return []agent.Message{{Role: agent.RoleUser, Content: "Return exactly one fak_inference_preflight tool call with {\"ok\":true}; do not execute any tool."}},
		[]agent.ToolDef{{Type: "function", Function: agent.ToolDefFunction{
			Name: opsRunInferenceProbeTool, Description: "Non-mutating inference route readiness witness.",
			Parameters: json.RawMessage(`{"type":"object","properties":{"ok":{"type":"boolean"}},"required":["ok"]}`),
		}}},
		json.RawMessage(`{"type":"function","function":{"name":"fak_inference_preflight"}}`)
}

func opsRunProbeInferenceRequest(req *http.Request, model string) opsRunProbeEvidence {
	client := &http.Client{Timeout: opsRunInferenceProbeTimeout}
	client.CheckRedirect = func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse }
	resp, err := client.Do(req)
	if err != nil {
		reason := "transport"
		if req.Context().Err() != nil {
			reason = "timeout"
		}
		return opsRunProbeEvidence{Reason: reason}
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return opsRunProbeEvidence{Reason: fmt.Sprintf("http_status_%d", resp.StatusCode)}
	}
	if !strings.Contains(strings.ToLower(resp.Header.Get("Content-Type")), "text/event-stream") {
		return opsRunProbeEvidence{Reason: "malformed_sse"}
	}
	return opsRunReadInferenceProbe(req.Context(), resp.Body, model)
}

const maxOpsRunLifecycleRecords = 16

func validChatCompletionTokenField(field string) bool {
	return field == "" || field == "max_tokens" || field == "max_completion_tokens"
}

type opsRunLifecycleRecord struct {
	Reason            string `json:"reason"`
	TerminationReason string `json:"termination_reason,omitempty"`
	ChildState        string `json:"child_state"`
	State             string `json:"state,omitempty"`
	Error             string `json:"error,omitempty"`
	OSError           string `json:"os_error,omitempty"`
	Signal            string `json:"signal,omitempty"`
	ExitCode          *int   `json:"exit_code,omitempty"`
	ElapsedMS         int64  `json:"elapsed_ms"`
	DurationMS        int64  `json:"duration_ms,omitempty"`
	Duration          string `json:"duration,omitempty"`
}

type opsRunReasonKey struct{}
type opsRunSignalCheckerKey struct{}

func withOpsRunTerminationReason(ctx context.Context, reason string) context.Context {
	return context.WithValue(ctx, opsRunReasonKey{}, reason)
}

func withSignalChecker(ctx context.Context, isSignal func() bool) context.Context {
	return context.WithValue(ctx, opsRunSignalCheckerKey{}, isSignal)
}

func opsRunDetermineTerminationReason(ctx context.Context) string {
	if checker, ok := ctx.Value(opsRunSignalCheckerKey{}).(func() bool); ok && checker() {
		return "shutdown"
	}
	if custom, ok := ctx.Value(opsRunReasonKey{}).(string); ok && custom != "" {
		return custom
	}
	if ctx.Err() == context.DeadlineExceeded {
		return "timeout"
	}
	if ctx.Err() == context.Canceled {
		return "cancelled"
	}
	return "cancelled"
}

func probeChildProcessState(cmd *exec.Cmd) string {
	if cmd == nil || cmd.Process == nil {
		return "unknown"
	}
	// Cancel can run concurrently with Wait, which owns ProcessState.
	// Probe the PID here; final exit information is collected after Run.
	pid := cmd.Process.Pid
	if pid <= 0 {
		return "unknown"
	}
	if processalive.Check(pid) {
		return "alive"
	}
	return "exited"
}

var (
	opsRunProbeChildState = probeChildProcessState
	opsRunCancelProcess   = func(cmd *exec.Cmd, origCancel func() error) error {
		if origCancel != nil {
			return origCancel()
		}
		if cmd == nil || cmd.Process == nil {
			return nil
		}
		if ok, detail := procguard.KillPID(cmd.Process.Pid); !ok {
			if err := cmd.Process.Kill(); err != nil {
				return err
			}
			if detail != "" {
				return errors.New(detail)
			}
		}
		return nil
	}
)

var opsRunExecute = executeOpsRun

type opsRunWorkspaceKey struct{}

func resolveOpsRunWorkspace(raw string) (string, error) {
	raw = strings.TrimSpace(raw)
	if raw == "" {
		return "", errors.New("workspace is required")
	}
	abs, err := filepath.Abs(raw)
	if err != nil {
		return "", fmt.Errorf("resolve workspace: %w", err)
	}
	resolved, err := filepath.EvalSymlinks(abs)
	if err != nil {
		return "", fmt.Errorf("resolve workspace: %w", err)
	}
	info, err := os.Stat(resolved)
	if err != nil {
		return "", fmt.Errorf("stat workspace: %w", err)
	}
	if !info.IsDir() {
		return "", errors.New("workspace must be a directory")
	}
	return filepath.Clean(resolved), nil
}

func withOpsRunWorkspace(ctx context.Context, workspace string) context.Context {
	return context.WithValue(ctx, opsRunWorkspaceKey{}, workspace)
}

func opsRunWorkspace(ctx context.Context) string {
	workspace, _ := ctx.Value(opsRunWorkspaceKey{}).(string)
	return workspace
}

func runOpsRun(stdout, stderr io.Writer, args []string) int {
	for i, arg := range args {
		if arg == "--harness=native" || arg == "-harness=native" || ((arg == "--harness" || arg == "-harness") && i+1 < len(args) && args[i+1] == "native") {
			return runOpsNative(stdout, stderr, args)
		}
		if arg == "--harness=pi" || arg == "-harness=pi" || ((arg == "--harness" || arg == "-harness") && i+1 < len(args) && args[i+1] == "pi") {
			return runOpsPi(stdout, stderr, args)
		}
	}
	fs := flag.NewFlagSet("ops run", flag.ContinueOnError)
	fs.SetOutput(stderr)
	harness := fs.String("harness", "opencode", "headless harness: opencode, native, or pi (use --harness native --help / --harness pi --help for their options)")
	provider := fs.String("provider", "openai", "upstream wire: openai or gemini (native Google adapter)")
	promptFile := fs.String("prompt-file", "", "UTF-8 prompt file, delivered over stdin")
	workspace := fs.String("workspace", "", "existing workspace directory for the child process (required except dry-run)")
	timeout := fs.Duration("timeout", 5*time.Minute, "positive wall-clock deadline")
	receiptPath := fs.String("receipt", "", "execution metadata JSON file (required except dry-run)")
	model := fs.String("model", "", "upstream model identifier without an OpenCode provider prefix (required)")
	baseURL := fs.String("base-url", "", "upstream endpoint for guard (Gemini native uses /v1beta)")
	apiKeyEnv := fs.String("api-key-env", "", "environment variable holding the upstream key")
	policy := fs.String("policy", "", "guard capability-floor policy file")
	audit := fs.String("audit", "", "guard audit journal file")
	guardModeFlag := fs.String("guard-mode", "", "guard posture: off (default, bounded direct child) or enforce (guarded child); other values refuse")
	opencodeBin := fs.String("opencode-bin", "opencode", "OpenCode executable; use the native .exe on Windows")
	auto := fs.Bool("auto", false, "ask OpenCode to approve permissions not explicitly denied")
	pure := fs.Bool("pure", false, "disable OpenCode external plugins")
	dryRun := fs.Bool("dry-run", false, "validate and print metadata without launching")
	if err := fs.Parse(args); err != nil {
		if err == flag.ErrHelp {
			return 0
		}
		return 2
	}
	if fs.NArg() != 0 || *harness != "opencode" || (*provider != "openai" && *provider != "gemini") || *timeout <= 0 || strings.TrimSpace(*model) == "" || *promptFile == "" || (!*dryRun && (*receiptPath == "" || strings.TrimSpace(*workspace) == "")) {
		fmt.Fprintln(stderr, "ops run: require --harness opencode, --provider openai|gemini, --model, --prompt-file, --workspace, --receipt and a positive --timeout; no positional arguments (--workspace and --receipt may be omitted only for --dry-run)")
		return 2
	}
	resolvedWorkspace := ""
	if strings.TrimSpace(*workspace) != "" {
		var err error
		resolvedWorkspace, err = resolveOpsRunWorkspace(*workspace)
		if err != nil {
			fmt.Fprintf(stderr, "ops run: invalid workspace: %v\n", err)
			return 2
		}
	}
	if *provider == "gemini" && (*apiKeyEnv == "" || strings.TrimSpace(os.Getenv(*apiKeyEnv)) == "") {
		fmt.Fprintln(stderr, "ops run: --provider gemini requires --api-key-env naming a nonempty upstream key")
		return 2
	}
	prompt, err := os.ReadFile(*promptFile)
	if err != nil || len(bytes.TrimSpace(prompt)) == 0 {
		fmt.Fprintln(stderr, "ops run: prompt file must be readable and nonempty")
		return 2
	}
	if !*dryRun {
		for _, input := range []string{*promptFile, *policy, *audit} {
			if input != "" && opsRunSamePath(*receiptPath, input) {
				fmt.Fprintln(stderr, "ops run: receipt must be distinct from prompt, policy and audit files")
				return 2
			}
		}
	}
	if runtime.GOOS == "windows" && *opencodeBin == "opencode" {
		// npm exposes a shell shim on PATH; choose its installed native binary.
		if native := filepath.Join(os.Getenv("APPDATA"), "npm", "node_modules", "opencode-ai", "bin", "opencode.exe"); os.Getenv("APPDATA") != "" {
			if info, err := os.Stat(native); err == nil && !info.IsDir() {
				*opencodeBin = native
			}
		}
	}
	if runtime.GOOS != "windows" && *opencodeBin == "opencode" {
		// Cron/launchd children inherit a minimal PATH that misses user-local
		// install dirs. Resolve the well-known binary locations when the bare
		// name is not on PATH so the guarded launch does not fail spuriously;
		// guard leaves explicit paths (containing a separator) to exec.
		if _, lookErr := exec.LookPath(*opencodeBin); lookErr != nil {
			if native := resolvePOSIXOpenCodeBinary(""); native != "" {
				*opencodeBin = native
			}
		}
	}
	argv := []string{tuiExecutable(), "guard", "--provider", *provider, "--split", "off", "--model", *model}
	for _, pair := range [][2]string{{"--base-url", *baseURL}, {"--api-key-env", *apiKeyEnv}, {"--policy", *policy}, {"--audit", *audit}} {
		if pair[1] != "" {
			argv = append(argv, pair[0], pair[1])
		}
	}
	var nonce [12]byte
	if _, err := rand.Read(nonce[:]); err != nil {
		fmt.Fprintln(stderr, "ops run: create run identity failed")
		return 1
	}
	runID := "ops-" + hex.EncodeToString(nonce[:])
	guardMode, guardPolicy := qualifyOpsRunGuardMode(*guardModeFlag)
	guardPolicy = opsRunRefuseGuardOptionConflict(guardMode, guardPolicy, *policy, *audit)
	if guardPolicy.Status != "qualified" {
		fmt.Fprintf(stderr, "ops run: guard mode refused: %s\n", guardPolicy.Reason)
		if *dryRun {
			return 2
		}
		now := time.Now().UTC()
		identity := newOpsRunLaunchIdentity(runID, *harness, resolvedWorkspace, *provider, *baseURL, *model, *opencodeBin, "", *policy, guardMode, *auto, *pure)
		receipt := opsRunReceipt{Schema: "fak-ops-run/1", Harness: *harness, Workspace: resolvedWorkspace, LaunchIdentity: &identity, Status: "refused", ExitCode: 1, Started: now, Finished: now, ConfigPolicy: &guardPolicy}
		if err := writeOpsRunReceipt(*receiptPath, receipt); err != nil {
			fmt.Fprintf(stderr, "ops run: write receipt: %v\n", err)
		}
		return 1
	}
	config, configPolicy := qualifyOpsRunConfig(os.Getenv("OPENCODE_CONFIG_CONTENT"), *auto, *pure)
	if configPolicy.Status != "qualified" {
		fmt.Fprintf(stderr, "ops run: inherited OpenCode config refused: %s\n", configPolicy.Reason)
		if *dryRun {
			return 2
		}
		now := time.Now().UTC()
		identity := newOpsRunLaunchIdentity(runID, *harness, resolvedWorkspace, *provider, *baseURL, *model, *opencodeBin, "", *policy, guardMode, *auto, *pure)
		receipt := opsRunReceipt{Schema: "fak-ops-run/1", Harness: *harness, Workspace: resolvedWorkspace, LaunchIdentity: &identity, Status: "refused", ExitCode: 1, Started: now, Finished: now, ConfigPolicy: &configPolicy}
		if err := writeOpsRunReceipt(*receiptPath, receipt); err != nil {
			fmt.Fprintf(stderr, "ops run: write receipt: %v\n", err)
		}
		return 1
	}
	// A fresh provider name prevents deep-merging model/provider overrides from
	// global or project config into the route owned by this invocation.
	providerID := "fak_ops_" + hex.EncodeToString(nonce[:])
	modelID := providerID + "/" + *model
	if guardMode == opsRunGuardModeEnforce {
		argv = append(argv, "--", *opencodeBin, "run", "--format", "json", "--model", modelID)
	} else {
		// Off: one bounded direct child; no Guard wrapper and no retry through it.
		argv = []string{*opencodeBin, "run", "--format", "json", "--model", modelID}
	}
	if *auto {
		argv = append(argv, "--auto")
	}
	// OpenCode v2 `run` rejects --pure; pure mode is enforced by stripping
	// plugins from the child config in qualifyOpsRunConfig instead.
	// Interpolation happens in the child after guard injects its local endpoint.
	// Start from a fresh config: ambient OpenCode configuration belongs to a
	// different trust boundary and must not alter this run's provider route.
	providers, _ := config["provider"].(map[string]any)
	if providers == nil {
		providers = map[string]any{}
	}
	npm, childBase, childKey := "@ai-sdk/openai-compatible", "{env:OPENAI_BASE_URL}", "{env:OPENAI_API_KEY}"
	if *provider == "gemini" {
		// Native Google carries thoughtSignature across tool turns. The compatible
		// adapter used above lost that metadata in the witnessed Gemini tool loop.
		npm, childBase, childKey = "@ai-sdk/google", "{env:GOOGLE_GEMINI_BASE_URL}/v1beta", "fak-ops-guard"
	}
	if guardMode == opsRunGuardModeOff {
		// Direct child: the route is the explicit upstream, and the credential is
		// resolved from the session-only child environment, never written inline.
		childBase = strings.TrimRight(strings.TrimSpace(*baseURL), "/")
		childKey = ""
		if name := strings.TrimSpace(*apiKeyEnv); name != "" {
			childKey = "{env:" + name + "}"
		}
		if *provider == "gemini" {
			childBase += "/v1beta"
		}
	}
	options := map[string]string{"baseURL": childBase}
	if childKey != "" {
		options["apiKey"] = childKey
	}
	providers[providerID] = map[string]any{"npm": npm, "options": options, "models": map[string]any{*model: map[string]any{}}}
	config["provider"], config["model"] = providers, modelID
	config["small_model"] = modelID
	config["enabled_providers"] = []string{providerID}
	encoded, _ := json.Marshal(config)
	identity := newOpsRunLaunchIdentity(runID, *harness, resolvedWorkspace, *provider, *baseURL, *model, *opencodeBin, string(encoded), *policy, guardMode, *auto, *pure)
	if *dryRun {
		_ = json.NewEncoder(stdout).Encode(map[string]any{"schema": "fak-ops-run-plan/1", "harness": *harness, "provider": *provider, "workspace": resolvedWorkspace, "guarded": false, "guard_requested": "fail_closed", "guard_effective": "unknown", "guard_mode_requested": guardMode, "guard_mode_effective": "unknown", "prompt_delivery": "stdin", "timeout": timeout.String(), "auto": *auto, "pure": *pure, "config_policy": configPolicy})
		return 0
	}
	env, cleanupEnv, err := opsRunChildEnvironment(string(encoded), *apiKeyEnv, true)
	if err != nil {
		fmt.Fprintf(stderr, "ops run: create isolated child environment: %v\n", err)
		return 1
	}
	defer cleanupEnv()
	opsRunBindSessionJournal(&identity, env, resolvedWorkspace)
	receipt := opsRunReceipt{Schema: "fak-ops-run/1", Harness: *harness, Workspace: resolvedWorkspace, LaunchIdentity: &identity, Status: "running", Started: time.Now().UTC(), ConfigPolicy: &configPolicy}
	if err := writeOpsRunReceipt(*receiptPath, receipt); err != nil {
		fmt.Fprintf(stderr, "ops run: write receipt: %v\n", err)
		return 1
	}
	sigCtx, stop := signal.NotifyContext(context.Background(), terminatingSignals()...)
	defer stop()
	ctx, cancel := context.WithTimeout(sigCtx, *timeout)
	defer cancel()
	ctx = withSignalChecker(ctx, func() bool {
		return sigCtx.Err() != nil
	})
	ctx = withOpsRunWorkspace(ctx, resolvedWorkspace)
	if *provider != "openai" {
		preflight := opsRunInferenceRefusal(*provider, *baseURL, *model, "unsupported_provider_protocol")
		return failOpsRunInferencePreflight(stderr, *receiptPath, receipt, preflight)
	}
	if strings.TrimSpace(*baseURL) == "" {
		preflight := opsRunInferenceRefusalWithStatus(*provider, *baseURL, *model, "missing_explicit_base_url", "refused")
		return failOpsRunInferencePreflight(stderr, *receiptPath, receipt, preflight)
	}
	preflight, err := opsRunInferencePreflight(ctx, *baseURL, *model, *apiKeyEnv)
	receipt.InferencePreflight = &preflight
	if err != nil {
		return failOpsRunInferencePreflight(stderr, *receiptPath, receipt, preflight)
	}
	opsRunAddCapabilityEvidence(receipt.LaunchIdentity, configPolicy.Digest, preflight.ReceiptRef)
	opsRunBindGuardMode(receipt.LaunchIdentity, guardMode)
	// Persist the qualifying reference before launch. A receipt write failure
	// cannot produce an unqualified child process.
	if err := writeOpsRunReceipt(*receiptPath, receipt); err != nil {
		fmt.Fprintf(stderr, "ops run: write receipt: %v\n", err)
		return 1
	}
	code, complete, eventError, lifecycle := opsRunExecute(ctx, stdout, stderr, argv, env, prompt)
	if len(lifecycle) > 0 {
		receipt.Lifecycle = append(receipt.Lifecycle, lifecycle...)
	}
	receipt.Status = "failed"
	if ctx.Err() != nil {
		if ctx.Err() == context.DeadlineExceeded {
			code = 124
			receipt.Status = "timed_out"
		} else {
			code = 130
			receipt.Status = "cancelled"
		}
		if len(receipt.Lifecycle) == 0 {
			reason := opsRunDetermineTerminationReason(ctx)
			receipt.Lifecycle = append(receipt.Lifecycle, opsRunLifecycleRecord{
				Reason:            reason,
				TerminationReason: reason,
				ChildState:        "unknown",
				State:             "unknown",
				Signal:            "SIGKILL",
				ElapsedMS:         0,
				DurationMS:        0,
				Duration:          "0s",
			})
		}
	} else if code == 0 {
		if eventError || !complete {
			code = 1
			fmt.Fprintln(stderr, "ops run: OpenCode did not report a successful completed turn")
		} else {
			receipt.Status = "succeeded"
		}
	}
	receipt.ExitCode, receipt.Finished = code, time.Now().UTC()
	if err := writeOpsRunReceipt(*receiptPath, receipt); err != nil {
		fmt.Fprintf(stderr, "ops run: write receipt: %v\n", err)
		return 1
	}
	return code
}

func opsRunChildEnvironment(configContent, apiKeyEnv string, forwardJournalOverride ...bool) ([]string, func(), error) {
	return opsRunChildEnvironmentValue(configContent, apiKeyEnv, os.Getenv(strings.TrimSpace(apiKeyEnv)), forwardJournalOverride...)
}

func opsRunChildEnvironmentValue(configContent, apiKeyEnv, apiKeyValue string, forwardJournalOverride ...bool) ([]string, func(), error) {
	runRoot, err := os.MkdirTemp("", "fak-ops-run-")
	if err != nil {
		return nil, func() {}, err
	}
	cleanup := func() { _ = os.RemoveAll(runRoot) }
	configHome := filepath.Join(runRoot, "config")
	dataHome := filepath.Join(runRoot, "data")
	home := filepath.Join(runRoot, "home")
	for _, dir := range []string{configHome, dataHome, home} {
		if err := os.Mkdir(dir, 0o700); err != nil {
			cleanup()
			return nil, func() {}, err
		}
	}

	out := make([]string, 0, 20)
	seen := make(map[string]bool)
	forwardJournal := len(forwardJournalOverride) > 0 && forwardJournalOverride[0]
	for _, item := range os.Environ() {
		name, _, ok := strings.Cut(item, "=")
		canonical := strings.ToUpper(name)
		if !ok || seen[canonical] || (!opsRunAllowedPlatformEnv(canonical) && !(forwardJournal && canonical == sessionjournal.EnvPath)) {
			continue
		}
		seen[canonical] = true
		out = append(out, item)
	}
	apiKeyEnv = strings.TrimSpace(apiKeyEnv)
	if apiKeyEnv != "" {
		canonical := strings.ToUpper(apiKeyEnv)
		if !opsRunValidEnvName(apiKeyEnv) || opsRunControlledEnv(canonical) || opsRunAllowedPlatformEnv(canonical) || (forwardJournal && canonical == sessionjournal.EnvPath) {
			cleanup()
			return nil, func() {}, fmt.Errorf("unsafe --api-key-env name %q", apiKeyEnv)
		}
		if apiKeyValue != "" {
			out = append(out, apiKeyEnv+"="+apiKeyValue)
		}
	}
	out = append(out,
		"OPENCODE_CONFIG_CONTENT="+configContent,
		"XDG_CONFIG_HOME="+configHome,
		"XDG_DATA_HOME="+dataHome,
		"HOME="+home,
		"USERPROFILE="+home,
	)
	return out, cleanup, nil
}

// opsRunSecretRedactor removes one exact selected credential from a stream,
// retaining only a bounded possible-prefix tail so split writes cannot evade it.
type opsRunSecretRedactor struct {
	dst      io.Writer
	patterns [][]byte
	pending  []byte
	err      error
}

func newOpsRunSecretRedactor(dst io.Writer, secret string) *opsRunSecretRedactor {
	w := &opsRunSecretRedactor{dst: dst}
	if secret == "" {
		return w
	}
	addPattern := func(pattern []byte) {
		for _, existing := range w.patterns {
			if bytes.Equal(existing, pattern) {
				return
			}
		}
		w.patterns = append(w.patterns, append([]byte(nil), pattern...))
	}
	addPattern([]byte(secret))
	if encoded, err := json.Marshal(secret); err == nil && len(encoded) >= 2 {
		addPattern(encoded[1 : len(encoded)-1])
	}
	var encoded bytes.Buffer
	encoder := json.NewEncoder(&encoded)
	encoder.SetEscapeHTML(false)
	if err := encoder.Encode(secret); err == nil {
		raw := bytes.TrimSpace(encoded.Bytes())
		if len(raw) >= 2 {
			addPattern(raw[1 : len(raw)-1])
		}
	}
	return w
}

func (w *opsRunSecretRedactor) Write(p []byte) (int, error) {
	if w.err != nil {
		return 0, w.err
	}
	if len(w.patterns) == 0 {
		_, w.err = w.dst.Write(p)
		if w.err != nil {
			return 0, w.err
		}
		return len(p), nil
	}
	for _, b := range p {
		w.pending = append(w.pending, b)
		if err := w.drain(false); err != nil {
			return 0, err
		}
	}
	return len(p), nil
}

func (w *opsRunSecretRedactor) Flush() error {
	if w.err == nil {
		w.err = w.drain(true)
	}
	return w.err
}

func (w *opsRunSecretRedactor) drain(flush bool) error {
	for len(w.pending) > 0 {
		canGrow := false
		var match []byte
		for _, pattern := range w.patterns {
			if len(pattern) > len(w.pending) && bytes.HasPrefix(pattern, w.pending) {
				canGrow = true
			}
			if len(pattern) <= len(w.pending) && bytes.HasPrefix(w.pending, pattern) && len(pattern) > len(match) {
				match = pattern
			}
		}
		if canGrow && !flush {
			return nil
		}
		if len(match) > 0 {
			if _, err := io.WriteString(w.dst, "[REDACTED]"); err != nil {
				return err
			}
			w.pending = w.pending[len(match):]
			continue
		}
		if _, err := w.dst.Write(w.pending[:1]); err != nil {
			return err
		}
		w.pending = w.pending[1:]
	}
	return nil
}

func opsRunAllowedPlatformEnv(name string) bool {
	switch name {
	case "PATH", "PATHEXT", "SYSTEMROOT", "WINDIR", "COMSPEC", "SYSTEMDRIVE",
		"OS", "PROCESSOR_ARCHITECTURE", "PROCESSOR_IDENTIFIER", "NUMBER_OF_PROCESSORS",
		"TEMP", "TMP", "TMPDIR", "LANG", "LANGUAGE", "LC_ALL", "TZ",
		"TERM", "COLORTERM", "NO_COLOR", "SSL_CERT_FILE", "SSL_CERT_DIR":
		return true
	default:
		return strings.HasPrefix(name, "LC_")
	}
}

func opsRunControlledEnv(name string) bool {
	switch name {
	case "NODE_OPTIONS", "OPENCODE_HOME", "OPENCODE_CONFIG", "OPENCODE_CONFIG_CONTENT",
		"XDG_CONFIG_HOME", "XDG_DATA_HOME", "HOME", "USERPROFILE", "HOMEDRIVE", "HOMEPATH":
		return true
	default:
		return false
	}
}

func opsRunValidEnvName(name string) bool {
	for i, r := range name {
		if (r >= 'a' && r <= 'z') || (r >= 'A' && r <= 'Z') || r == '_' || (i > 0 && r >= '0' && r <= '9') {
			continue
		}
		return false
	}
	return name != ""
}

func opsRunSamePath(a, b string) bool {
	left, le := filepath.Abs(a)
	right, re := filepath.Abs(b)
	if le == nil && re == nil && (left == right || (runtime.GOOS == "windows" && strings.EqualFold(left, right))) {
		return true
	}
	li, le := os.Stat(a)
	ri, re := os.Stat(b)
	return le == nil && re == nil && os.SameFile(li, ri)
}

// Forward output while retaining at most one bounded JSON event.
type opsRunEvents struct {
	output   io.Writer
	pending  []byte
	overflow bool
	complete bool
	failed   bool
}

func (w *opsRunEvents) Write(p []byte) (int, error) {
	n, err := w.output.Write(p)
	for _, b := range p[:n] {
		if b == '\n' {
			w.finishLine()
			continue
		}
		if len(w.pending) < 4*1024*1024 && !w.overflow {
			w.pending = append(w.pending, b)
		} else {
			w.overflow = true
			w.pending = nil
		}
	}
	return n, err
}
func (w *opsRunEvents) finishLine() {
	if w.overflow {
		w.failed = true
	}
	if !w.overflow {
		var ev struct {
			Type string `json:"type"`
			Part struct {
				Reason string `json:"reason"`
				State  struct {
					Status string `json:"status"`
				} `json:"state"`
			} `json:"part"`
		}
		if json.Unmarshal(w.pending, &ev) == nil {
			if ev.Type == "error" || (ev.Type == "tool_use" && ev.Part.State.Status == "error") {
				w.failed = true
			}
			if ev.Type == "step_start" {
				w.complete = false
			}
			if ev.Type == "step_finish" {
				w.complete = ev.Part.Reason == "stop"
			}
		} else if bytes.HasPrefix(bytes.TrimSpace(w.pending), []byte("{")) {
			w.failed = true
		}
	}
	w.pending = nil
	w.overflow = false
}

func executeOpsRun(ctx context.Context, stdout, stderr io.Writer, argv, env []string, prompt []byte) (int, bool, bool, []opsRunLifecycleRecord) {
	events := &opsRunEvents{output: stdout}
	cmd := exec.CommandContext(ctx, argv[0], argv[1:]...)
	cmd.Dir = opsRunWorkspace(ctx)
	cmd.Env = env
	cmd.Stdin = bytes.NewReader(prompt)
	cmd.Stdout, cmd.Stderr = events, stderr
	cmd.WaitDelay = 5 * time.Second
	procguard.ConfigureProcessTreeCancel(cmd)
	windowgate.ConfigureBackgroundCommand(cmd)

	var (
		mu         sync.Mutex
		lifecycle  []opsRunLifecycleRecord
		termStart  time.Time
		origCancel = cmd.Cancel
	)

	cmd.Cancel = func() error {
		now := time.Now()
		mu.Lock()
		termStart = now
		mu.Unlock()

		reason := opsRunDetermineTerminationReason(ctx)
		childState := opsRunProbeChildState(cmd)

		cancelErr := opsRunCancelProcess(cmd, origCancel)

		elapsed := time.Since(now)
		rec := opsRunLifecycleRecord{
			Reason:            reason,
			TerminationReason: reason,
			ChildState:        childState,
			State:             childState,
			Signal:            "SIGKILL",
			ElapsedMS:         elapsed.Milliseconds(),
			DurationMS:        elapsed.Milliseconds(),
			Duration:          elapsed.String(),
		}
		if cancelErr != nil {
			rec.Error = cancelErr.Error()
			rec.OSError = cancelErr.Error()
		}
		// Wait owns ProcessState; enrich the exit code after Run returns.

		mu.Lock()
		if len(lifecycle) < maxOpsRunLifecycleRecords {
			lifecycle = append(lifecycle, rec)
		}
		mu.Unlock()

		return cancelErr
	}

	err := cmd.Run()
	events.finishLine()

	mu.Lock()
	if len(lifecycle) > 0 && !termStart.IsZero() {
		totalElapsed := time.Since(termStart)
		last := len(lifecycle) - 1
		lifecycle[last].ElapsedMS = totalElapsed.Milliseconds()
		lifecycle[last].DurationMS = totalElapsed.Milliseconds()
		lifecycle[last].Duration = totalElapsed.String()
		if cmd.ProcessState != nil && lifecycle[last].ExitCode == nil {
			exitCode := cmd.ProcessState.ExitCode()
			lifecycle[last].ExitCode = &exitCode
		}
	}
	resLifecycle := make([]opsRunLifecycleRecord, len(lifecycle))
	copy(resLifecycle, lifecycle)
	mu.Unlock()

	if err != nil {
		fmt.Fprintf(stderr, "ops run: child: %v\n", err)
		return childprocess.ExitCode(err, 1), events.complete, events.failed, resLifecycle
	}
	return 0, events.complete, events.failed, resLifecycle
}

func writeOpsRunReceipt(path string, receipt opsRunReceipt) error {
	data, err := json.MarshalIndent(receipt, "", "  ")
	if err != nil {
		return err
	}
	// A newly registered routine may target a receipt directory that does not
	// exist yet; create it before the atomic temp file so the first occurrence
	// succeeds without operator mkdir (issue #13024).
	dir := filepath.Dir(path)
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return err
	}
	f, err := os.CreateTemp(dir, ".ops-run-*.json")
	if err != nil {
		return err
	}
	temp := f.Name()
	defer os.Remove(temp)
	if _, err = f.Write(append(data, '\n')); err != nil {
		_ = f.Close()
		return err
	}
	if err = f.Sync(); err != nil {
		_ = f.Close()
		return err
	}
	if err = f.Close(); err != nil {
		return err
	}
	return os.Rename(temp, path)
}

// resolvePOSIXOpenCodeBinary returns the first existing non-directory opencode
// binary among the well-known install locations (official installer, user-local
// bin, Homebrew), or "" when none is present. home may be empty to auto-detect.
func resolvePOSIXOpenCodeBinary(home string) string {
	if strings.TrimSpace(home) == "" {
		if h, err := os.UserHomeDir(); err == nil {
			home = h
		}
	}
	candidates := []string{}
	if home != "" {
		candidates = append(candidates,
			filepath.Join(home, ".opencode", "bin", "opencode"),
			filepath.Join(home, ".local", "bin", "opencode"),
		)
	}
	candidates = append(candidates, "/opt/homebrew/bin/opencode", "/usr/local/bin/opencode")
	for _, candidate := range candidates {
		if info, err := os.Stat(candidate); err == nil && !info.IsDir() {
			return candidate
		}
	}
	return ""
}
