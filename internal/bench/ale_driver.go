package bench

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"net"
	"net/url"
	"path"
	"path/filepath"
	"strconv"
	"strings"

	"github.com/anthony-chaudhary/fak/internal/agenticbench"
)

const (
	ALEOfficialRepo           = "https://github.com/rdi-berkeley/agents-last-exam"
	ALEOfficialCommit         = "2e91edd3cd26baa35a38127c90c8e5241dfbe62f"
	ALEOfficialRosterPath     = "selected_tasks/full.txt"
	ALEOfficialRosterSHA256   = "f780efa9974ff1e964bbf52bbbe5524bc3bcc6ef25c9b8549b925ade2658cf06"
	ALEExperimentConfigSchema = "fak.ale-experiment-plan.v1"

	ReasonALERosterDigest   = "ALE_ROSTER_DIGEST"
	ReasonALERosterInvalid  = "ALE_ROSTER_INVALID"
	ReasonALETaskUnlisted   = "ALE_TASK_UNLISTED"
	ReasonALEConfigInvalid  = "ALE_CONFIG_INVALID"
	ReasonALEPromptMismatch = "ALE_PROMPT_MISMATCH"
)

// ALEExperimentRequest is the FAK-side input to the official ALE
// ExperimentSpec YAML contract. It deliberately carries config references,
// not copies or reinterpretations of upstream agent/environment configs.
type ALEExperimentRequest struct {
	Name                  string                     `json:"name"`
	AgentConfigPath       string                     `json:"agent_config_path"`
	EnvironmentConfigPath string                     `json:"environment_config_path"`
	OutputBaseRoot        string                     `json:"output_base_root"`
	PromptSuffix          string                     `json:"prompt_suffix,omitempty"`
	MaxAttempts           int                        `json:"max_attempts"`
	Launch                agenticbench.ALELaunchSpec `json:"launch"`
}

// ALEExperimentConfig records the generated ALE configuration and the FAK launch identity.
type ALEExperimentConfig struct {
	Schema                  string                        `json:"schema"`
	UpstreamRepo            string                        `json:"upstream_repo"`
	UpstreamCommit          string                        `json:"upstream_commit"`
	RosterPath              string                        `json:"roster_path"`
	RosterSHA256            string                        `json:"roster_sha256"`
	ExperimentYAML          string                        `json:"experiment_yaml"`
	AgentConfigYAML         string                        `json:"agent_config_yaml"`
	AgentConfigSHA256       string                        `json:"agent_config_sha256"`
	Resume                  agenticbench.ALEResumeReceipt `json:"resume"`
	EvaluatorEvidenceSchema string                        `json:"evaluator_evidence_schema"`
}

type ALEDriverError struct {
	Reason string
	Detail string
}

func (e *ALEDriverError) Error() string { return e.Reason + ": " + e.Detail }

// BuildPinnedALEExperiment validates the byte-exact official v1.1 roster,
// reuses the native resume preflight, and renders only fields owned by ALE's
// ExperimentSpec/config_loader contract at ALEOfficialCommit.
func BuildPinnedALEExperiment(roster []byte, request ALEExperimentRequest) (ALEExperimentConfig, error) {
	if len(roster) == 0 || len(roster) > 64<<10 {
		return ALEExperimentConfig{}, driverError(ReasonALERosterInvalid, "roster must be between 1 byte and 64 KiB")
	}
	digest := sha256.Sum256(roster)
	if got := hex.EncodeToString(digest[:]); got != ALEOfficialRosterSHA256 {
		return ALEExperimentConfig{}, driverError(ReasonALERosterDigest, "sha256 %s; want %s", got, ALEOfficialRosterSHA256)
	}
	tasks, err := parseALERoster(roster)
	if err != nil {
		return ALEExperimentConfig{}, err
	}
	if request.Launch.Identity.SourceRepo != ALEOfficialRepo || request.Launch.Identity.SourceSHA != ALEOfficialCommit {
		return ALEExperimentConfig{}, driverError(ReasonALEConfigInvalid, "launch identity must pin official repository and commit")
	}
	if request.Launch.Identity.Variant != 0 {
		return ALEExperimentConfig{}, driverError(ReasonALEConfigInvalid, "the official text roster selects variant 0")
	}
	if _, ok := tasks[request.Launch.Identity.TaskPath]; !ok {
		return ALEExperimentConfig{}, driverError(ReasonALETaskUnlisted, "task %q is absent from the pinned roster", request.Launch.Identity.TaskPath)
	}
	if request.Launch.Identity.Harness != "ale_claw" {
		return ALEExperimentConfig{}, driverError(ReasonALEConfigInvalid, "generated agent config supports only the official ale_claw harness")
	}
	if err := validateALEConfigReference(request.AgentConfigPath); err != nil {
		return ALEExperimentConfig{}, err
	}
	if err := validateALEConfigReference(request.EnvironmentConfigPath); err != nil {
		return ALEExperimentConfig{}, err
	}
	if strings.TrimSpace(request.Name) == "" || strings.ContainsAny(request.Name, "\r\n/\\") || request.Name == "." || request.Name == ".." {
		return ALEExperimentConfig{}, driverError(ReasonALEConfigInvalid, "experiment name must be one nonempty path segment")
	}
	actualOutputRoot := filepath.Clean(filepath.Join(request.OutputBaseRoot, request.Name))
	if filepath.Clean(request.Launch.Output.Path) != actualOutputRoot {
		return ALEExperimentConfig{}, driverError(ReasonALEConfigInvalid, "resume output root %q; ALE Runner uses %q", request.Launch.Output.Path, actualOutputRoot)
	}
	if request.MaxAttempts < 1 || request.MaxAttempts > 3 {
		return ALEExperimentConfig{}, driverError(ReasonALEConfigInvalid, "max_attempts must be between 1 and 3")
	}
	promptDigest := sha256.Sum256([]byte(request.PromptSuffix))
	wantPromptDigest := "sha256:" + hex.EncodeToString(promptDigest[:])
	if request.Launch.Identity.PromptSuffixSHA256 != wantPromptDigest {
		return ALEExperimentConfig{}, driverError(ReasonALEPromptMismatch, "prompt suffix digest %s; identity pins %s", wantPromptDigest, request.Launch.Identity.PromptSuffixSHA256)
	}
	agentYAML, err := renderALEAgentConfig(request.Launch.Identity)
	if err != nil {
		return ALEExperimentConfig{}, err
	}
	resume, err := agenticbench.CheckALEResumeAlias(request.Launch)
	if err != nil {
		return ALEExperimentConfig{}, err
	}
	yaml := renderALEExperiment(request)
	agentDigest := sha256.Sum256([]byte(agentYAML))
	return ALEExperimentConfig{
		Schema: ALEExperimentConfigSchema, UpstreamRepo: ALEOfficialRepo,
		UpstreamCommit: ALEOfficialCommit, RosterPath: ALEOfficialRosterPath,
		RosterSHA256: ALEOfficialRosterSHA256, ExperimentYAML: yaml,
		AgentConfigYAML: agentYAML, AgentConfigSHA256: hex.EncodeToString(agentDigest[:]),
		Resume: resume, EvaluatorEvidenceSchema: agenticbench.EvaluatorEvidenceSchema,
	}, nil
}

// LoadALEEvaluation delegates to the existing evidence contract. It does not
// reinterpret ALE's official scalar as raw grader evidence.
func LoadALEEvaluation(root, manifestPath string) (agenticbench.EvaluatorEvidenceReport, error) {
	return agenticbench.LoadEvaluatorEvidence(root, manifestPath)
}

func parseALERoster(raw []byte) (map[string]struct{}, error) {
	tasks := make(map[string]struct{})
	for lineNumber, rawLine := range bytes.Split(raw, []byte("\n")) {
		line := strings.TrimSpace(strings.SplitN(string(rawLine), "#", 2)[0])
		if line == "" {
			continue
		}
		if strings.Contains(line, "\\") || path.IsAbs(line) || path.Clean(line) != line || line == "." || strings.HasPrefix(line, "../") {
			return nil, driverError(ReasonALERosterInvalid, "line %d has noncanonical task path %q", lineNumber+1, line)
		}
		if _, duplicate := tasks[line]; duplicate {
			return nil, driverError(ReasonALERosterInvalid, "line %d duplicates task %q", lineNumber+1, line)
		}
		tasks[line] = struct{}{}
	}
	if len(tasks) != 122 {
		return nil, driverError(ReasonALERosterInvalid, "roster contains %d tasks; want 122", len(tasks))
	}
	return tasks, nil
}

func validateALEConfigReference(value string) error {
	if strings.Contains(value, "\\") || path.IsAbs(value) || path.Clean(value) != value || !strings.HasSuffix(value, ".yaml") || strings.HasPrefix(value, "../") {
		return driverError(ReasonALEConfigInvalid, "config reference %q must be a canonical relative .yaml path", value)
	}
	return nil
}

func renderALEExperiment(request ALEExperimentRequest) string {
	identity := request.Launch.Identity
	var out strings.Builder
	fmt.Fprintf(&out, "name: %s\n", strconv.Quote(request.Name))
	fmt.Fprintf(&out, "agents:\n  - %s\n", strconv.Quote(request.AgentConfigPath))
	fmt.Fprintf(&out, "environment: %s\n", strconv.Quote(request.EnvironmentConfigPath))
	fmt.Fprintf(&out, "tasks:\n  - path: %s\n    variants: [0]\n", strconv.Quote(identity.TaskPath))
	fmt.Fprintf(&out, "output:\n  root: %s\n", strconv.Quote(request.OutputBaseRoot))
	fmt.Fprintf(&out, "concurrency: 1\nwall_time_s: %d\n", identity.BudgetSeconds)
	fmt.Fprintf(&out, "auto_resume: %t\nmax_attempts: %d\ncleanup_mode: delete\n", !request.Launch.DisableResume, request.MaxAttempts)
	if request.PromptSuffix != "" {
		fmt.Fprintf(&out, "prompt_suffix: %s\n", strconv.Quote(request.PromptSuffix))
	}
	return out.String()
}

func renderALEAgentConfig(identity agenticbench.ALEExperimentIdentity) (string, error) {
	thinking := "null"
	if identity.Effort != "default" {
		switch identity.Effort {
		case "off", "low", "medium", "high":
			thinking = strconv.Quote(identity.Effort)
		default:
			return "", driverError(ReasonALEConfigInvalid, "ale_claw effort must be default, off, low, medium, or high")
		}
	}
	baseURL := "null"
	if identity.Endpoint != "provider-default" {
		parsed, err := url.Parse(identity.Endpoint)
		if err != nil || (parsed.Scheme != "http" && parsed.Scheme != "https") || parsed.Host == "" || parsed.User != nil || parsed.RawQuery != "" || parsed.Fragment != "" {
			return "", driverError(ReasonALEConfigInvalid, "custom endpoint must be an http(s) URL without userinfo, query, or fragment")
		}
		host := parsed.Hostname()
		ip := net.ParseIP(host)
		if !strings.EqualFold(host, "localhost") && (ip == nil || !ip.IsLoopback()) {
			return "", driverError(ReasonALEConfigInvalid, "custom endpoint must be loopback; remote credentials remain outside this provider-free driver")
		}
		if !strings.HasPrefix(identity.Model, "openai/") {
			return "", driverError(ReasonALEConfigInvalid, "custom endpoint requires an openai/ model id under ALE-Claw")
		}
		baseURL = strconv.Quote(identity.Endpoint)
	}
	var out strings.Builder
	fmt.Fprintf(&out, "harness: ale_claw\nid: %s\nexecutor: local\nmodel: %s\n", strconv.Quote(identity.AgentID), strconv.Quote(identity.Model))
	fmt.Fprintf(&out, "config:\n  max_turns: 100\n  base_url: %s\n  api_key: null\n  thinking_level: %s\n", baseURL, thinking)
	return out.String(), nil
}

func driverError(reason, format string, args ...any) *ALEDriverError {
	return &ALEDriverError{Reason: reason, Detail: fmt.Sprintf(format, args...)}
}
