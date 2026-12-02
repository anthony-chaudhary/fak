package bench

import (
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/agenticbench"
)

// fak-test:runtime fast est=100ms lane=default
func TestBuildPinnedALEExperimentOfficialShape(t *testing.T) {
	roster := readOfficialRoster(t)
	request := validALEExperimentRequest(t)
	plan, err := BuildPinnedALEExperiment(roster, request)
	if err != nil {
		t.Fatalf("BuildPinnedALEExperiment: %v", err)
	}
	if plan.Schema != ALEExperimentConfigSchema || plan.UpstreamCommit != ALEOfficialCommit ||
		plan.RosterSHA256 != ALEOfficialRosterSHA256 || plan.EvaluatorEvidenceSchema != agenticbench.EvaluatorEvidenceSchema {
		t.Fatalf("plan lost pins: %+v", plan)
	}
	if plan.Resume.Decision != agenticbench.ALEResumeFresh {
		t.Fatalf("resume=%+v; want fresh", plan.Resume)
	}
	want := "name: \"fak-ale-smoke\"\n" +
		"agents:\n  - \"fak-generated-ale-agent.yaml\"\n" +
		"environment: \"configs/environments/docker.yaml\"\n" +
		"tasks:\n  - path: \"business_finance/american_option_pricing_ls\"\n    variants: [0]\n" +
		"output:\n  root: " + quoteForTest(request.OutputBaseRoot) + "\n" +
		"concurrency: 1\nwall_time_s: 7200\nauto_resume: false\nmax_attempts: 1\ncleanup_mode: delete\n"
	if plan.ExperimentYAML != want {
		t.Fatalf("yaml mismatch\n--- got ---\n%s--- want ---\n%s", plan.ExperimentYAML, want)
	}
	wantAgent := "harness: ale_claw\nid: \"ale_claw\"\nexecutor: local\n" +
		"model: \"openrouter/anthropic/claude-sonnet-4.6\"\n" +
		"config:\n  max_turns: 100\n  base_url: null\n  api_key: null\n  thinking_level: null\n"
	if plan.AgentConfigYAML != wantAgent || plan.AgentConfigSHA256 == "" {
		t.Fatalf("agent config did not bind identity: yaml=%q sha=%q", plan.AgentConfigYAML, plan.AgentConfigSHA256)
	}
}

// fak-test:runtime fast est=100ms lane=default
func TestBuildPinnedALEExperimentRefusals(t *testing.T) {
	roster := readOfficialRoster(t)
	tests := []struct {
		name   string
		mutate func([]byte, *ALEExperimentRequest) []byte
		reason string
	}{
		{"roster drift", func(raw []byte, _ *ALEExperimentRequest) []byte { return append(raw, '\n') }, ReasonALERosterDigest},
		{"unlisted task", func(raw []byte, r *ALEExperimentRequest) []byte {
			r.Launch.Identity.TaskPath = "unknown/task"
			return raw
		}, ReasonALETaskUnlisted},
		{"wrong source", func(raw []byte, r *ALEExperimentRequest) []byte {
			r.Launch.Identity.SourceSHA = strings.Repeat("0", 40)
			return raw
		}, ReasonALEConfigInvalid},
		{"nonzero variant", func(raw []byte, r *ALEExperimentRequest) []byte { r.Launch.Identity.Variant = 1; return raw }, ReasonALEConfigInvalid},
		{"unsafe agent config", func(raw []byte, r *ALEExperimentRequest) []byte { r.AgentConfigPath = "../agent.yaml"; return raw }, ReasonALEConfigInvalid},
		{"wrong actual output root", func(raw []byte, r *ALEExperimentRequest) []byte { r.Launch.Output.Path = r.OutputBaseRoot; return raw }, ReasonALEConfigInvalid},
		{"unsupported harness", func(raw []byte, r *ALEExperimentRequest) []byte { r.Launch.Identity.Harness = "other"; return raw }, ReasonALEConfigInvalid},
		{"unsupported effort", func(raw []byte, r *ALEExperimentRequest) []byte { r.Launch.Identity.Effort = "extreme"; return raw }, ReasonALEConfigInvalid},
		{"custom endpoint model mismatch", func(raw []byte, r *ALEExperimentRequest) []byte {
			r.Launch.Identity.Endpoint = "https://example.invalid/v1"
			return raw
		}, ReasonALEConfigInvalid},
		{"prompt mismatch", func(raw []byte, r *ALEExperimentRequest) []byte { r.PromptSuffix = "changed"; return raw }, ReasonALEPromptMismatch},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			request := validALEExperimentRequest(t)
			raw := tt.mutate(append([]byte(nil), roster...), &request)
			plan, err := BuildPinnedALEExperiment(raw, request)
			var typed *ALEDriverError
			if err == nil || !errors.As(err, &typed) || typed.Reason != tt.reason || plan != (ALEExperimentConfig{}) {
				t.Fatalf("plan=%+v err=%v; want zero plan and %s", plan, err, tt.reason)
			}
		})
	}
}

func readOfficialRoster(t *testing.T) []byte {
	t.Helper()
	path := os.Getenv("FAK_ALE_ROSTER_FIXTURE")
	if path == "" {
		path = "testdata/ale-v1.1-full.txt"
	}
	raw, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	return raw
}

func validALEExperimentRequest(t *testing.T) ALEExperimentRequest {
	t.Helper()
	empty := sha256.Sum256(nil)
	identity := agenticbench.ALEExperimentIdentity{
		TaskPath: "business_finance/american_option_pricing_ls", SourceRepo: ALEOfficialRepo,
		SourceSHA: ALEOfficialCommit, Harness: "ale_claw", AgentID: "ale_claw", Model: "openrouter/anthropic/claude-sonnet-4.6",
		Effort: "default", Endpoint: "provider-default", Arm: "direct", Snapshot: "official-task-card",
		BudgetSeconds: 7200, MaxTokens: 1, RetryPolicy: "single-attempt",
		PromptSuffixSHA256: "sha256:" + hex.EncodeToString(empty[:]), Repetition: 0, Variant: 0,
	}
	base := filepath.Join(t.TempDir(), "ale")
	return ALEExperimentRequest{
		Name: "fak-ale-smoke", AgentConfigPath: "fak-generated-ale-agent.yaml",
		EnvironmentConfigPath: "configs/environments/docker.yaml", OutputBaseRoot: base, MaxAttempts: 1,
		Launch: agenticbench.ALELaunchSpec{Identity: identity, Output: agenticbench.ALEOutputRoot{Path: filepath.Join(base, "fak-ale-smoke")}, DisableResume: true},
	}
}

func quoteForTest(value string) string {
	return `"` + strings.ReplaceAll(value, `\`, `\\`) + `"`
}
