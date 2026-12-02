package main

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"io"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/agenticbench"
	"github.com/anthony-chaudhary/fak/internal/bench"
)

type fakeALECommandRunner struct {
	root   string
	status []byte
	flags  []byte
	runs   [][]string
}

func (f *fakeALECommandRunner) Output(_ context.Context, _ string, name string, args ...string) ([]byte, error) {
	joined := name + " " + strings.Join(args, " ")
	switch {
	case strings.Contains(joined, "rev-parse --show-toplevel"):
		return []byte(f.root + "\n"), nil
	case strings.Contains(joined, "rev-parse HEAD"):
		return []byte(bench.ALEOfficialCommit + "\n"), nil
	case strings.Contains(joined, "status --porcelain"):
		return append([]byte(nil), f.status...), nil
	case strings.Contains(joined, "ls-files -v"):
		return append([]byte(nil), f.flags...), nil
	case strings.Contains(joined, "show HEAD:"):
		relative := strings.TrimPrefix(args[len(args)-1], "HEAD:")
		return os.ReadFile(filepath.Join(f.root, filepath.FromSlash(relative)))
	default:
		return nil, io.EOF
	}
}

func (f *fakeALECommandRunner) Run(_ context.Context, _ string, _ io.Writer, _ io.Writer, name string, args ...string) error {
	f.runs = append(f.runs, append([]string{name}, args...))
	return nil
}

// fak-test:runtime fast est=100ms lane=default
func TestALEPlanBindsCheckoutIdentityAndExclusiveOutputs(t *testing.T) {
	options, runner := alePlanFixture(t)
	receipt, err := buildALECLIPlan(context.Background(), options, runner)
	if err != nil {
		t.Fatalf("buildALECLIPlan: %v", err)
	}
	if receipt.Schema != alePlanReceiptSchema || receipt.Commit != bench.ALEOfficialCommit {
		t.Fatalf("receipt lost checkout pin: %+v", receipt)
	}
	wantActual := filepath.Join(options.OutputBase, options.Name)
	if receipt.Plan.Resume.OutputRoot != wantActual || !strings.Contains(receipt.Plan.AgentConfigYAML, "model: \"openrouter/anthropic/claude-sonnet-4.6\"") {
		t.Fatalf("identity/output binding lost: %+v", receipt.Plan)
	}
	for _, name := range []string{aleAgentFile, aleEnvironmentFile, aleExperimentFile, alePlanReceiptFile} {
		if info, err := os.Lstat(filepath.Join(options.WriteDir, name)); err != nil || !info.Mode().IsRegular() {
			t.Fatalf("%s not materialized as regular file: %v", name, err)
		}
	}
	if _, err := buildALECLIPlan(context.Background(), options, runner); err == nil || !strings.Contains(err.Error(), reasonALEWriteExists) {
		t.Fatalf("second plan err=%v; want overwrite refusal", err)
	}
}

// fak-test:runtime fast est=100ms lane=default
func TestALEDryRunUsesOfficialCLIAndWritesSeparateReceipt(t *testing.T) {
	options, runner := alePlanFixture(t)
	args := []string{
		"dry-run", "--upstream-root", options.UpstreamRoot, "--write-dir", options.WriteDir,
		"--output-base", options.OutputBase, "--task", options.Task, "--model", options.Model,
		"--max-tokens", "1000",
	}
	var stdout, stderr bytes.Buffer
	if code := runALE(&stdout, &stderr, args, runner); code != 0 {
		t.Fatalf("code=%d stderr=%s", code, stderr.String())
	}
	normalized, err := normalizeALEOptions(options)
	if err != nil {
		t.Fatal(err)
	}
	if len(runner.runs) != 1 || strings.Join(runner.runs[0], " ") != "uv run --frozen python -m ale_run run "+filepath.Join(normalized.WriteDir, aleExperimentFile)+" --dry-run --disable-resume" {
		t.Fatalf("official command=%v", runner.runs)
	}
	if _, err := os.Lstat(filepath.Join(normalized.WriteDir, aleDryRunReceiptFile)); err != nil {
		t.Fatalf("dry-run receipt: %v", err)
	}
}

// fak-test:runtime fast est=100ms lane=default
func TestALEPlanRejectsTrackedDriftAndSecretShapedEndpoint(t *testing.T) {
	options, runner := alePlanFixture(t)
	runner.status = []byte(" M configs/agents/ale_claw.yaml\n")
	if _, err := buildALECLIPlan(context.Background(), options, runner); err == nil || !strings.Contains(err.Error(), reasonALECheckoutAuthority) {
		t.Fatalf("tracked drift err=%v", err)
	}

	options, runner = alePlanFixture(t)
	options.Model = "openai/test"
	options.Endpoint = "https://user:secret@example.invalid/v1"
	if _, err := buildALECLIPlan(context.Background(), options, runner); err == nil || !strings.Contains(err.Error(), "userinfo") {
		t.Fatalf("secret-shaped endpoint err=%v", err)
	}
}

// fak-test:runtime fast est=100ms lane=default
func TestALEEvaluatorIngestReusesExistingContract(t *testing.T) {
	root := t.TempDir()
	eval := []byte("{\"eval_status\":\"success\",\"score\":0.75,\"eval_duration_s\":1.5,\"error\":null}\n")
	if err := os.WriteFile(filepath.Join(root, "eval_result.json"), eval, 0o644); err != nil {
		t.Fatal(err)
	}
	digest := sha256.Sum256(eval)
	manifest := agenticbench.EvaluatorEvidenceManifest{
		Schema:        agenticbench.EvaluatorEvidenceSchema,
		DeclaredLevel: agenticbench.EvaluatorEvidenceOfficialScalar,
		Artifacts: []agenticbench.EvaluatorEvidenceArtifact{{
			Kind: agenticbench.EvaluatorArtifactALEEvalResult, Level: agenticbench.EvaluatorEvidenceOfficialScalar,
			Authority: "ale_official_evaluator", Path: "eval_result.json", SHA256: "sha256:" + hex.EncodeToString(digest[:]),
		}},
	}
	body, _ := json.Marshal(manifest)
	manifestPath := filepath.Join(root, "manifest.json")
	if err := os.WriteFile(manifestPath, body, 0o644); err != nil {
		t.Fatal(err)
	}
	var stdout, stderr bytes.Buffer
	if code := runALE(&stdout, &stderr, []string{"ingest-evaluator", "--root", root, "--manifest", manifestPath}, &fakeALECommandRunner{}); code != 0 {
		t.Fatalf("code=%d stderr=%s", code, stderr.String())
	}
	if !strings.Contains(stdout.String(), `"resolved_level": "official_scalar"`) || !strings.Contains(stdout.String(), `"score": 0.75`) {
		t.Fatalf("unexpected evaluator report: %s", stdout.String())
	}
}

func alePlanFixture(t *testing.T) (alePlanOptions, *fakeALECommandRunner) {
	t.Helper()
	root := filepath.Join(t.TempDir(), "upstream")
	if err := os.MkdirAll(filepath.Join(root, "selected_tasks"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(filepath.Join(root, "configs", "environments"), 0o755); err != nil {
		t.Fatal(err)
	}
	task := "business_finance/american_option_pricing_ls"
	if err := os.MkdirAll(filepath.Join(root, "tasks", filepath.FromSlash(task)), 0o755); err != nil {
		t.Fatal(err)
	}
	rosterPath := os.Getenv("FAK_ALE_ROSTER_FIXTURE")
	if rosterPath == "" {
		rosterPath = filepath.Join("..", "..", "internal", "bench", "testdata", "ale-v1.1-full.txt")
	}
	roster, err := os.ReadFile(rosterPath)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(root, filepath.FromSlash(bench.ALEOfficialRosterPath)), roster, 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(root, "configs", "environments", "docker.yaml"), []byte("snapshots: {}\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(root, "tasks", filepath.FromSlash(task), "task_card.json"), []byte(`{"vm":{"snapshot":"cpu-free-ubuntu"}}`), 0o644); err != nil {
		t.Fatal(err)
	}
	parent := t.TempDir()
	outputBase := filepath.Join(parent, "outputs")
	if err := os.Mkdir(outputBase, 0o755); err != nil {
		t.Fatal(err)
	}
	options := alePlanOptions{
		UpstreamRoot: root, WriteDir: filepath.Join(parent, "plan"), OutputBase: outputBase,
		Task: task, Model: "openrouter/anthropic/claude-sonnet-4.6", Effort: "default",
		Endpoint: "provider-default", Environment: "configs/environments/docker.yaml", Name: "fak-ale-smoke",
		AgentID: "ale_claw", Arm: "direct", MaxTokens: 1000, Budget: 7200,
	}
	return options, &fakeALECommandRunner{root: root}
}

// fak-test:runtime fast est=100ms lane=default
func TestALENormalizesRelativeInputsBeforeWrites(t *testing.T) {
	options, _ := alePlanFixture(t)
	cwd, err := os.Getwd()
	if err != nil {
		t.Fatal(err)
	}
	for source, target := range map[*string]string{
		&options.UpstreamRoot: options.UpstreamRoot,
		&options.WriteDir:     options.WriteDir,
		&options.OutputBase:   options.OutputBase,
	} {
		relative, err := filepath.Rel(cwd, target)
		if err != nil {
			t.Fatal(err)
		}
		*source = relative
	}
	normalized, err := normalizeALEOptions(options)
	if err != nil {
		t.Fatal(err)
	}
	if !filepath.IsAbs(normalized.UpstreamRoot) || !filepath.IsAbs(normalized.WriteDir) || !filepath.IsAbs(normalized.OutputBase) {
		t.Fatalf("paths not normalized: %+v", normalized)
	}
}

// fak-test:runtime fast est=100ms lane=default
func TestALERejectsOutputInsideExistingAndHiddenCheckoutDrift(t *testing.T) {
	options, runner := alePlanFixture(t)
	options.OutputBase = options.UpstreamRoot
	options.WriteDir = filepath.Join(filepath.Dir(options.UpstreamRoot), "inside-output-plan")
	if _, err := buildALECLIPlan(context.Background(), options, runner); err == nil || !strings.Contains(err.Error(), reasonALEOutputUnsafe) {
		t.Fatalf("inside checkout output err=%v", err)
	}

	options, runner = alePlanFixture(t)
	if err := os.Mkdir(filepath.Join(options.OutputBase, options.Name), 0o755); err != nil {
		t.Fatal(err)
	}
	if _, err := buildALECLIPlan(context.Background(), options, runner); err == nil || !strings.Contains(err.Error(), reasonALEOutputUnsafe) {
		t.Fatalf("existing output err=%v", err)
	}

	options, runner = alePlanFixture(t)
	runner.status = []byte("?? configs/agents/untracked.yaml\n")
	if _, err := buildALECLIPlan(context.Background(), options, runner); err == nil || !strings.Contains(err.Error(), reasonALECheckoutAuthority) {
		t.Fatalf("untracked drift err=%v", err)
	}

	options, runner = alePlanFixture(t)
	runner.flags = []byte("S configs/environments/docker.yaml\n")
	if _, err := buildALECLIPlan(context.Background(), options, runner); err == nil || !strings.Contains(err.Error(), "skip-worktree") {
		t.Fatalf("index flag err=%v", err)
	}
}
