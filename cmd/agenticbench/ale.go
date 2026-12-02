package main

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"
	"time"
	"unicode"

	"github.com/anthony-chaudhary/fak/internal/agenticbench"
	"github.com/anthony-chaudhary/fak/internal/bench"
	"github.com/anthony-chaudhary/fak/internal/windowgate"
)

const (
	alePlanReceiptSchema   = "fak.ale-cli-plan.v1"
	aleDryRunReceiptSchema = "fak.ale-cli-dry-run.v1"
	aleExperimentFile      = "experiment.yaml"
	aleAgentFile           = "fak-generated-ale-agent.yaml"
	aleEnvironmentFile     = "upstream-environment.yaml"
	alePlanReceiptFile     = "fak-ale-plan.json"
	aleDryRunReceiptFile   = "fak-ale-dry-run.json"
)

const (
	reasonALEPathInvalid       = "ALE_PATH_INVALID"
	reasonALECheckoutAuthority = "ALE_CHECKOUT_AUTHORITY"
	reasonALEOutputUnsafe      = "ALE_OUTPUT_UNSAFE"
	reasonALEWriteExists       = "ALE_WRITE_EXISTS"
	reasonALECommandTimeout    = "ALE_COMMAND_TIMEOUT"
)

type aleCLIError struct {
	Reason string
	Detail string
}

func (e *aleCLIError) Error() string { return e.Reason + ": " + e.Detail }

type aleCommandRunner interface {
	Output(ctx context.Context, dir, name string, args ...string) ([]byte, error)
	Run(ctx context.Context, dir string, stdout, stderr io.Writer, name string, args ...string) error
}

type osCommandRunner struct{}

func (osCommandRunner) Output(ctx context.Context, dir, name string, args ...string) ([]byte, error) {
	cmd := windowgate.CommandContext(ctx, name, args...)
	windowgate.ConfigureBackgroundCommand(cmd)
	cmd.Dir = dir
	return cmd.Output()
}

func (osCommandRunner) Run(ctx context.Context, dir string, stdout, stderr io.Writer, name string, args ...string) error {
	cmd := windowgate.CommandContext(ctx, name, args...)
	windowgate.ConfigureBackgroundCommand(cmd)
	cmd.Dir = dir
	cmd.Stdout = stdout
	cmd.Stderr = stderr
	return cmd.Run()
}

type alePlanOptions struct {
	UpstreamRoot string
	WriteDir     string
	OutputBase   string
	Task         string
	Model        string
	Effort       string
	Endpoint     string
	Environment  string
	Name         string
	AgentID      string
	Arm          string
	MaxTokens    int
	Budget       int
}

type aleFileEvidence struct {
	Path   string `json:"path"`
	SHA256 string `json:"sha256"`
}

type aleCLIPlanReceipt struct {
	Schema      string                    `json:"schema"`
	Checkout    string                    `json:"checkout"`
	Commit      string                    `json:"commit"`
	TaskCard    aleFileEvidence           `json:"task_card"`
	Environment aleFileEvidence           `json:"environment"`
	Plan        bench.ALEExperimentConfig `json:"plan"`
}

type aleCLIDryRunReceipt struct {
	Schema           string   `json:"schema"`
	Commit           string   `json:"commit"`
	Experiment       string   `json:"experiment"`
	ActualOutputRoot string   `json:"actual_output_root"`
	Command          []string `json:"command"`
	Status           string   `json:"status"`
}

func runALE(stdout, stderr io.Writer, argv []string, runner aleCommandRunner) int {
	if len(argv) == 0 {
		aleUsage(stderr)
		return 2
	}
	switch argv[0] {
	case "plan", "dry-run":
		options, ok := parseALEPlanFlags(stderr, argv[0], argv[1:])
		if !ok {
			return 2
		}
		options, err := normalizeALEOptions(options)
		if err != nil {
			fmt.Fprintf(stderr, "agenticbench ale %s: %v\n", argv[0], err)
			return 1
		}
		ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
		receipt, err := buildALECLIPlan(ctx, options, runner)
		cancel()
		if err != nil {
			fmt.Fprintf(stderr, "agenticbench ale %s: %v\n", argv[0], err)
			return 1
		}
		if argv[0] == "dry-run" {
			args := []string{"run", "--frozen", "python", "-m", "ale_run", "run", filepath.Join(options.WriteDir, aleExperimentFile), "--dry-run", "--disable-resume"}
			dryContext, dryCancel := context.WithTimeout(context.Background(), 2*time.Minute)
			err := runner.Run(dryContext, options.UpstreamRoot, stdout, stderr, "uv", args...)
			timedOut := errors.Is(dryContext.Err(), context.DeadlineExceeded)
			dryCancel()
			if timedOut {
				fmt.Fprintf(stderr, "agenticbench ale dry-run: %s\n", cliError(reasonALECommandTimeout, "official ALE dry-run exceeded 2 minutes"))
				return 1
			}
			if err != nil {
				fmt.Fprintf(stderr, "agenticbench ale dry-run: official ALE CLI: %v\n", err)
				return 1
			}
			dry := aleCLIDryRunReceipt{
				Schema: aleDryRunReceiptSchema, Commit: bench.ALEOfficialCommit,
				Experiment:       filepath.Join(options.WriteDir, aleExperimentFile),
				ActualOutputRoot: receipt.Plan.Resume.OutputRoot,
				Command:          append([]string{"uv"}, args...), Status: "passed",
			}
			if err := writeExclusiveJSON(filepath.Join(options.WriteDir, aleDryRunReceiptFile), dry, 0o644); err != nil {
				fmt.Fprintf(stderr, "agenticbench ale dry-run: receipt: %v\n", err)
				return 1
			}
		}
		return 0
	case "ingest-evaluator":
		return runALEEvaluatorIngest(stdout, stderr, argv[1:])
	case "-h", "--help", "help":
		aleUsage(stdout)
		return 0
	default:
		fmt.Fprintf(stderr, "agenticbench ale: unknown subcommand %q\n", argv[0])
		aleUsage(stderr)
		return 2
	}
}

func aleUsage(w io.Writer) {
	fmt.Fprint(w, `usage:
  agenticbench ale plan --upstream-root DIR --write-dir NEW_DIR --output-base DIR --task PATH --model ID --max-tokens N [flags]
  agenticbench ale dry-run <same flags>
  agenticbench ale ingest-evaluator --root DIR --manifest FILE

The driver pins ALE v1.1, generates an ALE-Claw config without secrets, and
supports plan and provider-free official dry-run only. Real runs remain #8223.
`)
}

func parseALEPlanFlags(stderr io.Writer, subcommand string, argv []string) (alePlanOptions, bool) {
	fs := flag.NewFlagSet("agenticbench ale "+subcommand, flag.ContinueOnError)
	fs.SetOutput(stderr)
	var options alePlanOptions
	fs.StringVar(&options.UpstreamRoot, "upstream-root", "", "clean checkout at the pinned ALE commit")
	fs.StringVar(&options.WriteDir, "write-dir", "", "new exclusive output directory outside the checkout")
	fs.StringVar(&options.OutputBase, "output-base", "", "ALE output base (Runner appends experiment name)")
	fs.StringVar(&options.Task, "task", "", "one task from the pinned official roster")
	fs.StringVar(&options.Model, "model", "", "ALE-Claw LiteLLM model id")
	fs.StringVar(&options.Effort, "effort", "default", "default|off|low|medium|high")
	fs.StringVar(&options.Endpoint, "endpoint", "provider-default", "provider-default or non-secret http(s) base URL")
	fs.StringVar(&options.Environment, "environment", "configs/environments/docker.yaml", "tracked upstream environment yaml")
	fs.StringVar(&options.Name, "name", "fak-ale-smoke", "single-segment experiment name")
	fs.StringVar(&options.AgentID, "agent-id", "ale_claw", "ALE agent id")
	fs.StringVar(&options.Arm, "arm", "direct", "native identity arm")
	fs.IntVar(&options.MaxTokens, "max-tokens", 0, "identity token budget enforced by the selected endpoint")
	fs.IntVar(&options.Budget, "budget-seconds", 7200, "ALE wall-clock budget")
	if err := fs.Parse(argv); err != nil || fs.NArg() != 0 {
		return alePlanOptions{}, false
	}
	if options.UpstreamRoot == "" || options.WriteDir == "" || options.OutputBase == "" || options.Task == "" || options.Model == "" || options.MaxTokens <= 0 {
		fmt.Fprintln(stderr, "agenticbench ale: --upstream-root, --write-dir, --output-base, --task, --model, and positive --max-tokens are required")
		return alePlanOptions{}, false
	}
	return options, true
}

func normalizeALEOptions(options alePlanOptions) (alePlanOptions, error) {
	upstream, err := canonicalExistingDirectory(options.UpstreamRoot)
	if err != nil {
		return alePlanOptions{}, cliError(reasonALEPathInvalid, "upstream-root: %v", err)
	}
	writeDir, err := canonicalFuturePath(options.WriteDir)
	if err != nil {
		return alePlanOptions{}, cliError(reasonALEPathInvalid, "write-dir: %v", err)
	}
	outputBase, err := canonicalExistingDirectory(options.OutputBase)
	if err != nil {
		return alePlanOptions{}, cliError(reasonALEPathInvalid, "output-base: %v", err)
	}
	options.UpstreamRoot = upstream
	options.WriteDir = writeDir
	options.OutputBase = outputBase
	return options, nil
}

func canonicalExistingDirectory(value string) (string, error) {
	abs, err := filepath.Abs(value)
	if err != nil {
		return "", err
	}
	resolved, err := filepath.EvalSymlinks(abs)
	if err != nil {
		return "", err
	}
	info, err := os.Stat(resolved)
	if err != nil || !info.IsDir() {
		return "", errors.New("must resolve to an existing directory")
	}
	return filepath.Clean(resolved), nil
}

func canonicalFuturePath(value string) (string, error) {
	abs, err := filepath.Abs(value)
	if err != nil {
		return "", err
	}
	if _, err := os.Lstat(abs); err == nil {
		resolved, resolveErr := filepath.EvalSymlinks(abs)
		if resolveErr != nil {
			return "", resolveErr
		}
		return filepath.Clean(resolved), nil
	} else if !errors.Is(err, os.ErrNotExist) {
		return "", err
	}
	parent, err := canonicalExistingDirectory(filepath.Dir(abs))
	if err != nil {
		return "", fmt.Errorf("parent: %w", err)
	}
	return filepath.Join(parent, filepath.Base(abs)), nil
}

func buildALECLIPlan(ctx context.Context, options alePlanOptions, runner aleCommandRunner) (aleCLIPlanReceipt, error) {
	upstream, writeDir := options.UpstreamRoot, options.WriteDir
	if err := verifyPinnedALECheckout(ctx, upstream, runner); err != nil {
		return aleCLIPlanReceipt{}, err
	}
	if insidePath(upstream, writeDir) {
		return aleCLIPlanReceipt{}, cliError(reasonALEPathInvalid, "write-dir must be outside the pinned upstream checkout")
	}
	if _, err := os.Lstat(writeDir); !errors.Is(err, os.ErrNotExist) {
		if err == nil {
			return aleCLIPlanReceipt{}, cliError(reasonALEWriteExists, "write-dir %q already exists", writeDir)
		}
		return aleCLIPlanReceipt{}, cliError(reasonALEPathInvalid, "inspect write-dir: %v", err)
	}

	_, roster, err := readPinnedCheckoutFile(upstream, bench.ALEOfficialRosterPath, 64<<10)
	if err != nil {
		return aleCLIPlanReceipt{}, err
	}
	if err := verifyCommittedFile(ctx, upstream, bench.ALEOfficialRosterPath, roster, runner); err != nil {
		return aleCLIPlanReceipt{}, err
	}
	_, environment, err := readPinnedCheckoutFile(upstream, options.Environment, 1<<20)
	if err != nil {
		return aleCLIPlanReceipt{}, err
	}
	if err := verifyCommittedFile(ctx, upstream, options.Environment, environment, runner); err != nil {
		return aleCLIPlanReceipt{}, err
	}
	taskCardRel := filepath.ToSlash(filepath.Join("tasks", filepath.FromSlash(options.Task), "task_card.json"))
	taskCardPath, taskCard, err := readPinnedCheckoutFile(upstream, taskCardRel, 1<<20)
	if err != nil {
		return aleCLIPlanReceipt{}, err
	}
	if err := verifyCommittedFile(ctx, upstream, taskCardRel, taskCard, runner); err != nil {
		return aleCLIPlanReceipt{}, err
	}
	snapshot, err := aleTaskSnapshot(taskCard)
	if err != nil {
		return aleCLIPlanReceipt{}, fmt.Errorf("task card %s: %w", taskCardPath, err)
	}
	emptyPrompt := sha256.Sum256(nil)
	actualOutput := filepath.Join(options.OutputBase, options.Name)
	identity := agenticbench.ALEExperimentIdentity{
		TaskPath: options.Task, SourceRepo: bench.ALEOfficialRepo, SourceSHA: bench.ALEOfficialCommit,
		Harness: "ale_claw", AgentID: options.AgentID, Model: options.Model, Effort: options.Effort,
		Endpoint: options.Endpoint, Arm: options.Arm, Snapshot: snapshot,
		BudgetSeconds: options.Budget, MaxTokens: options.MaxTokens, RetryPolicy: "disable-resume",
		PromptSuffixSHA256: "sha256:" + hex.EncodeToString(emptyPrompt[:]), Repetition: 0, Variant: 0,
	}
	request := bench.ALEExperimentRequest{
		Name: options.Name, AgentConfigPath: aleAgentFile, EnvironmentConfigPath: aleEnvironmentFile,
		OutputBaseRoot: options.OutputBase, MaxAttempts: 1,
		Launch: agenticbench.ALELaunchSpec{
			Identity: identity, Output: agenticbench.ALEOutputRoot{Path: actualOutput}, DisableResume: true,
		},
	}
	plan, err := bench.BuildPinnedALEExperiment(roster, request)
	if err != nil {
		return aleCLIPlanReceipt{}, err
	}
	receipt := aleCLIPlanReceipt{
		Schema: alePlanReceiptSchema, Checkout: upstream, Commit: bench.ALEOfficialCommit, Plan: plan,
		TaskCard: fileEvidence(taskCardRel, taskCard), Environment: fileEvidence(options.Environment, environment),
	}
	if insidePath(upstream, actualOutput) {
		return aleCLIPlanReceipt{}, cliError(reasonALEOutputUnsafe, "actual output root must be outside the pinned checkout")
	}
	if _, err := os.Lstat(actualOutput); !errors.Is(err, os.ErrNotExist) {
		if err == nil {
			return aleCLIPlanReceipt{}, cliError(reasonALEOutputUnsafe, "actual output root %q already exists", actualOutput)
		}
		return aleCLIPlanReceipt{}, cliError(reasonALEPathInvalid, "inspect actual output root: %v", err)
	}
	if err := os.Mkdir(actualOutput, 0o700); err != nil {
		return aleCLIPlanReceipt{}, cliError(reasonALEOutputUnsafe, "reserve exclusive actual output root: %v", err)
	}
	if err := os.Mkdir(writeDir, 0o700); err != nil {
		return aleCLIPlanReceipt{}, fmt.Errorf("create exclusive write-dir: %w", err)
	}
	files := []struct {
		name string
		body []byte
		mode os.FileMode
	}{
		{aleAgentFile, []byte(plan.AgentConfigYAML), 0o600},
		{aleEnvironmentFile, environment, 0o644},
		{aleExperimentFile, []byte(plan.ExperimentYAML), 0o644},
	}
	for _, file := range files {
		if err := writeExclusive(filepath.Join(writeDir, file.name), file.body, file.mode); err != nil {
			return aleCLIPlanReceipt{}, err
		}
	}
	if err := writeExclusiveJSON(filepath.Join(writeDir, alePlanReceiptFile), receipt, 0o644); err != nil {
		return aleCLIPlanReceipt{}, err
	}
	return receipt, nil
}

func verifyPinnedALECheckout(ctx context.Context, root string, runner aleCommandRunner) error {
	info, err := os.Lstat(root)
	if err != nil || !info.IsDir() {
		return cliError(reasonALEPathInvalid, "upstream root must be an ordinary directory")
	}
	top, err := runner.Output(ctx, root, "git", "rev-parse", "--show-toplevel")
	if err != nil || !samePath(strings.TrimSpace(string(top)), root) {
		return cliError(reasonALECheckoutAuthority, "upstream root is not the selected git checkout")
	}
	head, err := runner.Output(ctx, root, "git", "rev-parse", "HEAD")
	if err != nil || strings.TrimSpace(string(head)) != bench.ALEOfficialCommit {
		return cliError(reasonALECheckoutAuthority, "upstream HEAD is not pinned commit %s", bench.ALEOfficialCommit)
	}
	paths := []string{"selected_tasks/full.txt", "ale_run", "configs", "tasks", "pyproject.toml", "uv.lock"}
	statusArgs := append([]string{"status", "--porcelain", "--untracked-files=all", "--"}, paths...)
	status, err := runner.Output(ctx, root, "git", statusArgs...)
	if err != nil {
		return cliError(reasonALECheckoutAuthority, "inspect upstream tree: %v", err)
	}
	if len(bytes.TrimSpace(status)) != 0 {
		return cliError(reasonALECheckoutAuthority, "upstream benchmark/config/task tree has tracked or untracked drift")
	}
	flagArgs := append([]string{"ls-files", "-v", "--"}, paths...)
	flags, err := runner.Output(ctx, root, "git", flagArgs...)
	if err != nil {
		return cliError(reasonALECheckoutAuthority, "inspect upstream index flags: %v", err)
	}
	for _, line := range strings.Split(string(flags), "\n") {
		if line == "" {
			continue
		}
		marker := rune(line[0])
		if marker == 'S' || unicode.IsLower(marker) {
			return cliError(reasonALECheckoutAuthority, "upstream index hides changes via skip-worktree/assume-unchanged: %s", line)
		}
	}
	return nil
}

func verifyCommittedFile(ctx context.Context, root, relative string, body []byte, runner aleCommandRunner) error {
	committed, err := runner.Output(ctx, root, "git", "show", "HEAD:"+filepath.ToSlash(relative))
	if err != nil {
		return cliError(reasonALECheckoutAuthority, "selected path %q is not commit-tracked: %v", relative, err)
	}
	if !bytes.Equal(committed, body) {
		return cliError(reasonALECheckoutAuthority, "selected path %q bytes differ from pinned Git blob", relative)
	}
	return nil
}

func readPinnedCheckoutFile(root, relative string, max int64) (string, []byte, error) {
	clean := filepath.Clean(filepath.FromSlash(relative))
	if filepath.IsAbs(clean) || filepath.ToSlash(clean) != relative || relative == "." || strings.HasPrefix(clean, ".."+string(filepath.Separator)) {
		return "", nil, fmt.Errorf("checkout path %q must be canonical and relative", relative)
	}
	full := filepath.Join(root, clean)
	resolved, err := filepath.EvalSymlinks(full)
	if err != nil || !insidePath(root, resolved) {
		return "", nil, fmt.Errorf("checkout path %q escapes or is unreadable", relative)
	}
	info, err := os.Lstat(full)
	if err != nil || !info.Mode().IsRegular() || info.Size() < 0 || info.Size() > max {
		return "", nil, fmt.Errorf("checkout path %q must be an ordinary file no larger than %d bytes", relative, max)
	}
	body, err := os.ReadFile(full)
	if err != nil {
		return "", nil, err
	}
	return full, body, nil
}

func aleTaskSnapshot(raw []byte) (string, error) {
	var card struct {
		Snapshot   string `json:"snapshot"`
		VMCategory string `json:"vm_category"`
		VM         struct {
			Snapshot string `json:"snapshot"`
		} `json:"vm"`
	}
	dec := json.NewDecoder(bytes.NewReader(raw))
	if err := dec.Decode(&card); err != nil {
		return "", err
	}
	for _, value := range []string{card.VM.Snapshot, card.Snapshot, card.VMCategory} {
		if strings.TrimSpace(value) != "" {
			return value, nil
		}
	}
	return "", errors.New("snapshot identity is absent")
}

func runALEEvaluatorIngest(stdout, stderr io.Writer, argv []string) int {
	fs := flag.NewFlagSet("agenticbench ale ingest-evaluator", flag.ContinueOnError)
	fs.SetOutput(stderr)
	root := fs.String("root", "", "evaluator evidence root")
	manifest := fs.String("manifest", "", "existing evaluator-evidence manifest")
	if err := fs.Parse(argv); err != nil || fs.NArg() != 0 || *root == "" || *manifest == "" {
		fmt.Fprintln(stderr, "usage: agenticbench ale ingest-evaluator --root DIR --manifest FILE")
		return 2
	}
	report, err := bench.LoadALEEvaluation(*root, *manifest)
	if err != nil {
		fmt.Fprintf(stderr, "agenticbench ale ingest-evaluator: %v\n", err)
		return 1
	}
	encoder := json.NewEncoder(stdout)
	encoder.SetIndent("", "  ")
	if err := encoder.Encode(report); err != nil {
		fmt.Fprintf(stderr, "agenticbench ale ingest-evaluator: %v\n", err)
		return 1
	}
	return 0
}

func writeExclusiveJSON(path string, value any, mode os.FileMode) error {
	body, err := json.MarshalIndent(value, "", "  ")
	if err != nil {
		return err
	}
	return writeExclusive(path, append(body, '\n'), mode)
}

func writeExclusive(path string, body []byte, mode os.FileMode) error {
	file, err := os.OpenFile(path, os.O_WRONLY|os.O_CREATE|os.O_EXCL, mode)
	if err != nil {
		return fmt.Errorf("exclusive create %s: %w", path, err)
	}
	if _, err := file.Write(body); err != nil {
		_ = file.Close()
		return err
	}
	return file.Close()
}

func fileEvidence(path string, body []byte) aleFileEvidence {
	digest := sha256.Sum256(body)
	return aleFileEvidence{Path: filepath.ToSlash(path), SHA256: hex.EncodeToString(digest[:])}
}

func insidePath(root, candidate string) bool {
	relative, err := filepath.Rel(root, candidate)
	return err == nil && relative != ".." && !strings.HasPrefix(relative, ".."+string(filepath.Separator))
}

func samePath(left, right string) bool {
	return strings.EqualFold(filepath.Clean(left), filepath.Clean(right))
}

func cliError(reason, format string, args ...any) *aleCLIError {
	return &aleCLIError{Reason: reason, Detail: fmt.Sprintf(format, args...)}
}
