package agentbench

import (
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/anthony-chaudhary/fak/internal/agentbench/taskrun"
)

const taskRunUsage = "usage: fak bench agent task-run --harness opencode --manifest FILE --endpoint URL --model ID --out DIR [--concurrency 1] [--task-timeout 5m] [--policy FILE] [--opencode-bin PATH]\n       fak bench agent task-run verify --receipt FILE --manifest FILE"

type taskRunOptions struct {
	harness, manifest, endpoint, model, out, policy, opencodeBin string
	concurrency                                                  int
	timeout                                                      time.Duration
}

func parseTaskRunOptions(stderr io.Writer, args []string) (taskRunOptions, error) {
	var o taskRunOptions
	fs := flag.NewFlagSet("task-run", flag.ContinueOnError)
	fs.SetOutput(stderr)
	fs.StringVar(&o.harness, "harness", "", "external harness (opencode)")
	fs.StringVar(&o.manifest, "manifest", "", "frozen six-task manifest")
	fs.StringVar(&o.endpoint, "endpoint", "", "OpenAI-compatible base URL ending in /v1")
	fs.StringVar(&o.model, "model", "", "model id")
	fs.StringVar(&o.out, "out", "", "output directory")
	fs.StringVar(&o.policy, "policy", "", "guard capability-floor policy file")
	fs.StringVar(&o.opencodeBin, "opencode-bin", "", "OpenCode executable")
	fs.IntVar(&o.concurrency, "concurrency", 1, "tasks at a time (must be 1)")
	fs.DurationVar(&o.timeout, "task-timeout", 5*time.Minute, "per-task wall-clock bound")
	if err := fs.Parse(args); err != nil {
		return o, err
	}
	if fs.NArg() != 0 {
		return o, errors.New("unexpected positional arguments")
	}
	switch {
	case o.harness != taskrun.HarnessOpenCode:
		return o, fmt.Errorf("--harness must be %q", taskrun.HarnessOpenCode)
	case o.manifest == "" || strings.TrimSpace(o.endpoint) == "" || strings.TrimSpace(o.model) == "" || o.out == "":
		return o, errors.New("--manifest, --endpoint, --model and --out are required")
	case o.concurrency != 1:
		return o, errors.New("--concurrency must be 1")
	case o.timeout <= 0:
		return o, errors.New("--task-timeout must be positive")
	}
	return o, nil
}

// runTaskRunCLI wires `fak bench agent task-run [verify]`: sealed coding tasks
// through guarded OpenCode, and the offline model-free verifier for its output.
func runTaskRunCLI(ctx context.Context, stdout, stderr io.Writer, args []string) int {
	if len(args) > 0 && args[0] == "verify" {
		return runTaskRunVerifyCLI(ctx, stdout, stderr, args[1:])
	}
	opts, err := parseTaskRunOptions(stderr, args)
	if err != nil {
		if !errors.Is(err, flag.ErrHelp) {
			fmt.Fprintf(stderr, "agentbench: task-run: %v\n%s\n", err, taskRunUsage)
		}
		return 2
	}
	manifest, digest, err := taskrun.LoadManifest(opts.manifest)
	if err != nil {
		fmt.Fprintf(stderr, "agentbench: task-run: %v\n", err)
		return 2
	}
	executable, err := os.Executable()
	if err != nil {
		fmt.Fprintf(stderr, "agentbench: task-run: executable: %v\n", err)
		return 1
	}
	receipt, err := taskrun.Run(ctx, taskrun.Options{
		Executable: executable, Endpoint: strings.TrimSuffix(opts.endpoint, "/chat/completions"), Model: opts.model, OutDir: opts.out,
		Concurrency: opts.concurrency, Harness: taskrun.HarnessOpenCode, Manifest: &manifest, ManifestSHA256: digest,
		Policy: opts.policy, OpenCodeBin: opts.opencodeBin, TaskTimeout: opts.timeout,
	})
	if err != nil {
		fmt.Fprintf(stderr, "agentbench: task-run: %v\n", err)
		return 1
	}
	if err := json.NewEncoder(stdout).Encode(receipt); err != nil {
		return 1
	}
	if receipt.Aggregate.Accepted != len(receipt.Tasks) {
		fmt.Fprintf(stderr, "agentbench: task-run: accepted %d of %d tasks\n", receipt.Aggregate.Accepted, len(receipt.Tasks))
		return 1
	}
	return 0
}

func runTaskRunVerifyCLI(ctx context.Context, stdout, stderr io.Writer, args []string) int {
	fs := flag.NewFlagSet("task-run verify", flag.ContinueOnError)
	fs.SetOutput(stderr)
	receipt := fs.String("receipt", "", "receipt.json written by task-run")
	manifest := fs.String("manifest", "", "frozen six-task manifest")
	if err := fs.Parse(args); err != nil {
		return 2
	}
	if *receipt == "" || *manifest == "" || fs.NArg() != 0 {
		fmt.Fprintln(stderr, taskRunUsage)
		return 2
	}
	report := taskrun.VerifyReceipt(ctx, filepath.Clean(*receipt), *manifest)
	if err := json.NewEncoder(stdout).Encode(report); err != nil {
		return 1
	}
	if !report.OK {
		fmt.Fprintf(stderr, "agentbench: task-run verify: FAILED %s\n", report.Error)
		return 1
	}
	return 0
}
