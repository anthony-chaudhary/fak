package main

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"os"

	"github.com/anthony-chaudhary/fak/internal/eval/swarmedit"
)

func cmdEvalSwarmEdit(args []string) {
	os.Exit(runEvalSwarmEdit(os.Stdout, os.Stderr, args))
}

func runEvalSwarmEdit(stdout, stderr io.Writer, argv []string) int {
	fs := flag.NewFlagSet("fak internal eval swarm-edit", flag.ContinueOnError)
	fs.SetOutput(stderr)
	concurrency := fs.Int("concurrency", swarmedit.DefaultConcurrency, "concurrent file edits (1..128)")
	model := fs.String("model", swarmedit.DefaultModel, "model identifier")
	harness := fs.String("harness", swarmedit.DefaultHarness, "harness identifier")
	endpoint := fs.String("endpoint", "", "optional OpenAI-compatible HTTP endpoint")
	asJSON := fs.Bool("json", false, "emit only the JSON receipt on stdout")
	if !parseFlags(fs, argv) {
		return 2
	}

	rec, err := swarmedit.Run(context.Background(), swarmedit.Config{
		Concurrency: *concurrency,
		Model:       *model,
		Harness:     *harness,
		Endpoint:    *endpoint,
	})
	if err != nil {
		fmt.Fprintf(stderr, "fak eval swarm-edit: %v\n", err)
		return 1
	}

	jb, err := json.MarshalIndent(rec, "", "  ")
	if err != nil {
		fmt.Fprintf(stderr, "fak eval swarm-edit: marshal: %v\n", err)
		return 1
	}
	fmt.Fprintln(stdout, string(jb))
	if !*asJSON {
		fmt.Fprintf(stderr, "swarm-edit C=%d model=%s evidence=%s passed=%d/%d elapsed_ms=%.1f\n",
			rec.Concurrency, rec.Model, rec.Evidence, rec.EditsPassed, rec.EditsAttempted, rec.ElapsedMS)
	}
	if !rec.PostEditTestPassed || rec.EditsPassed != rec.EditsAttempted {
		return 1
	}
	if rec.Evidence == "http_response" && rec.OutputTokens == 0 {
		fmt.Fprintln(stderr, "swarm-edit: HTTP output-token usage unavailable for the completed cohort")
		return 1
	}
	return 0
}
