package main

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"io"

	"github.com/anthony-chaudhary/fak/internal/eval/agentswarm"
)

func runEvalAgentSwarm(stdout, stderr io.Writer, argv []string) int {
	fs := flag.NewFlagSet("fak ultracode swarm eval", flag.ContinueOnError)
	fs.SetOutput(stderr)
	model := fs.String("model", agentswarm.DefaultModel, "model identifier")
	harness := fs.String("harness", agentswarm.DefaultHarness, "harness identifier")
	asJSON := fs.Bool("json", false, "emit only the JSON receipt on stdout")
	if !parseFlags(fs, argv) {
		return 2
	}

	rec, err := agentswarm.Run(context.Background(), agentswarm.Config{
		Model:   *model,
		Harness: *harness,
	})
	if err != nil {
		fmt.Fprintf(stderr, "fak eval agent-swarm: %v\n", err)
		return 1
	}

	raw, err := json.MarshalIndent(rec, "", "  ")
	if err != nil {
		fmt.Fprintf(stderr, "fak eval agent-swarm: marshal: %v\n", err)
		return 1
	}
	if !*asJSON {
		fmt.Fprintf(stderr, "agent-swarm model=%s passed=%d/%d elapsed_ms=%.1f\n",
			rec.Model, rec.Passed, rec.Total, rec.ElapsedMS)
	}
	fmt.Fprintln(stdout, string(raw))
	if !rec.AllPassed {
		return 1
	}
	return 0
}
