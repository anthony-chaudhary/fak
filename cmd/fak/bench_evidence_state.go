package main

import (
	"bytes"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"slices"

	"github.com/anthony-chaudhary/fak/internal/bench"
)

const (
	benchEvidenceRequestSchema = "fak.bench-evidence-request/1"
	benchEvidenceRequestLimit  = 64 << 10
)

func runBenchEvidenceState(stdin io.Reader, stdout, stderr io.Writer, args []string) int {
	flags := flag.NewFlagSet("bench evidence-state", flag.ContinueOnError)
	flags.SetOutput(stderr)
	source := flags.String("in", "-", "fak.bench-evidence-request/1 JSON file, or - for stdin")
	if err := flags.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return 0
		}
		return 2
	}
	if flags.NArg() != 0 {
		fmt.Fprintln(stderr, "usage: fak bench evidence-state [-in FILE]")
		return 2
	}

	input := stdin
	if *source != "-" {
		file, err := os.Open(*source)
		if err != nil {
			fmt.Fprintln(stderr, "fak bench evidence-state:", err)
			return 2
		}
		defer file.Close()
		input = file
	}

	raw, err := io.ReadAll(io.LimitReader(input, benchEvidenceRequestLimit+1))
	if err != nil {
		fmt.Fprintln(stderr, "fak bench evidence-state:", err)
		return 2
	}
	if len(raw) > benchEvidenceRequestLimit {
		fmt.Fprintln(stderr, "fak bench evidence-state: request exceeds 64 KiB")
		return 2
	}
	request, err := decodeBenchEvidenceRequest(raw)
	if err != nil {
		fmt.Fprintln(stderr, "fak bench evidence-state:", err)
		return 2
	}

	receipt := bench.AssessEvidence(request)
	encoder := json.NewEncoder(stdout)
	encoder.SetIndent("", "  ")
	if err := encoder.Encode(receipt); err != nil {
		fmt.Fprintln(stderr, "fak bench evidence-state:", err)
		return 2
	}
	if !receipt.Accepted {
		return 1
	}
	return 0
}

func decodeBenchEvidenceRequest(raw []byte) (bench.EvidenceRequest, error) {
	if !profileLedgerUniqueJSON(raw) {
		return bench.EvidenceRequest{}, errors.New("expected one JSON object with unique field names")
	}
	var fields map[string]json.RawMessage
	if err := json.Unmarshal(raw, &fields); err != nil {
		return bench.EvidenceRequest{}, err
	}
	if err := checkBenchEvidenceFields(fields, []string{"schema", "metric", "target", "candidate"}, "baseline"); err != nil {
		return bench.EvidenceRequest{}, err
	}
	for _, field := range []string{"candidate", "baseline"} {
		if rawObservation, present := fields[field]; present {
			var observation map[string]json.RawMessage
			if err := json.Unmarshal(rawObservation, &observation); err != nil {
				return bench.EvidenceRequest{}, fmt.Errorf("%s: %w", field, err)
			}
			if err := checkBenchEvidenceFields(observation, []string{"successes", "samples", "counterexamples"}, "counterexample_ids"); err != nil {
				return bench.EvidenceRequest{}, fmt.Errorf("%s: %w", field, err)
			}
		}
	}
	var wire struct {
		Schema string `json:"schema"`
		bench.EvidenceRequest
	}
	if err := json.Unmarshal(raw, &wire); err != nil {
		return bench.EvidenceRequest{}, err
	}
	if wire.Schema != benchEvidenceRequestSchema {
		return bench.EvidenceRequest{}, fmt.Errorf("expected schema %q", benchEvidenceRequestSchema)
	}
	return wire.EvidenceRequest, nil
}

func checkBenchEvidenceFields(fields map[string]json.RawMessage, required []string, optional ...string) error {
	for _, name := range required {
		if _, present := fields[name]; !present {
			return fmt.Errorf("missing field %q", name)
		}
	}
	for name, raw := range fields {
		if !slices.Contains(required, name) && !slices.Contains(optional, name) {
			return fmt.Errorf("unknown field %q", name)
		}
		if bytes.Equal(bytes.TrimSpace(raw), []byte("null")) {
			return fmt.Errorf("field %q is null", name)
		}
	}
	return nil
}
