package main

import (
	"bytes"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"os"

	"github.com/anthony-chaudhary/fak/internal/providerjobaccounting"
)

// defaultProviderJobAccountingFile is the committed GPT-5.6-SOL API ledger
// fixture; the verb validates it out of the box when run from the repo root.
const defaultProviderJobAccountingFile = "docs/standards/fixtures/provider-job-accounting-gpt56-sol-api.jsonl"

// cmdProviderJobAccounting is the production entry point for
// internal/providerjobaccounting (flow ticket
// debtwave2-internal-providerjobaccounting): validate a provider-job
// accounting ledger JSONL against the closed docs/standards #9575 contract.
func cmdProviderJobAccounting(argv []string) {
	os.Exit(runProviderJobAccounting(os.Stdout, os.Stderr, argv))
}

func runProviderJobAccounting(stdout, stderr io.Writer, argv []string) int {
	fs := flag.NewFlagSet("providerjobaccounting", flag.ContinueOnError)
	fs.SetOutput(stderr)
	file := fs.String("file", defaultProviderJobAccountingFile, "path to a provider-job-accounting ledger JSONL file (relative to the working directory)")
	asJSON := fs.Bool("json", false, "emit the validation report as indented JSON")

	if rc, ok := parseFlagsOrHelp(fs, argv); !ok {
		return rc
	}

	data, err := os.ReadFile(*file)
	if err != nil {
		fmt.Fprintf(stderr, "fak providerjobaccounting: read %s: %v\n", *file, err)
		return 1
	}
	records, err := providerjobaccounting.ReadLedger(bytes.NewReader(data))
	if err != nil {
		fmt.Fprintf(stderr, "fak providerjobaccounting: %v\n", err)
		return 1
	}
	verdictErr := providerjobaccounting.ValidateLedger(records)

	report := struct {
		File    string `json:"file"`
		Schema  string `json:"schema"`
		Issue   string `json:"issue"`
		Records int    `json:"records"`
		Valid   bool   `json:"valid"`
		Error   string `json:"error,omitempty"`
	}{
		File:    *file,
		Schema:  providerjobaccounting.SchemaName,
		Issue:   providerjobaccounting.IssueID,
		Records: len(records),
		Valid:   verdictErr == nil,
	}
	if verdictErr != nil {
		report.Error = verdictErr.Error()
	}

	if *asJSON {
		out, encErr := json.MarshalIndent(report, "", "  ")
		if encErr != nil {
			fmt.Fprintf(stderr, "fak providerjobaccounting: encode json: %v\n", encErr)
			return 1
		}
		fmt.Fprintln(stdout, string(out))
	} else if verdictErr == nil {
		fmt.Fprintf(stdout, "PASS records=%d schema=%s issue=%s\n", len(records), providerjobaccounting.SchemaName, providerjobaccounting.IssueID)
	} else {
		fmt.Fprintf(stderr, "FAIL %v\n", verdictErr)
	}
	if verdictErr != nil {
		return 1
	}
	return 0
}
