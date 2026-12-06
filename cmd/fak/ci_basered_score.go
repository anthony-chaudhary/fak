package main

import (
	"bufio"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"os"
	"strings"

	"github.com/anthony-chaudhary/fak/internal/releasestatus"
)

func cmdCIBaseRedDiagnosisScore(argv []string) {
	os.Exit(runCIBaseRedDiagnosisScore(os.Stdout, os.Stderr, argv))
}

func runCIBaseRedDiagnosisScore(stdout, stderr io.Writer, argv []string) int {
	fs := flag.NewFlagSet("ci-base-red-diagnosis", flag.ContinueOnError)
	fs.SetOutput(stderr)
	asJSON := fs.Bool("json", false, "emit JSON scorecard")
	ledgerPath := fs.String("ledger", "", "optional JSONL ledger of CIDiagnosis records")
	if err := fs.Parse(argv); err != nil {
		return 2
	}
	w, err := loadCIBaseRedWitness(*ledgerPath)
	if err != nil {
		fmt.Fprintf(stderr, "fak score ci-base-red-diagnosis: %v\n", err)
		return 2
	}
	if w.Samples == 0 {
		fmt.Fprintln(stderr, "fak score ci-base-red-diagnosis: cold corpus (no --ledger provided; 0 CI_BASE_RED samples)")
	}
	payload := releasestatus.ScoreCIBaseRedDiagnosis(w)
	if *asJSON {
		enc := json.NewEncoder(stdout)
		enc.SetIndent("", "  ")
		if err := enc.Encode(payload); err != nil {
			fmt.Fprintf(stderr, "fak score ci-base-red-diagnosis: %v\n", err)
			return 2
		}
	} else {
		fmt.Fprintf(stdout, "%s: %s\n", payload.Verdict, payload.Finding)
	}
	if !payload.OK {
		return 1
	}
	return 0
}

func loadCIBaseRedWitness(ledgerPath string) (releasestatus.CIBaseRedWitness, error) {
	if strings.TrimSpace(ledgerPath) == "" {
		return releasestatus.CIBaseRedWitness{}, nil
	}
	f, err := os.Open(ledgerPath)
	if err != nil {
		return releasestatus.CIBaseRedWitness{}, err
	}
	defer f.Close()
	var w releasestatus.CIBaseRedWitness
	scanner := bufio.NewScanner(f)
	for scanner.Scan() {
		line := strings.TrimSpace(scanner.Text())
		if line == "" {
			continue
		}
		var d releasestatus.CIDiagnosis
		if err := json.Unmarshal([]byte(line), &d); err != nil {
			return releasestatus.CIBaseRedWitness{}, err
		}
		w.Samples++
		switch d.Status {
		case "diagnosed":
			w.Diagnosed++
			if d.Action == "" || ((d.Action == "fix_ci" || d.Action == "fix_ci_test") && len(d.Reproducer) == 0 && len(d.WorkUnits) == 0) {
				w.UnverifiedFixes = append(w.UnverifiedFixes, fmt.Sprintf("run-%d", d.Run.DatabaseID))
			}
		case "unavailable":
			w.Unavailable = append(w.Unavailable, fmt.Sprintf("run-%d", d.Run.DatabaseID))
		default:
			w.DriftedRuns = append(w.DriftedRuns, fmt.Sprintf("run-%d:%s", d.Run.DatabaseID, d.Status))
		}
	}
	if err := scanner.Err(); err != nil {
		return releasestatus.CIBaseRedWitness{}, err
	}
	return w, nil
}
