package main

import (
	"flag"
	"fmt"
	"io"
	"os"
	"os/exec"

	"github.com/anthony-chaudhary/fak/internal/trajctl"
	"github.com/anthony-chaudhary/fak/pkg/sysproc"
)

func runTrajctlWatermark(stdout, stderr io.Writer, argv []string) int {
	fs := flag.NewFlagSet("fak trajctl watermark", flag.ContinueOnError)
	fs.SetOutput(stderr)
	objective := fs.String("objective", "", "objective id to inspect (default: worst-first across all open objectives)")
	ledger := fs.String("ledger", "", "ledger path override (default: <root>/"+trajctl.DefaultLedgerRel+")")
	failOnReg := fs.Bool("fail-on-regression", false, "exit 3 if any objective regressed below its peak")
	asJSON := fs.Bool("json", false, "emit the pinned "+trajctl.WatermarkSchema+" report as JSON")
	if code, done := parseFlagsRejectArgs(fs, argv, stderr); done {
		return code
	}

	path := trajctlLedgerPath(*ledger)
	st := trajctl.Fold(trajctl.ReadLedgerFile(path))

	var rep trajctl.WatermarkReport
	if *objective != "" {
		hwm, ok := st.HighWaterMark(*objective)
		if !ok {
			fmt.Fprintf(stderr, "fak trajctl watermark: unknown objective %q\n", *objective)
			return 1
		}
		rep = trajctl.WatermarkReport{
			Schema:     trajctl.WatermarkSchema,
			Objectives: []trajctl.HighWaterMark{hwm},
		}
	} else {
		rep = st.HighWaterMarks()
	}

	anyRegressed := false
	for _, hwm := range rep.Objectives {
		if hwm.Regressed {
			anyRegressed = true
			break
		}
	}

	if *asJSON {
		if code := trajctlEmitJSON(stdout, stderr, rep); code != 0 {
			return code
		}
	} else if len(rep.Objectives) == 0 {
		fmt.Fprintf(stdout, "no open objectives in %s\n", path)
	} else {
		for _, hwm := range rep.Objectives {
			sha := hwm.PeakCommitSHA
			if sha == "" {
				sha = "-"
			}
			fmt.Fprintf(stdout, "%-24s peak=%.2f latest=%.2f reg=%.2f dips=%d regressed=%v rollback=%v peak_sha=%s\n",
				hwm.ObjectiveID, hwm.PeakValue, hwm.LatestValue, hwm.Regression, hwm.TransientDips,
				hwm.Regressed, hwm.RollbackRecommended, sha)
		}
	}

	if *failOnReg && anyRegressed {
		return 3
	}
	return 0
}

func runTrajctlTamperCheck(stdout, stderr io.Writer, argv []string) int {
	fs := flag.NewFlagSet("fak trajctl tamper-check", flag.ContinueOnError)
	fs.SetOutput(stderr)
	diffFile := fs.String("diff", "", "unified diff file to inspect")
	fromStdin := fs.Bool("stdin", false, "read unified diff from stdin")
	staged := fs.Bool("staged", false, "inspect `git diff --cached` instead of working-tree `git diff`")
	asJSON := fs.Bool("json", false, "emit the pinned "+trajctl.TamperSchema+" report as JSON")
	if code, done := parseFlagsRejectArgs(fs, argv, stderr); done {
		return code
	}

	sources := 0
	if *diffFile != "" {
		sources++
	}
	if *fromStdin {
		sources++
	}
	if *staged {
		sources++
	}
	if sources > 1 {
		fmt.Fprintln(stderr, "fak trajctl tamper-check: --diff, --stdin, and --staged are mutually exclusive")
		return 2
	}

	var diffBytes []byte
	var err error
	switch {
	case *diffFile != "":
		diffBytes, err = os.ReadFile(*diffFile)
	case *fromStdin:
		diffBytes, err = io.ReadAll(os.Stdin)
	default:
		args := []string{"diff"}
		if *staged {
			args = append(args, "--cached")
		}
		cmd := exec.Command("git", args...)
		sysproc.ConfigureBackground(cmd)
		diffBytes, err = cmd.Output()
	}
	if err != nil {
		fmt.Fprintf(stderr, "fak trajctl tamper-check: read diff: %v\n", err)
		return 1
	}

	rep := trajctl.AnalyzeDiffForTestTampering(string(diffBytes))
	if *asJSON {
		if code := trajctlEmitJSON(stdout, stderr, rep); code != 0 {
			return code
		}
	} else if rep.Clean {
		fmt.Fprintln(stdout, "tamper-check: CLEAN (0 findings)")
	} else {
		for _, f := range rep.Findings {
			fmt.Fprintf(stdout, "%s: %s:%d [%s] %s\n", f.Kind, f.File, f.Line, f.Rule, f.Snippet)
		}
	}

	if !rep.Clean {
		return 3
	}
	return 0
}
