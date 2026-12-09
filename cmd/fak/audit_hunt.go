package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"io/fs"
	"os"
	"path/filepath"
	"strings"

	"github.com/anthony-chaudhary/fak/pkg/injectionhunt"
)

func cmdAuditHunt(args []string) {
	os.Exit(runAuditHunt(os.Stdout, os.Stderr, args))
}

func runAuditHunt(stdout, stderr io.Writer, argv []string) int {
	fs := flag.NewFlagSet("audit hunt", flag.ContinueOnError)
	fs.SetOutput(stderr)
	asJSON := fs.Bool("json", false, "emit machine-readable JSON report")
	strict := fs.Bool("strict", false, "treat downgraded paths (tests, scanner rules, docs) as blocking")
	severityStr := fs.String("severity", "", "minimum finding severity (low, medium, high, critical)")
	categoryStr := fs.String("category", "", "comma-separated categories (unicode, prompt_injection, agent_tamper)")
	var transcripts multiFlag
	fs.Var(&transcripts, "transcripts", "path to JSONL transcript file or directory to scan (repeatable)")
	commits := fs.Int("commits", 0, "also scan last N git commits per target root")
	failOnStr := fs.String("fail-on", string(injectionhunt.SeverityHigh), "minimum blocking severity to exit 1 (low, medium, high, critical)")
	includeDowngraded := fs.Bool("include-downgraded", false, "include downgraded findings in output")
	maxFindings := fs.Int("max-findings", 0, "maximum findings to collect (0 = unlimited)")
	fs.Usage = func() {
		fmt.Fprintln(stderr, "usage: fak audit hunt [--json] [--strict] [--severity SEV] [--category CAT] [--transcripts PATH] [--commits N] [--fail-on SEV] [--include-downgraded] [--max-findings N] [PATH ...]")
	}
	if !parseFlags(fs, argv) {
		return 2
	}

	var opts injectionhunt.Options
	opts.Strict = *strict
	opts.IncludeDowngraded = *includeDowngraded
	opts.MaxFindings = *maxFindings

	if *severityStr != "" {
		sev, err := injectionhunt.ParseSeverity(*severityStr)
		if err != nil {
			fmt.Fprintf(stderr, "fak audit hunt: --severity: %v\n", err)
			return 2
		}
		opts.MinSeverity = sev
	}

	failOn, err := injectionhunt.ParseSeverity(*failOnStr)
	if err != nil {
		fmt.Fprintf(stderr, "fak audit hunt: --fail-on: %v\n", err)
		return 2
	}

	if *categoryStr != "" {
		for _, part := range strings.Split(*categoryStr, ",") {
			part = strings.TrimSpace(part)
			if part == "" {
				continue
			}
			cat, err := injectionhunt.ParseCategory(part)
			if err != nil {
				fmt.Fprintf(stderr, "fak audit hunt: --category: %v\n", err)
				return 2
			}
			opts.Categories = append(opts.Categories, cat)
		}
	}

	targets := fs.Args()
	if len(targets) == 0 && len(transcripts) == 0 {
		targets = []string{"."}
	}

	var reports []*injectionhunt.Report
	for _, target := range targets {
		rep, err := injectionhunt.ScanDir(target, opts)
		if err != nil {
			fmt.Fprintf(stderr, "fak audit hunt: scan %s: %v\n", target, err)
			return 2
		}
		reports = append(reports, rep)
		if *commits > 0 {
			gitRoot := target
			if info, statErr := os.Stat(target); statErr == nil && !info.IsDir() {
				gitRoot = filepath.Dir(target)
			}
			creport, err := injectionhunt.ScanGitCommits(gitRoot, *commits, opts)
			if err != nil {
				fmt.Fprintf(stderr, "fak audit hunt: git commits %s: %v\n", target, err)
				return 2
			}
			reports = append(reports, creport)
		}
	}

	for _, tp := range transcripts {
		tReports, err := scanTranscriptTarget(tp, opts)
		if err != nil {
			fmt.Fprintf(stderr, "fak audit hunt: transcripts %s: %v\n", tp, err)
			return 2
		}
		reports = append(reports, tReports...)
	}

	rootLabel := "."
	if len(targets) > 0 {
		rootLabel = strings.Join(targets, ",")
	} else if len(transcripts) > 0 {
		rootLabel = strings.Join(transcripts, ",")
	}
	merged := injectionhunt.MergeReports(rootLabel, reports...)
	if opts.MaxFindings > 0 && len(merged.Findings) > opts.MaxFindings {
		merged.Findings = merged.Findings[:opts.MaxFindings]
	}

	if *asJSON {
		enc := json.NewEncoder(stdout)
		enc.SetIndent("", "  ")
		if err := enc.Encode(merged); err != nil {
			fmt.Fprintf(stderr, "fak audit hunt: encode json: %v\n", err)
			return 2
		}
	} else {
		renderAuditHuntText(stdout, merged)
	}

	for _, f := range merged.Findings {
		if f.Blocking && f.Severity.Rank() >= failOn.Rank() {
			return 1
		}
	}
	return 0
}

func scanTranscriptTarget(path string, opts injectionhunt.Options) ([]*injectionhunt.Report, error) {
	info, err := os.Stat(path)
	if err != nil {
		return nil, err
	}
	if !info.IsDir() {
		rep, err := injectionhunt.ScanTranscript(path, opts)
		if err != nil {
			return nil, err
		}
		return []*injectionhunt.Report{rep}, nil
	}
	var out []*injectionhunt.Report
	err = filepath.WalkDir(path, func(p string, d fs.DirEntry, walkErr error) error {
		if walkErr != nil {
			return walkErr
		}
		if d.IsDir() || !d.Type().IsRegular() {
			return nil
		}
		if !strings.HasSuffix(strings.ToLower(d.Name()), ".jsonl") {
			return nil
		}
		rep, err := injectionhunt.ScanTranscript(p, opts)
		if err != nil {
			return err
		}
		out = append(out, rep)
		return nil
	})
	if err != nil {
		return nil, err
	}
	return out, nil
}

func renderAuditHuntText(w io.Writer, rep *injectionhunt.Report) {
	for _, f := range rep.Findings {
		tag := "blocking"
		if f.Downgraded && !f.Blocking {
			tag = "downgraded"
		}
		fmt.Fprintf(w, "[%s] %s %s:%d:%d (%s, %s) %s\n",
			strings.ToUpper(string(f.Severity)), f.RuleID, f.File, f.Line, f.Column, f.Category, tag, f.Match)
	}
	fmt.Fprintf(w, "fak audit hunt: files=%d commits=%d transcripts=%d findings=%d blocking=%d duration_ms=%d\n",
		rep.ScannedFiles, rep.ScannedCommits, rep.ScannedTranscripts, len(rep.Findings), rep.BlockingFindings, rep.DurationMS)
}
