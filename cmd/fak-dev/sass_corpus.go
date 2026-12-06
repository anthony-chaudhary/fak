package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"sort"
	"strings"

	"github.com/anthony-chaudhary/fak/internal/compute/sasscorpus"
)

const sassCorpusUsage = `Usage: fak-dev sass-corpus <summary|query|show|check> [flags]

Query and validate the structured SASS, cubin, PTX-to-SASS, and cross-vendor ISA corpus
(docs/data/sass/ or embedded fallback).

Subcommands:
  summary             Show dataset totals, expansion factor, and axis/provenance counts
  query <term>        Search across kernel, climb, lowering, microarch, and cross-vendor tables
  show <id>           Print one exact dataset record by ID
  check               Validate SHA-256 hashes, schemas, unique IDs, and cubin/control-word invariants

Flags:
  --root PATH         Optional repo root containing docs/data/sass (auto-discovers from cwd; falls back to embedded)
  --axis AXIS         Filter query: all | kernels | climb_pairs | lowering | microarch | cross_vendor
  --backend BACKEND   Filter query by backend (cuda, metal, cpu_amd64, cpu_arm64, rocm_gfx1151)
  --provenance TAG    Filter query by provenance_tag (measured, source, derived)
  --limit N           Maximum matches to return (default 25)
  --json              Emit machine-readable JSON output`

func runSassCorpus(stdout, stderr io.Writer, argv []string) int {
	if len(argv) == 0 || argv[0] == "-h" || argv[0] == "--help" {
		fmt.Fprintln(stdout, sassCorpusUsage)
		return 0
	}
	sub := argv[0]
	rest := argv[1:]
	fs := flag.NewFlagSet("sass-corpus", flag.ContinueOnError)
	fs.SetOutput(stderr)
	var root, axis, backend, prov string
	var limit int
	var asJSON bool
	fs.StringVar(&root, "root", "", "")
	fs.StringVar(&axis, "axis", "all", "")
	fs.StringVar(&backend, "backend", "", "")
	fs.StringVar(&prov, "provenance", "", "")
	fs.IntVar(&limit, "limit", 25, "")
	fs.BoolVar(&asJSON, "json", false, "")

	flagsFirst, pos := splitSassFlagsAndPos(rest)
	if err := fs.Parse(flagsFirst); err != nil {
		fmt.Fprintln(stderr, sassCorpusUsage)
		return 2
	}
	pos = append(pos, fs.Args()...)

	corpus, sourceLabel, err := loadSassCorpusForCLI(root)
	if err != nil {
		fmt.Fprintf(stderr, "sass-corpus: %v\n", err)
		return 2
	}

	switch sub {
	case "summary":
		sum := corpus.Summary()
		if asJSON {
			writeSassJSON(stdout, map[string]any{"source": sourceLabel, "summary": sum})
			return 0
		}
		fmt.Fprintf(stdout, "source: %s\ntotal_records: %d (baseline=%d, %.2fx)\nhw_pending_captures: %d\n",
			sourceLabel, sum.TotalRecords, sum.BaselineRecords, sum.ExpansionFactor, sum.HWPendingCaptures)
		keys := make([]string, 0, len(sum.AxisCounts))
		for k := range sum.AxisCounts {
			keys = append(keys, k)
		}
		sort.Strings(keys)
		for _, k := range keys {
			fmt.Fprintf(stdout, "  %-14s %d\n", k, sum.AxisCounts[k])
		}
		return 0

	case "query":
		term := strings.Join(pos, " ")
		res := corpus.Query(sasscorpus.QueryOptions{
			Term: term, Axis: axis, Backend: backend, Provenance: prov, Limit: limit,
		})
		if asJSON {
			writeSassJSON(stdout, res)
			return 0
		}
		fmt.Fprintf(stdout, "hits: %d (showing %d)\n", res.TotalHits, res.Returned)
		for _, m := range res.Matches {
			fmt.Fprintf(stdout, "  [%s] %-42s (%s, %s) %s\n", m.Axis, m.ID, m.BackendOrScope, m.ProvenanceTag, m.SourceRef)
		}
		return 0

	case "show":
		if len(pos) != 1 || strings.TrimSpace(pos[0]) == "" {
			fmt.Fprintln(stderr, "sass-corpus show requires <id>")
			return 2
		}
		rec, ax, ok := corpus.Show(pos[0])
		if !ok {
			fmt.Fprintf(stderr, "sass-corpus show: unknown id %q\n", pos[0])
			return 1
		}
		if asJSON {
			writeSassJSON(stdout, map[string]any{"axis": ax, "record": rec})
			return 0
		}
		writeSassJSON(stdout, rec)
		return 0

	case "check":
		issues := corpus.Validate()
		sum := corpus.Summary()
		ok := len(issues) == 0 && sum.TotalRecords >= sum.BaselineRecords*10
		if asJSON {
			writeSassJSON(stdout, map[string]any{
				"schema":        "fak.sass-corpus-check/1",
				"source":        sourceLabel,
				"ok":            ok,
				"total_records": sum.TotalRecords,
				"issues":        issues,
			})
		} else if ok {
			fmt.Fprintf(stdout, "OK (%s): %d records validated (%.2fx baseline)\n", sourceLabel, sum.TotalRecords, sum.ExpansionFactor)
		} else {
			fmt.Fprintf(stderr, "FAIL (%s): %d issues\n", sourceLabel, len(issues))
			for _, iss := range issues {
				fmt.Fprintf(stderr, "  %s: %s\n", iss.Rule, iss.Detail)
			}
		}
		if !ok {
			return 1
		}
		return 0

	default:
		fmt.Fprintf(stderr, "sass-corpus: unknown subcommand %q\n%s\n", sub, sassCorpusUsage)
		return 2
	}
}

func splitSassFlagsAndPos(argv []string) (flags, pos []string) {
	valueFlags := map[string]bool{"--root": true, "-root": true, "--axis": true, "-axis": true, "--backend": true, "-backend": true, "--provenance": true, "-provenance": true, "--limit": true, "-limit": true}
	for i := 0; i < len(argv); i++ {
		arg := argv[i]
		if strings.HasPrefix(arg, "-") {
			flags = append(flags, arg)
			if valueFlags[arg] && i+1 < len(argv) {
				i++
				flags = append(flags, argv[i])
			}
			continue
		}
		pos = append(pos, arg)
	}
	return flags, pos
}

func loadSassCorpusForCLI(root string) (*sasscorpus.Corpus, string, error) {
	if strings.TrimSpace(root) != "" {
		c, err := sasscorpus.LoadFromRoot(root)
		return c, filepath.ToSlash(filepath.Join(root, "docs", "data", "sass")), err
	}
	wd, err := os.Getwd()
	if err == nil {
		dir := wd
		for i := 0; i <= 8; i++ {
			cand := filepath.Join(dir, "docs", "data", "sass", "manifest.json")
			if _, statErr := os.Stat(cand); statErr == nil {
				c, loadErr := sasscorpus.LoadFromRoot(dir)
				return c, "docs/data/sass", loadErr
			}
			parent := filepath.Dir(dir)
			if parent == dir {
				break
			}
			dir = parent
		}
	}
	c, err := sasscorpus.LoadEmbedded()
	return c, "embedded", err
}

func writeSassJSON(w io.Writer, v any) {
	enc := json.NewEncoder(w)
	enc.SetEscapeHTML(false)
	enc.SetIndent("", "  ")
	_ = enc.Encode(v)
}
