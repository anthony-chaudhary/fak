package main

import (
	"flag"
	"fmt"
	"io"
	"os"

	"github.com/anthony-chaudhary/fak/internal/docappeal"
)

func cmdDocAppealScore(argv []string) { os.Exit(runDocAppealScore(os.Stdout, os.Stderr, argv)) }

func runDocAppealScore(stdout, stderr io.Writer, argv []string) int {
	fs := flag.NewFlagSet("fak score doc-appeal", flag.ContinueOnError)
	fs.SetOutput(stderr)
	workspace := fs.String("workspace", "", "workspace root (default: repo root)")
	target := fs.String("target", docappeal.DefaultTargetRel, "doc to score, repo-relative")
	asJSON := fs.Bool("json", false, "emit machine-readable JSON")
	asMarkdown := fs.Bool("markdown", false, "emit the snapshot markdown body")
	stamp := fs.String("stamp", "", "date stamp for the markdown header")
	strict := fs.Bool("strict", false, "exit non-zero when appeal_debt > 0 (default: advisory exit 0)")
	if !parseFlags(fs, argv) {
		return 2
	}
	root := *workspace
	if root == "" {
		root = repoRoot()
	}
	payload := docappeal.Collect(root, *target)
	switch {
	case *asJSON:
		if err := writeIndentedJSON(stdout, payload); err != nil {
			fmt.Fprintf(stderr, "fak score doc-appeal: %v\n", err)
			return 2
		}
	case *asMarkdown:
		fmt.Fprintln(stdout, docappeal.RenderMarkdown(payload, *stamp))
	default:
		fmt.Fprintln(stdout, docappeal.Render(payload))
	}
	if payload.Verdict == "AUDIT_ERROR" {
		return 1
	}
	if *strict && !payload.OK {
		return 1
	}
	return 0
}
