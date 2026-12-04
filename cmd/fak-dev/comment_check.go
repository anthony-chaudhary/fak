package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"os"

	"github.com/anthony-chaudhary/fak/pkg/commentgate"
)

func runCommentCheck(stdout, stderr io.Writer, argv []string) int {
	fs := flag.NewFlagSet("comment-check", flag.ContinueOnError)
	fs.SetOutput(stderr)
	staged := fs.Bool("staged", false, "check staged Go files")
	root := fs.String("root", ".", "repository root directory")
	asJSON := fs.Bool("json", false, "emit JSON report")
	if err := fs.Parse(argv); err != nil {
		return 2
	}
	if fs.NArg() != 0 || !*staged {
		fmt.Fprintln(stderr, "usage: fak-dev comment-check --staged [--root DIR] [--json]")
		return 2
	}

	rep, err := commentgate.CheckStaged(*root, os.Environ())
	if err != nil {
		fmt.Fprintf(stderr, "fak-dev comment-check: %v\n", err)
		return 2
	}

	if *asJSON {
		enc := json.NewEncoder(stdout)
		enc.SetIndent("", "  ")
		if err := enc.Encode(rep); err != nil {
			fmt.Fprintf(stderr, "fak-dev comment-check: encode json: %v\n", err)
			return 2
		}
	} else if rep.Passed {
		fmt.Fprintf(stdout, "comment-check: passed (%d staged Go file(s))\n", len(rep.Files))
	} else {
		for _, v := range rep.Violations {
			if v.Line > 0 {
				fmt.Fprintf(stderr, "%s:%d: [%s] %s\n", v.Path, v.Line, v.Kind, v.Detail)
			} else {
				fmt.Fprintf(stderr, "%s: [%s] %s\n", v.Path, v.Kind, v.Detail)
			}
		}
	}

	if !rep.Passed {
		return 1
	}
	return 0
}
