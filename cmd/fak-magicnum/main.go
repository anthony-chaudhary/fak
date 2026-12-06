package main

import (
	"flag"
	"fmt"
	"os"
	"strings"

	"github.com/anthony-chaudhary/fak/internal/magicnum"
)

func main() {
	rootsFlag := flag.String("root", ".", "comma-separated repo roots or name=path specs")
	jsonFlag := flag.Bool("json", false, "emit deterministic JSON report")
	outFlag := flag.String("out", "", "optional output file path")
	minDupFlag := flag.Int("min-dup", 2, "minimum occurrences for duplicate literal reporting")
	flag.Parse()

	specs := parseRepoSpecs(*rootsFlag)
	rep, err := magicnum.Scan(magicnum.Options{
		Repos:        specs,
		MinDuplicate: *minDupFlag,
	})
	if err != nil {
		fmt.Fprintf(os.Stderr, "fak-magicnum: %v\n", err)
		os.Exit(1)
	}

	var output []byte
	if *jsonFlag {
		output, err = magicnum.FormatJSON(rep)
		if err != nil {
			fmt.Fprintf(os.Stderr, "fak-magicnum: marshal json: %v\n", err)
			os.Exit(1)
		}
		output = append(output, '\n')
	} else {
		output = []byte(magicnum.FormatSummary(rep))
	}

	if *outFlag != "" {
		if err := os.WriteFile(*outFlag, output, 0o644); err != nil {
			fmt.Fprintf(os.Stderr, "fak-magicnum: write %s: %v\n", *outFlag, err)
			os.Exit(1)
		}
		return
	}

	if _, err := os.Stdout.Write(output); err != nil {
		fmt.Fprintf(os.Stderr, "fak-magicnum: write stdout: %v\n", err)
		os.Exit(1)
	}
}

func parseRepoSpecs(raw string) []magicnum.RepoSpec {
	parts := strings.Split(raw, ",")
	specs := make([]magicnum.RepoSpec, 0, len(parts))
	for _, p := range parts {
		p = strings.TrimSpace(p)
		if p == "" {
			continue
		}
		if name, root, ok := strings.Cut(p, "="); ok {
			specs = append(specs, magicnum.RepoSpec{
				Name: strings.TrimSpace(name),
				Root: strings.TrimSpace(root),
			})
			continue
		}
		specs = append(specs, magicnum.RepoSpec{Root: p})
	}
	return specs
}
