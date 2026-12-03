package main

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"os"

	"github.com/anthony-chaudhary/fak/internal/slopscore"
)

func cmdSlopScorecard(argv []string) {
	fs := flag.NewFlagSet("fak score slop", flag.ContinueOnError)
	asJSON := fs.Bool("json", false, "emit machine-readable JSON")
	ratchet := fs.Bool("ratchet", false, "fail if slop_debt > 0")
	maxDebt := fs.Int("max-debt", 0, "maximum allowed slop_debt when --ratchet is set")
	rootFlag := fs.String("root", ".", "repository root")
	if err := fs.Parse(argv); err != nil {
		os.Exit(2)
	}
	rep, err := slopscore.Score(context.Background(), *rootFlag)
	if err != nil {
		fmt.Fprintf(os.Stderr, "fak score slop: %v\n", err)
		os.Exit(2)
	}
	if *asJSON {
		enc := json.NewEncoder(os.Stdout)
		enc.SetIndent("", "  ")
		_ = enc.Encode(rep)
	} else {
		fmt.Printf("slop: %.1f/100 (grade %s, slop_debt=%d) — %s\n",
			rep.Corpus.Score, rep.Corpus.Grade, rep.Corpus.SlopDebt, rep.Reason)
	}
	if *ratchet {
		if rErr := rep.CheckRatchet(*maxDebt); rErr != nil {
			fmt.Fprintf(os.Stderr, "%v\n", rErr)
			os.Exit(1)
		}
	}
	if !rep.OK {
		os.Exit(1)
	}
}
