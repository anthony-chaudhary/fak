package main

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"os"

	"github.com/anthony-chaudhary/fak/internal/stabilityscore"
)

func cmdStabilityScorecard(argv []string) {
	fs := flag.NewFlagSet("fak score stability", flag.ContinueOnError)
	asJSON := fs.Bool("json", false, "emit machine-readable JSON")
	rootFlag := fs.String("root", ".", "repository root")
	if err := fs.Parse(argv); err != nil {
		os.Exit(2)
	}
	rep, err := stabilityscore.Score(context.Background(), *rootFlag)
	if err != nil {
		fmt.Fprintf(os.Stderr, "fak score stability: %v\n", err)
		os.Exit(2)
	}
	if *asJSON {
		enc := json.NewEncoder(os.Stdout)
		enc.SetIndent("", "  ")
		_ = enc.Encode(rep)
	} else {
		fmt.Printf("stability: %.1f/100 (grade %s, stability_debt=%d) — %s\n",
			rep.Corpus.Score, rep.Corpus.Grade, rep.Corpus.StabilityDebt, rep.Reason)
	}
	if !rep.OK {
		os.Exit(1)
	}
}
