package main

import (
	"flag"
	"fmt"
	"io"
	"os"
	"strings"

	"github.com/anthony-chaudhary/fak/internal/model/visionpin"
)

func cmdVision(argv []string) {
	os.Exit(runVision(os.Stdout, os.Stderr, argv))
}

func runVision(stdout, stderr io.Writer, argv []string) int {
	if len(argv) == 0 || argv[0] != "pin" {
		fmt.Fprintln(stderr, "usage: fak vision pin --manifest FILE [--json]")
		return 2
	}

	fs := flag.NewFlagSet("vision pin", flag.ContinueOnError)
	fs.SetOutput(stderr)
	manifest := fs.String("manifest", "", "checked vision eval-set manifest")
	asJSON := fs.Bool("json", false, "emit the versioned vision pin receipt as JSON")
	if err := fs.Parse(argv[1:]); err != nil {
		return 2
	}
	if fs.NArg() != 0 || strings.TrimSpace(*manifest) == "" {
		fmt.Fprintln(stderr, "usage: fak vision pin --manifest FILE [--json]")
		return 2
	}

	receipt, verifyErr := visionpin.Verify(*manifest)
	if *asJSON {
		if err := writeIndentedJSONNoEscape(stdout, receipt); err != nil {
			fmt.Fprintf(stderr, "fak vision pin: encode receipt: %v\n", err)
			return 1
		}
	}
	if verifyErr != nil {
		fmt.Fprintf(stderr, "fak vision pin: %v\n", verifyErr)
		return 1
	}
	if !receipt.Match {
		fmt.Fprintf(stderr, "fak vision pin: %s\n", receipt.Reason)
		return 1
	}
	if !*asJSON {
		fmt.Fprintf(stdout, "MATCH pin_sha256=%s eval_set_id=%s\n", receipt.PinSHA256, receipt.EvalSetID)
	}
	return 0
}
