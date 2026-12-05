package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"os"

	"github.com/anthony-chaudhary/fak/internal/ggufload"
)

type imatrixCalibInput struct {
	Activations map[string][][]float32 `json:"activations"`
}

func runModelImatrix(stdout, stderr io.Writer, args []string) int {
	fs := flag.NewFlagSet("model imatrix", flag.ContinueOnError)
	fs.SetOutput(stderr)
	input := fs.String("input", "", "calibration activations JSON file")
	output := fs.String("output", "", "output imatrix path (.dat or .json)")
	inspect := fs.String("inspect", "", "inspect an existing imatrix file and print JSON summary")
	fs.Usage = func() {
		fmt.Fprintln(stderr, "usage: fak model imatrix (--input activations.json --output imatrix.dat | --inspect imatrix.dat)")
		fs.PrintDefaults()
	}
	if err := fs.Parse(args); err != nil {
		if err == flag.ErrHelp {
			return 0
		}
		return 2
	}
	if *inspect != "" {
		im, err := ggufload.LoadIMatrix(*inspect)
		if err != nil {
			fmt.Fprintf(stderr, "fak model imatrix: %v\n", err)
			return 1
		}
		summary := map[string]any{
			"entries": len(im.Entries),
		}
		_ = json.NewEncoder(stdout).Encode(summary)
		return 0
	}
	if *input == "" || *output == "" || fs.NArg() != 0 {
		fs.Usage()
		return 2
	}
	raw, err := os.ReadFile(*input)
	if err != nil {
		fmt.Fprintf(stderr, "fak model imatrix: %v\n", err)
		return 1
	}
	var payload imatrixCalibInput
	if err := json.Unmarshal(raw, &payload); err != nil {
		fmt.Fprintf(stderr, "fak model imatrix: parse input: %v\n", err)
		return 1
	}
	im := ggufload.NewImportanceMatrix()
	for name, rows := range payload.Activations {
		for _, row := range rows {
			if err := im.Accumulate(name, row); err != nil {
				fmt.Fprintf(stderr, "fak model imatrix: %v\n", err)
				return 1
			}
		}
	}
	if err := ggufload.SaveIMatrix(*output, im); err != nil {
		fmt.Fprintf(stderr, "fak model imatrix: %v\n", err)
		return 1
	}
	_ = json.NewEncoder(stdout).Encode(map[string]any{
		"output":  *output,
		"entries": len(im.Entries),
	})
	return 0
}
