package main

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"os"
	"os/signal"

	"github.com/anthony-chaudhary/fak/internal/ggufload"
)

func runModelQuantize(stdout, stderr io.Writer, args []string) int {
	fs := flag.NewFlagSet("model quantize", flag.ContinueOnError)
	fs.SetOutput(stderr)
	input := fs.String("input", "", "local single-file GGUFv3 or Safetensors input; no aliases or downloads")
	output := fs.String("output", "", "new local GGUF output; must not exist")
	kind := fs.String("type", "", "q4_k, q5_k, q6_k, q4_k_m, or mxfp4")
	imatrixPath := fs.String("imatrix", "", "optional importance matrix (.dat or .json) for weighted Q4_K quantization")
	fs.Usage = func() {
		fmt.Fprintln(stderr, "usage: fak model quantize --input local.gguf --output new.gguf --type q4_k|q5_k|q6_k|q4_k_m|mxfp4 [--imatrix imatrix.dat]")
		fs.PrintDefaults()
	}
	if err := fs.Parse(args); err != nil {
		if err == flag.ErrHelp {
			return 0
		}
		return 2
	}
	if *input == "" || *output == "" || fs.NArg() != 0 {
		fs.Usage()
		return 2
	}
	ctx, cancel := signal.NotifyContext(context.Background(), os.Interrupt)
	defer cancel()
	if *kind == "mxfp4" {
		report, err := ggufload.AssembleMXFP4GGUF(ctx, *input, *output, nil)
		if err != nil {
			fmt.Fprintf(stderr, "fak model quantize: %v\n", err)
			return 1
		}
		if err := json.NewEncoder(stdout).Encode(report); err != nil {
			fmt.Fprintf(stderr, "fak model quantize: output was published; report write failed: %v\n", err)
			return 1
		}
		return 0
	}
	var im *ggufload.ImportanceMatrix
	if *imatrixPath != "" {
		var err error
		im, err = ggufload.LoadIMatrix(*imatrixPath)
		if err != nil {
			fmt.Fprintf(stderr, "fak model quantize: %v\n", err)
			return 1
		}
	}
	if *kind == "q4_k_m" {
		report, err := ggufload.QuantizeGGUFWithRecipe(ctx, *input, *output, ggufload.RecipeQuantizeOptions{
			Recipe:  "Q4_K_M",
			IMatrix: im,
		})
		if err != nil {
			fmt.Fprintf(stderr, "fak model quantize: %v\n", err)
			return 1
		}
		if err := json.NewEncoder(stdout).Encode(report); err != nil {
			fmt.Fprintf(stderr, "fak model quantize: output was published; report write failed: %v\n", err)
			return 1
		}
		return 0
	}
	target, ok := map[string]ggufload.TensorType{"q4_k": ggufload.TensorQ4_K, "q5_k": ggufload.TensorQ5_K, "q6_k": ggufload.TensorQ6_K}[*kind]
	if !ok {
		fs.Usage()
		return 2
	}
	var report ggufload.ConversionReport
	var err error
	if im != nil {
		report, err = ggufload.QuantizeGGUFWithRecipe(ctx, *input, *output, ggufload.RecipeQuantizeOptions{
			Target:  target,
			IMatrix: im,
		})
	} else {
		report, err = ggufload.ConvertGGUF(ctx, *input, *output, target)
	}
	if err != nil {
		fmt.Fprintf(stderr, "fak model quantize: %v\n", err)
		return 1
	}
	if err := json.NewEncoder(stdout).Encode(report); err != nil {
		fmt.Fprintf(stderr, "fak model quantize: output was published; report write failed: %v\n", err)
		return 1
	}
	return 0
}
