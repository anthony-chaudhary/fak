package main

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"os"
	"os/signal"
	"strings"

	"github.com/anthony-chaudhary/fak/internal/model"
)

func runModelMerge(stdout, stderr io.Writer, args []string) int {
	fs := flag.NewFlagSet("model merge", flag.ContinueOnError)
	fs.SetOutput(stderr)
	method := fs.String("method", "slerp", "merge method: slerp, task_arithmetic, ties, dare")
	basePath := fs.String("base", "", "base safetensors path (required for task_arithmetic/ties/dare)")
	modelsCSV := fs.String("models", "", "comma-separated safetensors model paths")
	outputPath := fs.String("output", "", "new safetensors output path")
	tVal := fs.Float64("t", 0.5, "slerp interpolation factor")
	density := fs.Float64("density", 0.5, "ties/dare density in (0,1]")
	seed := fs.Int64("seed", 42, "dare deterministic PRNG seed")
	fs.Usage = func() {
		fmt.Fprintln(stderr, "usage: fak model merge --method slerp|task_arithmetic|ties|dare --models m1.safetensors,m2.safetensors --output merged.safetensors [--base base.safetensors]")
		fs.PrintDefaults()
	}
	if err := fs.Parse(args); err != nil {
		if err == flag.ErrHelp {
			return 0
		}
		return 2
	}
	if *modelsCSV == "" || *outputPath == "" || fs.NArg() != 0 {
		fs.Usage()
		return 2
	}
	var modelPaths []string
	for _, p := range strings.Split(*modelsCSV, ",") {
		if p = strings.TrimSpace(p); p != "" {
			modelPaths = append(modelPaths, p)
		}
	}
	ctx, cancel := signal.NotifyContext(context.Background(), os.Interrupt)
	defer cancel()
	report, err := model.MergeSafetensors(ctx, *basePath, modelPaths, *outputPath, model.MergeOptions{
		Method:  model.MergeMethod(*method),
		T:       *tVal,
		Density: *density,
		Seed:    *seed,
	})
	if err != nil {
		fmt.Fprintf(stderr, "fak model merge: %v\n", err)
		return 1
	}
	_ = json.NewEncoder(stdout).Encode(report)
	return 0
}
