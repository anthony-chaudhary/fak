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

func runModelProject(stdout, stderr io.Writer, args []string) int {
	fs := flag.NewFlagSet("model project", flag.ContinueOnError)
	fs.SetOutput(stderr)
	inputPath := fs.String("input", "", "stock safetensors input file")
	outputPath := fs.String("output", "", "new safetensors output file (isolated from stock)")
	dirPath := fs.String("direction", "", "JSON file containing float32 direction vector")
	targetsCSV := fs.String("targets", "", "optional comma-separated tensor names")
	fs.Usage = func() {
		fmt.Fprintln(stderr, "usage: fak model project --input stock.safetensors --output projected.safetensors --direction dir.json [--targets t1,t2]")
		fs.PrintDefaults()
	}
	if err := fs.Parse(args); err != nil {
		if err == flag.ErrHelp {
			return 0
		}
		return 2
	}
	if *inputPath == "" || *outputPath == "" || *dirPath == "" || fs.NArg() != 0 {
		fs.Usage()
		return 2
	}
	rawDir, err := os.ReadFile(*dirPath)
	if err != nil {
		fmt.Fprintf(stderr, "fak model project: %v\n", err)
		return 1
	}
	var dir []float32
	if err := json.Unmarshal(rawDir, &dir); err != nil {
		fmt.Fprintf(stderr, "fak model project: parse direction: %v\n", err)
		return 1
	}
	var targets []string
	if *targetsCSV != "" {
		for _, t := range strings.Split(*targetsCSV, ",") {
			if t = strings.TrimSpace(t); t != "" {
				targets = append(targets, t)
			}
		}
	}
	ctx, cancel := signal.NotifyContext(context.Background(), os.Interrupt)
	defer cancel()
	report, err := model.ProjectSafetensors(ctx, *inputPath, *outputPath, model.ProjectOptions{
		TargetTensors: targets,
		Direction:     dir,
	})
	if err != nil {
		fmt.Fprintf(stderr, "fak model project: %v\n", err)
		return 1
	}
	_ = json.NewEncoder(stdout).Encode(report)
	return 0
}
