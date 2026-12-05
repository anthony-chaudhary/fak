package main

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"os"
	"os/signal"

	"github.com/anthony-chaudhary/fak/internal/model"
)

func runModelBake(stdout, stderr io.Writer, args []string) int {
	fs := flag.NewFlagSet("model bake", flag.ContinueOnError)
	fs.SetOutput(stderr)
	basePath := fs.String("base", "", "base safetensors file")
	adapterDir := fs.String("adapter", "", "PEFT LoRA adapter directory")
	outputPath := fs.String("output", "", "new safetensors output; must not exist or overwrite base")
	fs.Usage = func() {
		fmt.Fprintln(stderr, "usage: fak model bake --base model.safetensors --adapter lora_dir --output baked.safetensors")
		fs.PrintDefaults()
	}
	if err := fs.Parse(args); err != nil {
		if err == flag.ErrHelp {
			return 0
		}
		return 2
	}
	if *basePath == "" || *adapterDir == "" || *outputPath == "" || fs.NArg() != 0 {
		fs.Usage()
		return 2
	}
	ctx, cancel := signal.NotifyContext(context.Background(), os.Interrupt)
	defer cancel()
	report, err := model.BakeLoRASafetensors(ctx, *basePath, *adapterDir, *outputPath, nil)
	if err != nil {
		fmt.Fprintf(stderr, "fak model bake: %v\n", err)
		return 1
	}
	_ = json.NewEncoder(stdout).Encode(report)
	return 0
}
