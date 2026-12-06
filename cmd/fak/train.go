package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"io"

	"github.com/anthony-chaudhary/fak/internal/train"
)

func runTrain(stdout, stderr io.Writer, args []string) int {
	fs := flag.NewFlagSet("fak train", flag.ContinueOnError)
	fs.SetOutput(stderr)
	selfTest := fs.Bool("self-test", false, "run native LoRA + PEFT safetensors self-test")
	asJSON := fs.Bool("json", false, "output JSON summary")
	dataPath := fs.String("data", "", "JSONL/ATIF training dataset path")
	outDir := fs.String("out", "", "output adapter directory")
	rank := fs.Int("rank", 4, "LoRA rank")
	alpha := fs.Float64("alpha", 8, "LoRA alpha")
	steps := fs.Int("steps", 20, "training steps")
	lr := fs.Float64("lr", 0.05, "AdamW learning rate")
	seqLen := fs.Int("seq-len", 16, "packed sequence length")
	if err := fs.Parse(args); err != nil {
		return 2
	}

	var res train.TrainResult
	var err error
	if *selfTest {
		res, err = train.SelfTest()
	} else {
		res, err = train.RunTrain(train.TrainConfig{
			DataPath: *dataPath,
			OutDir:   *outDir,
			Rank:     *rank,
			Alpha:    float32(*alpha),
			Steps:    *steps,
			LR:       float32(*lr),
			SeqLen:   *seqLen,
		})
	}
	if err != nil {
		fmt.Fprintf(stderr, "fak train: %v\n", err)
		return 1
	}
	if *asJSON {
		_ = json.NewEncoder(stdout).Encode(res)
		return 0
	}
	fmt.Fprintf(stdout, "ok=%v steps=%d initial_loss=%.4f final_loss=%.4f tensors=%d examples=%d adapter=%s\n",
		res.OK, res.Steps, res.InitialLoss, res.FinalLoss, res.Tensors, res.Examples, res.AdapterDir)
	return 0
}
