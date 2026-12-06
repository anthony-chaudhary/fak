package train

import (
	"fmt"
	"math/rand"
	"os"
	"path/filepath"
	"strings"
)

type TrainConfig struct {
	DataPath string
	OutDir   string
	Rank     int
	Alpha    float32
	Steps    int
	LR       float32
	SeqLen   int
}

type TrainResult struct {
	OK          bool    `json:"ok"`
	Steps       int     `json:"steps"`
	InitialLoss float32 `json:"initial_loss"`
	FinalLoss   float32 `json:"final_loss"`
	AdapterDir  string  `json:"adapter_dir"`
	Tensors     int     `json:"tensors"`
	Examples    int     `json:"examples"`
}

// RunTrain runs a native LoRA fine-tuning loop and writes PEFT safetensors to cfg.OutDir.
func RunTrain(cfg TrainConfig) (TrainResult, error) {
	if cfg.Rank <= 0 {
		cfg.Rank = 4
	}
	if cfg.Alpha <= 0 {
		cfg.Alpha = float32(cfg.Rank * 2)
	}
	if cfg.Steps <= 0 {
		cfg.Steps = 20
	}
	if cfg.LR <= 0 {
		cfg.LR = 0.05
	}
	if cfg.SeqLen <= 0 {
		cfg.SeqLen = 16
	}

	var rawData string
	if cfg.DataPath != "" {
		b, err := os.ReadFile(cfg.DataPath)
		if err != nil {
			return TrainResult{}, fmt.Errorf("train: read dataset: %w", err)
		}
		rawData = string(b)
	} else {
		rawData = `{"prompt":"fix bug","response":"done"}` + "\n" + `{"steps":[{"role":"user","content":"run test"},{"role":"agent","content":"pass"}]}` + "\n"
	}

	examples, err := PackJSONL(strings.NewReader(rawData), cfg.SeqLen, ByteTokenize)
	if err != nil {
		return TrainResult{}, fmt.Errorf("train: pack dataset: %w", err)
	}
	if len(examples) == 0 {
		return TrainResult{}, fmt.Errorf("train: dataset produced 0 packed examples")
	}

	const dim = 16
	const vocab = 258
	rng := rand.New(rand.NewSource(42))
	embed := make([]float32, vocab*dim)
	for i := range embed {
		embed[i] = float32(rng.NormFloat64() * 0.1)
	}
	lora := NewLoRALayer("base_model.model.layers.0.self_attn.q_proj", dim, vocab, cfg.Rank, cfg.Alpha, 7)
	opt := NewAdamW(cfg.LR, 0.01)

	batch := len(examples[0].InputIDs)
	x := make([]float32, batch*dim)
	targets := make([]int, batch)
	for pos := 0; pos < batch; pos++ {
		id := examples[0].InputIDs[pos]
		if id < 0 || id >= vocab {
			id = 0
		}
		copy(x[pos*dim:(pos+1)*dim], embed[id*dim:(id+1)*dim])
		lbl := examples[0].Labels[pos]
		if lbl < 0 || lbl >= vocab {
			targets[pos] = -100
		} else {
			targets[pos] = lbl
		}
	}

	var initialLoss, finalLoss float32
	for step := 0; step < cfg.Steps; step++ {
		lora.ZeroGrad()
		logits := lora.Forward(x, batch)
		loss, dLogits := ChunkedCrossEntropy(logits, targets, vocab, 8)
		if step == 0 {
			initialLoss = loss
		}
		finalLoss = loss
		_ = lora.Backward(x, dLogits, batch)
		opt.Step([][]float32{lora.A, lora.B}, [][]float32{lora.GradA, lora.GradB})
	}

	outDir := cfg.OutDir
	if outDir == "" {
		tmp, err := os.MkdirTemp("", "fak-train-lora-*")
		if err != nil {
			return TrainResult{}, err
		}
		outDir = tmp
	}
	tensors := lora.Tensors()
	adapterCfg := AdapterConfig{
		Rank:          cfg.Rank,
		Alpha:         cfg.Alpha,
		TargetModules: []string{"q_proj"},
		BaseModel:     "fak-native",
	}
	if err := SaveLoRAAdapter(outDir, adapterCfg, tensors); err != nil {
		return TrainResult{}, err
	}
	if _, err := ReadSafetensorsHeader(filepath.Join(outDir, "adapter_model.safetensors")); err != nil {
		return TrainResult{}, err
	}

	return TrainResult{
		OK:          finalLoss < initialLoss,
		Steps:       cfg.Steps,
		InitialLoss: initialLoss,
		FinalLoss:   finalLoss,
		AdapterDir:  outDir,
		Tensors:     len(tensors),
		Examples:    len(examples),
	}, nil
}

func SelfTest() (TrainResult, error) {
	tmp, err := os.MkdirTemp("", "fak-train-selftest-*")
	if err != nil {
		return TrainResult{}, err
	}
	defer os.RemoveAll(tmp)
	res, err := RunTrain(TrainConfig{OutDir: tmp, Rank: 4, Alpha: 8, Steps: 20, LR: 0.1, SeqLen: 16})
	if err != nil {
		return res, err
	}
	if !res.OK {
		return res, fmt.Errorf("train self-test failed to reduce loss: initial=%f final=%f", res.InitialLoss, res.FinalLoss)
	}
	return res, nil
}
