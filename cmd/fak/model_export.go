package main

import (
	"context"
	"encoding/binary"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strings"

	"github.com/anthony-chaudhary/fak/internal/model"
)

type modelExportOptions struct {
	Model     string
	Adapter   string
	MergeLoRA bool
	Out       string
	Format    string
}

type exportSafetensorsEntry struct {
	Dtype       string   `json:"dtype"`
	Shape       []int    `json:"shape"`
	DataOffsets [2]int64 `json:"data_offsets"`
}

type exportReceipt struct {
	Schema        string   `json:"schema"`
	Format        string   `json:"format"`
	Out           string   `json:"out"`
	MergedTargets []string `json:"merged_targets,omitempty"`
	TensorCount   int      `json:"tensor_count"`
}

func parseModelExportFlags(stderr io.Writer, args []string) (modelExportOptions, int, bool) {
	fs := flag.NewFlagSet("model export", flag.ContinueOnError)
	fs.SetOutput(stderr)
	var opts modelExportOptions
	fs.StringVar(&opts.Model, "model", "", "base model safetensors file or directory")
	fs.StringVar(&opts.Adapter, "adapter", "", "LoRA adapter directory")
	fs.BoolVar(&opts.MergeLoRA, "merge-lora", false, "merge LoRA adapter into base weights")
	fs.StringVar(&opts.Out, "out", "", "output file path")
	fs.StringVar(&opts.Format, "format", "safetensors", "output format: safetensors or gguf-lora")
	fs.Usage = func() {
		fmt.Fprintln(stderr, "usage: fak model export --model <base> --adapter <dir> --merge-lora --out <path> [--format safetensors|gguf-lora]")
		fs.PrintDefaults()
	}
	if err := fs.Parse(args); err != nil {
		if err == flag.ErrHelp {
			return opts, 0, false
		}
		return opts, 2, false
	}
	if opts.Out == "" || (opts.Format != "safetensors" && opts.Format != "gguf-lora") {
		fs.Usage()
		return opts, 2, false
	}
	if opts.MergeLoRA && (opts.Model == "" || opts.Adapter == "") {
		fs.Usage()
		return opts, 2, false
	}
	if !opts.MergeLoRA && opts.Format == "safetensors" && opts.Model == "" {
		fs.Usage()
		return opts, 2, false
	}
	if !opts.MergeLoRA && opts.Format == "gguf-lora" && opts.Adapter == "" {
		fs.Usage()
		return opts, 2, false
	}
	return opts, 0, true
}

func runModelExport(stdout, stderr io.Writer, args []string) int {
	opts, code, ok := parseModelExportFlags(stderr, args)
	if !ok {
		return code
	}
	receipt, err := executeModelExport(context.Background(), opts)
	if err != nil {
		fmt.Fprintf(stderr, "fak model export: %v\n", err)
		return 1
	}
	if err := json.NewEncoder(stdout).Encode(receipt); err != nil {
		fmt.Fprintf(stderr, "fak model export: encode receipt: %v\n", err)
		return 1
	}
	return 0
}

func executeModelExport(ctx context.Context, opts modelExportOptions) (exportReceipt, error) {
	var set *model.LoRASet
	if opts.Adapter != "" {
		var err error
		set, err = model.LoadLoRAAdapter(opts.Adapter)
		if err != nil {
			return exportReceipt{}, err
		}
	}

	if opts.Format == "gguf-lora" && !opts.MergeLoRA {
		tensors, err := loadSafetensorsAsExportTensors(filepath.Join(opts.Adapter, "adapter_model.safetensors"))
		if err != nil {
			return exportReceipt{}, err
		}
		if err := writeGGUFF32(opts.Out, tensors); err != nil {
			return exportReceipt{}, err
		}
		return exportReceipt{
			Schema:      "fak.model.export/1",
			Format:      opts.Format,
			Out:         opts.Out,
			TensorCount: len(tensors),
		}, nil
	}

	basePath, err := resolveBaseSafetensorsPath(opts.Model)
	if err != nil {
		return exportReceipt{}, err
	}
	tensors, err := loadSafetensorsAsExportTensors(basePath)
	if err != nil {
		return exportReceipt{}, err
	}

	var merged []string
	if opts.MergeLoRA && set != nil {
		targets := make(map[string]bool)
		for _, t := range set.Targets() {
			targets[t] = true
		}
		for i := range tensors {
			if !targets[tensors[i].Name] {
				continue
			}
			f32, err := decodeTensorBytesToF32(tensors[i].Dtype, tensors[i].Data)
			if err != nil {
				return exportReceipt{}, fmt.Errorf("tensor %q: %w", tensors[i].Name, err)
			}
			if err := set.MergeInto(tensors[i].Name, f32); err != nil {
				return exportReceipt{}, err
			}
			tensors[i].Dtype = "F32"
			tensors[i].Data = encodeF32ToLE(f32)
			tensors[i].Size = int64(len(tensors[i].Data))
			merged = append(merged, tensors[i].Name)
		}
	}

	if opts.Format == "gguf-lora" {
		if err := writeGGUFF32(opts.Out, tensors); err != nil {
			return exportReceipt{}, err
		}
	} else {
		if err := model.WriteSafetensors(ctx, opts.Out, tensors, model.SafetensorsWriteOptions{}); err != nil {
			return exportReceipt{}, err
		}
	}

	return exportReceipt{
		Schema:        "fak.model.export/1",
		Format:        opts.Format,
		Out:           opts.Out,
		MergedTargets: merged,
		TensorCount:   len(tensors),
	}, nil
}

func resolveBaseSafetensorsPath(base string) (string, error) {
	info, err := os.Stat(base)
	if err != nil {
		return "", err
	}
	if !info.IsDir() {
		return base, nil
	}
	candidate := filepath.Join(base, "model.safetensors")
	if _, err := os.Stat(candidate); err == nil {
		return candidate, nil
	}
	return "", fmt.Errorf("no model.safetensors found in %q", base)
}

func loadSafetensorsAsExportTensors(path string) ([]model.SafetensorsTensor, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer func() { _ = f.Close() }()

	var hdrLen uint64
	if err := binary.Read(f, binary.LittleEndian, &hdrLen); err != nil {
		return nil, fmt.Errorf("read safetensors header len: %w", err)
	}
	if hdrLen == 0 || hdrLen > 128<<20 {
		return nil, fmt.Errorf("invalid safetensors header length %d", hdrLen)
	}
	hdrBytes := make([]byte, hdrLen)
	if _, err := io.ReadFull(f, hdrBytes); err != nil {
		return nil, fmt.Errorf("read safetensors header: %w", err)
	}
	rawHdr := map[string]json.RawMessage{}
	if err := json.Unmarshal(hdrBytes, &rawHdr); err != nil {
		return nil, fmt.Errorf("parse safetensors header: %w", err)
	}

	names := make([]string, 0, len(rawHdr))
	for k := range rawHdr {
		if k != "__metadata__" {
			names = append(names, k)
		}
	}
	sort.Strings(names)

	dataBase := int64(8) + int64(hdrLen)
	out := make([]model.SafetensorsTensor, 0, len(names))
	for _, name := range names {
		var entry exportSafetensorsEntry
		if err := json.Unmarshal(rawHdr[name], &entry); err != nil {
			return nil, fmt.Errorf("parse tensor %q header: %w", name, err)
		}
		nbytes := entry.DataOffsets[1] - entry.DataOffsets[0]
		if nbytes < 0 {
			return nil, fmt.Errorf("tensor %q has negative byte range", name)
		}
		buf := make([]byte, nbytes)
		if _, err := f.ReadAt(buf, dataBase+entry.DataOffsets[0]); err != nil {
			return nil, fmt.Errorf("read tensor %q data: %w", name, err)
		}
		out = append(out, model.SafetensorsTensor{
			Name:  name,
			Dtype: entry.Dtype,
			Shape: entry.Shape,
			Data:  buf,
			Size:  nbytes,
		})
	}
	return out, nil
}

func decodeTensorBytesToF32(dtype string, raw []byte) ([]float32, error) {
	switch strings.ToUpper(dtype) {
	case "F32":
		if len(raw)%4 != 0 {
			return nil, fmt.Errorf("f32 byte length %d not divisible by 4", len(raw))
		}
		out := make([]float32, len(raw)/4)
		for i := range out {
			out[i] = math.Float32frombits(binary.LittleEndian.Uint32(raw[i*4:]))
		}
		return out, nil
	case "BF16":
		if len(raw)%2 != 0 {
			return nil, fmt.Errorf("bf16 byte length %d not divisible by 2", len(raw))
		}
		out := make([]float32, len(raw)/2)
		for i := range out {
			bits := uint32(binary.LittleEndian.Uint16(raw[i*2:])) << 16
			out[i] = math.Float32frombits(bits)
		}
		return out, nil
	case "F16":
		if len(raw)%2 != 0 {
			return nil, fmt.Errorf("f16 byte length %d not divisible by 2", len(raw))
		}
		out := make([]float32, len(raw)/2)
		for i := range out {
			out[i] = f16ToF32Export(binary.LittleEndian.Uint16(raw[i*2:]))
		}
		return out, nil
	default:
		return nil, fmt.Errorf("unsupported dtype %q for LoRA merge", dtype)
	}
}

func f16ToF32Export(h uint16) float32 {
	sign := uint32(h>>15) << 31
	exp := uint32((h >> 10) & 0x1f)
	frac := uint32(h & 0x03ff)
	switch exp {
	case 0:
		if frac == 0 {
			return math.Float32frombits(sign)
		}
		for frac&0x0400 == 0 {
			frac <<= 1
			exp--
		}
		exp++
		frac &= 0x03ff
		return math.Float32frombits(sign | ((exp + 112) << 23) | (frac << 13))
	case 0x1f:
		return math.Float32frombits(sign | 0x7f800000 | (frac << 13))
	default:
		return math.Float32frombits(sign | ((exp + 112) << 23) | (frac << 13))
	}
}

func encodeF32ToLE(v []float32) []byte {
	out := make([]byte, len(v)*4)
	for i, x := range v {
		binary.LittleEndian.PutUint32(out[i*4:], math.Float32bits(x))
	}
	return out
}

func writeGGUFF32(output string, tensors []model.SafetensorsTensor) error {
	if err := os.MkdirAll(filepath.Dir(output), 0o755); err != nil {
		return err
	}
	f, err := os.Create(output)
	if err != nil {
		return err
	}
	defer func() { _ = f.Close() }()

	if _, err := f.Write([]byte("GGUF")); err != nil {
		return err
	}
	if err := binary.Write(f, binary.LittleEndian, uint32(3)); err != nil {
		return err
	}
	if err := binary.Write(f, binary.LittleEndian, uint64(len(tensors))); err != nil {
		return err
	}
	if err := binary.Write(f, binary.LittleEndian, uint64(0)); err != nil {
		return err
	}

	payloads := make([][]byte, len(tensors))
	var offset uint64
	for i, t := range tensors {
		f32, err := decodeTensorBytesToF32(t.Dtype, t.Data)
		if err != nil {
			return err
		}
		payloads[i] = encodeF32ToLE(f32)
		if err := binary.Write(f, binary.LittleEndian, uint64(len(t.Name))); err != nil {
			return err
		}
		if _, err := f.WriteString(t.Name); err != nil {
			return err
		}
		if err := binary.Write(f, binary.LittleEndian, uint32(len(t.Shape))); err != nil {
			return err
		}
		for _, d := range t.Shape {
			if err := binary.Write(f, binary.LittleEndian, uint64(d)); err != nil {
				return err
			}
		}
		if err := binary.Write(f, binary.LittleEndian, uint32(0)); err != nil {
			return err
		}
		if err := binary.Write(f, binary.LittleEndian, offset); err != nil {
			return err
		}
		offset += uint64(len(payloads[i]))
	}
	pos, err := f.Seek(0, io.SeekCurrent)
	if err != nil {
		return err
	}
	if rem := pos % 32; rem != 0 {
		pad := make([]byte, 32-rem)
		if _, err := f.Write(pad); err != nil {
			return err
		}
	}
	for _, p := range payloads {
		if _, err := f.Write(p); err != nil {
			return err
		}
	}
	return f.Close()
}
