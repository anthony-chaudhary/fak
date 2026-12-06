package train

import (
	"encoding/binary"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"sort"
)

type TensorSpec struct {
	Name  string
	DType string
	Shape []int
	Data  []float32
}

type AdapterConfig struct {
	Rank          int      `json:"r"`
	Alpha         float32  `json:"lora_alpha"`
	TargetModules []string `json:"target_modules"`
	BaseModel     string   `json:"base_model_name_or_path,omitempty"`
	PeftType      string   `json:"peft_type"`
	TaskType      string   `json:"task_type"`
	Bias          string   `json:"bias"`
}

type SafetensorsEntry struct {
	DType       string   `json:"dtype"`
	Shape       []int    `json:"shape"`
	DataOffsets [2]int64 `json:"data_offsets"`
}

// SaveLoRAAdapter writes PEFT-compatible adapter_config.json and adapter_model.safetensors to dir.
func SaveLoRAAdapter(dir string, cfg AdapterConfig, tensors []TensorSpec) error {
	if dir == "" {
		return fmt.Errorf("train: output directory is required")
	}
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return fmt.Errorf("train: mkdir %s: %w", dir, err)
	}
	if cfg.PeftType == "" {
		cfg.PeftType = "LORA"
	}
	if cfg.TaskType == "" {
		cfg.TaskType = "CAUSAL_LM"
	}
	if cfg.Bias == "" {
		cfg.Bias = "none"
	}
	cfgBytes, err := json.MarshalIndent(cfg, "", "  ")
	if err != nil {
		return fmt.Errorf("train: marshal adapter_config.json: %w", err)
	}
	if err := os.WriteFile(filepath.Join(dir, "adapter_config.json"), append(cfgBytes, '\n'), 0o644); err != nil {
		return fmt.Errorf("train: write adapter_config.json: %w", err)
	}
	return writeSafetensors(filepath.Join(dir, "adapter_model.safetensors"), tensors)
}

func writeSafetensors(path string, tensors []TensorSpec) error {
	sorted := make([]TensorSpec, len(tensors))
	copy(sorted, tensors)
	sort.Slice(sorted, func(i, j int) bool { return sorted[i].Name < sorted[j].Name })

	header := make(map[string]any, len(sorted)+1)
	header["__metadata__"] = map[string]string{"format": "pt"}

	var offset int64
	totalFloats := 0
	for _, t := range sorted {
		if t.Name == "" {
			return fmt.Errorf("train: tensor name must not be empty")
		}
		if t.DType != "" && t.DType != "F32" {
			return fmt.Errorf("train: unsupported dtype %q (only F32)", t.DType)
		}
		expected := 1
		for _, d := range t.Shape {
			if d <= 0 {
				return fmt.Errorf("train: invalid shape %v for %s", t.Shape, t.Name)
			}
			expected *= d
		}
		if len(t.Shape) == 0 || expected != len(t.Data) {
			return fmt.Errorf("train: tensor %s shape %v does not match data len %d", t.Name, t.Shape, len(t.Data))
		}
		sizeBytes := int64(len(t.Data)) * 4
		header[t.Name] = SafetensorsEntry{
			DType:       "F32",
			Shape:       t.Shape,
			DataOffsets: [2]int64{offset, offset + sizeBytes},
		}
		offset += sizeBytes
		totalFloats += len(t.Data)
	}

	hdrBytes, err := json.Marshal(header)
	if err != nil {
		return fmt.Errorf("train: marshal safetensors header: %w", err)
	}
	out := make([]byte, 8+len(hdrBytes)+int(offset))
	binary.LittleEndian.PutUint64(out[:8], uint64(len(hdrBytes)))
	copy(out[8:8+len(hdrBytes)], hdrBytes)
	pos := 8 + len(hdrBytes)
	for _, t := range sorted {
		for _, v := range t.Data {
			binary.LittleEndian.PutUint32(out[pos:pos+4], math.Float32bits(v))
			pos += 4
		}
	}
	return os.WriteFile(path, out, 0o644)
}

func ReadSafetensorsHeader(path string) (map[string]SafetensorsEntry, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	if len(raw) < 8 {
		return nil, fmt.Errorf("train: safetensors file too short")
	}
	hdrLen := binary.LittleEndian.Uint64(raw[:8])
	if int(8+hdrLen) > len(raw) {
		return nil, fmt.Errorf("train: truncated safetensors header")
	}
	var rawMap map[string]json.RawMessage
	if err := json.Unmarshal(raw[8:8+hdrLen], &rawMap); err != nil {
		return nil, err
	}
	entries := make(map[string]SafetensorsEntry, len(rawMap))
	for k, v := range rawMap {
		if k == "__metadata__" {
			continue
		}
		var e SafetensorsEntry
		if err := json.Unmarshal(v, &e); err != nil {
			return nil, fmt.Errorf("train: parse tensor %s: %w", k, err)
		}
		entries[k] = e
	}
	return entries, nil
}
