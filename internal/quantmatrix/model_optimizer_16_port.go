package quantmatrix

import (
	"encoding/json"
	"fmt"
	"sort"
)

// HFScaleLayout describes how quantization scales are laid out for a tensor.
type HFScaleLayout string

const (
	HFScaleLayoutPerTensor  HFScaleLayout = "per_tensor"
	HFScaleLayoutPerChannel HFScaleLayout = "per_channel"
	HFScaleLayoutBlock1D    HFScaleLayout = "block_1d"
	HFScaleLayoutBlock2D    HFScaleLayout = "block_2d"
)

// HFProducerMeta identifies the tool/version that emitted the sidecar contract.
type HFProducerMeta struct {
	Name    string `json:"name"`
	Version string `json:"version"`
}

// HFTensorScaleLayout describes per-tensor quantization and scale layout metadata.
type HFTensorScaleLayout struct {
	QuantAlgo        string        `json:"quant_algo"`
	ScaleLayout      HFScaleLayout `json:"scale_layout"`
	ScaleDtype       string        `json:"scale_dtype,omitempty"`
	GroupSize        int           `json:"group_size,omitempty"`
	BlockShape       []int         `json:"block_shape,omitempty"`
	ScaleTensorNames []string      `json:"scale_tensor_names,omitempty"`
	InputScaleName   string        `json:"input_scale_name,omitempty"`
	WeightScaleName  string        `json:"weight_scale_name,omitempty"`
	OutputScaleName  string        `json:"output_scale_name,omitempty"`
	Ignored          bool          `json:"ignored,omitempty"`
}

// HFEmbeddedQuantizationConfig mirrors the embedded quantization_config block in config.json.
type HFEmbeddedQuantizationConfig struct {
	QuantMethod      string          `json:"quant_method"`
	QuantAlgo        string          `json:"quant_algo"`
	KVCacheQuantAlgo string          `json:"kv_cache_quant_algo,omitempty"`
	GroupSize        int             `json:"group_size,omitempty"`
	ExcludeModules   []string        `json:"exclude_modules,omitempty"`
	Producer         *HFProducerMeta `json:"producer,omitempty"`
}

// HFQuantSidecarConfig is the top-level hf_quant_config.json sidecar contract.
type HFQuantSidecarConfig struct {
	Producer     HFProducerMeta                 `json:"producer"`
	Quantization HFEmbeddedQuantizationConfig   `json:"quantization"`
	Tensors      map[string]HFTensorScaleLayout `json:"tensors,omitempty"`
}

// Validate checks structural invariants of the sidecar and embedded quant config.
func (c *HFQuantSidecarConfig) Validate() error {
	if c.Producer.Name == "" {
		return fmt.Errorf("quantmatrix: producer.name is required")
	}
	if c.Quantization.QuantMethod == "" {
		return fmt.Errorf("quantmatrix: quantization.quant_method is required")
	}
	if c.Quantization.QuantAlgo == "" {
		return fmt.Errorf("quantmatrix: quantization.quant_algo is required")
	}
	for name, t := range c.Tensors {
		if name == "" {
			return fmt.Errorf("quantmatrix: empty tensor name in sidecar")
		}
		if t.Ignored {
			continue
		}
		if t.QuantAlgo == "" {
			return fmt.Errorf("quantmatrix: tensor %q missing quant_algo", name)
		}
		switch t.ScaleLayout {
		case HFScaleLayoutPerTensor, HFScaleLayoutPerChannel:
		case HFScaleLayoutBlock1D:
			if t.GroupSize <= 0 {
				return fmt.Errorf("quantmatrix: tensor %q block_1d requires group_size > 0", name)
			}
		case HFScaleLayoutBlock2D:
			if len(t.BlockShape) != 2 || t.BlockShape[0] <= 0 || t.BlockShape[1] <= 0 {
				return fmt.Errorf("quantmatrix: tensor %q block_2d requires positive 2D block_shape", name)
			}
		default:
			return fmt.Errorf("quantmatrix: tensor %q unknown scale_layout %q", name, t.ScaleLayout)
		}
	}
	return nil
}

// EmbeddedConfig returns a normalized copy suitable for embedding under config.json["quantization_config"].
func (c *HFQuantSidecarConfig) EmbeddedConfig() HFEmbeddedQuantizationConfig {
	out := c.Quantization
	prod := c.Producer
	out.Producer = &prod
	if len(c.Quantization.ExcludeModules) > 0 {
		out.ExcludeModules = append([]string(nil), c.Quantization.ExcludeModules...)
	}
	return out
}

// LookupTensor returns the scale layout for tensorName, or false if not present.
func (c *HFQuantSidecarConfig) LookupTensor(tensorName string) (HFTensorScaleLayout, bool) {
	if c.Tensors == nil {
		return HFTensorScaleLayout{}, false
	}
	v, ok := c.Tensors[tensorName]
	return v, ok
}

// SortedTensorNames returns deterministic sorted tensor keys in the sidecar.
func (c *HFQuantSidecarConfig) SortedTensorNames() []string {
	keys := make([]string, 0, len(c.Tensors))
	for k := range c.Tensors {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	return keys
}

// MarshalJSONIndented validates and serializes the sidecar contract as indented JSON.
func (c *HFQuantSidecarConfig) MarshalJSONIndented() ([]byte, error) {
	if err := c.Validate(); err != nil {
		return nil, err
	}
	return json.MarshalIndent(c, "", "  ")
}

// ParseHFQuantSidecarConfig parses and validates hf_quant_config.json bytes.
func ParseHFQuantSidecarConfig(data []byte) (*HFQuantSidecarConfig, error) {
	var cfg HFQuantSidecarConfig
	if err := json.Unmarshal(data, &cfg); err != nil {
		return nil, fmt.Errorf("quantmatrix: parse hf_quant_config: %w", err)
	}
	if err := cfg.Validate(); err != nil {
		return nil, err
	}
	return &cfg, nil
}
