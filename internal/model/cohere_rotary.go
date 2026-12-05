package model

import (
	"encoding/binary"
	"fmt"
	"math"
	"os"
)

func newHFCheckpointModel(cfg Config, man map[string]tensorMeta, raw []byte) (*Model, error) {
	if err := relayoutCohereRotaryTensors(cfg, man, raw); err != nil {
		return nil, err
	}
	if cfg.IsQwen35Hybrid() {
		_ = Qwen35TrunkShiftNormNames(man)
	}
	if os.Getenv("FAK_MODEL_GLM53_STATE_CONTRACT") == "1" {
		if err := ValidateGlm53StateTensorContract(Glm53ArchStateDescriptor{}, nil); err != nil {
			return nil, err
		}
	}
	return newModel(cfg, man, raw)
}

func (c Config) usesCohereInterleavedRope() bool {
	return c.archFamilyHas("cohere")
}

func relayoutCohereRotaryTensors(cfg Config, man map[string]tensorMeta, raw []byte) error {
	if !cfg.usesCohereInterleavedRope() {
		return nil
	}
	hd := cfg.HeadDim
	if hd <= 0 || hd%2 != 0 {
		return fmt.Errorf("model: cohere rotary re-layout needs an even head_dim, got %d", hd)
	}
	for l := 0; l < cfg.NumLayers; l++ {
		for _, tn := range []struct {
			name     string
			rowElems int
		}{
			{layerName(l, "self_attn.q_proj.weight"), 0},
			{layerName(l, "self_attn.k_proj.weight"), 0},
			{layerName(l, "self_attn.q_proj.bias"), 1},
			{layerName(l, "self_attn.k_proj.bias"), 1},
			{layerName(l, "self_attn.q_norm.weight"), 1},
			{layerName(l, "self_attn.k_norm.weight"), 1},
		} {
			meta, ok := man[tn.name]
			if !ok {
				continue
			}
			rowElems := tn.rowElems
			if rowElems == 0 {
				var err error
				if rowElems, err = rotaryRowElems(tn.name, meta); err != nil {
					return err
				}
			}
			if err := interleavedToHalfSplitRows(tn.name, meta, raw, hd, rowElems); err != nil {
				return err
			}
		}
	}
	return nil
}

// rotaryRowElems is the element width of one output row of a [out, in] projection.
func rotaryRowElems(name string, meta tensorMeta) (int, error) {
	if len(meta.Shape) == 0 || meta.Shape[0] <= 0 {
		return 0, fmt.Errorf("model: %s has no output dimension for the cohere rotary re-layout", name)
	}
	total := meta.Nbytes / 4
	if total%meta.Shape[0] != 0 {
		return 0, fmt.Errorf("model: %s has %d f32 values, not a multiple of its %d output rows", name, total, meta.Shape[0])
	}
	return total / meta.Shape[0], nil
}

func interleavedToHalfSplitRows(name string, meta tensorMeta, raw []byte, hd, rowElems int) error {
	if meta.Nbytes%4 != 0 {
		return fmt.Errorf("model: %s is not an f32 tensor (%d bytes)", name, meta.Nbytes)
	}
	total := meta.Nbytes / 4
	if rowElems <= 0 || total%rowElems != 0 {
		return fmt.Errorf("model: %s cannot be cut into %d-element rows (%d values)", name, rowElems, total)
	}
	rows := total / rowElems
	if rows%hd != 0 {
		return fmt.Errorf("model: %s has %d rotary rows, not a multiple of head_dim %d", name, rows, hd)
	}
	src := make([]float32, total)
	for i := 0; i < total; i++ {
		src[i] = math.Float32frombits(binary.LittleEndian.Uint32(raw[meta.Offset+i*4:]))
	}
	half := hd / 2
	for h := 0; h < rows/hd; h++ {
		base := h * hd
		for j := 0; j < half; j++ {
			for p := 0; p < 2; p++ {
				dst := (base + p*half + j) * rowElems
				from := src[(base+2*j+p)*rowElems:]
				for e := 0; e < rowElems; e++ {
					binary.LittleEndian.PutUint32(raw[meta.Offset+(dst+e)*4:], math.Float32bits(from[e]))
				}
			}
		}
	}
	return nil
}
