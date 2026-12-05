package model

import "fmt"

const (
	suffixQKVProj    = "self_attn.qkv_proj.weight"
	suffixGateUpProj = "mlp.gate_up_proj.weight"

	suffixQProj    = "self_attn.q_proj.weight"
	suffixKProj    = "self_attn.k_proj.weight"
	suffixVProj    = "self_attn.v_proj.weight"
	suffixGateProj = "mlp.gate_proj.weight"
	suffixUpProj   = "mlp.up_proj.weight"
)

type fusedPart struct {
	suffix string
	rows   int
}

func splitFusedProjections(cfg Config, man map[string]tensorMeta) error {
	nH, nKV, hd := cfg.NumHeads, cfg.NumKVHeads, cfg.HeadDim
	I := cfg.IntermediateSize

	qkvParts := []fusedPart{
		{suffixQProj, nH * hd},
		{suffixKProj, nKV * hd},
		{suffixVProj, nKV * hd},
	}
	gateUpParts := []fusedPart{
		{suffixGateProj, I},
		{suffixUpProj, I},
	}

	for l := 0; l < cfg.NumLayers; l++ {
		pre := layerPrefix(l)
		if err := splitOneFused(man, pre, suffixQKVProj, qkvParts); err != nil {
			return err
		}
		if err := splitOneFused(man, pre, suffixGateUpProj, gateUpParts); err != nil {
			return err
		}
	}
	return nil
}

func splitOneFused(man map[string]tensorMeta, pre, fusedSuffix string, parts []fusedPart) error {
	fusedName := pre + fusedSuffix
	meta, ok := man[fusedName]
	if !ok {
		return nil // not a fused checkpoint for this tensor — no-op
	}
	if len(meta.Shape) != 2 {
		return fmt.Errorf("model: fused tensor %s has shape %v, want 2-D [out,in]", fusedName, meta.Shape)
	}
	out, in := meta.Shape[0], meta.Shape[1]

	wantRows := 0
	for _, p := range parts {
		wantRows += p.rows
	}
	if out != wantRows {
		return fmt.Errorf("model: fused tensor %s has %d rows, config implies %d (%s)",
			fusedName, out, wantRows, partsDesc(parts))
	}
	if meta.Nbytes != out*in*4 {
		return fmt.Errorf("model: fused tensor %s has %d bytes, shape [%d,%d] f32 implies %d",
			fusedName, meta.Nbytes, out, in, out*in*4)
	}

	rowBytes := in * 4
	cursor := meta.Offset
	for _, p := range parts {
		name := pre + p.suffix
		if _, exists := man[name]; exists {
			return fmt.Errorf("model: cannot split %s: component %s already present", fusedName, name)
		}
		nbytes := p.rows * rowBytes
		man[name] = tensorMeta{
			Dtype:  meta.Dtype,
			Shape:  []int{p.rows, in},
			Offset: cursor,
			Nbytes: nbytes,
		}
		cursor += nbytes
	}
	delete(man, fusedName)
	return nil
}

func partsDesc(parts []fusedPart) string {
	s := ""
	for i, p := range parts {
		if i > 0 {
			s += "+"
		}
		s += fmt.Sprintf("%d", p.rows)
	}
	return s
}
