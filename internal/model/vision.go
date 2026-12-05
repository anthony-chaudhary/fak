package model

import (
	"encoding/binary"
	"fmt"
	"math"
	"sort"
	"strings"
)

var RetainVision bool

type VisionConfig struct {
	HiddenSize    int     // ViT hidden width (clip.vision.embedding_length)
	NumLayers     int     // ViT block count (clip.vision.block_count); drives the resolver's per-layer template
	NumHeads      int     // ViT attention heads (clip.vision.attention.head_count)
	FFNLength     int     // ViT MLP inner size (clip.vision.feed_forward_length)
	PatchSize     int     // conv patch edge in pixels (clip.vision.patch_size)
	ImageSize     int     // native square input edge (clip.vision.image_size)
	ProjOutDim    int     // projector output width = decoder hidden size (mm.* out features)
	ProjectorType string  // llama.cpp clip.projector_type (e.g. "mlp", "qwen2vl_merger")
	LNEps         float32 // ViT layernorm epsilon (clip.vision.attention.layer_norm_epsilon)
	MergeSize     int     // spatial patch-merge factor for Qwen2/2.5-VL (1 when absent)
}

type VisionTower struct {
	Cfg      VisionConfig
	manifest map[string]tensorMeta
	raw      []byte
}

func NewVisionTower(cfg VisionConfig, tensors []NamedTensorF32) (*VisionTower, error) {
	man := make(map[string]tensorMeta, len(tensors))
	var raw []byte
	off := 0
	for _, t := range tensors {
		if t.Name == "" {
			return nil, fmt.Errorf("model: vision tower: empty tensor name")
		}
		if _, ok := man[t.Name]; ok {
			return nil, fmt.Errorf("model: vision tower: duplicate tensor %s", t.Name)
		}
		elems, err := tensorShapeElems(t.Name, t.Shape)
		if err != nil {
			return nil, err
		}
		if elems != len(t.Data) {
			return nil, fmt.Errorf("model: vision tensor %s has %d values, shape wants %d", t.Name, len(t.Data), elems)
		}
		nbytes := len(t.Data) * 4
		if nbytes/4 != len(t.Data) || off > math.MaxInt-nbytes {
			return nil, fmt.Errorf("model: vision tensor %s byte size overflows int", t.Name)
		}
		start := len(raw)
		raw = append(raw, make([]byte, nbytes)...)
		for i, v := range t.Data {
			binary.LittleEndian.PutUint32(raw[start+i*4:], math.Float32bits(v))
		}
		shape := append([]int(nil), t.Shape...)
		man[t.Name] = tensorMeta{Dtype: "f32", Shape: shape, Offset: off, Nbytes: nbytes}
		off += nbytes
	}
	return &VisionTower{Cfg: cfg, manifest: man, raw: raw}, nil
}

// Config returns the tower's parsed geometry.
func (t *VisionTower) Config() VisionConfig { return t.Cfg }

func (t *VisionTower) Bytes() int64 { return int64(len(t.raw)) }

func (t *VisionTower) TensorNames() []string {
	names := make([]string, 0, len(t.manifest))
	for n := range t.manifest {
		names = append(names, n)
	}
	sort.Strings(names)
	return names
}

func (t *VisionTower) has(name string) bool {
	_, ok := t.manifest[name]
	return ok
}

func (t *VisionTower) tensor(name string) []float32 {
	return manifestTensor(t.manifest, t.raw, "vision tower ", name)
}

func (t *VisionTower) tensorOptional(name string) []float32 {
	if t.has(name) {
		return t.tensor(name)
	}
	return nil
}

func (m *Model) AttachVisionTower(tower *VisionTower) error {
	if tower == nil {
		return fmt.Errorf("model: attach vision tower: nil tower")
	}
	if m.Vision != nil {
		return fmt.Errorf("model: attach vision tower: this model already carries a vision tower (%d tensor(s), %d bytes); attaching is one-shot",
			len(m.Vision.manifest), m.Vision.Bytes())
	}
	if _, err := newVisionEncoder(tower, m.Cfg.HiddenSize); err != nil {
		return fmt.Errorf("model: attach vision tower: %w", err)
	}
	m.Vision = tower
	return nil
}

func extractQwen35VisionTower(man map[string]tensorMeta, raw []byte) (*VisionTower, error) {
	const prefix = "model.visual."
	var names []string
	for n := range man {
		if strings.HasPrefix(n, prefix) {
			names = append(names, n)
		}
	}
	if len(names) == 0 {
		return nil, nil
	}
	sort.Strings(names)
	tensors := make([]NamedTensorF32, 0, len(names))
	for _, n := range names {
		meta := man[n]
		if meta.Nbytes%4 != 0 {
			return nil, fmt.Errorf("model: vision tensor %s is %d bytes, not an f32 multiple", n, meta.Nbytes)
		}
		nf := meta.Nbytes / 4
		if meta.Offset < 0 || meta.Offset+meta.Nbytes > len(raw) {
			return nil, fmt.Errorf("model: vision tensor %s [%d,%d) out of raw bounds %d", n, meta.Offset, meta.Offset+meta.Nbytes, len(raw))
		}
		data := make([]float32, nf)
		for i := 0; i < nf; i++ {
			data[i] = math.Float32frombits(binary.LittleEndian.Uint32(raw[meta.Offset+i*4:]))
		}
		shape := append([]int(nil), meta.Shape...)
		tensors = append(tensors, NamedTensorF32{Name: n, Shape: shape, Data: data})
		delete(man, n)
	}
	cfg := VisionConfig{NumLayers: countIndexedChildren(names, prefix+"blocks."), MergeSize: 1}
	return NewVisionTower(cfg, tensors)
}

func countIndexedChildren(names []string, prefix string) int {
	max := -1
	for _, n := range names {
		if !strings.HasPrefix(n, prefix) {
			continue
		}
		rest := n[len(prefix):]
		dot := strings.IndexByte(rest, '.')
		if dot <= 0 {
			continue
		}
		idx, ok := atoiStrict(rest[:dot])
		if !ok {
			continue
		}
		if idx > max {
			max = idx
		}
	}
	return max + 1
}

func atoiStrict(s string) (int, bool) {
	if s == "" {
		return 0, false
	}
	n := 0
	for i := 0; i < len(s); i++ {
		c := s[i]
		if c < '0' || c > '9' {
			return 0, false
		}
		n = n*10 + int(c-'0')
	}
	return n, true
}

func ResolveVisionTensorNames(cfg VisionConfig, manifest map[string]tensorMeta) (*Resolution, error) {
	return resolveAgainstSpec(visionSpec(cfg), cfg.NumLayers, manifest)
}

func visionSpec(cfg VisionConfig) resolverSpec {
	return resolverSpec{
		family: "vision-clip",
		globals: []tensorReq{
			{canonical: "v.patch_embd.weight", aliases: []string{"model.visual.patch_embed.proj.weight"}},
			{canonical: "v.patch_embd.bias", aliases: []string{"model.visual.patch_embed.proj.bias"}, optional: true},
			{canonical: "v.position_embd.weight", aliases: []string{"model.visual.pos_embed", "model.visual.position_embedding.weight"}, optional: true},
			{canonical: "v.post_ln.weight", aliases: []string{"model.visual.post_layernorm.weight", "model.visual.merger.ln_q.weight"}, optional: true},
			{canonical: "v.post_ln.bias", aliases: []string{"model.visual.post_layernorm.bias"}, optional: true},
			{canonical: "mm.0.weight", aliases: []string{"model.visual.merger.mlp.0.weight", "mm.mlp.0.weight"}},
			{canonical: "mm.0.bias", aliases: []string{"model.visual.merger.mlp.0.bias"}, optional: true},
			{canonical: "mm.2.weight", aliases: []string{"model.visual.merger.mlp.2.weight"}, optional: true},
			{canonical: "mm.2.bias", aliases: []string{"model.visual.merger.mlp.2.bias"}, optional: true},
		},
		perLayer: func(l int) []tensorReq {
			p := "v.blk." + itoa(l) + "."
			hf := "model.visual.blocks." + itoa(l) + "."
			return []tensorReq{
				{canonical: p + "attn_q.weight", aliases: []string{hf + "attn.q.weight"}},
				{canonical: p + "attn_q.bias", aliases: []string{hf + "attn.q.bias"}, optional: true},
				{canonical: p + "attn_k.weight", aliases: []string{hf + "attn.k.weight"}},
				{canonical: p + "attn_k.bias", aliases: []string{hf + "attn.k.bias"}, optional: true},
				{canonical: p + "attn_v.weight", aliases: []string{hf + "attn.v.weight"}},
				{canonical: p + "attn_v.bias", aliases: []string{hf + "attn.v.bias"}, optional: true},
				{canonical: p + "attn_out.weight", aliases: []string{hf + "attn.proj.weight"}},
				{canonical: p + "attn_out.bias", aliases: []string{hf + "attn.proj.bias"}, optional: true},
				{canonical: p + "ln1.weight", aliases: []string{hf + "norm1.weight"}},
				{canonical: p + "ln1.bias", aliases: []string{hf + "norm1.bias"}, optional: true},
				{canonical: p + "ln2.weight", aliases: []string{hf + "norm2.weight"}},
				{canonical: p + "ln2.bias", aliases: []string{hf + "norm2.bias"}, optional: true},
				{canonical: p + "ffn_up.weight", aliases: []string{hf + "mlp.fc1.weight"}},
				{canonical: p + "ffn_up.bias", aliases: []string{hf + "mlp.fc1.bias"}, optional: true},
				{canonical: p + "ffn_down.weight", aliases: []string{hf + "mlp.fc2.weight"}},
				{canonical: p + "ffn_down.bias", aliases: []string{hf + "mlp.fc2.bias"}, optional: true},
			}
		},
	}
}
