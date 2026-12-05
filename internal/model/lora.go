package model

import (
	"encoding/binary"
	"encoding/json"
	"fmt"
	"math"
	"path/filepath"
	"sort"
	"strings"
)

type LoRAAdapter struct {
	Adapter string  // bundle name, e.g. "math-lora" — the unit of dynamic switching
	Target  string  // base weight patched, e.g. "model.layers.0.self_attn.q_proj.weight"
	In      int     // base input features
	Out     int     // base output features
	Rank    int     // low-rank inner dimension
	Alpha   float64 // PEFT lora_alpha; the applied scaling is Alpha/Rank
	A       []float32
	B       []float32
}

// Scaling is the PEFT scaling factor alpha/Rank that ΔW is multiplied by.
func (a *LoRAAdapter) Scaling() float32 { return float32(a.Alpha / float64(a.Rank)) }

func (a *LoRAAdapter) validate() error {
	if a.Rank <= 0 || a.In <= 0 || a.Out <= 0 {
		return fmt.Errorf("lora %q/%q: non-positive dim (rank=%d in=%d out=%d)", a.Adapter, a.Target, a.Rank, a.In, a.Out)
	}
	if len(a.A) != a.Rank*a.In {
		return fmt.Errorf("lora %q/%q: A has %d values, want rank*in=%d", a.Adapter, a.Target, len(a.A), a.Rank*a.In)
	}
	if len(a.B) != a.Out*a.Rank {
		return fmt.Errorf("lora %q/%q: B has %d values, want out*rank=%d", a.Adapter, a.Target, len(a.B), a.Out*a.Rank)
	}
	if a.Alpha == 0 {
		return fmt.Errorf("lora %q/%q: zero alpha", a.Adapter, a.Target)
	}
	return nil
}

func (a *LoRAAdapter) Delta(x []float32) []float32 {
	if len(x) != a.In {
		panic(fmt.Sprintf("lora %q/%q: Delta input len %d != in %d", a.Adapter, a.Target, len(x), a.In))
	}
	ax := matRows(a.A, x, a.Rank, a.In)    // [Rank]
	bax := matRows(a.B, ax, a.Out, a.Rank) // [Out]
	s := a.Scaling()
	for o := range bax {
		bax[o] *= s
	}
	return bax
}

func (a *LoRAAdapter) MergeInto(w []float32) error {
	if len(w) != a.Out*a.In {
		return fmt.Errorf("lora %q/%q: base weight has %d values, want out*in=%d", a.Adapter, a.Target, len(w), a.Out*a.In)
	}
	s := a.Scaling()
	for o := 0; o < a.Out; o++ {
		brow := a.B[o*a.Rank : o*a.Rank+a.Rank]
		wrow := w[o*a.In : o*a.In+a.In]
		for r := 0; r < a.Rank; r++ {
			c := s * brow[r]
			if c == 0 {
				continue
			}
			arow := a.A[r*a.In : r*a.In+a.In]
			for i := 0; i < a.In; i++ {
				wrow[i] += c * arow[i]
			}
		}
	}
	return nil
}

func (a *LoRAAdapter) OverheadFraction() float64 {
	return float64(a.Rank) * float64(a.In+a.Out) / (float64(a.In) * float64(a.Out))
}

type LoRASet struct {
	byTarget map[string][]*LoRAAdapter // base weight name -> adapters, in add order
	active   map[string]bool           // bundle name -> on (absent/false => off)
}

// NewLoRASet returns an empty, ready set.
func NewLoRASet() *LoRASet {
	return &LoRASet{byTarget: map[string][]*LoRAAdapter{}, active: map[string]bool{}}
}

func (s *LoRASet) Add(a *LoRAAdapter) error {
	if a == nil {
		return fmt.Errorf("lora: nil adapter")
	}
	if err := a.validate(); err != nil {
		return err
	}
	s.byTarget[a.Target] = append(s.byTarget[a.Target], a)
	if _, seen := s.active[a.Adapter]; !seen {
		s.active[a.Adapter] = true
	}
	return nil
}

func (s *LoRASet) Activate(bundle string)   { s.active[bundle] = true }
func (s *LoRASet) Deactivate(bundle string) { s.active[bundle] = false }

// IsActive reports whether a bundle currently contributes.
func (s *LoRASet) IsActive(bundle string) bool { return s.active[bundle] }

// Bundles returns the loaded bundle names, sorted.
func (s *LoRASet) Bundles() []string {
	seen := map[string]bool{}
	for _, as := range s.byTarget {
		for _, a := range as {
			seen[a.Adapter] = true
		}
	}
	out := make([]string, 0, len(seen))
	for b := range seen {
		out = append(out, b)
	}
	sort.Strings(out)
	return out
}

// activeFor returns the active adapters patching one target, in add order.
func (s *LoRASet) activeFor(target string) []*LoRAAdapter {
	var out []*LoRAAdapter
	for _, a := range s.byTarget[target] {
		if s.active[a.Adapter] {
			out = append(out, a)
		}
	}
	return out
}

func (s *LoRASet) Targets() []string {
	var out []string
	for target := range s.byTarget {
		if len(s.activeFor(target)) > 0 {
			out = append(out, target)
		}
	}
	sort.Strings(out)
	return out
}

func (s *LoRASet) Delta(target string, x []float32) []float32 {
	active := s.activeFor(target)
	if len(active) == 0 {
		return nil
	}
	sum := active[0].Delta(x)
	for _, a := range active[1:] {
		d := a.Delta(x)
		for o := range sum {
			sum[o] += d[o]
		}
	}
	return sum
}

// MergeInto folds every active adapter for target into base weight w in place.
func (s *LoRASet) MergeInto(target string, w []float32) error {
	for _, a := range s.activeFor(target) {
		if err := a.MergeInto(w); err != nil {
			return err
		}
	}
	return nil
}

func (m *Model) MergeLoRA(set *LoRASet) error {
	if set == nil {
		return nil
	}
	for _, target := range set.Targets() {
		meta, ok := m.manifest[target]
		if !ok {
			return fmt.Errorf("lora: base weight %q is not f32-resident; merge needs the f32 weight (quantized-store merge is not yet supported)", target)
		}
		if len(meta.Shape) != 2 {
			return fmt.Errorf("lora: base weight %q has shape %v, want 2-D [out,in]", target, meta.Shape)
		}
		out, in := meta.Shape[0], meta.Shape[1]
		for _, a := range set.activeFor(target) {
			if a.Out != out || a.In != in {
				return fmt.Errorf("lora %q: adapter dims [out=%d,in=%d] != base %q [out=%d,in=%d]", a.Adapter, a.Out, a.In, target, out, in)
			}
		}
		w := m.tensor(target) // zero-copy mutable view into m.raw
		if err := set.MergeInto(target, w); err != nil {
			return err
		}
	}
	return nil
}

func (m *Model) SetLoRA(set *LoRASet) { m.lora = set }

// ClearLoRA removes any installed adapters, restoring the unadapted decode path.
func (m *Model) ClearLoRA() { m.lora = nil }

func (m *Model) loraApply(name string, x, y []float32) bool {
	if m.lora == nil {
		return false
	}
	d := m.lora.Delta(name, x)
	if d == nil {
		return false
	}
	for o := range y {
		y[o] += d[o]
	}
	return true
}

// LoRAConfig is the subset of PEFT's adapter_config.json this loader reads.
type LoRAConfig struct {
	R             int      `json:"r"`
	Alpha         float64  `json:"lora_alpha"`
	TargetModules []string `json:"target_modules"`
	PeftType      string   `json:"peft_type"`
}

func LoadLoRAAdapter(dir string) (*LoRASet, error) {
	set := NewLoRASet()
	if err := AddLoRAAdapter(set, dir); err != nil {
		return nil, err
	}
	return set, nil
}

func AddLoRAAdapter(set *LoRASet, dir string) error {
	var cfg LoRAConfig
	if err := readJSON(filepath.Join(dir, "adapter_config.json"), &cfg); err != nil {
		return fmt.Errorf("lora: adapter_config.json: %w", err)
	}
	if cfg.R <= 0 {
		return fmt.Errorf("lora: adapter_config.json has non-positive r=%d", cfg.R)
	}
	if cfg.PeftType != "" && !strings.EqualFold(cfg.PeftType, "LORA") {
		return fmt.Errorf("lora: unsupported peft_type %q (only LORA)", cfg.PeftType)
	}
	tensors, err := readLoRASafetensors(filepath.Join(dir, "adapter_model.safetensors"))
	if err != nil {
		return err
	}
	bundle := filepath.Base(filepath.Clean(dir))
	adapters, err := parseLoRATensors(bundle, cfg, tensors)
	if err != nil {
		return err
	}
	for _, a := range adapters {
		if err := set.Add(a); err != nil {
			return err
		}
	}
	return nil
}

func readLoRASafetensors(path string) ([]NamedTensorF32, error) {
	sf, err := openSafetensorsFile(path)
	if err != nil {
		return nil, fmt.Errorf("lora: %w", err)
	}
	defer func() { _ = sf.Close() }()

	names := safetensorsTensorNames(sf.hdr)
	out := make([]NamedTensorF32, 0, len(names))
	for _, name := range names {
		var e stEntry
		if err := json.Unmarshal(sf.hdr[name], &e); err != nil {
			return nil, fmt.Errorf("lora: tensor %q header: %w", name, err)
		}
		raw, err := sf.tensorBytes(e)
		if err != nil {
			return nil, fmt.Errorf("lora: tensor %q bytes: %w", name, err)
		}
		f32b, err := decodeSafetensorF32(name, e, raw)
		if err != nil {
			return nil, fmt.Errorf("lora: %w", err)
		}
		out = append(out, NamedTensorF32{Name: name, Shape: e.Shape, Data: f32sFromLE(f32b)})
	}
	return out, nil
}

func f32sFromLE(b []byte) []float32 {
	n := len(b) / 4
	out := make([]float32, n)
	for i := 0; i < n; i++ {
		out[i] = math.Float32frombits(binary.LittleEndian.Uint32(b[i*4:]))
	}
	return out
}

func parseLoRATensors(bundle string, cfg LoRAConfig, tensors []NamedTensorF32) ([]*LoRAAdapter, error) {
	type pair struct{ a, b *NamedTensorF32 }
	pairs := map[string]*pair{}
	order := []string{}
	get := func(target string) *pair {
		p, ok := pairs[target]
		if !ok {
			p = &pair{}
			pairs[target] = p
			order = append(order, target)
		}
		return p
	}
	for i := range tensors {
		t := &tensors[i]
		name := strings.TrimPrefix(t.Name, "base_model.model.")
		switch {
		case strings.HasSuffix(name, ".lora_A.weight"):
			get(strings.TrimSuffix(name, ".lora_A.weight") + ".weight").a = t
		case strings.HasSuffix(name, ".lora_B.weight"):
			get(strings.TrimSuffix(name, ".lora_B.weight") + ".weight").b = t
		default:
			// Non-factor tensors (e.g. modules_to_save copies) are not LoRA factors.
		}
	}
	if len(order) == 0 {
		return nil, fmt.Errorf("lora %q: no lora_A/lora_B factor tensors found", bundle)
	}
	alpha := cfg.Alpha
	if alpha == 0 {
		alpha = float64(cfg.R) // PEFT default scaling 1.0 when alpha is unset
	}
	out := make([]*LoRAAdapter, 0, len(order))
	for _, target := range order {
		p := pairs[target]
		if p.a == nil || p.b == nil {
			return nil, fmt.Errorf("lora %q: target %q missing %s factor", bundle, target, missingFactor(p.a, p.b))
		}
		if len(p.a.Shape) != 2 || len(p.b.Shape) != 2 {
			return nil, fmt.Errorf("lora %q: target %q factors must be 2-D (A=%v B=%v)", bundle, target, p.a.Shape, p.b.Shape)
		}
		rank, in := p.a.Shape[0], p.a.Shape[1]
		out2, rankB := p.b.Shape[0], p.b.Shape[1]
		if rank != rankB {
			return nil, fmt.Errorf("lora %q: target %q rank mismatch (A rank=%d, B rank=%d)", bundle, target, rank, rankB)
		}
		a := &LoRAAdapter{
			Adapter: bundle, Target: target,
			In: in, Out: out2, Rank: rank, Alpha: alpha,
			A: p.a.Data, B: p.b.Data,
		}
		if err := a.validate(); err != nil {
			return nil, err
		}
		out = append(out, a)
	}
	sort.Slice(out, func(i, j int) bool { return out[i].Target < out[j].Target })
	return out, nil
}

func missingFactor(a, b *NamedTensorF32) string {
	if a == nil {
		return "lora_A"
	}
	if b == nil {
		return "lora_B"
	}
	return "?"
}
