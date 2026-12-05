package model

import (
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

var ErrModelOptNVFP4Config = errors.New("model: unsupported ModelOpt quantization config")

var ErrModelOptMixedGroupUnsupported = errors.New("model: ModelOpt mixed-precision group not executable (execution is not wired yet: fak#14364, fak#14365)")

var ErrModelOptNVFP4Checkpoint = errors.New("model: invalid ModelOpt NVFP4 checkpoint")

const ModelOptMXFP8BlockSize = 32

type ModelOptMixedGroupKind string

const (
	ModelOptMixedGroupNVFP4 ModelOptMixedGroupKind = "NVFP4"
	ModelOptMixedGroupMXFP8 ModelOptMixedGroupKind = "MXFP8"
)

// ModelOptMixedQuantSpec is one weights or input_activations quant spec.
type ModelOptMixedQuantSpec struct {
	NumBits   int
	GroupSize int
	Dynamic   bool
}

type ModelOptMixedGroupSpec struct {
	Name    string
	Kind    ModelOptMixedGroupKind
	Weights ModelOptMixedQuantSpec
	Inputs  *ModelOptMixedQuantSpec // nil when the group declares no input_activations
	Targets int
}

type ModelOptMixedConfig struct {
	QuantAlgo       string
	Groups          []ModelOptMixedGroupSpec // sorted by group name
	QuantizedLayers int
}

type ModelOptNVFP4Config struct {
	QuantAlgo      string
	GroupSize      int
	ExcludeModules []string
	Mixed          *ModelOptMixedConfig // non-nil for MIXED_PRECISION declarations
}

type modelOptQuantDecl struct {
	QuantMethod    string   `json:"quant_method"`
	QuantAlgo      string   `json:"quant_algo"`
	GroupSize      int      `json:"group_size"`
	ExcludeModules []string `json:"exclude_modules"`
}

type modelOptQuantSpecDecl struct {
	NumBits   int    `json:"num_bits"`
	GroupSize int    `json:"group_size"`
	Dynamic   bool   `json:"dynamic"`
	Type      string `json:"type"`
	Strategy  string `json:"strategy"`
}

type modelOptMixedGroupDecl struct {
	Weights          *modelOptQuantSpecDecl `json:"weights"`
	InputActivations *modelOptQuantSpecDecl `json:"input_activations"`
	Targets          []string               `json:"targets"`
}

type modelOptLayerQuantDecl struct {
	Weights          *modelOptQuantSpecDecl `json:"weights"`
	InputActivations *modelOptQuantSpecDecl `json:"input_activations"`
}

type modelOptMixedDecl struct {
	modelOptQuantDecl
	ConfigGroups    map[string]modelOptMixedGroupDecl `json:"config_groups"`
	QuantizedLayers map[string]modelOptLayerQuantDecl `json:"quantized_layers"`
	Ignore          []string                          `json:"ignore"`
}

func ReadModelOptNVFP4Config(dir string) (cfg ModelOptNVFP4Config, ok bool, err error) {
	var decl *modelOptMixedDecl
	if b, rerr := os.ReadFile(filepath.Join(dir, "config.json")); rerr == nil {
		var doc struct {
			QuantizationConfig *modelOptMixedDecl `json:"quantization_config"`
		}
		if err := json.Unmarshal(b, &doc); err != nil {
			return cfg, false, fmt.Errorf("modelopt config.json: %w", err)
		}
		if q := doc.QuantizationConfig; q != nil &&
			(strings.EqualFold(q.QuantMethod, "modelopt") || strings.EqualFold(q.QuantMethod, "modelopt_mixed")) {
			decl = q
		}
	}
	if b, rerr := os.ReadFile(filepath.Join(dir, "hf_quant_config.json")); rerr == nil {
		var doc struct {
			Producer struct {
				Name string `json:"name"`
			} `json:"producer"`
			Quantization *modelOptMixedDecl `json:"quantization"`
		}
		if err := json.Unmarshal(b, &doc); err != nil {
			return cfg, false, fmt.Errorf("modelopt hf_quant_config.json: %w", err)
		}
		if doc.Quantization != nil && strings.EqualFold(doc.Producer.Name, "modelopt") {
			if decl != nil && !strings.EqualFold(decl.QuantAlgo, doc.Quantization.QuantAlgo) {
				return cfg, false, fmt.Errorf("%w: config.json quant_algo %q disagrees with hf_quant_config.json %q",
					ErrModelOptNVFP4Config, decl.QuantAlgo, doc.Quantization.QuantAlgo)
			}
			if decl == nil {
				decl = doc.Quantization
			}
		}
	}
	if decl == nil {
		return cfg, false, nil
	}
	if strings.EqualFold(decl.QuantAlgo, "MIXED_PRECISION") || decl.ConfigGroups != nil {
		return readModelOptMixedConfig(decl)
	}
	if !strings.EqualFold(decl.QuantAlgo, "NVFP4") {
		return cfg, true, fmt.Errorf("%w: quant_algo %q (only NVFP4 is admitted)", ErrModelOptNVFP4Config, decl.QuantAlgo)
	}
	if decl.GroupSize != 0 && decl.GroupSize != compute.NVFP4BlockSize {
		return cfg, true, fmt.Errorf("%w: group_size %d (NVFP4 requires %d)", ErrModelOptNVFP4Config, decl.GroupSize, compute.NVFP4BlockSize)
	}
	return ModelOptNVFP4Config{
		QuantAlgo:      "NVFP4",
		GroupSize:      compute.NVFP4BlockSize,
		ExcludeModules: append([]string(nil), decl.ExcludeModules...),
	}, true, nil
}

func readModelOptMixedConfig(decl *modelOptMixedDecl) (ModelOptNVFP4Config, bool, error) {
	groups, err := parseModelOptMixedGroups(decl.ConfigGroups)
	if err != nil {
		return ModelOptNVFP4Config{}, true, err
	}
	return ModelOptNVFP4Config{
		QuantAlgo:      "MIXED_PRECISION",
		ExcludeModules: append([]string(nil), decl.ExcludeModules...),
		Mixed: &ModelOptMixedConfig{
			QuantAlgo:       "MIXED_PRECISION",
			Groups:          groups,
			QuantizedLayers: len(decl.QuantizedLayers),
		},
	}, true, nil
}

func modelOptMixedGroupKind(spec modelOptQuantSpecDecl) (ModelOptMixedGroupKind, error) {
	if spec.Type != "" && !strings.EqualFold(spec.Type, "float") {
		return "", fmt.Errorf("%w: quant type %q (only float is admitted)", ErrModelOptNVFP4Config, spec.Type)
	}
	switch {
	case spec.NumBits == 4 && spec.GroupSize == compute.NVFP4BlockSize:
		return ModelOptMixedGroupNVFP4, nil
	case spec.NumBits == 8 && spec.GroupSize == ModelOptMXFP8BlockSize:
		return ModelOptMixedGroupMXFP8, nil
	default:
		return "", fmt.Errorf("%w: %d-bit group-%d spec (only 4-bit group-%d NVFP4 and 8-bit group-%d MXFP8 are admitted)",
			ErrModelOptNVFP4Config, spec.NumBits, spec.GroupSize, compute.NVFP4BlockSize, ModelOptMXFP8BlockSize)
	}
}

func parseModelOptMixedGroups(groups map[string]modelOptMixedGroupDecl) ([]ModelOptMixedGroupSpec, error) {
	names := make([]string, 0, len(groups))
	for name := range groups {
		names = append(names, name)
	}
	sort.Strings(names)
	specs := make([]ModelOptMixedGroupSpec, 0, len(names))
	for _, name := range names {
		g := groups[name]
		if g.Weights == nil {
			return nil, fmt.Errorf("%w: config group %q declares no weights spec", ErrModelOptNVFP4Config, name)
		}
		kind, err := modelOptMixedGroupKind(*g.Weights)
		if err != nil {
			return nil, fmt.Errorf("config group %q weights: %w", name, err)
		}
		var inputs *ModelOptMixedQuantSpec
		if g.InputActivations != nil {
			inKind, err := modelOptMixedGroupKind(*g.InputActivations)
			if err != nil {
				return nil, fmt.Errorf("config group %q input_activations: %w", name, err)
			}
			if inKind != kind {
				return nil, fmt.Errorf("%w: config group %q mixes %s weights with %s input_activations", ErrModelOptNVFP4Config, name, kind, inKind)
			}
			inputs = &ModelOptMixedQuantSpec{NumBits: g.InputActivations.NumBits, GroupSize: g.InputActivations.GroupSize, Dynamic: g.InputActivations.Dynamic}
		}
		specs = append(specs, ModelOptMixedGroupSpec{
			Name:    name,
			Kind:    kind,
			Weights: ModelOptMixedQuantSpec{NumBits: g.Weights.NumBits, GroupSize: g.Weights.GroupSize, Dynamic: g.Weights.Dynamic},
			Inputs:  inputs,
			Targets: len(g.Targets),
		})
	}
	return specs, nil
}

// modelOptMixedKindLabel renders one group kind with its bit/group envelope.
func modelOptMixedKindLabel(kind ModelOptMixedGroupKind) string {
	switch kind {
	case ModelOptMixedGroupNVFP4:
		return fmt.Sprintf("%s (4-bit group-%d)", kind, compute.NVFP4BlockSize)
	case ModelOptMixedGroupMXFP8:
		return fmt.Sprintf("%s (8-bit group-%d)", kind, ModelOptMXFP8BlockSize)
	default:
		return string(kind)
	}
}

func refuseModelOptMixed(mixed *ModelOptMixedConfig) error {
	if len(mixed.Groups) == 0 {
		return fmt.Errorf("%w: MIXED_PRECISION declaration with no parsable config groups", ErrModelOptMixedGroupUnsupported)
	}
	type kindTally struct{ groups, targets int }
	tally := map[ModelOptMixedGroupKind]*kindTally{}
	for _, g := range mixed.Groups {
		t := tally[g.Kind]
		if t == nil {
			t = &kindTally{}
			tally[g.Kind] = t
		}
		t.groups++
		t.targets += g.Targets
	}
	parts := make([]string, 0, len(tally))
	for _, kind := range []ModelOptMixedGroupKind{ModelOptMixedGroupNVFP4, ModelOptMixedGroupMXFP8} {
		if t := tally[kind]; t != nil {
			plural := "groups"
			if t.groups == 1 {
				plural = "group"
			}
			parts = append(parts, fmt.Sprintf("%d %s %s over %d targets", t.groups, modelOptMixedKindLabel(kind), plural, t.targets))
		}
	}
	return fmt.Errorf("%w: %s", ErrModelOptMixedGroupUnsupported, strings.Join(parts, " + "))
}

func qwen35CanonicalWeightName(cfg Config, name string) (canonical string, keep bool) {
	if !cfg.IsQwen35Hybrid() {
		return name, true
	}
	const lm = "model.language_model."
	switch {
	case strings.HasPrefix(name, lm):
		name = "model." + name[len(lm):]
	case strings.HasPrefix(name, "model.visual."):
		if !RetainVision {
			return "", false
		}
	case strings.HasPrefix(name, "mtp."):
		if !RetainMTP {
			return "", false
		}
	}
	for l := 0; l < cfg.NumLayers; l++ {
		if !cfg.isLinearAttnLayer(l) {
			continue
		}
		p := layerPrefix(l)
		switch name {
		case p + "self_attn.qkv_proj.weight":
			return p + "linear_attn.in_proj_qkv.weight", true
		case p + "self_attn.q_gate_proj.weight":
			return p + "linear_attn.in_proj_z.weight", true
		}
	}
	return name, true
}

type ModelOptNVFP4Checkpoint struct {
	sources map[string]*ModelOptNVFP4Source // shard file -> source
	byName  map[string]modelOptNVFP4Ref     // canonical weight name -> location
	aux     map[string]bool                 // checkpoint names owned by NVFP4 triples
}

type modelOptNVFP4Ref struct {
	shard string
	base  string // checkpoint base name (no ".weight")
}

func OpenModelOptNVFP4Checkpoint(dir string, cfg Config, be compute.Backend) (*ModelOptNVFP4Checkpoint, error) {
	shards, err := modelOptShardFiles(dir)
	if err != nil {
		return nil, err
	}
	ck := &ModelOptNVFP4Checkpoint{
		sources: map[string]*ModelOptNVFP4Source{},
		byName:  map[string]modelOptNVFP4Ref{},
		aux:     map[string]bool{},
	}
	present := map[string]string{} // checkpoint tensor name -> shard
	for _, shard := range shards {
		src, err := OpenModelOptNVFP4Source(filepath.Join(dir, shard), be)
		if err != nil {
			ck.Close()
			return nil, fmt.Errorf("modelopt shard %s: %w", shard, err)
		}
		ck.sources[shard] = src
		for name := range src.file.hdr {
			if name != "__metadata__" {
				present[name] = shard
			}
		}
	}
	bases := map[string]bool{}
	for name := range present {
		for _, suffix := range []string{".weight_scale_2", ".weights_scaling_factor_2"} {
			if strings.HasSuffix(name, suffix) {
				bases[strings.TrimSuffix(name, suffix)] = true
			}
		}
	}
	for base := range bases {
		siblings := []string{base + ".weight"}
		for _, suffix := range []string{".weight_scale", ".weight_scale_2", ".weights_scaling_factor", ".weights_scaling_factor_2", ".input_scale"} {
			if _, ok := present[base+suffix]; ok {
				siblings = append(siblings, base+suffix)
			}
		}
		shard, ok := present[base+".weight"]
		if !ok {
			ck.Close()
			return nil, fmt.Errorf("%w: %s has scales but no packed weight", ErrModelOptNVFP4Checkpoint, base)
		}
		for _, s := range siblings {
			if present[s] != shard {
				ck.Close()
				return nil, fmt.Errorf("%w: %s is split across shards %s and %s", ErrModelOptNVFP4Checkpoint, base, shard, present[s])
			}
			ck.aux[s] = true
		}
		canonical, keep := qwen35CanonicalWeightName(cfg, base+".weight")
		if !keep {
			continue
		}
		if prior, dup := ck.byName[canonical]; dup {
			ck.Close()
			return nil, fmt.Errorf("%w: %s and %s both map to %s", ErrModelOptNVFP4Checkpoint, prior.base, base, canonical)
		}
		ck.byName[canonical] = modelOptNVFP4Ref{shard: shard, base: base}
	}
	return ck, nil
}

func modelOptShardFiles(dir string) ([]string, error) {
	idxPath := filepath.Join(dir, "model.safetensors.index.json")
	if _, err := os.Stat(idxPath); err != nil {
		if _, serr := os.Stat(filepath.Join(dir, "model.safetensors")); serr != nil {
			return nil, fmt.Errorf("%w: %s has neither model.safetensors.index.json nor model.safetensors", ErrModelOptNVFP4Checkpoint, dir)
		}
		return []string{"model.safetensors"}, nil
	}
	shards, _, err := safetensorsIndexShards(idxPath)
	if err != nil {
		return nil, err
	}
	if len(shards) == 0 {
		return nil, fmt.Errorf("%w: empty weight_map in %s", ErrModelOptNVFP4Checkpoint, idxPath)
	}
	return shards, nil
}

// Names returns the canonical NVFP4 weight names in sorted order.
func (c *ModelOptNVFP4Checkpoint) Names() []string {
	names := make([]string, 0, len(c.byName))
	for name := range c.byName {
		names = append(names, name)
	}
	sort.Strings(names)
	return names
}

// CheckpointBase returns the checkpoint base name behind a canonical weight.
func (c *ModelOptNVFP4Checkpoint) CheckpointBase(canonical string) (string, bool) {
	ref, ok := c.byName[canonical]
	return ref.base, ok
}

// Weight implements compute.WeightSource over canonical names.
func (c *ModelOptNVFP4Checkpoint) Weight(name string, want compute.Dtype) (compute.Tensor, error) {
	ref, ok := c.byName[name]
	if !ok {
		return compute.Tensor{}, fmt.Errorf("%w: no NVFP4 tensor %s", ErrModelOptNVFP4Checkpoint, name)
	}
	return c.sources[ref.shard].Weight(ref.base, want)
}

func (c *ModelOptNVFP4Checkpoint) ownsCheckpointTensor(name string) bool { return c.aux[name] }

// Close releases every shard.
func (c *ModelOptNVFP4Checkpoint) Close() error {
	var first error
	for _, src := range c.sources {
		if err := src.Close(); err != nil && first == nil {
			first = err
		}
	}
	return first
}
