package model

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
)

// SafetensorsPreflight roles, in the loader's own consumption order.
const (
	// SafetensorsRoleDroppedMTP: Flash mtp.* tensors dropped before any pairing.
	SafetensorsRoleDroppedMTP       = "dropped-mtp"
	SafetensorsRoleDroppedHashTable = "dropped-hash-table"
	SafetensorsRoleDroppedSource    = "dropped-source"
	// SafetensorsRoleCompressedHead: the compressed-tensors FP8 lm_head pair.
	SafetensorsRoleCompressedHead = "compressed-tensors-head"
	// SafetensorsRoleV4DenseFP8: DeepSeek-V4-Flash dense E4M3 weight + E8M0 .scale pair.
	SafetensorsRoleV4DenseFP8 = "v4-dense-fp8"
	// SafetensorsRoleV41DenseFP8: V4.1 dense E4M3 weight + E8M0 .scale pair.
	SafetensorsRoleV41DenseFP8 = "v41-dense-fp8"
	// SafetensorsRoleV41Expert: V4.1 routed-expert packed I8 (E2M1 nibbles) weight.
	SafetensorsRoleV41Expert = "v41-expert"
	// SafetensorsRoleV41ExpertScale: the F8_E8M0 .scale sibling of a V4.1 routed expert.
	SafetensorsRoleV41ExpertScale = "v41-expert-scale"
	// SafetensorsRoleMXFP4: U8 _blocks + _scales MXFP4 pair.
	SafetensorsRoleMXFP4 = "mxfp4"
	// SafetensorsRoleFP8BlockScale: F8_E4M3 .weight + F32 _scale_inv block-scale pair.
	SafetensorsRoleFP8BlockScale = "fp8-block-scale"
	// SafetensorsRoleSkippedBias: gpt_neox U8 attention biases the loader skips.
	SafetensorsRoleSkippedBias = "skipped-bias"
	// SafetensorsRolePlain: the ordinary decode tail (BF16/F16/F32 or an unpaired dtype).
	SafetensorsRolePlain = "plain"
)

// Load-time representations a role installs.
const (
	// SafetensorsRepNone: the tensor is dropped and never materialized.
	SafetensorsRepNone = "none"
	// SafetensorsRepSourceRange: the payload stays in the indexed source for range reads.
	SafetensorsRepSourceRange = "source-range"
	// SafetensorsRepQ8: a Q8_0 resident tensor is installed at load.
	SafetensorsRepQ8 = "q8_0"
	// SafetensorsRepF32Host: the tensor decodes to f32 and stays host-resident.
	SafetensorsRepF32Host   = "f32-host"
	SafetensorsRepV41Expert = "packed-i8+f8_e8m0"
)

// SafetensorsPreflightInput names the checkpoint directory and an optional HF config override.
type SafetensorsPreflightInput struct {
	// Dir holds model.safetensors.index.json + shards, or a single model.safetensors.
	Dir string
	// HFConfig, when non-empty, overrides <Dir>/config.json.
	HFConfig []byte
}

type SafetensorsPreflightTensor struct {
	Name           string
	Dtype          string
	Role           string
	Representation string
}

type SafetensorsScaleGap struct {
	Weight  string
	Sibling string
	Dtype   string
}

type SafetensorsPreflight struct {
	Config       Config
	AdmissionErr error
	// Missing: index-declared tensors absent from their declared shard's header.
	Missing []string
	// Orphans: header tensors no index entry claims.
	Orphans []string
	// DTypes censuses source dtype strings across every header tensor.
	DTypes map[string]int
	// ScaleGaps: F8_E4M3/I8 weights missing (or mistyping) their scale sibling.
	ScaleGaps []SafetensorsScaleGap
	// HostGaps keys "host_dequant(<dtype>)" to the tensors no host decode path accepts.
	HostGaps map[string][]string
	// RoleErrors keys a tensor name to the loader-role metadata failure a load would hit.
	RoleErrors map[string]string
	// Tensors lists every header tensor once, sorted by name.
	Tensors []SafetensorsPreflightTensor
}

func BuildSafetensorsPreflight(in SafetensorsPreflightInput) (*SafetensorsPreflight, error) {
	raw := in.HFConfig
	if len(raw) == 0 {
		configPath := filepath.Join(in.Dir, "config.json")
		b, err := os.ReadFile(configPath)
		if err != nil {
			return nil, fmt.Errorf("safetensors: read config %s: %w", configPath, err)
		}
		raw = b
	}
	var cfg Config
	if err := json.Unmarshal(raw, &cfg); err != nil {
		return nil, fmt.Errorf("safetensors: parse config: %w", err)
	}
	if cfg.ModelType == "" || cfg.HiddenSize <= 0 || cfg.NumLayers <= 0 {
		return nil, fmt.Errorf("safetensors: config is missing model_type/hidden_size/num_hidden_layers")
	}

	rep := &SafetensorsPreflight{
		Config:     cfg,
		DTypes:     map[string]int{},
		HostGaps:   map[string][]string{},
		RoleErrors: map[string]string{},
	}
	if _, err := admitQuantLoad(cfg, nil); err != nil {
		rep.AdmissionErr = err
	}

	idxPath := filepath.Join(in.Dir, "model.safetensors.index.json")
	var (
		shards    []string
		weightMap map[string]string
	)
	if _, statErr := os.Stat(idxPath); statErr == nil {
		var err error
		shards, weightMap, err = safetensorsIndexShards(idxPath)
		if err != nil {
			return nil, err
		}
	} else {
		single := filepath.Join(in.Dir, "model.safetensors")
		if _, err := os.Stat(single); err != nil {
			return nil, fmt.Errorf("safetensors: %s has neither model.safetensors.index.json nor model.safetensors", in.Dir)
		}
		shards = []string{"model.safetensors"}
	}

	byShard := map[string]map[string]stEntry{}
	byName := map[string]stEntry{}
	tensorShard := map[string]string{}
	for _, shard := range shards {
		sf, err := openSafetensorsFile(filepath.Join(in.Dir, shard))
		if err != nil {
			return nil, err
		}
		hdr := sf.hdr
		_ = sf.Close()
		entries := map[string]stEntry{}
		for name, rawMsg := range hdr {
			var e stEntry
			if err := json.Unmarshal(rawMsg, &e); err != nil {
				return nil, fmt.Errorf("safetensors: entry %s in %s: %w", name, shard, err)
			}
			entries[name] = e
			if prior, duplicate := tensorShard[name]; duplicate {
				rep.RoleErrors[name] = fmt.Sprintf("safetensors: tensor %s appears in both %s and %s", name, prior, shard)
				continue
			}
			tensorShard[name] = shard
			byName[name] = e
			rep.DTypes[e.Dtype]++
		}
		byShard[shard] = entries
	}

	if weightMap != nil {
		for name, shard := range weightMap {
			if _, ok := byShard[shard][name]; !ok {
				rep.Missing = append(rep.Missing, name)
			}
		}
		sort.Strings(rep.Missing)
		for name := range byName {
			if _, ok := weightMap[name]; !ok {
				rep.Orphans = append(rep.Orphans, name)
			}
		}
		sort.Strings(rep.Orphans)
	}

	names := make([]string, 0, len(byName))
	for n := range byName {
		names = append(names, n)
	}
	sort.Strings(names)
	for _, name := range names {
		e := byName[name]
		t := SafetensorsPreflightTensor{Name: name, Dtype: e.Dtype}
		t.Role, t.Representation = rep.routeRole(name, e, byShard[tensorShard[name]])
		rep.Tensors = append(rep.Tensors, t)
	}
	rep.checkFusedProjectionCollisions(shards, byShard)
	return rep, nil
}

func (rep *SafetensorsPreflight) checkFusedProjectionCollisions(shards []string, byShard map[string]map[string]stEntry) {
	installed := map[string]bool{}
	for _, shard := range shards {
		entries := byShard[shard]
		names := make([]string, 0, len(entries))
		for name := range entries {
			names = append(names, name)
		}
		sort.Strings(names)
		for _, name := range names {
			e := entries[name]
			switch e.Dtype {
			case "BF16", "F16", "F32":
			case "F8_E4M3":
				if !strings.HasSuffix(name, ".weight") {
					continue
				}
				scale, ok := entries[name+"_scale_inv"]
				if !ok || (scale.Dtype != "BF16" && scale.Dtype != "F16" && scale.Dtype != "F32") {
					continue
				}
			default:
				continue
			}
			canonical, keep := quantSourceTensorNameWithRetention(rep.Config, name, false)
			if !keep {
				continue
			}
			layer, suffix, ok := parseLayerTensorSuffix(canonical)
			if !ok {
				continue
			}
			if fused, err := preflightFP8FusedProjection(rep.Config, canonical, e.Shape); fused {
				if err != nil {
					continue // The invalid source never installs output components.
				}
				outputs := []string{layerPrefix(layer) + suffixGateProj, layerPrefix(layer) + suffixUpProj}
				if suffix == suffixQKVProj {
					outputs = []string{layerPrefix(layer) + suffixQProj, layerPrefix(layer) + suffixKProj, layerPrefix(layer) + suffixVProj}
				}
				conflict := false
				for _, output := range outputs {
					if installed[output] {
						rep.RoleErrors[name] = fmt.Sprintf("safetensors: cannot split %s: component %s already exists", name, output)
						conflict = true
						break
					}
				}
				if !conflict {
					for _, output := range outputs {
						installed[output] = true
					}
				}
				continue
			}
			if len(e.Shape) == 2 {
				switch suffix {
				case suffixQProj, suffixKProj, suffixVProj, suffixGateProj, suffixUpProj:
					installed[canonical] = true
				}
			}
		}
	}
}

func (rep *SafetensorsPreflight) routeRole(name string, e stEntry, byName map[string]stEntry) (role, representation string) {
	cfg := rep.Config
	switch {
	case isDeepSeekV4FlashProfile(cfg) && strings.HasPrefix(name, "mtp."):
		return SafetensorsRoleDroppedMTP, SafetensorsRepNone
	case isDeepSeekV4FlashProfile(cfg) && isDeepSeekV4FlashLazyHashTable(name):
		return SafetensorsRoleDroppedHashTable, SafetensorsRepSourceRange
	}

	if cfg.IsDeepSeekV41() {
		if stem, projection, err := parseV41ExpertQuantWeightName(name); err == nil {
			rep.checkV41ExpertPair(name, stem+projection+".scale", projection, e, byName)
			return SafetensorsRoleV41Expert, SafetensorsRepV41Expert
		}
		if strings.HasSuffix(name, ".scale") {
			owner := strings.TrimSuffix(name, ".scale") + ".weight"
			if _, _, err := parseV41ExpertQuantWeightName(owner); err == nil {
				return SafetensorsRoleV41ExpertScale, SafetensorsRepV41Expert
			}
		}
		if r, ok, err := v41DenseFP8RoleForName(name, cfg); err != nil {
			rep.RoleErrors[name] = err.Error()
			return SafetensorsRoleV41DenseFP8, ""
		} else if ok {
			rep.checkV41DensePair(name, r, e, byName)
			return SafetensorsRoleV41DenseFP8, SafetensorsRepQ8
		}
	}

	if enabled, err := compressedTensorsLMHeadEnabled(cfg); err == nil && enabled && strings.HasPrefix(name, "lm_head.") {
		switch name {
		case "lm_head.weight", "lm_head.weight_scale":
			return SafetensorsRoleCompressedHead, SafetensorsRepQ8
		default:
			rep.RoleErrors[name] = "unsupported compressed-tensors head companion " + name
			return SafetensorsRoleCompressedHead, ""
		}
	}

	if r, ok, err := v4DenseFP8RoleForName(name, cfg); err != nil {
		rep.RoleErrors[name] = err.Error()
		return SafetensorsRoleV4DenseFP8, ""
	} else if ok {
		rep.checkV4DensePair(name, r, e, byName)
		return SafetensorsRoleV4DenseFP8, SafetensorsRepQ8
	}

	base, paired := strings.CutSuffix(name, "_blocks")
	if !paired {
		base, paired = strings.CutSuffix(name, "_scales")
	}
	if paired {
		blocks, haveBlocks := byName[base+"_blocks"]
		scales, haveScales := byName[base+"_scales"]
		if haveBlocks && haveScales {
			shape, err := preflightMXFP4Shape(base, blocks, scales)
			if err != nil {
				rep.RoleErrors[base+"_blocks"] = err.Error()
				return SafetensorsRoleMXFP4, ""
			}
			canonical, keep := quantSourceTensorNameWithRetention(cfg, base, false)
			if !keep {
				return SafetensorsRoleDroppedSource, SafetensorsRepNone
			}
			representation, err := preflightMXFP4Representation(cfg, canonical, shape)
			if err != nil {
				rep.RoleErrors[base+"_blocks"] = err.Error()
				return SafetensorsRoleMXFP4, ""
			}
			return SafetensorsRoleMXFP4, representation
		}
		// An unpaired name follows the ordinary dtype decoder, just as at load.
	}

	if strings.HasSuffix(name, ".weight") && e.Dtype == "F8_E4M3" {
		scaleName := name + "_scale_inv"
		if _, ok := byName[scaleName]; ok {
			if len(e.Shape) != 2 || e.Shape[0] <= 0 || e.Shape[1] <= 0 {
				rep.RoleErrors[name] = fmt.Sprintf("fp8 block-scale %s: shape %v, want positive rank-2 [O,I]", name, e.Shape)
				return SafetensorsRoleFP8BlockScale, ""
			}
			if _, ok := checkedShapeProduct(e.Shape...); !ok {
				rep.RoleErrors[name] = fmt.Sprintf("fp8 block-scale %s: shape %v overflows element count", name, e.Shape)
				return SafetensorsRoleFP8BlockScale, ""
			}
			if _, direct := fp8DirectQ8Name(cfg, name, e.Shape); direct && e.Shape[1]%qBlk != 0 {
				rep.RoleErrors[name] = fmt.Sprintf("fp8 block-scale %s: Q8_0 reduction dim %d is not a multiple of %d", name, e.Shape[1], qBlk)
				return SafetensorsRoleFP8BlockScale, ""
			}
			canonical, keep := quantSourceTensorName(cfg, name)
			representation := SafetensorsRepF32Host
			if keep {
				fused, err := preflightFP8FusedProjection(cfg, canonical, e.Shape)
				if err != nil {
					rep.RoleErrors[name] = err.Error()
					return SafetensorsRoleFP8BlockScale, ""
				}
				if fused || (isQuantWeight(canonical) && len(e.Shape) == 2) {
					representation = SafetensorsRepQ8
				}
			}
			return SafetensorsRoleFP8BlockScale, representation
		}
		rep.ScaleGaps = append(rep.ScaleGaps, SafetensorsScaleGap{Weight: name, Sibling: scaleName})
		rep.addHostGap(name, e.Dtype)
		return SafetensorsRolePlain, ""
	}

	if skipSafetensorsTensor(name, e) {
		return SafetensorsRoleSkippedBias, SafetensorsRepNone
	}

	switch e.Dtype {
	case "BF16", "F16", "F32":
		resolved, keep := quantSourceTensorNameWithRetention(cfg, name, false)
		if !keep {
			return SafetensorsRoleDroppedSource, SafetensorsRepNone
		}
		representation := SafetensorsRepF32Host
		if DecodedFloatGoesToQ8(cfg, resolved, e.Shape) {
			representation = SafetensorsRepQ8
		}
		return SafetensorsRolePlain, representation
	default:
		rep.addHostGap(name, e.Dtype)
		return SafetensorsRolePlain, ""
	}
}

func preflightFP8FusedProjection(cfg Config, name string, shape []int) (bool, error) {
	layer, suffix, ok := parseLayerTensorSuffix(name)
	if !ok || layer < 0 || layer >= cfg.NumLayers {
		return false, nil
	}
	switch suffix {
	case suffixQKVProj:
		qRows := cfg.NumHeads * cfg.HeadDim
		kRows, vRows := cfg.NumKVHeads*cfg.HeadDim, cfg.NumKVHeads*cfg.HeadDim
		return true, requireSafetensorShape(name, shape, []int{qRows + kRows + vRows, cfg.HiddenSize})
	case suffixGateUpProj:
		return true, requireSafetensorShape(name, shape, []int{2 * cfg.IntermediateSize, cfg.HiddenSize})
	default:
		return false, nil
	}
}

func preflightMXFP4Shape(name string, blocks, scales stEntry) ([]int, error) {
	if blocks.Dtype != "U8" || scales.Dtype != "U8" {
		return nil, fmt.Errorf("safetensors: MXFP4 pair %s dtypes %q/%q, want U8/U8", name, blocks.Dtype, scales.Dtype)
	}
	if len(blocks.Shape) != 4 {
		return nil, fmt.Errorf("safetensors: MXFP4 blocks %s shape %v, want rank-4 [E,R,G,B]", name, blocks.Shape)
	}
	E, R, G, B := blocks.Shape[0], blocks.Shape[1], blocks.Shape[2], blocks.Shape[3]
	if _, ok := checkedShapeProduct(E, R, G, B); !ok {
		return nil, fmt.Errorf("safetensors: MXFP4 blocks %s shape %v has invalid or overflowing dimensions", name, blocks.Shape)
	}
	if !sameShape(scales.Shape, []int{E, R, G}) {
		return nil, fmt.Errorf("safetensors: MXFP4 scales %s shape %v, want %v", name, scales.Shape, []int{E, R, G})
	}
	C, ok := checkedShapeProduct(G, B, 2)
	if !ok {
		return nil, fmt.Errorf("safetensors: MXFP4 blocks %s decoded shape column count overflows", name)
	}
	if _, ok := checkedShapeProduct(E, C, R); !ok {
		return nil, fmt.Errorf("safetensors: MXFP4 blocks %s decoded shape [%d %d %d] overflows", name, E, C, R)
	}
	return []int{E, C, R}, nil
}

func preflightMXFP4Representation(cfg Config, name string, shape []int) (string, error) {
	representation := SafetensorsRepF32Host
	layer, suffix, ok := parseLayerTensorSuffix(name)
	if !ok || layer < 0 || layer >= cfg.NumLayers {
		return representation, nil
	}
	var want []int
	switch suffix {
	case suffixQKVProj, suffixGateUpProj:
		return "", fmt.Errorf("safetensors: MXFP4 tensor %s decoded shape %v, fused projection requires rank 2", name, shape)
	}
	if cfg.NumExperts > 0 {
		E, I, H := cfg.NumExperts, cfg.IntermediateSize, cfg.HiddenSize
		switch suffix {
		case "mlp.experts.gate_up_proj", "mlp.experts.gate_up_proj.weight":
			want, representation = []int{E, H, 2 * I}, SafetensorsRepQ8
		case "mlp.experts.down_proj", "mlp.experts.down_proj.weight":
			want, representation = []int{E, I, H}, SafetensorsRepQ8
		case "mlp.router.weight", "block_sparse_moe.gate.weight":
			want = []int{E, H}
		case "mlp.router.bias":
			want = []int{E}
		case "mlp.experts.gate_up_proj_bias", "mlp.experts.gate_up_proj.bias":
			want = []int{E, 2 * I}
		case "mlp.experts.down_proj_bias", "mlp.experts.down_proj.bias":
			want = []int{E, H}
		}
		if rest, cut := strings.CutPrefix(suffix, "block_sparse_moe.experts."); cut {
			expertText, weightSuffix, dot := strings.Cut(rest, ".")
			expert, err := strconv.Atoi(expertText)
			if dot && err == nil && expert >= 0 && expert < E {
				switch weightSuffix {
				case "w1.weight", "w3.weight":
					want = []int{I, H}
				case "w2.weight":
					want = []int{H, I}
				}
			}
		}
	}
	if want != nil {
		if err := requireSafetensorShape(name, shape, want); err != nil {
			return "", err
		}
	}
	return representation, nil
}

func (rep *SafetensorsPreflight) addHostGap(name, dtype string) {
	key := "host_dequant(" + dtype + ")"
	rep.HostGaps[key] = append(rep.HostGaps[key], name)
}

func (rep *SafetensorsPreflight) checkV41ExpertPair(weight, scaleName, projection string, weightEntry stEntry, byName map[string]stEntry) {
	if weightEntry.Dtype != "I8" {
		rep.RoleErrors[weight] = fmt.Sprintf("V4.1 %s dtype %q, want I8", weight, weightEntry.Dtype)
		return
	}
	scale, ok := byName[scaleName]
	if !ok {
		rep.ScaleGaps = append(rep.ScaleGaps, SafetensorsScaleGap{Weight: weight, Sibling: scaleName})
		return
	}
	if scale.Dtype != "F8_E8M0" {
		rep.ScaleGaps = append(rep.ScaleGaps, SafetensorsScaleGap{Weight: weight, Sibling: scaleName, Dtype: scale.Dtype})
		return
	}
	if _, ok := selectV41ExpertQuantSpec(projection, weightEntry.Shape, scale.Shape); !ok {
		rep.RoleErrors[weight] = fmt.Sprintf("V4.1 %s shape %v with %s shape %v does not match a supported V4.1 profile", weight, weightEntry.Shape, scaleName, scale.Shape)
	}
}

func (rep *SafetensorsPreflight) checkV41DensePair(name string, r v41DenseFP8Role, e stEntry, byName map[string]stEntry) {
	if strings.HasSuffix(name, ".scale") {
		// The loader visits the scale first and validates both same-shard entries.
		if _, ok := byName[r.weightName]; !ok {
			rep.RoleErrors[name] = fmt.Sprintf("V4.1 dense FP8 pair is missing %s", r.weightName)
			return
		}
		if e.Dtype != "F8_E8M0" {
			rep.RoleErrors[name] = fmt.Sprintf("V4.1 dense scale %s dtype %q, want F8_E8M0", name, e.Dtype)
		} else if want := []int{(r.shape[0]-1)/v41FP8BlockDim + 1, (r.shape[1]-1)/v41FP8BlockDim + 1}; !sameShape(e.Shape, want) {
			rep.RoleErrors[name] = fmt.Sprintf("V4.1 dense scale %s shape %v, want %v for weight shape %v", name, e.Shape, want, r.shape[:])
		}
		return
	}
	if len(e.Shape) != 2 || e.Shape[0] != r.shape[0] || e.Shape[1] != r.shape[1] {
		rep.RoleErrors[name] = fmt.Sprintf("V4.1 dense tensor %s shape %v, want published shape %v", name, e.Shape, r.shape[:])
		return
	}
	if strings.HasSuffix(name, ".weight") {
		want := "F8_E4M3"
		if e.Dtype != want {
			rep.RoleErrors[name] = fmt.Sprintf("V4.1 dense weight %s dtype %q, want %s", name, e.Dtype, want)
			return
		}
		scaleName := strings.TrimSuffix(name, ".weight") + ".scale"
		scale, ok := byName[scaleName]
		if !ok {
			rep.ScaleGaps = append(rep.ScaleGaps, SafetensorsScaleGap{Weight: name, Sibling: scaleName})
			return
		}
		if scale.Dtype != "F8_E8M0" {
			rep.ScaleGaps = append(rep.ScaleGaps, SafetensorsScaleGap{Weight: name, Sibling: scaleName, Dtype: scale.Dtype})
		}
	}
}

// checkV4DensePair is the DeepSeek-V4-Flash twin of checkV41DensePair.
func (rep *SafetensorsPreflight) checkV4DensePair(name string, r v4DenseFP8Role, e stEntry, byName map[string]stEntry) {
	if strings.HasSuffix(name, ".scale") {
		// The loader visits the scale first and validates both same-shard entries.
		if _, ok := byName[r.weightName]; !ok {
			rep.RoleErrors[name] = fmt.Sprintf("V4 dense FP8 pair is missing %s", r.weightName)
			return
		}
		if e.Dtype != "F8_E8M0" {
			rep.RoleErrors[name] = fmt.Sprintf("V4 dense scale %s dtype %q, want F8_E8M0", name, e.Dtype)
		} else if want := []int{(r.shape[0]-1)/fp8BlockDim + 1, (r.shape[1]-1)/fp8BlockDim + 1}; !sameShape(e.Shape, want) {
			rep.RoleErrors[name] = fmt.Sprintf("V4 dense scale %s shape %v, want %v for weight shape %v", name, e.Shape, want, r.shape[:])
		}
		return
	}
	if len(e.Shape) != 2 || e.Shape[0] != r.shape[0] || e.Shape[1] != r.shape[1] {
		rep.RoleErrors[name] = fmt.Sprintf("V4 dense tensor %s shape %v, want published shape %v", name, e.Shape, r.shape[:])
		return
	}
	if strings.HasSuffix(name, ".weight") {
		if e.Dtype != "F8_E4M3" {
			rep.RoleErrors[name] = fmt.Sprintf("V4 dense weight %s dtype %q, want F8_E4M3", name, e.Dtype)
			return
		}
		scaleName := strings.TrimSuffix(name, ".weight") + ".scale"
		scale, ok := byName[scaleName]
		if !ok {
			rep.ScaleGaps = append(rep.ScaleGaps, SafetensorsScaleGap{Weight: name, Sibling: scaleName})
			return
		}
		if scale.Dtype != "F8_E8M0" {
			rep.ScaleGaps = append(rep.ScaleGaps, SafetensorsScaleGap{Weight: name, Sibling: scaleName, Dtype: scale.Dtype})
		}
	}
}

func DecodedFloatGoesToQ8(cfg Config, canon string, shape []int) bool {
	layer, suffix, ok := parseLayerTensorSuffix(canon)
	if !ok || layer < 0 || layer >= cfg.NumLayers {
		return isQuantWeight(canon) && len(shape) == 2
	}
	switch suffix {
	case suffixQKVProj, suffixGateUpProj:
		return true
	}
	if cfg.NumExperts > 0 {
		switch suffix {
		case "mlp.router.weight",
			"mlp.experts.gate_up_proj", "mlp.experts.gate_up_proj.weight",
			"mlp.experts.down_proj", "mlp.experts.down_proj.weight",
			"block_sparse_moe.gate.weight":
			return true
		}
		if rest, cut := strings.CutPrefix(suffix, "block_sparse_moe.experts."); cut {
			expertText, weightSuffix, dot := strings.Cut(rest, ".")
			if dot {
				if _, err := strconv.Atoi(expertText); err == nil {
					switch weightSuffix {
					case "w1.weight", "w2.weight", "w3.weight":
						return true
					}
				}
			}
		}
	}
	return isQuantWeight(canon) && len(shape) == 2
}
