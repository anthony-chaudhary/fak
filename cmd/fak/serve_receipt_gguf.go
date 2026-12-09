package main

import (
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"strings"

	"github.com/anthony-chaudhary/fak/internal/ggufload"
	"github.com/anthony-chaudhary/fak/internal/servereceipt"
)

func deriveFactsFromGGUF(ggufPath, rcoSidecarPath string) (servereceipt.Facts, error) {
	f, err := ggufload.OpenHeaders(ggufPath)
	if err != nil {
		return servereceipt.Facts{}, fmt.Errorf("read gguf header %s: %w", ggufPath, err)
	}
	var sc *ggufload.AllocationSidecar
	if rcoSidecarPath != "" {
		sf, err := os.Open(rcoSidecarPath)
		if err != nil {
			return servereceipt.Facts{}, fmt.Errorf("open rco allocation sidecar %s: %w", rcoSidecarPath, err)
		}
		sc, err = ggufload.ParseAllocationSidecar(sf)
		_ = sf.Close()
		if err != nil {
			return servereceipt.Facts{}, fmt.Errorf("parse rco allocation sidecar %s (%s): %w", rcoSidecarPath, ggufload.AllocationErrorToken(err), err)
		}
		var opts ggufload.AllocationValidationOptions
		if strings.Contains(strings.ToLower(sc.TargetScope), "backbone") {
			opts.ExcludeBpw = func(name string) bool {
				cls, _ := ggufload.ClassifyTensor(name)
				return cls == ggufload.TensorClassSparseLookup
			}
		}
		if err := ggufload.ValidateAllocation(sc, f.Tensors, opts); err != nil {
			return servereceipt.Facts{}, fmt.Errorf("validate rco allocation sidecar %s (%s): %w", rcoSidecarPath, ggufload.AllocationErrorToken(err), err)
		}
	}
	return deriveFactsFromGGUFFile(f, ggufPath, sc, rcoSidecarPath)
}

func deriveFactsFromGGUFFile(f *ggufload.File, ggufPath string, sc *ggufload.AllocationSidecar, rcoSidecarPath string) (servereceipt.Facts, error) {
	arch, _ := f.String("general.architecture")
	modelName, _ := f.String("general.name")
	if strings.TrimSpace(modelName) == "" {
		modelName = filepath.Base(ggufPath)
	}

	prefix := ""
	if arch != "" {
		prefix = arch + "."
	}

	baseLayers, nextnLayers := ggufLayerCounts(f, prefix)

	var (
		vramWeightsBytes     int64
		offloadedLookupBytes int64
		optionalMTPBytes     int64
		expertBytesPacked    int64
		vramTensors          []ggufload.TensorInfo
	)
	for _, t := range f.Tensors {
		sz := t.OnDiskBytes()
		if isOptionalMTPTensor(t.Name, baseLayers, nextnLayers) {
			optionalMTPBytes += sz
			continue
		}
		if cls, _ := ggufload.ClassifyTensor(t.Name); cls == ggufload.TensorClassSparseLookup {
			offloadedLookupBytes += sz
			continue
		}
		vramWeightsBytes += sz
		vramTensors = append(vramTensors, t)
		if isRoutedExpertTensor(t.Name) {
			expertBytesPacked += sz
		}
	}
	if vramWeightsBytes <= 0 {
		return servereceipt.Facts{}, fmt.Errorf("gguf %s: no VRAM-resident weight tensors found", ggufPath)
	}

	aq := ggufload.ClassifyTensorQuant(vramTensors)
	quant := aq.Name
	if aq.Recipe != "" {
		quant = aq.Recipe
	}

	numHeads := 0
	if v, ok := f.Uint64(prefix + "attention.head_count"); ok {
		numHeads = int(v)
	}
	routedExperts := 0
	if v, ok := f.Uint64(prefix + "expert_count"); ok {
		routedExperts = int(v)
	}
	expertsPerTok := 0
	if v, ok := f.Uint64(prefix + "expert_used_count"); ok {
		expertsPerTok = int(v)
	}

	sources := []string{ggufPath}
	var notes []string
	if sc != nil {
		if rcoSidecarPath != "" {
			sources = append(sources, rcoSidecarPath)
		}
		sources = append(sources, sc.Sources...)
		note := fmt.Sprintf("rco-allocation: target %.2f bpw (%s), %d tensors", sc.TargetBPW, sc.TargetScope, sc.TensorCount)
		if sc.MeasuredBPW != nil {
			note += fmt.Sprintf(" (measured %.4f bpw)", *sc.MeasuredBPW)
		}
		notes = append(notes, note)
	}

	facts := servereceipt.Facts{
		Schema:               servereceipt.FactsSchema,
		Model:                modelName,
		WeightsBytes:         vramWeightsBytes,
		ObservedAt:           "gguf-header",
		SourceURLs:           sources,
		Notes:                notes,
		NumAttentionHeads:    numHeads,
		KV:                   deriveGGUFKVShape(f, prefix, baseLayers),
		OffloadedLookupBytes: offloadedLookupBytes,
		OptionalMTPBytes:     optionalMTPBytes,
		CheckpointQuant:      quant,
	}
	if routedExperts > 0 && expertsPerTok > 0 {
		facts.RoutedExperts = routedExperts
		facts.ExpertsPerToken = expertsPerTok
		facts.ExpertBytesPacked = expertBytesPacked
	}
	return facts, nil
}

func ggufLayerCounts(f *ggufload.File, prefix string) (baseLayers, nextnLayers int) {
	if v, ok := f.Uint64(prefix + "block_count"); ok && v > 0 {
		baseLayers = int(v)
	}
	if v, ok := f.Uint64(prefix + "nextn_predict_layers"); ok && v > 0 {
		nextnLayers = int(v)
	} else if v, ok := f.Uint64("nextn_predict_layers"); ok && v > 0 {
		nextnLayers = int(v)
	}
	if baseLayers == 0 {
		maxBlk := -1
		for _, t := range f.Tensors {
			if idx, ok := parseBlkIndex(t.Name); ok && idx > maxBlk {
				maxBlk = idx
			}
		}
		if maxBlk >= 0 {
			baseLayers = maxBlk + 1
		} else {
			baseLayers = 1
		}
	}
	if nextnLayers > 0 && nextnLayers < baseLayers {
		baseLayers -= nextnLayers
	}
	return baseLayers, nextnLayers
}

func parseBlkIndex(name string) (int, bool) {
	rest, ok := strings.CutPrefix(name, "blk.")
	if !ok {
		return 0, false
	}
	dot := strings.IndexByte(rest, '.')
	if dot <= 0 {
		return 0, false
	}
	n, err := strconv.Atoi(rest[:dot])
	if err != nil || n < 0 {
		return 0, false
	}
	return n, true
}

func isOptionalMTPTensor(name string, baseLayers, nextnLayers int) bool {
	lower := strings.ToLower(name)
	if strings.HasPrefix(lower, "mtp.") || strings.Contains(lower, ".mtp.") || strings.Contains(lower, "nextn") {
		return true
	}
	if nextnLayers > 0 && baseLayers > 0 {
		if idx, ok := parseBlkIndex(name); ok && idx >= baseLayers {
			return true
		}
	}
	return false
}

func isRoutedExpertTensor(name string) bool {
	lower := strings.ToLower(name)
	return strings.Contains(lower, "_exps.") || strings.Contains(lower, ".experts.")
}

func deriveGGUFKVShape(f *ggufload.File, prefix string, baseLayers int) servereceipt.KVShape {
	fullAttnLayers := baseLayers
	if interval, ok := f.Uint64(prefix + "full_attention_interval"); ok && interval > 0 {
		fullAttnLayers = baseLayers / int(interval)
	}
	if fullAttnLayers < 1 {
		fullAttnLayers = 1
	}

	if kvLora, ok := f.Uint64(prefix + "attention.kv_lora_rank"); ok && kvLora > 0 {
		ropeDim := 64
		if v, ok := f.Uint64(prefix + "rope.dimension_count"); ok && v > 0 {
			ropeDim = int(v)
		}
		return servereceipt.KVShape{
			FullAttnLayers:   fullAttnLayers,
			KVLoraRank:       int(kvLora),
			QKRopeHeadDim:    ropeDim,
			LatentDTypeBytes: 1,
			TPReplicated:     true,
		}
	}

	numHeads := 1
	if v, ok := f.Uint64(prefix + "attention.head_count"); ok && v > 0 {
		numHeads = int(v)
	}
	numKVHeads := numHeads
	if v, ok := f.Uint64(prefix + "attention.head_count_kv"); ok && v > 0 {
		numKVHeads = int(v)
	}
	keyLen := 128
	if v, ok := f.Uint64(prefix + "attention.key_length"); ok && v > 0 {
		keyLen = int(v)
	} else if emb, ok := f.Uint64(prefix + "embedding_length"); ok && emb > 0 && numHeads > 0 {
		if d := int(emb) / numHeads; d > 0 {
			keyLen = d
		}
	}
	valLen := keyLen
	if v, ok := f.Uint64(prefix + "attention.value_length"); ok && v > 0 {
		valLen = int(v)
	}

	return servereceipt.KVShape{
		FullAttnLayers:   fullAttnLayers,
		KVLoraRank:       numKVHeads * keyLen,
		QKRopeHeadDim:    numKVHeads * valLen,
		LatentDTypeBytes: 2,
		TPReplicated:     numKVHeads <= 1,
	}
}
