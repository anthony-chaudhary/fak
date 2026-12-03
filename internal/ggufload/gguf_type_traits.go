package ggufload

import (
	"errors"
	"fmt"
	"sort"
	"strings"
)

// Block geometry translated from llama.cpp at
// "llama.cpp".
type tensorTraits struct {
	BlockSize, TypeSize uint64
	IsQuantized         bool
}

var ggufTypeTraits = map[TensorType]tensorTraits{
	// Integer auxiliaries have byte geometry, not a host float decoder.
	TensorType(26): {1, 4, false}, // GGML I32
	TensorType(27): {1, 8, false}, // GGML I64

	TensorF32:     {1, 4, false},
	TensorF16:     {1, 2, false},
	TensorBF16:    {1, 2, false},
	TensorQ4_0:    {qk4, blockQ4_0Bytes, true},
	TensorQ4_1:    {qk4, blockQ4_1Bytes, true},
	TensorQ5_0:    {qk5, blockQ5_0Bytes, true},
	TensorQ5_1:    {qk5, blockQ5_1Bytes, true},
	TensorQ8_0:    {qk8_0, blockQ8_0Bytes, true},
	TensorQ2_K:    {qkK, blockQ2KBytes, true},
	TensorQ3_K:    {qkK, blockQ3KBytes, true},
	TensorQ4_K:    {qkK, blockQ4KBytes, true},
	TensorQ5_K:    {qkK, blockQ5KBytes, true},
	TensorQ6_K:    {qkK, blockQ6KBytes, true},
	TensorIQ2_XXS: {qkK, blockIQ2XXSBytes, true},
	TensorIQ2_XS:  {qkK, blockIQ2XSBytes, true},
	TensorIQ1_S:   {qkK, blockIQ1SBytes, true},
	TensorIQ2_S:   {qkK, blockIQ2SBytes, true},
	TensorIQ1_M:   {qkK, blockIQ1MBytes, true},
	TensorMXFP4:   {qkMXFP4, blockMXFP4Bytes, true},
	TensorIQ4_NL:  {qkIQ4NL, blockIQ4NLBytes, true},
	TensorIQ3_S:   {qkIQ3S, blockIQ3SBytes, true},
	TensorIQ4_XS:  {qkK, blockIQ4XSBytes, true},
	TensorIQ3_XXS: {qkK, blockIQ3XXSBytes, true},
	// These format identities retain the loader's existing geometry; upstream Q2_0 uses a different block size.
	TensorQ2_0:  {128, blockQ2_0Bytes, true},
	TensorPQ2_0: {128, blockPQ2_0Bytes, true},
	// Upstream ggml Q2_0 group-64, retyped from id 42 by the header reader.
	TensorQ2_0G64: {64, blockQ2_0G64Bytes, true},
	// Legacy Prism/Bonsai Q1_0 (128 elements / 18 bytes). Unsloth/DeepSeek forks assign
	// numeric tag 43 to MXFP8 (32 elements / 33 bytes); header/config/source boundaries
	// call validateFileType43Dialect before sizing or decoding any type-43 tensor.
	TensorQ1_0: {128, blockQ1_0Bytes, true},
	TensorHQQ4: {qkHQQ4, blockHQQ4Bytes, true},
}

func tensorTypeTraits(t TensorType) (tensorTraits, bool) {
	traits, ok := ggufTypeTraits[t]
	return traits, ok
}

// ErrAmbiguousType43Dialect marks a GGUF numeric type 43 tensor whose checkpoint
// metadata conflicts with or fails to establish the legacy Prism/Bonsai Q1_0
// (128-element, 18-byte) dialect, such as Unsloth/DeepSeek-V4.1 checkpoints that
// assign numeric tag 43 to MXFP8 (32-element, 33-byte) blocks.
var ErrAmbiguousType43Dialect = errors.New("gguf: ambiguous or unsupported type 43 (Q1_0 vs MXFP8) dialect")

// Type43DialectError describes a fail-closed refusal for GGUF numeric type 43
// before payload sizing, allocation, or host dequantization.
type Type43DialectError struct {
	Tensor string
	Arch   string
	Reason string
}

func (e *Type43DialectError) Error() string {
	arch := e.Arch
	if arch == "" {
		arch = "<missing>"
	}
	return fmt.Sprintf(
		"gguf: tensor %s uses numeric type 43 (legacy Prism/Bonsai Q1_0=128x18B vs Unsloth/DeepSeek MXFP8=32x33B) under general.architecture=%q: %s; MXFP8 decoding is unsupported and numeric tag 43 requires unambiguous legacy Prism/Bonsai provenance",
		e.Tensor, arch, e.Reason,
	)
}

func (e *Type43DialectError) Unwrap() error {
	return ErrAmbiguousType43Dialect
}

func isType43EngramOrPLETensorName(name string) bool {
	if deepseek41EngramTableTensor(name) || deepSeek41EngramAuxTensor(name) {
		return true
	}
	lower := strings.ToLower(name)
	return strings.Contains(lower, "per_layer_token_embd") || strings.Contains(lower, "engram")
}

func checkBareTensorType43Name(t TensorInfo) error {
	if t.Type == TensorQ1_0 && isType43EngramOrPLETensorName(t.Name) {
		return &Type43DialectError{
			Tensor: t.Name,
			Reason: "Engram/per-layer embedding tensor uses conflicting Unsloth/DeepSeek MXFP8 type 43 layout (32 elements / 33 bytes), not legacy Q1_0 (128 elements / 18 bytes)",
		}
	}
	return nil
}

func (f *File) validateType43Dialect() error {
	if f == nil {
		return nil
	}
	return validateFileType43Dialect(f.Metadata, f.Tensors)
}

func (f *File) validateType43DialectForTensor(t TensorInfo) error {
	if t.Type != TensorQ1_0 {
		return nil
	}
	var meta map[string]Value
	var tensors []TensorInfo
	if f != nil {
		meta = f.Metadata
		tensors = f.Tensors
	}
	return checkType43TensorProvenance(meta, tensors, t)
}

func (s *WeightSource) validateTensorType43Dialect(t TensorInfo) error {
	if s == nil {
		return (*File)(nil).validateType43DialectForTensor(t)
	}
	return s.File.validateType43DialectForTensor(t)
}

func validateFileType43Dialect(meta map[string]Value, tensors []TensorInfo) error {
	for _, t := range tensors {
		if t.Type == TensorQ1_0 {
			if err := checkType43TensorProvenance(meta, tensors, t); err != nil {
				return err
			}
		}
	}
	return nil
}

func checkType43TensorProvenance(meta map[string]Value, tensors []TensorInfo, target TensorInfo) error {
	rawArch, archIsString := rawMetaString(meta, "general.architecture")
	arch := strings.TrimSpace(rawArch)

	if isType43EngramOrPLETensorName(target.Name) {
		return &Type43DialectError{
			Tensor: target.Name,
			Arch:   arch,
			Reason: "Engram/per-layer embedding tensor uses conflicting Unsloth/DeepSeek MXFP8 type 43 layout (32 elements / 33 bytes), not legacy Q1_0 (128 elements / 18 bytes)",
		}
	}
	for _, other := range tensors {
		if isType43EngramOrPLETensorName(other.Name) {
			return &Type43DialectError{
				Tensor: target.Name,
				Arch:   arch,
				Reason: fmt.Sprintf("checkpoint carries Engram/PLE tensor %s alongside numeric type 43", other.Name),
			}
		}
	}

	if _, present := meta["general.architecture"]; present && !archIsString {
		return &Type43DialectError{
			Tensor: target.Name,
			Reason: "non-string general.architecture metadata cannot disambiguate numeric tag 43",
		}
	}
	if !archIsString || arch == "" {
		return &Type43DialectError{
			Tensor: target.Name,
			Reason: "missing general.architecture metadata; numeric tag 43 cannot be disambiguated between legacy Prism/Bonsai Q1_0 and MXFP8 by type alone",
		}
	}

	archLower := strings.ToLower(arch)
	canonArch := canonicalGGUFArch(archLower)
	if archIsDeepSeek41(canonArch) || strings.HasPrefix(archLower, "deepseek") {
		return &Type43DialectError{
			Tensor: target.Name,
			Arch:   arch,
			Reason: "DeepSeek/Unsloth checkpoints assign numeric tag 43 to unsupported MXFP8 (32 elements / 33 bytes), conflicting with legacy Q1_0 (128 elements / 18 bytes)",
		}
	}

	keys := make([]string, 0, len(meta))
	for k := range meta {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	for _, k := range keys {
		kl := strings.ToLower(k)
		if strings.HasPrefix(kl, "deepseek") ||
			strings.HasPrefix(kl, "dspark.") ||
			strings.HasPrefix(kl, "engram.") ||
			strings.Contains(kl, ".engram.") ||
			strings.Contains(kl, ".ple.") ||
			strings.Contains(kl, "per_layer_input") ||
			strings.Contains(kl, "mxfp8") {
			return &Type43DialectError{
				Tensor: target.Name,
				Arch:   arch,
				Reason: fmt.Sprintf("conflicting metadata key %q indicates DeepSeek/Engram/MXFP8 provenance alongside type 43", k),
			}
		}
		if strings.HasPrefix(kl, "tokenizer.") {
			continue
		}
		if badVal, conflict := metaValueConflictsWithLegacyQ1_0(meta[k]); conflict {
			return &Type43DialectError{
				Tensor: target.Name,
				Arch:   arch,
				Reason: fmt.Sprintf("conflicting metadata %s=%q indicates Unsloth/DeepSeek/MXFP8 provenance alongside type 43", k, badVal),
			}
		}
	}

	probe := File{Metadata: meta}
	prismMeta, prismErr := probe.PrismHadamardMeta()
	if prismErr != nil {
		return &Type43DialectError{
			Tensor: target.Name,
			Arch:   arch,
			Reason: fmt.Sprintf("malformed prism.hadamard metadata cannot establish legacy Prism/Bonsai Q1_0 provenance: %v", prismErr),
		}
	}

	if arch == "bonsai" || arch == "ternary-bonsai" {
		return nil
	}
	if (arch == "qwen35" || arch == "qwen3.6" || arch == "qwen36") &&
		(prismMeta != nil || hasExplicitPrismBonsaiProducer(meta) || hasSiblingPQ2_0(tensors)) {
		return nil
	}

	return &Type43DialectError{
		Tensor: target.Name,
		Arch:   arch,
		Reason: "numeric tag 43 lacks explicit legacy Prism/Bonsai Q1_0 provenance and collides with fork-local MXFP8",
	}
}

func rawMetaString(meta map[string]Value, key string) (string, bool) {
	if meta == nil {
		return "", false
	}
	v, ok := meta[key]
	if !ok || v.Type != TypeString {
		return "", false
	}
	s, ok := v.Value.(string)
	return s, ok
}

func metaValueConflictsWithLegacyQ1_0(v Value) (string, bool) {
	if v.Type == TypeString {
		s, ok := v.Value.(string)
		if ok && stringIndicatesConflictingType43(s) {
			return s, true
		}
		return "", false
	}
	if v.Type == TypeArray {
		items, ok := v.Value.([]Value)
		if !ok {
			return "", false
		}
		for _, item := range items {
			if item.Type != TypeString {
				continue
			}
			s, ok := item.Value.(string)
			if ok && stringIndicatesConflictingType43(s) {
				return s, true
			}
		}
	}
	return "", false
}

func stringIndicatesConflictingType43(s string) bool {
	lower := strings.ToLower(s)
	return strings.Contains(lower, "mxfp8") ||
		strings.Contains(lower, "unsloth") ||
		strings.Contains(lower, "deepseek")
}

func hasExplicitPrismBonsaiProducer(meta map[string]Value) bool {
	for _, key := range []string{"general.quantized_by", "general.organization"} {
		s, ok := rawMetaString(meta, key)
		if !ok {
			continue
		}
		lower := strings.ToLower(strings.TrimSpace(s))
		if strings.Contains(lower, "prism-ml") || strings.Contains(lower, "prismml") || strings.Contains(lower, "bonsai") {
			return true
		}
	}
	return false
}

func hasSiblingPQ2_0(tensors []TensorInfo) bool {
	for _, t := range tensors {
		if t.Type == TensorPQ2_0 {
			return true
		}
	}
	return false
}
