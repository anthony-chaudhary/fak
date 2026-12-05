package model

import (
	"strings"
	"testing"
)

func TestLoadSafetensorsRejectsShapePayloadLengthMismatch(t *testing.T) {
	path := writeTinySafetensors(t, map[string]tinySTTensor{
		"model.embed_tokens.weight": {
			dtype: "F32",
			shape: []int{16, 32},
			data:  f32TestBytes(sequenceFloats(16*32/4, 0.05)),
		},
		"model.norm.weight": {
			dtype: "F32",
			shape: []int{32},
			data:  f32TestBytes(sequenceFloats(32, 0.25)),
		},
	})
	cfg := Config{HiddenSize: 32, NumLayers: 1, VocabSize: 16, TieWordEmbeddings: true}

	_, err := LoadSafetensors(path, cfg)
	if err == nil {
		t.Fatal("LoadSafetensors accepted a tensor whose payload length disagrees with its declared shape")
	}
	if !strings.Contains(err.Error(), "embed_tokens.weight") {
		t.Fatalf("error must name the malformed tensor; got: %v", err)
	}
}

func TestLoadSafetensorsAcceptsConsistentShapePayload(t *testing.T) {
	path := writeTinySafetensors(t, map[string]tinySTTensor{
		"model.embed_tokens.weight": {
			dtype: "F32",
			shape: []int{16, 32},
			data:  f32TestBytes(sequenceFloats(16*32, 0.05)),
		},
		"model.norm.weight": {
			dtype: "F32",
			shape: []int{32},
			data:  f32TestBytes(sequenceFloats(32, 0.25)),
		},
	})
	cfg := Config{HiddenSize: 32, NumLayers: 1, VocabSize: 16, TieWordEmbeddings: true}

	if _, err := LoadSafetensors(path, cfg); err != nil {
		t.Fatalf("LoadSafetensors rejected a well-formed tensor: %v", err)
	}
}
