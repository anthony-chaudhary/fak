package ggufload

import "testing"

func TestGGUFConfigPreservesLinearRoPEScaling(t *testing.T) {
	file := &File{Metadata: map[string]Value{
		"general.architecture":                   {Type: TypeString, Value: "llama"},
		"llama.embedding_length":                 {Type: TypeUint32, Value: uint32(64)},
		"llama.block_count":                      {Type: TypeUint32, Value: uint32(1)},
		"llama.attention.head_count":             {Type: TypeUint32, Value: uint32(4)},
		"llama.feed_forward_length":              {Type: TypeUint32, Value: uint32(128)},
		"llama.attention.layer_norm_rms_epsilon": {Type: TypeFloat32, Value: float32(1e-5)},
		"llama.rope.scaling.type":                {Type: TypeString, Value: "linear"},
		"llama.rope.scaling.factor":              {Type: TypeFloat32, Value: float32(4)},
	}}
	cfg, err := file.Config()
	if err != nil {
		t.Fatal(err)
	}
	if cfg.RopeScaling != "linear" || cfg.RopeFactor != 4 {
		t.Fatalf("scaling = %q, factor = %g, want linear with factor 4", cfg.RopeScaling, cfg.RopeFactor)
	}
}
