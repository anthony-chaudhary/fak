package ggufload

import (
	"slices"
	"testing"
)

// fak-test:runtime fast est=1ms lane=default
func TestGGMLSPMTokenizer(t *testing.T) {
	strArr := func(ss ...string) Value {
		vs := make([]Value, len(ss))
		for i, s := range ss {
			vs[i] = Value{Type: TypeString, Value: s}
		}
		return Value{Type: TypeArray, Value: vs}
	}
	f32Arr := func(fs ...float32) Value {
		vs := make([]Value, len(fs))
		for i, x := range fs {
			vs[i] = Value{Type: TypeFloat32, Value: x}
		}
		return Value{Type: TypeArray, Value: vs}
	}
	i32Arr := func(is ...int32) Value {
		vs := make([]Value, len(is))
		for i, x := range is {
			vs[i] = Value{Type: TypeInt32, Value: x}
		}
		return Value{Type: TypeArray, Value: vs}
	}

	f := &File{Metadata: map[string]Value{
		"tokenizer.ggml.model":            {Type: TypeString, Value: "llama"},
		"tokenizer.ggml.tokens":           strArr("<unk>", "<s>", "</s>", "▁hi"),
		"tokenizer.ggml.scores":           f32Arr(0, 0, 0, -1.5),
		"tokenizer.ggml.token_type":       i32Arr(2, 3, 3, 1),
		"tokenizer.ggml.bos_token_id":     {Type: TypeUint32, Value: uint32(1)},
		"tokenizer.ggml.eos_token_id":     {Type: TypeUint32, Value: uint32(2)},
		"tokenizer.ggml.add_bos_token":    {Type: TypeBool, Value: true},
		"tokenizer.ggml.add_eos_token":    {Type: TypeBool, Value: false},
		"tokenizer.ggml.add_space_prefix": {Type: TypeBool, Value: false},
	}}
	if _, ok := f.GGMLTokenizer(); ok {
		t.Fatal("GGMLTokenizer() = ok for SPM-only metadata without merges")
	}
	sp, ok := f.GGMLSPMTokenizer()
	if !ok {
		t.Fatal("GGMLSPMTokenizer() = !ok, want ok")
	}
	if len(sp.Tokens) != 4 || !slices.Equal(sp.Scores, []float32{0, 0, 0, -1.5}) || !slices.Equal(sp.TokenTypes, []int32{2, 3, 3, 1}) {
		t.Fatalf("unexpected SPM vocab arrays: %+v", sp)
	}
	if sp.BOS != 1 || sp.EOS != 2 || !sp.AddBOS || sp.AddEOS || sp.AddSpacePrefix {
		t.Fatalf("unexpected SPM options: %+v", sp)
	}

	nonSPM := &File{Metadata: map[string]Value{
		"tokenizer.ggml.model":      {Type: TypeString, Value: "gpt2"},
		"tokenizer.ggml.tokens":     strArr("a"),
		"tokenizer.ggml.scores":     f32Arr(0),
		"tokenizer.ggml.token_type": i32Arr(1),
	}}
	if _, ok := nonSPM.GGMLSPMTokenizer(); ok {
		t.Fatal("GGMLSPMTokenizer() = ok for model=gpt2, want false")
	}
}
