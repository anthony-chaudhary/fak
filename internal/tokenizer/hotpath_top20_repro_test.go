package tokenizer

import (
	"bytes"
	"reflect"
	"testing"
)

func TestNonSpecialAddedTokensDecode(t *testing.T) {
	raw := `{
		"model": {
			"type": "BPE",
			"vocab": {"a": 0, "b": 1},
			"merges": []
		},
		"decoder": {"type": "ByteLevel"},
		"added_tokens": [
			{"id": 2, "content": "<|eos|>", "special": true},
			{"id": 3, "content": " -> ", "special": false},
			{"id": 4, "content": "café", "special": false}
		]
	}`
	tok, err := ParseJSON([]byte(raw))
	if err != nil {
		t.Fatalf("ParseJSON: %v", err)
	}

	specials := tok.SpecialTokens()
	if len(specials) != 1 || specials[2] != "<|eos|>" {
		t.Fatalf("SpecialTokens() = %v, want only id 2", specials)
	}

	want := "a -> café<|eos|>b"
	ids := []int{0, 3, 4, 2, 1}
	got, err := tok.Decode(ids)
	if err != nil {
		t.Fatalf("Decode: %v", err)
	}
	if got != want {
		t.Fatalf("Decode = %q, want %q", got, want)
	}

	dec := tok.NewIncrementalDecoder()
	var streamed string
	for _, id := range ids {
		delta, err := dec.Push(id)
		if err != nil {
			t.Fatalf("Push(%d): %v", id, err)
		}
		streamed += delta
	}
	tail, err := dec.Finalize()
	if err != nil {
		t.Fatalf("Finalize: %v", err)
	}
	streamed += tail
	if streamed != want {
		t.Fatalf("IncrementalDecoder = %q, want %q", streamed, want)
	}

	if gotBytes := tok.TokenBytes(3); !bytes.Equal(gotBytes, []byte(" -> ")) {
		t.Fatalf("TokenBytes(3) = %q, want %q", gotBytes, " -> ")
	}
	if gotBytes := tok.TokenBytes(4); !bytes.Equal(gotBytes, []byte("café")) {
		t.Fatalf("TokenBytes(4) = %q, want %q", gotBytes, "café")
	}
}

func TestMetaspaceBPEPreservesInvalidUTF8Bytes(t *testing.T) {
	vocab := []string{
		"a", "b", "▁", "ab",
		"<0xEF>", "<0xBF>", "<0xBD>",
		"<0xFF>", "<0xFE>",
	}
	gemma, err := FromGGML(vocab, []string{"a b"}, nil, "gemma4")
	if err != nil {
		t.Fatalf("FromGGML: %v", err)
	}

	gotSingle, err := gemma.Encode("\xff")
	if err != nil {
		t.Fatalf("Encode(\\xff): %v", err)
	}
	if !reflect.DeepEqual(gotSingle, []int{7}) {
		t.Fatalf("Encode(\\xff) = %v, want [7]", gotSingle)
	}
	decSingle, err := gemma.Decode(gotSingle)
	if err != nil || decSingle != "\xff" {
		t.Fatalf("Decode(%v) = %q, %v; want %q", gotSingle, decSingle, err, "\xff")
	}

	gotMulti, err := gemma.Encode("\xff\xfeab")
	if err != nil {
		t.Fatalf("Encode(\\xff\\xfeab): %v", err)
	}
	if !reflect.DeepEqual(gotMulti, []int{7, 8, 3}) {
		t.Fatalf("Encode(\\xff\\xfeab) = %v, want [7 8 3]", gotMulti)
	}
	decMulti, err := gemma.Decode(gotMulti)
	if err != nil || decMulti != "\xff\xfeab" {
		t.Fatalf("Decode(%v) = %q, %v; want %q", gotMulti, decMulti, err, "\xff\xfeab")
	}

	gotSegs, err := gemma.EncodeSegments([]Segment{{Text: "\xff"}, {Text: "ab"}})
	if err != nil {
		t.Fatalf("EncodeSegments: %v", err)
	}
	if !reflect.DeepEqual(gotSegs, []int{7, 3}) {
		t.Fatalf("EncodeSegments = %v, want [7 3]", gotSegs)
	}
}
