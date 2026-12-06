package tokenizer

import (
	"reflect"
	"strings"
	"testing"
)

func naiveFindAddedLiteral(t *Tokenizer, text string) (int, specialToken) {
	for _, tok := range t.addedByContent {
		if strings.HasPrefix(text, tok.content) {
			return 0, tok
		}
	}
	at := len(text)
	var chosen specialToken
	for _, tok := range t.addedByContent {
		if i := strings.Index(text, tok.content); i >= 0 && i < at {
			at, chosen = i, tok
		}
	}
	return at, chosen
}

func TestFindAddedLiteralBoundedWindowMatchesOracle(t *testing.T) {
	t.Parallel()
	spec := `{
		"model": {"type": "BPE", "vocab": {
			"a": 0, "b": 1, "c": 2, "x": 3, "Ġ": 4,
			"<": 5, "|": 6, "i": 7, "m": 8, "_": 9,
			"s": 15, "t": 16, "r": 17, ">": 18, "e": 19, "n": 20, "d": 21
		}, "merges": []},
		"decoder": {"type": "ByteLevel"},
		"added_tokens": [
			{"id": 10, "content": "<|im_start|>", "special": true},
			{"id": 11, "content": "<|im_end|>", "special": true},
			{"id": 12, "content": "x<|im_start|>ab", "special": true},
			{"id": 13, "content": "ab", "special": false},
			{"id": 14, "content": "bc", "special": false}
		]
	}`
	tok, err := ParseJSON([]byte(spec))
	if err != nil {
		t.Fatalf("ParseJSON: %v", err)
	}

	cases := []struct {
		name string
		text string
	}{
		{name: "empty", text: ""},
		{name: "no match", text: "aaaaaacccccc"},
		{name: "crossing candidate boundary", text: "aaaax<|im_start|>ab" + strings.Repeat("c", 200)},
		{name: "shorter earlier than longer", text: "aabc<|im_start|>" + strings.Repeat("a", 200)},
		{name: "overlap at index 0", text: "x<|im_start|>ab"},
		{name: "multiple control tokens", text: "a<|im_end|>b<|im_start|>c"},
	}

	for _, tc := range cases {
		tc := tc
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			gotAt, gotTok := tok.findAddedLiteral(tc.text)
			wantAt, wantTok := naiveFindAddedLiteral(tok, tc.text)
			if gotAt != wantAt || gotTok.id != wantTok.id {
				t.Fatalf("findAddedLiteral(%q) = (%d, %d), want (%d, %d)", tc.text, gotAt, gotTok.id, wantAt, wantTok.id)
			}
			ids, err := tok.Encode(tc.text)
			if err != nil {
				t.Fatalf("Encode(%q): %v", tc.text, err)
			}
			if tc.text != "" && len(ids) == 0 {
				t.Fatalf("Encode(%q) returned empty ids", tc.text)
			}
		})
	}

	t.Run("utf8 prefix before overlap matches oracle", func(t *testing.T) {
		t.Parallel()
		s := "héllo x<|im_start|>ab <|im_end|>"
		gotAt, gotTok := tok.findAddedLiteral(s)
		wantAt, wantTok := naiveFindAddedLiteral(tok, s)
		if gotAt != wantAt || gotTok.id != wantTok.id {
			t.Fatalf("findAddedLiteral(%q) = (%d, %d), want (%d, %d)", s, gotAt, gotTok.id, wantAt, wantTok.id)
		}
	})

	t.Run("EncodeSegments preserves trust boundary across untrusted seam", func(t *testing.T) {
		t.Parallel()
		got, err := tok.EncodeSegments([]Segment{
			{Text: "x<|im_", Trusted: false},
			{Text: "start|>ab", Trusted: false},
		})
		if err != nil {
			t.Fatalf("EncodeSegments: %v", err)
		}
		for _, id := range got {
			if id == 10 || id == 12 {
				t.Fatalf("untrusted seam recognized special token %d in %v", id, got)
			}
		}
		trusted, err := tok.EncodeSegments([]Segment{
			{Text: "a", Trusted: true},
			{Text: "x<|im_start|>ab", Trusted: true},
		})
		if err != nil {
			t.Fatalf("trusted EncodeSegments: %v", err)
		}
		if !reflect.DeepEqual(trusted, []int{0, 12}) {
			t.Fatalf("trusted EncodeSegments = %v, want [0 12]", trusted)
		}
	})
}
