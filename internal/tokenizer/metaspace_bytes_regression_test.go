package tokenizer

import (
	"slices"
	"strings"
	"testing"
)

func TestMetaspaceEncodingUsesVocabularyByteFallback(t *testing.T) {
	tok, err := FromGGML([]string{"a", "b", "ab", "<0xC3>", "<0xA9>"}, []string{"a b"}, nil, "gemma4")
	if err != nil {
		t.Fatal(err)
	}
	for _, tc := range []struct {
		name   string
		encode func() ([]int, error)
	}{
		{"prompt", func() ([]int, error) { return tok.Encode("abé") }},
		{"segments", func() ([]int, error) { return tok.EncodeSegments([]Segment{{Text: "ab"}, {Text: "é"}}) }},
	} {
		t.Run(tc.name, func(t *testing.T) {
			ids, err := tc.encode()
			if err != nil || !slices.Equal(ids, []int{2, 3, 4}) {
				t.Fatalf("encoded %v, %v", ids, err)
			}
			if text, err := tok.Decode(ids); err != nil || text != "abé" {
				t.Fatalf("decoded %q, %v", text, err)
			}
		})
	}
}

// fak-test:runtime fast est=10ms lane=default
func TestMetaspaceByteFallbackSkipsControlIDs(t *testing.T) {
	tok, err := FromGGML(
		[]string{"a", "b", "ab", "<0xC3>", "<0xc3>", "<0xA9>", "<0xB1>"},
		[]string{"a b"},
		[]int32{1, 1, 1, ggmlTypeControl, 6, 6, ggmlTypeControl},
		"gemma4",
	)
	if err != nil {
		t.Fatal(err)
	}
	for _, tc := range []struct {
		name   string
		encode func(string) ([]int, error)
	}{
		{"prompt", tok.Encode},
		{"segments", func(text string) ([]int, error) { return tok.EncodeSegments([]Segment{{Text: text}}) }},
	} {
		t.Run(tc.name, func(t *testing.T) {
			ids, err := tc.encode("abé")
			if err != nil || !slices.Equal(ids, []int{2, 4, 5}) {
				t.Fatalf("encoded %v, %v", ids, err)
			}
			if text, err := tok.Decode(ids); err != nil || text != "abé" {
				t.Fatalf("decoded %q, %v", text, err)
			}
			if ids, err := tc.encode("ñ"); ids != nil || err == nil || !strings.Contains(err.Error(), "no byte fallback") {
				t.Fatalf("encoding with missing fallback = %v, %v", ids, err)
			}
		})
	}
}
