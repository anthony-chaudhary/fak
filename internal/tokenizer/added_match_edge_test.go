package tokenizer

import (
	"encoding/json"
	"slices"
	"testing"
)

func TestAddedMatchSingleWordOverlap(t *testing.T) {
	t.Run("overlapping_inside_rejected_span", func(t *testing.T) {
		tok := hotPathTokenizerFixture(t, newByteLevelVocab(), false, nil,
			hotPathAddedToken{ID: 256, Content: "foo", Special: true, SingleWord: true},
			hotPathAddedToken{ID: 257, Content: "oo", Special: true, SingleWord: false},
		)
		got, err := tok.Encode("afoo")
		if err != nil {
			t.Fatal(err)
		}
		want := []int{'a', 'f', 257}
		if !slices.Equal(got, want) {
			t.Fatalf("Encode(%q) = %v, want %v", "afoo", got, want)
		}
		segGot := mustEncodeSegments(t, tok, Segment{Text: "afoo", Trusted: true})
		if !slices.Equal(segGot, want) {
			t.Fatalf("EncodeSegments(%q) = %v, want %v", "afoo", segGot, want)
		}
	})

	t.Run("shorter_non_single_word_at_same_offset", func(t *testing.T) {
		tok := hotPathTokenizerFixture(t, newByteLevelVocab(), false, nil,
			hotPathAddedToken{ID: 256, Content: "<tok>x", Special: true, SingleWord: true},
			hotPathAddedToken{ID: 257, Content: "<tok>", Special: true, SingleWord: false},
		)
		got, err := tok.Encode("<tok>xy")
		if err != nil {
			t.Fatal(err)
		}
		want := []int{257, 'x', 'y'}
		if !slices.Equal(got, want) {
			t.Fatalf("Encode(%q) = %v, want %v", "<tok>xy", got, want)
		}
		segGot := mustEncodeSegments(t, tok, Segment{Text: "<tok>xy", Trusted: true})
		if !slices.Equal(segGot, want) {
			t.Fatalf("EncodeSegments(%q) = %v, want %v", "<tok>xy", segGot, want)
		}
	})

	t.Run("shorter_single_word_valid_at_same_offset", func(t *testing.T) {
		tok := hotPathTokenizerFixture(t, newByteLevelVocab(), false, nil,
			hotPathAddedToken{ID: 256, Content: "foo-bar", Special: true, SingleWord: true},
			hotPathAddedToken{ID: 257, Content: "foo", Special: true, SingleWord: true},
		)
		got, err := tok.Encode("foo-barz")
		if err != nil {
			t.Fatal(err)
		}
		want := []int{257, '-', 'b', 'a', 'r', 'z'}
		if !slices.Equal(got, want) {
			t.Fatalf("Encode(%q) = %v, want %v", "foo-barz", got, want)
		}
		segGot := mustEncodeSegments(t, tok, Segment{Text: "foo-barz", Trusted: true})
		if !slices.Equal(segGot, want) {
			t.Fatalf("EncodeSegments(%q) = %v, want %v", "foo-barz", segGot, want)
		}
	})
}

func TestAddedMatchRStripOverlapAndBounds(t *testing.T) {
	t.Run("non_lstrip_inside_rstrip_span_preserves_hf_parity", func(t *testing.T) {
		tok := hotPathTokenizerFixture(t, newByteLevelVocab(), false, nil,
			hotPathAddedToken{ID: 256, Content: "<m>", Special: true, RStrip: true},
			hotPathAddedToken{ID: 257, Content: "  ", Special: true},
			hotPathAddedToken{ID: 258, Content: "<x>", Special: true},
		)
		cases := []struct {
			text string
			want []int
		}{
			{"<m>   z", []int{256, 257, ' ', 'z'}},
			{"<m>   <x>", []int{256, 257, ' ', 258}},
			{"<m>    <x>", []int{256, 257, 257, 258}},
		}
		for _, tc := range cases {
			got, err := tok.Encode(tc.text)
			if err != nil {
				t.Fatalf("Encode(%q): %v", tc.text, err)
			}
			if !slices.Equal(got, tc.want) {
				t.Fatalf("Encode(%q) = %v, want %v", tc.text, got, tc.want)
			}
			segGot := mustEncodeSegments(t, tok, Segment{Text: tc.text, Trusted: true})
			if !slices.Equal(segGot, tc.want) {
				t.Fatalf("EncodeSegments(%q) = %v, want %v", tc.text, segGot, tc.want)
			}
		}
	})

	t.Run("lstrip_inside_rstrip_span_skipped", func(t *testing.T) {
		tok := hotPathTokenizerFixture(t, newByteLevelVocab(), false, nil,
			hotPathAddedToken{ID: 256, Content: "<m>", Special: true, RStrip: true},
			hotPathAddedToken{ID: 257, Content: "  ", Special: true, LStrip: true},
		)
		got, err := tok.Encode("<m>   z")
		if err != nil {
			t.Fatal(err)
		}
		want := []int{256, 'z'}
		if !slices.Equal(got, want) {
			t.Fatalf("Encode = %v, want %v", got, want)
		}
		segGot := mustEncodeSegments(t, tok, Segment{Text: "<m>   z", Trusted: true})
		if !slices.Equal(segGot, want) {
			t.Fatalf("EncodeSegments = %v, want %v", segGot, want)
		}
	})
}

func TestAddedTokenJSONNormalizedParsed(t *testing.T) {
	doc, err := json.Marshal(map[string]any{
		"model": map[string]any{
			"type":   "BPE",
			"vocab":  map[string]int{"a": 0, "b": 1},
			"merges": []string{},
		},
		"decoder": map[string]any{"type": "ByteLevel"},
		"added_tokens": []map[string]any{
			{"id": 2, "content": "<norm_true>", "special": false, "normalized": true},
			{"id": 3, "content": "<norm_false>", "special": true, "normalized": false},
			{"id": 4, "content": "<norm_omit>", "special": false},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	tok, err := ParseJSON(doc)
	if err != nil {
		t.Fatal(err)
	}
	want := map[int]bool{
		2: true,
		3: false,
		4: false,
	}
	seen := make(map[int]bool, len(want))
	for _, entry := range tok.addedByContent {
		expected, ok := want[entry.id]
		if !ok {
			t.Fatalf("unexpected added token id %d", entry.id)
		}
		if entry.normalized != expected {
			t.Fatalf("added token id %d normalized=%t, want %t", entry.id, entry.normalized, expected)
		}
		seen[entry.id] = true
	}
	if len(seen) != len(want) {
		t.Fatalf("parsed %d added tokens, want %d", len(seen), len(want))
	}
}
