package tokenizer

import (
	"encoding/json"
	"slices"
	"testing"
)

type hotPathAddedToken struct {
	ID                                  int
	Content                             string
	Special, SingleWord, LStrip, RStrip bool
}

func hotPathTokenizerFixture(t *testing.T, vocab *syntheticVocab, prefix bool, regex *bool, added ...hotPathAddedToken) *Tokenizer {
	t.Helper()
	base := make(map[string]int, len(vocab.tokens))
	for id, token := range vocab.tokens {
		base[token] = id
	}
	pre := map[string]any{"type": "ByteLevel", "add_prefix_space": prefix, "trim_offsets": true}
	if regex != nil {
		pre["use_regex"] = *regex
	}
	tokens := make([]map[string]any, len(added))
	for i, token := range added {
		tokens[i] = map[string]any{
			"id": token.ID, "content": token.Content, "single_word": token.SingleWord,
			"lstrip": token.LStrip, "rstrip": token.RStrip, "normalized": !token.Special, "special": token.Special,
		}
	}
	merges := append([]string{}, vocab.merges...)
	doc, err := json.Marshal(map[string]any{
		"model":         map[string]any{"type": "BPE", "vocab": base, "merges": merges},
		"pre_tokenizer": pre,
		"decoder":       map[string]any{"type": "ByteLevel", "add_prefix_space": true, "trim_offsets": true, "use_regex": true},
		"added_tokens":  tokens,
	})
	if err != nil {
		t.Fatal(err)
	}
	tok, err := ParseJSON(doc)
	if err != nil {
		t.Fatal(err)
	}
	return tok
}

func hotPathTokenizerCheck(t *testing.T, tok *Tokenizer, text string, want []int) {
	t.Helper()
	got, err := tok.Encode(text)
	if err != nil || !slices.Equal(got, want) {
		t.Fatalf("Encode(%q) = %v, %v, want %v", text, got, err, want)
	}
	got, err = encodeNaive(tok, text)
	if err != nil || !slices.Equal(got, want) {
		t.Fatalf("encodeNaive(%q) = %v, %v, want %v", text, got, err, want)
	}
}

// fak-test:runtime fast est=10ms lane=default
func TestHotPathTokenizerAddedSingleWord(t *testing.T) {
	tok := hotPathTokenizerFixture(t, newByteLevelVocab(), false, nil, hotPathAddedToken{ID: 256, Content: "ab", SingleWord: true})
	for _, tc := range []struct {
		text string
		want []int
	}{
		{"ab!", []int{256, '!'}},
		{"_ab", []int{'_', 'a', 'b'}},
		{"abé", []int{'a', 'b', 0xc3, 0xa9}},
		{"ab\u0301", []int{'a', 'b', 0xcc, 0x81}},
		{"éab ab", []int{0xc3, 0xa9, 'a', 'b', ' ', 256}},
	} {
		hotPathTokenizerCheck(t, tok, tc.text, tc.want)
	}
	got := mustEncodeSegments(t, tok, Segment{Text: "é"}, Segment{Text: "ab", Trusted: true})
	if want := []int{0xc3, 0xa9, 'a', 'b'}; !slices.Equal(got, want) {
		t.Fatalf("segmented whole word = %v, want %v", got, want)
	}
}

// fak-test:runtime fast est=10ms lane=default
func TestHotPathTokenizerAddedModelVocabulary(t *testing.T) {
	for _, tc := range []struct {
		name                  string
		inModel, ignoreMerges bool
		want                  []int
	}{
		{"added_only", false, false, []int{0, 1, 2}},
		{"added_only_ignore_merges", false, true, []int{0, 1, 2}},
		{"base_vocab_ranked_merges", true, false, []int{0, 1, 2}},
		{"base_vocab_ignore_merges", true, true, []int{0, 3}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			vocab := map[string]int{"_": 0, "a": 1, "b": 2}
			if tc.inModel {
				vocab["ab"] = 3
			}
			doc, err := json.Marshal(map[string]any{
				"model":         map[string]any{"type": "BPE", "vocab": vocab, "merges": []string{}, "ignore_merges": tc.ignoreMerges},
				"pre_tokenizer": map[string]any{"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true},
				"decoder":       map[string]any{"type": "ByteLevel", "add_prefix_space": true, "trim_offsets": true},
				"added_tokens":  []map[string]any{{"id": 3, "content": "ab", "single_word": true, "lstrip": false, "rstrip": false, "normalized": true, "special": false}},
			})
			if err != nil {
				t.Fatal(err)
			}
			tok, err := ParseJSON(doc)
			if err != nil {
				t.Fatal(err)
			}
			hotPathTokenizerCheck(t, tok, "_ab", tc.want)
			hotPathTokenizerCheck(t, tok, "ab", []int{3})
		})
	}
}

// fak-test:runtime fast est=10ms lane=default
func TestHotPathTokenizerAddedWhitespace(t *testing.T) {
	tok := hotPathTokenizerFixture(t, newByteLevelVocab(), false, nil,
		hotPathAddedToken{ID: 256, Content: "<m>", Special: true, LStrip: true, RStrip: true})
	hotPathTokenizerCheck(t, tok, "a \t\u00a0<m>\n  b", []int{'a', 256, 'b'})
	hotPathTokenizerCheck(t, tok, "<m>   <m>", []int{256, 256})
	got := mustEncodeSegments(t, tok, Segment{Text: "a "}, Segment{Text: "\t<m>\n", Trusted: true}, Segment{Text: " b"})
	if want := []int{'a', ' ', 256, ' ', 'b'}; !slices.Equal(got, want) {
		t.Fatalf("segmented whitespace = %v, want %v", got, want)
	}
	got = mustEncodeSegments(t, tok, Segment{Text: "a <m> b"})
	if want := []int{'a', ' ', '<', 'm', '>', ' ', 'b'}; !slices.Equal(got, want) {
		t.Fatalf("untrusted token spelling = %v, want %v", got, want)
	}
}

// fak-test:runtime fast est=10ms lane=default
func TestHotPathTokenizerAddedTrustedOverlap(t *testing.T) {
	tok := hotPathTokenizerFixture(t, newByteLevelVocab(), false, nil,
		hotPathAddedToken{ID: 256, Content: "<m>", Special: true, RStrip: true},
		hotPathAddedToken{ID: 257, Content: " <n>", Special: true},
		hotPathAddedToken{ID: 258, Content: "  ", Special: true})
	hotPathTokenizerCheck(t, tok, "<m> <n>", []int{256, 257})
	hotPathTokenizerCheck(t, tok, "<m>  z", []int{256, 258, 'z'})
	hotPathTokenizerCheck(t, tok, "<m>   z", []int{256, 258, ' ', 'z'})
	hotPathTokenizerCheck(t, tok, "<m>   ", []int{256, 258, ' '})
	for _, tc := range []struct {
		name string
		segs []Segment
		want []int
	}{
		{"trusted_shared_prefix", []Segment{{Text: "<m> ", Trusted: true}, {Text: "<n>", Trusted: true}}, []int{256, 257}},
		{"trusted_contained", []Segment{{Text: "<m>  ", Trusted: true}, {Text: "z", Trusted: true}}, []int{256, 258, 'z'}},
		{"trusted_contained_with_suffix", []Segment{{Text: "<m>   ", Trusted: true}, {Text: "z", Trusted: true}}, []int{256, 258, ' ', 'z'}},
		{"trusted_contained_at_end", []Segment{{Text: "<m>   ", Trusted: true}}, []int{256, 258, ' '}},
		{"untrusted_shared_prefix", []Segment{{Text: "<m>", Trusted: true}, {Text: " "}, {Text: "<n>", Trusted: true}}, []int{256, ' ', '<', 'n', '>'}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			got := mustEncodeSegments(t, tok, tc.segs...)
			if !slices.Equal(got, tc.want) {
				t.Fatalf("segmented overlap = %v, want %v", got, tc.want)
			}
		})
	}

	lstrip := hotPathTokenizerFixture(t, newByteLevelVocab(), false, nil,
		hotPathAddedToken{ID: 256, Content: "<m>", Special: true, RStrip: true},
		hotPathAddedToken{ID: 257, Content: " <n>", Special: true},
		hotPathAddedToken{ID: 258, Content: "  ", Special: true, LStrip: true, RStrip: true})
	want := []int{256, 'z'}
	hotPathTokenizerCheck(t, lstrip, "<m>   z", want)
	got := mustEncodeSegments(t, lstrip, Segment{Text: "<m>   z", Trusted: true})
	if !slices.Equal(got, want) {
		t.Fatalf("empty stripped match = %v, want %v", got, want)
	}
}

// fak-test:runtime fast est=10ms lane=default
func TestHotPathTokenizerByteLevelPrefixAndRegex(t *testing.T) {
	vocab := newByteLevelVocab()
	spaceA := vocab.merge(" ", "a")
	vocab.merge("1", "2")
	space12 := vocab.merge(" ", "12")
	aPunct := vocab.merge("a", "!")
	added := hotPathAddedToken{ID: len(vocab.tokens), Content: "<m>", Special: true}
	tok := hotPathTokenizerFixture(t, vocab, true, nil, added)
	hotPathTokenizerCheck(t, tok, "a<m>a", []int{spaceA, added.ID, spaceA})
	hotPathTokenizerCheck(t, tok, " a", []int{spaceA})
	hotPathTokenizerCheck(t, tok, "12", []int{space12})
	hotPathTokenizerCheck(t, tok, "a!", []int{spaceA, '!'})
	hotPathTokenizerCheck(t, tok, "", nil)
	none := false
	whole := hotPathTokenizerFixture(t, vocab, false, &none, added)
	hotPathTokenizerCheck(t, whole, "a!", []int{aPunct})
	got := mustEncodeSegments(t, tok, Segment{Text: "a"}, Segment{Text: "<m>", Trusted: true}, Segment{Text: "a"})
	if want := []int{spaceA, added.ID, spaceA}; !slices.Equal(got, want) {
		t.Fatalf("segmented ByteLevel = %v, want %v", got, want)
	}
}

// fak-test:runtime fast est=10ms lane=default
func TestHotPathTokenizerIdentity(t *testing.T) {
	vocab := newByteLevelVocab()
	added := hotPathAddedToken{ID: 256, Content: "ab"}
	on, off := true, false
	base := hotPathTokenizerFixture(t, vocab, false, nil, added).Identity()
	if got := hotPathTokenizerFixture(t, vocab, false, &on, added).Identity(); got != base {
		t.Fatalf("omitted and explicit regex=true identities differ: %s / %s", base, got)
	}
	variants := []*Tokenizer{
		hotPathTokenizerFixture(t, vocab, true, nil, added),
		hotPathTokenizerFixture(t, vocab, false, &off, added),
		hotPathTokenizerFixture(t, vocab, false, nil, hotPathAddedToken{ID: 256, Content: "ab", SingleWord: true}),
		hotPathTokenizerFixture(t, vocab, false, nil, hotPathAddedToken{ID: 256, Content: "ab", LStrip: true}),
		hotPathTokenizerFixture(t, vocab, false, nil, hotPathAddedToken{ID: 256, Content: "ab", RStrip: true}),
	}
	seen := map[string]bool{base: true}
	for i, variant := range variants {
		id := variant.Identity()
		if seen[id] {
			t.Fatalf("variant %d reused operational identity %s", i, id)
		}
		seen[id] = true
	}
}
