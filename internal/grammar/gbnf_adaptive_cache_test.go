package grammar

import (
	"errors"
	"fmt"
	"slices"
	"strings"
	"testing"
)

// fak-test:runtime fast est=1s lane=default
func TestGBNFAdaptiveCacheMatchesOracle(t *testing.T) {
	dec := gbnfByteDecoder()
	dec = append(dec,
		[]byte("ab"),
		[]byte("ac"),
		[]byte("bc"),
		[]byte("aé"),
		[]byte("日本"),
		[]byte("()"),
		[]byte("true"),
		[]byte("false"),
		[]byte(`{"k":`),
		[]byte("123"),
		[]byte{0xC3},
		[]byte{0xA9},
		[]byte{0xE6, 0x97},
		[]byte{0xFF, 0xFE},
	)
	cases := []struct {
		source string
		words  []string
	}{
		{`root ::= "a" | "bc"`, []string{"a", "bc"}},
		{`root ::= ("a" | "b") ("c" | "")`, []string{"a", "ac", "b", "bc"}},
		{`root ::= "x"{1,3}`, []string{"x", "xx", "xxx"}},
		{`root ::= [a-c] [x-z]`, []string{"ax", "bz", "cy"}},
		{`root ::= "é" | "日本" | "\u03BB"`, []string{"é", "日本", "λ"}},
		{`root ::= "(" root ")" root | ""`, []string{"", "()", "(())", "(()())"}},
		{`root ::= "a"+ "b"* "c"{2,}`, []string{"acc", "aabbcccc"}},
		{`root ::= [^a-c] .`, []string{"zé", "日本"}},
		{`root ::= "{" "\"k\"" ":" ("true" | "false" | [0-9]+) "}"`, []string{`{"k":true}`, `{"k":123}`}},
	}
	for _, tc := range cases {
		cached := gbnfCompileTest(t, tc.source, dec)
		oracle := gbnfCompileTest(t, tc.source, dec)
		oracle.forceUncached = true
		prefixes := map[string]bool{"": true}
		for _, word := range tc.words {
			for i := 0; i <= len(word); i++ {
				prefixes[word[:i]] = true
			}
		}
		for prefix := range prefixes {
			hist := gbnfTestHistory(prefix)
			got := gbnfTestLogits(len(dec))
			want := gbnfTestLogits(len(dec))
			gotErr := cached.MaskLogitsChecked(hist, got)
			wantErr := oracle.MaskLogitsChecked(hist, want)
			if (gotErr == nil) != (wantErr == nil) {
				t.Fatalf("grammar %q prefix %x: cached err=%v oracle err=%v", tc.source, prefix, gotErr, wantErr)
			}
			if !slices.Equal(got, want) {
				t.Fatalf("grammar %q prefix %x: cached mask differs from oracle", tc.source, prefix)
			}
		}
	}
}

// fak-test:runtime fast est=1s lane=default
func TestGBNFAdaptiveCacheBudgetExhaustion(t *testing.T) {
	alternatives := make([]string, 256)
	for i := range alternatives {
		alternatives[i] = `"a" ("b" | "c")`
	}
	m := gbnfCompileTest(t, "root ::= "+strings.Join(alternatives, " | "), gbnfByteDecoder())
	logits := gbnfTestLogits(258)
	if err := m.MaskLogitsChecked(nil, logits); !errors.Is(err, ErrGBNF) {
		t.Fatalf("expected budget/stack refusal, got %v", err)
	}
	for _, v := range logits {
		if gbnfAllowed(v) {
			t.Fatal("refusal left an allowed token")
		}
	}
	c := newGBNFAdaptiveCache([][]byte{nil, []byte("a"), []byte("ab")}, 0, 1)
	prog, err := parseGBNF(`root ::= "a"`)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := c.classEntry(prog, 0, &gbnfWork{left: 1}); !errors.Is(err, ErrGBNF) {
		t.Fatalf("expected work refusal from classEntry, got %v", err)
	}
}

func gbnfLargeVocabDecoder(size int) gbnfTestDecoder {
	dec := make(gbnfTestDecoder, size)
	for b := 0; b < 256 && b+2 < size; b++ {
		dec[b+2] = []byte{byte(b)}
	}
	words := []string{"true", "false", "null", "key", "value", "item", "name", "count", "status", "data"}
	for id := 258; id < size; id++ {
		w := words[id%len(words)]
		dec[id] = []byte(fmt.Sprintf("%s_%d", w, id))
	}
	return dec
}

func BenchmarkGBNFMaskLargeVocab(b *testing.B) {
	const vocab = 32768
	dec := gbnfLargeVocabDecoder(vocab)
	source := `root ::= "{" ws "\"key\"" ws ":" ws value ws "}"
value ::= "\"ok\"" | "true" | "false" | [0-9]+
ws ::= [ \t\n]*`
	history := gbnfTestHistory(`{"key":`)
	for _, tc := range []struct {
		name     string
		uncached bool
	}{
		{name: "adaptive", uncached: false},
		{name: "uncached", uncached: true},
	} {
		b.Run(tc.name, func(b *testing.B) {
			m, err := CompileGBNF(source, dec, CompileOptions{EOS: 0})
			if err != nil {
				b.Fatal(err)
			}
			m.forceUncached = tc.uncached
			logits := gbnfTestLogits(vocab)
			if err := m.MaskLogitsChecked(history, logits); err != nil {
				b.Fatal(err)
			}
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				for j := range logits {
					logits[j] = 1
				}
				if err := m.MaskLogitsChecked(history, logits); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}
