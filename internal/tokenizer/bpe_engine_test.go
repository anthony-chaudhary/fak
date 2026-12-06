package tokenizer

import (
	"errors"
	"reflect"
	"strings"
	"sync"
	"testing"
)

func TestBPEEngineMatchesNaiveAndLegacy(t *testing.T) {
	small, err := ParseJSON([]byte(`{
	  "model": {
	    "type": "BPE",
	    "vocab": {
	      "H": 2, "e": 3, "l": 4, "o": 5, "He": 6, "Hel": 7, "Hell": 8, "Hello": 9,
	      "Ġ": 10, "w": 11, "r": 12, "d": 13, "wo": 14, "wor": 15, "worl": 16, "world": 17, "Ġworld": 18
	    },
	    "merges": ["H e", "He l", "Hel l", "Hell o", "w o", "wo r", "wor l", "worl d", "Ġ world"]
	  },
	  "decoder": {"type": "ByteLevel"}
	}`))
	if err != nil {
		t.Fatalf("ParseJSON: %v", err)
	}
	gemma, err := FromGGML([]string{"a", "b", "▁", "▁b", "<0x0A>"}, []string{"▁ b"}, nil, "gemma4")
	if err != nil {
		t.Fatalf("FromGGML: %v", err)
	}
	doubling := &Tokenizer{mergeRank: doublingMergeRank()}

	cases := []struct {
		name    string
		tok     *Tokenizer
		encoded string
	}{
		{"empty", small, ""},
		{"single", small, "H"},
		{"hello", small, byteLevelEncode("Hello")},
		{"hello-world", small, byteLevelEncode("Hello world")},
		{"gemma-space-b", gemma, metaspaceEncode(" b b b")},
		{"doubling-1", doubling, strings.Repeat("▁", 1)},
		{"doubling-3", doubling, strings.Repeat("▁", 3)},
		{"doubling-7", doubling, strings.Repeat("▁", 7)},
		{"doubling-31", doubling, strings.Repeat("▁", 31)},
		{"doubling-32", doubling, strings.Repeat("▁", 32)},
		{"doubling-33", doubling, strings.Repeat("▁", 33)},
		{"doubling-64", doubling, strings.Repeat("▁", 64)},
		{"indent-block", doubling, strings.Repeat(strings.Repeat("▁", 4)+"defoo", 200)},
		{"unseen-small", small, "H😀e⚡l"},
		{"unseen-large", doubling, strings.Repeat("▁", 20) + "😀" + strings.Repeat("▁", 20) + "defoo" + "🔥"},
		{"invalid-utf8-single", doubling, "\xff"},
		{"invalid-utf8-pair", doubling, "\xff\xfe"},
		{"invalid-utf8-mixed-small", doubling, "de\xfffo\xfeo"},
		{"invalid-utf8-mixed-large", doubling, strings.Repeat("▁", 18) + "\xff" + strings.Repeat("▁", 18) + "defoo"},
		{"invalid-utf8-metaspace", gemma, "▁b\xff▁b"},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			eng := compileBPEEngine(tc.tok)
			got, err := eng.bpeSymbols(tc.tok, tc.encoded)
			if err != nil {
				t.Fatalf("bpeSymbols(%q): %v", tc.encoded, err)
			}
			legacy, err := tc.tok.bpe(tc.encoded)
			if err != nil {
				t.Fatalf("legacy bpe(%q): %v", tc.encoded, err)
			}
			if !reflect.DeepEqual(got, legacy) {
				t.Fatalf("bpeSymbols = %v, legacy = %v", got, legacy)
			}
			if !tc.tok.metaspace || strings.IndexByte(tc.encoded, 0xff) < 0 {
				naive := bpeNaive(tc.tok.mergeRank, tc.encoded)
				if !reflect.DeepEqual(got, naive) {
					t.Fatalf("bpeSymbols = %v, naive = %v", got, naive)
				}
			}
		})
	}
}

func TestBPEEngineSymbolsOwnership(t *testing.T) {
	tok := &Tokenizer{mergeRank: doublingMergeRank()}
	eng := compileBPEEngine(tok)
	first, err := eng.bpeSymbols(tok, "H")
	if err != nil {
		t.Fatalf("bpeSymbols: %v", err)
	}
	first[0] = "MUTATED"
	second, err := eng.bpeSymbols(tok, "H")
	if err != nil {
		t.Fatalf("bpeSymbols: %v", err)
	}
	if !reflect.DeepEqual(second, []string{"H"}) {
		t.Fatalf("got %v, want [H]", second)
	}
}

func buildFullByteLevelTokenizer(t *testing.T, extraVocab map[string]int, merges []string, ignoreMerges bool, added map[int]string) *Tokenizer {
	t.Helper()
	vocab := make(map[string]int, 256+len(extraVocab))
	maxID := 255
	for b := 0; b < 256; b++ {
		vocab[string(byteLevelEncodeRune[byte(b)])] = b
	}
	for tok, id := range extraVocab {
		vocab[tok] = id
		if id > maxID {
			maxID = id
		}
	}
	idToToken := make([]string, maxID+1)
	for tok, id := range vocab {
		idToToken[id] = tok
	}
	mr := make(map[tokenPair]int, len(merges))
	for i, m := range merges {
		parts := strings.Split(m, " ")
		if len(parts) != 2 {
			t.Fatalf("invalid merge %q", m)
		}
		mr[tokenPair{left: parts[0], right: parts[1]}] = i
	}
	tok := &Tokenizer{
		idToToken:    idToToken,
		tokenToID:    vocab,
		mergeRank:    mr,
		ignoreMerges: ignoreMerges,
		split:        preTokenizeByteLevel,
	}
	if len(added) > 0 {
		tok.addedLiteral = added
		for id, content := range added {
			tok.addedByContent = append(tok.addedByContent, specialToken{id: id, content: content})
		}
	}
	return tok
}

func TestBPEEngineAppendByteLevelPieceParity(t *testing.T) {
	extra := map[string]int{
		"aa":               256,
		"aaaa":             257,
		"aaaaaaaa":         258,
		"aaaaaaaaaaaaaaaa": 259,
		"He":               260,
		"Hel":              261,
		"Hell":             262,
		"Hello":            263,
		"Ġw":               264,
		"Ġwo":              265,
		"Ġwor":             266,
		"Ġworl":            267,
		"Ġworld":           268,
	}
	merges := []string{
		"a a",
		"aa aa",
		"aaaa aaaa",
		"aaaaaaaa aaaaaaaa",
		"H e",
		"He l",
		"Hel l",
		"Hell o",
		"Ġ w",
		"Ġw o",
		"Ġwo r",
		"Ġwor l",
		"Ġworl d",
	}
	tok := buildFullByteLevelTokenizer(t, extra, merges, false, nil)
	eng := compileBPEEngine(tok)

	pieces := []string{
		"",
		"a",
		"H",
		"Hello",
		" world",
		"aaaaaaaaaaaaaaaa",
		strings.Repeat("a", 31),
		strings.Repeat("a", 32),
		strings.Repeat("a", 33),
		strings.Repeat("a", 73),
		"Hello\xff\xfe\x00world",
		strings.Repeat("Hello world", 8),
		"unmerged0123456789abcdefghij",
	}

	for _, piece := range pieces {
		want, err := tok.appendOrdinary(nil, piece, nil)
		if err != nil {
			t.Fatalf("appendOrdinary(%q): %v", piece, err)
		}
		origPieces := tok.ordinaryPieces(piece)
		var got []int
		for _, p := range origPieces {
			got, err = eng.appendByteLevelPiece(tok, got, p, nil)
			if err != nil {
				t.Fatalf("appendByteLevelPiece(%q): %v", p, err)
			}
		}
		if !reflect.DeepEqual(got, want) {
			t.Fatalf("piece %q: got %v, want %v", piece, got, want)
		}
	}

	directCases := []string{
		"",
		"x",
		"Hello",
		strings.Repeat("a", 32),
		strings.Repeat("a", 33),
		strings.Repeat("a", 65),
		"\xff\xfe\x00",
	}
	for _, piece := range directCases {
		encoded := byteLevelEncode(piece)
		syms, err := tok.bpe(encoded)
		if err != nil {
			t.Fatalf("bpe(%q): %v", piece, err)
		}
		var want []int
		for _, s := range syms {
			want = append(want, tok.tokenToID[s])
		}
		got1, err := eng.appendByteLevelPiece(tok, nil, piece, nil)
		if err != nil {
			t.Fatalf("first appendByteLevelPiece(%q): %v", piece, err)
		}
		got2, err := eng.appendByteLevelPiece(tok, nil, piece, nil)
		if err != nil {
			t.Fatalf("second appendByteLevelPiece(%q): %v", piece, err)
		}
		if !reflect.DeepEqual(got1, want) || !reflect.DeepEqual(got2, want) {
			t.Fatalf("direct %q: got1=%v got2=%v want=%v", piece, got1, got2, want)
		}
	}
}

func TestBPEEngineIgnoreMerges(t *testing.T) {
	extra := map[string]int{
		"ab":  256,
		"abc": 257,
	}
	tok := buildFullByteLevelTokenizer(t, extra, []string{"a b"}, true, nil)
	eng := compileBPEEngine(tok)

	for _, piece := range []string{"abc", "ab", "abcd", "a"} {
		want, err := tok.Encode(piece)
		if err != nil {
			t.Fatalf("Encode(%q): %v", piece, err)
		}
		got, err := eng.appendByteLevelPiece(tok, nil, piece, nil)
		if err != nil {
			t.Fatalf("appendByteLevelPiece(%q): %v", piece, err)
		}
		if !reflect.DeepEqual(got, want) {
			t.Fatalf("ignoreMerges %q: got %v, want %v", piece, got, want)
		}
	}

	addedCheck := func(id int) bool { return id == 257 }
	got, err := eng.appendByteLevelPiece(tok, nil, "abc", addedCheck)
	if err != nil {
		t.Fatalf("appendByteLevelPiece(abc, addedCheck): %v", err)
	}
	want := []int{256, tok.tokenToID["c"]}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("ignoreMerges added bypass: got %v, want %v", got, want)
	}
}

func TestBPEEngineIgnoreMergesParityAndZeroAlloc(t *testing.T) {
	longHit := strings.Repeat("x", 40)
	veryLongHit := strings.Repeat("y", 140)
	extra := map[string]int{
		"ab":                         256,
		"abc":                        257,
		byteLevelEncode(" hello"):    258,
		byteLevelEncode("caf\u00e9"): 259,
		byteLevelEncode(longHit):     260,
		byteLevelEncode(veryLongHit): 261,
		byteLevelEncode(" h"):        262,
	}
	merges := []string{
		"a b",
		string(byteLevelEncodeRune[' ']) + " h",
	}
	tok := buildFullByteLevelTokenizer(t, extra, merges, true, nil)
	eng := compileBPEEngine(tok)

	reference := func(piece string, addedCheck func(int) bool) ([]int, error) {
		if len(piece) == 0 {
			return nil, nil
		}
		if id, ok := tok.tokenToID[byteLevelEncode(piece)]; ok && (addedCheck == nil || !addedCheck(id)) {
			return []int{id}, nil
		}
		return eng.appendByteLevelPieceSlow(tok, nil, piece, addedCheck)
	}

	t.Run("whole-piece hit", func(t *testing.T) {
		for _, piece := range []string{"abc", " hello", longHit, veryLongHit, "a"} {
			want, err := reference(piece, nil)
			if err != nil {
				t.Fatalf("reference(%q): %v", piece, err)
			}
			got1, err := eng.appendByteLevelPiece(tok, nil, piece, nil)
			if err != nil {
				t.Fatalf("first appendByteLevelPiece(%q): %v", piece, err)
			}
			got2, err := eng.appendByteLevelPiece(tok, nil, piece, nil)
			if err != nil {
				t.Fatalf("second appendByteLevelPiece(%q): %v", piece, err)
			}
			if !reflect.DeepEqual(got1, want) || !reflect.DeepEqual(got2, want) {
				t.Fatalf("piece %q: got1=%v got2=%v want=%v", piece, got1, got2, want)
			}
		}
	})

	t.Run("fallback to BPE", func(t *testing.T) {
		for _, piece := range []string{"abcd", " hez", strings.Repeat("a", 35)} {
			want, err := eng.appendByteLevelPieceSlow(tok, nil, piece, nil)
			if err != nil {
				t.Fatalf("appendByteLevelPieceSlow(%q): %v", piece, err)
			}
			got1, err := eng.appendByteLevelPiece(tok, nil, piece, nil)
			if err != nil {
				t.Fatalf("first appendByteLevelPiece(%q): %v", piece, err)
			}
			got2, err := eng.appendByteLevelPiece(tok, nil, piece, nil)
			if err != nil {
				t.Fatalf("second appendByteLevelPiece(%q): %v", piece, err)
			}
			if !reflect.DeepEqual(got1, want) || !reflect.DeepEqual(got2, want) {
				t.Fatalf("piece %q: got1=%v got2=%v want=%v", piece, got1, got2, want)
			}
		}
	})

	t.Run("mixed ASCII and Unicode", func(t *testing.T) {
		for _, piece := range []string{"caf\u00e9", "caf\u00e9!", " \u4e2d\u6587\U0001f600"} {
			want, err := reference(piece, nil)
			if err != nil {
				t.Fatalf("reference(%q): %v", piece, err)
			}
			got1, err := eng.appendByteLevelPiece(tok, nil, piece, nil)
			if err != nil {
				t.Fatalf("first appendByteLevelPiece(%q): %v", piece, err)
			}
			got2, err := eng.appendByteLevelPiece(tok, nil, piece, nil)
			if err != nil {
				t.Fatalf("second appendByteLevelPiece(%q): %v", piece, err)
			}
			if !reflect.DeepEqual(got1, want) || !reflect.DeepEqual(got2, want) {
				t.Fatalf("piece %q: got1=%v got2=%v want=%v", piece, got1, got2, want)
			}
		}
	})

	t.Run("addedCheck rejection", func(t *testing.T) {
		rejected := func(id int) bool {
			return id == 257 || id == 259 || id == 260
		}
		for _, piece := range []string{"abc", "caf\u00e9", longHit} {
			want, err := eng.appendByteLevelPieceSlow(tok, nil, piece, rejected)
			if err != nil {
				t.Fatalf("appendByteLevelPieceSlow(%q): %v", piece, err)
			}
			got, err := eng.appendByteLevelPiece(tok, nil, piece, rejected)
			if err != nil {
				t.Fatalf("appendByteLevelPiece(%q): %v", piece, err)
			}
			if !reflect.DeepEqual(got, want) {
				t.Fatalf("piece %q: got=%v want=%v", piece, got, want)
			}
		}
	})

	t.Run("zero-alloc repeated pieces", func(t *testing.T) {
		buf := make([]int, 0, 16)
		for _, piece := range []string{"abc", " hello", "caf\u00e9", "abcd"} {
			var err error
			buf, err = eng.appendByteLevelPiece(tok, buf[:0], piece, nil)
			if err != nil {
				t.Fatalf("warmup %q: %v", piece, err)
			}
			allocs := testing.AllocsPerRun(64, func() {
				var runErr error
				buf, runErr = eng.appendByteLevelPiece(tok, buf[:0], piece, nil)
				if runErr != nil || len(buf) == 0 {
					t.Fatalf("cached %q: %v %v", piece, buf, runErr)
				}
			})
			if allocs != 0 {
				t.Fatalf("repeated piece %q allocs = %v, want 0", piece, allocs)
			}
		}

		noReject := func(int) bool { return false }
		for _, piece := range []string{"abc", " hello", "caf\u00e9", longHit} {
			allocs := testing.AllocsPerRun(64, func() {
				var runErr error
				buf, runErr = eng.appendByteLevelPiece(tok, buf[:0], piece, noReject)
				if runErr != nil || len(buf) != 1 {
					t.Fatalf("uncached hit %q: %v %v", piece, buf, runErr)
				}
			})
			if allocs != 0 {
				t.Fatalf("uncached ignoreMerges hit %q allocs = %v, want 0", piece, allocs)
			}
		}
	})
}

func TestBPEEngineAddedTokenGuard(t *testing.T) {
	extra := map[string]int{
		"<|":    256,
		"<|x":   257,
		"<|x|":  258,
		"<|x|>": 259,
		"aa":    260,
		"aaaa":  261,
	}
	merges := []string{
		"< |",
		"<| x",
		"<|x |",
		"<|x| >",
		"a a",
		"aa aa",
	}
	added := map[int]string{259: "<|x|>"}
	tok := buildFullByteLevelTokenizer(t, extra, merges, false, added)
	eng := compileBPEEngine(tok)

	addedCheck := func(id int) bool { return id == 259 }

	for _, piece := range []string{"<|x|>", strings.Repeat("a", 34) + "<|x|>"} {
		want, err := tok.appendOrdinary(nil, piece, addedCheck)
		if err != nil {
			t.Fatalf("appendOrdinary(%q): %v", piece, err)
		}
		var got []int
		for _, p := range tok.ordinaryPieces(piece) {
			got, err = eng.appendByteLevelPiece(tok, got, p, addedCheck)
			if err != nil {
				t.Fatalf("appendByteLevelPiece(%q): %v", p, err)
			}
		}
		if !reflect.DeepEqual(got, want) {
			t.Fatalf("added guard %q: got %v, want %v", piece, got, want)
		}
		for _, id := range got {
			if id == 259 {
				t.Fatalf("added token id 259 leaked for %q", piece)
			}
		}
	}

	singleAddedID := tok.tokenToID["z"]
	_, err := eng.appendByteLevelPiece(tok, nil, "z", func(id int) bool { return id == singleAddedID })
	if !errors.Is(err, ErrOrdinaryAddedToken) {
		t.Fatalf("single added byte err = %v, want %v", err, ErrOrdinaryAddedToken)
	}
}

func TestBPEEngineMissingVocabAndSyntheticMerge(t *testing.T) {
	tok, err := ParseJSON([]byte(`{
	  "model": {
	    "type": "BPE",
	    "vocab": {"a": 0, "b": 1, "ab": 2},
	    "merges": ["a b"]
	  },
	  "decoder": {"type": "ByteLevel"}
	}`))
	if err != nil {
		t.Fatalf("ParseJSON: %v", err)
	}
	eng := compileBPEEngine(tok)

	got, err := eng.appendByteLevelPiece(tok, nil, "ab", nil)
	if err != nil || !reflect.DeepEqual(got, []int{2}) {
		t.Fatalf("appendByteLevelPiece(ab) = %v, %v; want [2]", got, err)
	}
	_, err = eng.appendByteLevelPiece(tok, nil, "z", nil)
	if err == nil || !strings.Contains(err.Error(), "not in vocab") {
		t.Fatalf("missing vocab err = %v, want not in vocab", err)
	}
}

func TestBPEEngineZeroAllocWarmCacheAndConcurrent(t *testing.T) {
	extra := map[string]int{
		"He":    256,
		"Hel":   257,
		"Hell":  258,
		"Hello": 259,
	}
	tok := buildFullByteLevelTokenizer(t, extra, []string{"H e", "He l", "Hel l", "Hell o"}, false, nil)
	eng := compileBPEEngine(tok)

	buf := make([]int, 0, 16)
	var err error
	buf, err = eng.appendByteLevelPiece(tok, buf[:0], "Hello", nil)
	if err != nil || !reflect.DeepEqual(buf, []int{259}) {
		t.Fatalf("warmup = %v, %v; want [259]", buf, err)
	}
	allocs := testing.AllocsPerRun(64, func() {
		var runErr error
		buf, runErr = eng.appendByteLevelPiece(tok, buf[:0], "Hello", nil)
		if runErr != nil || len(buf) != 1 || buf[0] != 259 {
			t.Fatalf("cached = %v, %v", buf, runErr)
		}
	})
	if allocs != 0 {
		t.Fatalf("warm cached appendByteLevelPiece allocs = %v, want 0", allocs)
	}

	var wg sync.WaitGroup
	inputs := []string{"Hello", "H", "world", strings.Repeat("Hello", 10), "\xff\xfe"}
	for g := 0; g < 8; g++ {
		wg.Add(1)
		go func(id int) {
			defer wg.Done()
			local := make([]int, 0, 64)
			for i := 0; i < 100; i++ {
				in := inputs[(id+i)%len(inputs)]
				out, err := eng.appendByteLevelPiece(tok, local[:0], in, nil)
				if err != nil {
					t.Errorf("concurrent appendByteLevelPiece(%q): %v", in, err)
					return
				}
				local = out
				syms, err := eng.bpeSymbols(tok, byteLevelEncode(in))
				if err != nil || len(syms) == 0 {
					t.Errorf("concurrent bpeSymbols(%q): %v %v", in, syms, err)
					return
				}
			}
		}(g)
	}
	wg.Wait()
}
