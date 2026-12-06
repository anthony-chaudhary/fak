package tokenizer

import (
	"fmt"
	"reflect"
	"strings"
	"sync"
	"testing"
)

func buildPathologicalBacktrackTokenizer(tb testing.TB) *Tokenizer {
	tb.Helper()
	extra := map[string]int{}
	merges := make([]string, 0, 128)
	nextID := 256
	seen := map[string]bool{}
	add := func(l, r string) {
		key := l + " " + r
		if seen[key] {
			return
		}
		seen[key] = true
		merges = append(merges, key)
		m := l + r
		if _, ok := extra[m]; !ok {
			extra[m] = nextID
			nextID++
		}
	}

	unit := "a"
	for i := 0; i < 8; i++ {
		add(unit, unit)
		unit += unit
	}

	add("b", "c")
	add("c", "d")
	add("d", "e")
	add("e", "f")
	add("x", "y")
	add("y", "z")
	add("a", "b")
	add("ab", "c")
	add("bc", "d")
	add("ab", "bc")
	add("cd", "ef")
	add("ab", "cd")
	add("xy", "z")
	add("x", "yz")
	add("a", "x")
	add("ax", "y")
	add("axy", "z")

	vocab := make(map[string]int, 256+len(extra))
	maxID := 255
	for b := 0; b < 256; b++ {
		vocab[string(byteLevelEncodeRune[byte(b)])] = b
	}
	for tok, id := range extra {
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
		mr[tokenPair{left: parts[0], right: parts[1]}] = i
	}
	return &Tokenizer{
		idToToken: idToToken,
		tokenToID: vocab,
		mergeRank: mr,
		split:     preTokenizeByteLevel,
	}
}

func appendPieceViaFallback(t *Tokenizer, piece string, addedCheck func(int) bool) ([]int, error) {
	eng := compileBPEEngine(t)
	eng.backtrack = nil
	return eng.appendByteLevelPiece(t, nil, piece, addedCheck)
}

func TestBPEBacktrackActiveOnStandardFamilies(t *testing.T) {
	cases := []struct {
		name string
		tok  *Tokenizer
	}{
		{"qwen", bigOBenchBuildQwenTokenizer(t, 32)},
		{"deepseek3", bigOBenchBuildGGMLTokenizer(t, "deepseek-v3")},
		{"llama3", bigOBenchBuildGGMLTokenizer(t, "llama-bpe")},
		{"o200k", bigOBenchBuildGGMLTokenizer(t, "o200k")},
		{"pathological", buildPathologicalBacktrackTokenizer(t)},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			eng := tc.tok.getBPEEngine()
			if eng.backtrack == nil {
				t.Fatalf("%s: expected backtrack encoder to be active", tc.name)
			}
		})
	}
}

func TestBPEBacktrackFallbackGates(t *testing.T) {
	t.Run("ignore_merges", func(t *testing.T) {
		tok := buildFullByteLevelTokenizer(t, map[string]int{"ab": 256}, []string{"a b"}, true, nil)
		eng := compileBPEEngine(tok)
		if eng.backtrack != nil {
			t.Fatal("expected backtrack nil when ignoreMerges=true")
		}
		got, err := eng.appendByteLevelPiece(tok, nil, "ab", nil)
		if err != nil || !reflect.DeepEqual(got, []int{256}) {
			t.Fatalf("fallback ignoreMerges = %v, %v", got, err)
		}
	})

	t.Run("metaspace", func(t *testing.T) {
		tok, err := FromGGML([]string{"a", "b", "▁", "▁b", "<0x0A>"}, []string{"▁ b"}, nil, "gemma4")
		if err != nil {
			t.Fatalf("FromGGML: %v", err)
		}
		eng := compileBPEEngine(tok)
		if eng.backtrack != nil {
			t.Fatal("expected backtrack nil for metaspace tokenizer")
		}
	})

	t.Run("incomplete_byte_vocab", func(t *testing.T) {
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
		if eng.backtrack != nil {
			t.Fatal("expected backtrack nil for incomplete byte vocab")
		}
		got, err := eng.appendByteLevelPiece(tok, nil, "ab", nil)
		if err != nil || !reflect.DeepEqual(got, []int{2}) {
			t.Fatalf("fallback incomplete vocab = %v, %v", got, err)
		}
	})

	t.Run("out_of_order_merge_rank", func(t *testing.T) {
		tok := buildFullByteLevelTokenizer(t, map[string]int{"ab": 256, "abc": 257}, []string{"ab c", "a b"}, false, nil)
		eng := compileBPEEngine(tok)
		if eng.backtrack != nil {
			t.Fatal("expected backtrack nil for out-of-order merge rank")
		}
		got, err := eng.appendByteLevelPiece(tok, nil, "abc", nil)
		want, werr := appendPieceViaFallback(tok, "abc", nil)
		if err != nil || werr != nil || !reflect.DeepEqual(got, want) {
			t.Fatalf("out-of-order got=%v (%v), want=%v (%v)", got, err, want, werr)
		}
	})

	t.Run("synthetic_merge_target", func(t *testing.T) {
		tok := buildFullByteLevelTokenizer(t, map[string]int{"abc": 256}, []string{"a b", "ab c"}, false, nil)
		eng := compileBPEEngine(tok)
		if eng.backtrack != nil {
			t.Fatal("expected backtrack nil when reachable merge target is not in vocab")
		}
	})
}

func TestBPEBacktrackParityAcrossFamilies(t *testing.T) {
	families := []struct {
		name  string
		tok   *Tokenizer
		input string
	}{
		{"qwen_prose", bigOBenchBuildQwenTokenizer(t, 64), bigOBenchGoProseText(16384)},
		{"qwen_unicode", bigOBenchBuildQwenTokenizer(t, 64), bigOBenchMixedUnicodeText(8192)},
		{"deepseek3", bigOBenchBuildGGMLTokenizer(t, "deepseek-v3"), bigOBenchMixedUnicodeText(16384)},
		{"llama3", bigOBenchBuildGGMLTokenizer(t, "llama-bpe"), bigOBenchMixedUnicodeText(16384)},
		{"o200k", bigOBenchBuildGGMLTokenizer(t, "o200k"), bigOBenchMixedUnicodeText(16384)},
	}

	for _, tc := range families {
		t.Run(tc.name, func(t *testing.T) {
			btEng := compileBPEEngine(tc.tok)
			if btEng.backtrack == nil {
				t.Fatalf("%s: backtrack not active", tc.name)
			}
			fbEng := compileBPEEngine(tc.tok)
			fbEng.backtrack = nil

			var gotIDs, wantIDs []int
			err := tc.tok.forEachOrdinaryPiece(tc.input, func(piece string) error {
				var err error
				gotIDs, err = btEng.appendByteLevelPiece(tc.tok, gotIDs, piece, nil)
				if err != nil {
					return err
				}
				wantIDs, err = fbEng.appendByteLevelPiece(tc.tok, wantIDs, piece, nil)
				return err
			})
			if err != nil {
				t.Fatalf("%s: %v", tc.name, err)
			}
			if !reflect.DeepEqual(gotIDs, wantIDs) {
				t.Fatalf("%s: mismatch len(got)=%d len(want)=%d", tc.name, len(gotIDs), len(wantIDs))
			}
		})
	}
}

func TestBPEBacktrackAdversarialLongPieces(t *testing.T) {
	tok := buildPathologicalBacktrackTokenizer(t)
	btEng := compileBPEEngine(tok)
	if btEng.backtrack == nil {
		t.Fatal("expected backtrack active on pathological tokenizer")
	}
	fbEng := compileBPEEngine(tok)
	fbEng.backtrack = nil

	var allBytes [256]byte
	for i := range allBytes {
		allBytes[i] = byte(i)
	}

	pieces := []struct {
		name  string
		piece string
	}{
		{"a_1", "a"},
		{"a_3", "aaa"},
		{"a_31", strings.Repeat("a", 31)},
		{"a_32", strings.Repeat("a", 32)},
		{"a_33", strings.Repeat("a", 33)},
		{"a_63", strings.Repeat("a", 63)},
		{"a_64", strings.Repeat("a", 64)},
		{"a_65", strings.Repeat("a", 65)},
		{"a_1023", strings.Repeat("a", 1023)},
		{"a_1024", strings.Repeat("a", 1024)},
		{"a_1025", strings.Repeat("a", 1025)},
		{"a_4096", strings.Repeat("a", 4096)},
		{"a_16384", strings.Repeat("a", 16384)},
		{"a_65536", strings.Repeat("a", 65536)},
		{"trap_abc_short", "abc"},
		{"trap_abcd_short", "abcd"},
		{"trap_abcdef", "abcdef"},
		{"trap_axyz", "axyz"},
		{"trap_repeat_1kb", strings.Repeat("abcdeaxyzabcdaaa", 64)},
		{"trap_repeat_16kb", strings.Repeat("abcdeaxyzabcdaaa", 1024)},
		{"trap_chain_32kb", strings.Repeat("abbcdeffxyzaxyaaaa", 1820)},
		{"all_bytes_4x", strings.Repeat(string(allBytes[:]), 4)},
	}

	for _, tc := range pieces {
		t.Run(tc.name, func(t *testing.T) {
			got, err := btEng.appendByteLevelPiece(tok, nil, tc.piece, nil)
			if err != nil {
				t.Fatalf("backtrack(%s): %v", tc.name, err)
			}
			want, err := fbEng.appendByteLevelPiece(tok, nil, tc.piece, nil)
			if err != nil {
				t.Fatalf("fallback(%s): %v", tc.name, err)
			}
			if !reflect.DeepEqual(got, want) {
				t.Fatalf("%s: len(got)=%d len(want)=%d", tc.name, len(got), len(want))
			}
		})
	}
}

func TestBPEBacktrackAddedCheckAndConcurrent(t *testing.T) {
	tok := buildPathologicalBacktrackTokenizer(t)
	btEng := compileBPEEngine(tok)
	fbEng := compileBPEEngine(tok)
	fbEng.backtrack = nil

	addedCheck := func(id int) bool {
		return id == 256 || id == 260
	}

	inputs := []string{
		"aaaa",
		strings.Repeat("a", 40),
		strings.Repeat("abcdeaxyz", 20),
	}
	for _, piece := range inputs {
		got, err := btEng.appendByteLevelPiece(tok, nil, piece, addedCheck)
		if err != nil {
			t.Fatalf("backtrack addedCheck(%q): %v", piece, err)
		}
		want, err := fbEng.appendByteLevelPiece(tok, nil, piece, addedCheck)
		if err != nil {
			t.Fatalf("fallback addedCheck(%q): %v", piece, err)
		}
		if !reflect.DeepEqual(got, want) {
			t.Fatalf("addedCheck(%q): got %v, want %v", piece, got, want)
		}
	}

	var wg sync.WaitGroup
	for g := 0; g < 8; g++ {
		wg.Add(1)
		go func(id int) {
			defer wg.Done()
			buf := make([]int, 0, 256)
			for i := 0; i < 64; i++ {
				p := inputs[(id+i)%len(inputs)]
				out, err := btEng.appendByteLevelPiece(tok, buf[:0], p, nil)
				if err != nil || len(out) == 0 {
					t.Errorf("concurrent backtrack: err=%v len=%d", err, len(out))
					return
				}
				buf = out
			}
		}(g)
	}
	wg.Wait()
}

func BenchmarkBigOBPEBacktrackLongPiece(b *testing.B) {
	tok := buildPathologicalBacktrackTokenizer(b)
	btEng := compileBPEEngine(tok)
	if btEng.backtrack == nil {
		b.Fatal("expected backtrack active")
	}
	fbEng := compileBPEEngine(tok)
	fbEng.backtrack = nil

	for _, size := range []int{1024, 4096, 16384, 65536} {
		piece := strings.Repeat("abcdeaxyzabcdaaa", size/16)
		want, err := fbEng.appendByteLevelPiece(tok, nil, piece, nil)
		if err != nil {
			b.Fatalf("warmup fallback: %v", err)
		}
		got, err := btEng.appendByteLevelPiece(tok, nil, piece, nil)
		if err != nil || !reflect.DeepEqual(got, want) {
			b.Fatalf("warmup parity mismatch at %d bytes", size)
		}

		b.Run(fmt.Sprintf("backtrack/%dB", size), func(b *testing.B) {
			b.SetBytes(int64(len(piece)))
			buf := make([]int, 0, len(got))
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				var runErr error
				buf, runErr = btEng.appendByteLevelPiece(tok, buf[:0], piece, nil)
				if runErr != nil || len(buf) != len(got) {
					b.Fatal(runErr)
				}
			}
		})

		b.Run(fmt.Sprintf("heap_fallback/%dB", size), func(b *testing.B) {
			b.SetBytes(int64(len(piece)))
			buf := make([]int, 0, len(want))
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				var runErr error
				buf, runErr = fbEng.appendByteLevelPiece(tok, buf[:0], piece, nil)
				if runErr != nil || len(buf) != len(want) {
					b.Fatal(runErr)
				}
			}
		})
	}
}
