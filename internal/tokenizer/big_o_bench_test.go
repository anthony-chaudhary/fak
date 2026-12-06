package tokenizer

import (
	"encoding/json"
	"fmt"
	"strings"
	"testing"
)

type bigOBenchJSONDoc struct {
	Model        bigOBenchJSONModel   `json:"model"`
	Decoder      bigOBenchJSONDecoder `json:"decoder"`
	PreTokenizer bigOBenchJSONPreTok  `json:"pre_tokenizer"`
	AddedTokens  []addedTokenJSON     `json:"added_tokens"`
}

type bigOBenchJSONModel struct {
	Type   string         `json:"type"`
	Vocab  map[string]int `json:"vocab"`
	Merges []string       `json:"merges"`
}

type bigOBenchJSONDecoder struct {
	Type string `json:"type"`
}

type bigOBenchJSONPreTok struct {
	Type    string        `json:"type"`
	Pattern preTokPattern `json:"pattern"`
}

func bigOBenchBaseVocabAndMerges() ([]string, map[string]int, []string) {
	tokens := make([]string, 0, 1024)
	vocab := make(map[string]int, 1024)
	addTok := func(s string) int {
		if id, ok := vocab[s]; ok {
			return id
		}
		id := len(tokens)
		tokens = append(tokens, s)
		vocab[s] = id
		return id
	}
	for b := 0; b < 256; b++ {
		addTok(string(byteLevelEncodeRune[byte(b)]))
	}

	words := []string{
		" the", " and", " for", " that", " with", " from", " this", " have",
		" func", " return", " error", " string", " package", " import", " struct",
		" interface", " range", " const", " type", " make", " append", " bytes",
		" slice", " token", " tokenizer", " encode", " decode", " merge", " prefix",
		" suffix", " buffer", " memory", " alloc", " benchmark", " latency",
		" throughput", " cache", " index", " lookup", " table", " array", " vector",
		" matrix", " kernel", " worker", " queue", " channel", " context", " cancel",
		" timeout", " result", " value", " count", " total", " length", " capacity",
		" offset", " limit", " start", " finish", " check", " verify", " parse",
		" format", " write", " reader", " stream", " block", " chunk", " batch",
		" input", " output", " state", " graph", " model", " layer", " weight",
		" score", " rank", " pair", " left", " right", " next", " prev", " node",
		" tree", " trie", " hash", " match", " split", " scan", " fast", " linear",
		"the", "and", "ing", "tion", "ment", "ness", "able", "ible", "er", "ed",
		"es", "en", "in", "on", "at", "to", "of", "is", "it", "be", "as", "or",
		"func", "return", "error", "string", "int", "byte", "bool", "nil", "true",
		"false", "if", "else", "for", "switch", "case", "default", "break", "continue",
		"defer", "select", "struct", "interface", "map", "chan", "var", "const", "type",
		"    ", "  ", "\n\t", "\n    ", " := ", " == ", " != ", " <= ", " >= ",
		"()", "{}", "[]", "[]byte", "[]int", "[]string", "err != nil",
	}

	merges := make([]string, 0, 512)
	seenMerge := make(map[string]bool, 512)
	addMerge := func(l, r string) {
		if l == "" || r == "" {
			return
		}
		if _, ok := vocab[l]; !ok {
			return
		}
		if _, ok := vocab[r]; !ok {
			return
		}
		key := l + " " + r
		if seenMerge[key] {
			return
		}
		seenMerge[key] = true
		merges = append(merges, key)
		addTok(l + r)
	}

	for _, w := range words {
		enc := byteLevelEncode(w)
		rs := []rune(enc)
		if len(rs) < 2 {
			continue
		}
		cur := string(rs[0])
		for i := 1; i < len(rs); i++ {
			nxt := string(rs[i])
			addMerge(cur, nxt)
			cur += nxt
		}
	}

	return tokens, vocab, merges
}

func bigOBenchBuildQwenTokenizer(tb testing.TB, numAdded int) *Tokenizer {
	tb.Helper()
	tokens, vocab, merges := bigOBenchBaseVocabAndMerges()
	added := make([]addedTokenJSON, 0, numAdded)
	nextID := len(tokens)
	for i := 0; i < numAdded; i++ {
		added = append(added, addedTokenJSON{
			ID:      nextID + i,
			Content: fmt.Sprintf("<|tok_%04d|>", i),
			Special: true,
		})
	}
	doc := bigOBenchJSONDoc{
		Model: bigOBenchJSONModel{
			Type:   "BPE",
			Vocab:  vocab,
			Merges: merges,
		},
		Decoder: bigOBenchJSONDecoder{Type: "ByteLevel"},
		PreTokenizer: bigOBenchJSONPreTok{
			Type: "Split",
			Pattern: preTokPattern{
				Regex: `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`,
			},
		},
		AddedTokens: added,
	}
	raw, err := json.Marshal(doc)
	if err != nil {
		tb.Fatalf("marshal tokenizer: %v", err)
	}
	tok, err := ParseJSON(raw)
	if err != nil {
		tb.Fatalf("ParseJSON: %v", err)
	}
	return tok
}

func bigOBenchBuildGGMLTokenizer(tb testing.TB, pre string) *Tokenizer {
	tb.Helper()
	tokens, _, merges := bigOBenchBaseVocabAndMerges()
	tok, err := FromGGML(tokens, merges, nil, pre)
	if err != nil {
		tb.Fatalf("FromGGML(%q): %v", pre, err)
	}
	return tok
}

func bigOBenchBuildSPMTokenizer(tb testing.TB) *Tokenizer {
	tb.Helper()
	tokens := make([]string, 0, 1024)
	scores := make([]float32, 0, 1024)
	types := make([]int32, 0, 1024)
	seen := make(map[string]bool, 1024)

	add := func(piece string, score float32, typ int32) {
		if seen[piece] {
			return
		}
		seen[piece] = true
		tokens = append(tokens, piece)
		scores = append(scores, score)
		types = append(types, typ)
	}

	add("<unk>", 0, spmUnknown)
	add("<s>", 0, spmControl)
	add("</s>", 0, spmControl)
	for b := 0; b < 256; b++ {
		add(fmt.Sprintf("<0x%02X>", b), 0, spmByte)
	}
	for i := 0; i < 16; i++ {
		add(fmt.Sprintf("<|spm_ctrl_%02d|>", i), 0, spmUserDefined)
	}

	add("▁", -100, spmNormal)
	for c := 33; c <= 126; c++ {
		add(string(rune(c)), -100, spmNormal)
	}
	add("\n", -100, spmNormal)
	add("\t", -100, spmNormal)

	words := []string{
		"▁the", "▁and", "▁for", "▁that", "▁with", "▁from", "▁this", "▁have",
		"▁func", "▁return", "▁error", "▁string", "▁package", "▁import", "▁struct",
		"▁interface", "▁range", "▁const", "▁type", "▁make", "▁append", "▁bytes",
		"▁slice", "▁token", "▁tokenizer", "▁encode", "▁decode", "▁merge", "▁prefix",
		"▁suffix", "▁buffer", "▁memory", "▁alloc", "▁benchmark", "▁latency",
		"▁throughput", "▁cache", "▁index", "▁lookup", "▁table", "▁array", "▁vector",
		"▁matrix", "▁kernel", "▁worker", "▁queue", "▁channel", "▁context", "▁cancel",
		"▁timeout", "▁result", "▁value", "▁count", "▁total", "▁length", "▁capacity",
		"▁offset", "▁limit", "▁start", "▁finish", "▁check", "▁verify", "▁parse",
		"▁format", "▁write", "▁reader", "▁stream", "▁block", "▁chunk", "▁batch",
		"▁input", "▁output", "▁state", "▁graph", "▁model", "▁layer", "▁weight",
		"▁score", "▁rank", "▁pair", "▁left", "▁right", "▁next", "▁prev", "▁node",
		"the", "and", "ing", "tion", "ment", "ness", "able", "ible", "er", "ed",
		"es", "en", "in", "on", "at", "to", "of", "is", "it", "be", "as", "or",
		"func", "return", "error", "string", "int", "byte", "bool", "nil", "true",
		"false", "if", "else", "for", "switch", "case", "default", "break", "continue",
	}

	score := float32(-1.0)
	for _, w := range words {
		rs := []rune(w)
		for l := 2; l <= len(rs); l++ {
			add(string(rs[:l]), score, spmNormal)
			score -= 0.1
		}
	}

	tok, err := FromGGMLSPM(tokens, scores, types, SPMOptions{
		BOS:            1,
		EOS:            2,
		AddBOS:         false,
		AddEOS:         false,
		AddSpacePrefix: true,
	})
	if err != nil {
		tb.Fatalf("FromGGMLSPM: %v", err)
	}
	return tok
}

func bigOBenchGoProseText(targetBytes int) string {
	const block = `package engine

import (
	"context"
	"errors"
	"fmt"
)

type BatchScheduler struct {
	capacity int
	pending  []string
	active   map[string]int
}

func (s *BatchScheduler) Dispatch(ctx context.Context, prompt string) (int, error) {
	if prompt == "" {
		return 0, errors.New("empty prompt for scheduler dispatch")
	}
	note := "The tokenizer splits identifiers, numbers 123456, contractions like don't and we're, and preserves indentation across multi-line Go source files and technical prose."
	total := len(prompt) + len(note) + s.capacity
	for i, item := range s.pending {
		if len(item) > 0 && i < 16 {
			total += len(item)
		}
	}
	return total, fmt.Errorf("dispatch budget %d exceeded for %s", total, prompt[:1])
}
`
	var b strings.Builder
	b.Grow(targetBytes + len(block))
	for b.Len() < targetBytes {
		b.WriteString(block)
	}
	return b.String()[:targetBytes]
}

func bigOBenchPeriodicSpecialText(targetBytes int, numAdded int, stride int) string {
	base := bigOBenchGoProseText(targetBytes)
	var b strings.Builder
	b.Grow(targetBytes + (targetBytes/stride+1)*16)
	idx := 0
	for off := 0; off < len(base); off += stride {
		end := off + stride
		if end > len(base) {
			end = len(base)
		}
		b.WriteString(base[off:end])
		if end < len(base) {
			fmt.Fprintf(&b, "<|tok_%04d|>", idx%numAdded)
			idx++
		}
	}
	return b.String()
}

func bigOBenchMixedUnicodeText(targetBytes int) string {
	const block = "Tokenizer throughput benchmark 2026-12-06: 1234567890, 98765.4321, don't stop! " +
		"Café résumé naïve über façade — ελληνικά, кириллица, العربية. " +
		"自然语言处理与高效分词器基准测试：在大规模上下文窗口中保持线性时间复杂度与低内存分配。" +
		"日本語のトークナイザー性能評価とハイブリッド圧縮キャッシュの検証 2048 4096 16384。\n" +
		"func encodeChunk(input string, limit int) ([]int, error) { return nil, nil }\n"
	var b strings.Builder
	b.Grow(targetBytes + len(block))
	for b.Len() < targetBytes {
		b.WriteString(block)
	}
	return b.String()
}

func BenchmarkBigOAddedTokens(b *testing.B) {
	cases := []struct {
		name     string
		numAdded int
		periodic bool
	}{
		{"a256_0match", 256, false},
		{"a256_periodic", 256, true},
		{"a1024_0match", 1024, false},
		{"a1024_periodic", 1024, true},
	}
	for _, tc := range cases {
		tok := bigOBenchBuildQwenTokenizer(b, tc.numAdded)
		var input string
		if tc.periodic {
			input = bigOBenchPeriodicSpecialText(65536, tc.numAdded, 512)
		} else {
			input = bigOBenchGoProseText(65536)
		}
		ids, err := tok.Encode(input)
		if err != nil || len(ids) == 0 {
			b.Fatalf("%s warmup Encode: ids=%d err=%v", tc.name, len(ids), err)
		}
		b.Run(tc.name, func(b *testing.B) {
			b.SetBytes(int64(len(input)))
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				got, err := tok.Encode(input)
				if err != nil || len(got) == 0 {
					b.Fatal(err)
				}
			}
		})
	}
}

func BenchmarkBigODecodeInterleaved(b *testing.B) {
	tok := bigOBenchBuildQwenTokenizer(b, 64)
	normalIDs := make([]int, 0, 128)
	specialIDs := make([]int, 0, len(tok.special))
	for id := 0; id < tok.Vocab(); id++ {
		if _, isSpec := tok.special[id]; isSpec {
			specialIDs = append(specialIDs, id)
			continue
		}
		if len(tok.idToToken[id]) >= 3 {
			normalIDs = append(normalIDs, id)
		}
	}
	if len(normalIDs) == 0 {
		b.Fatal("no multi-byte normal tokens found")
	}
	if len(specialIDs) == 0 {
		b.Fatal("no special tokens found")
	}

	for _, n := range []int{4096, 16384} {
		ids := make([]int, n)
		for i := 0; i < n; i++ {
			if i%32 == 0 {
				ids[i] = specialIDs[(i/32)%len(specialIDs)]
			} else {
				ids[i] = normalIDs[i%len(normalIDs)]
			}
		}
		sample, err := tok.Decode(ids)
		if err != nil || len(sample) == 0 {
			b.Fatalf("n=%d warmup Decode: len=%d err=%v", n, len(sample), err)
		}
		b.Run(fmt.Sprintf("n%d", n), func(b *testing.B) {
			b.SetBytes(int64(len(sample)))
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				out, err := tok.Decode(ids)
				if err != nil || len(out) == 0 {
					b.Fatal(err)
				}
			}
		})
	}
}

func BenchmarkBigOEncodeQwen(b *testing.B) {
	tok := bigOBenchBuildQwenTokenizer(b, 256)
	for _, size := range []struct {
		name  string
		bytes int
	}{
		{"16KB", 16384},
		{"64KB", 65536},
	} {
		input := bigOBenchGoProseText(size.bytes)
		ids, err := tok.Encode(input)
		if err != nil || len(ids) == 0 {
			b.Fatalf("%s warmup Encode: ids=%d err=%v", size.name, len(ids), err)
		}
		b.Run(size.name, func(b *testing.B) {
			b.SetBytes(int64(len(input)))
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				got, err := tok.Encode(input)
				if err != nil || len(got) == 0 {
					b.Fatal(err)
				}
			}
		})
	}
}

func BenchmarkBigOEncodeDeepSeek3(b *testing.B) {
	tok := bigOBenchBuildGGMLTokenizer(b, "deepseek-v3")
	input := bigOBenchMixedUnicodeText(16384)
	ids, err := tok.Encode(input)
	if err != nil || len(ids) == 0 {
		b.Fatalf("warmup Encode: ids=%d err=%v", len(ids), err)
	}
	b.SetBytes(int64(len(input)))
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		got, err := tok.Encode(input)
		if err != nil || len(got) == 0 {
			b.Fatal(err)
		}
	}
}

func BenchmarkBigOEncodeO200k(b *testing.B) {
	tok := bigOBenchBuildGGMLTokenizer(b, "inkling2")
	input := bigOBenchMixedUnicodeText(16384)
	ids, err := tok.Encode(input)
	if err != nil || len(ids) == 0 {
		b.Fatalf("warmup Encode: ids=%d err=%v", len(ids), err)
	}
	b.SetBytes(int64(len(input)))
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		got, err := tok.Encode(input)
		if err != nil || len(got) == 0 {
			b.Fatal(err)
		}
	}
}

func BenchmarkBigOSPMEncode(b *testing.B) {
	tok := bigOBenchBuildSPMTokenizer(b)
	for _, size := range []struct {
		name  string
		bytes int
	}{
		{"4KB", 4096},
		{"16KB", 16384},
	} {
		input := bigOBenchGoProseText(size.bytes)
		ids, err := tok.Encode(input)
		if err != nil || len(ids) == 0 {
			b.Fatalf("%s warmup Encode: ids=%d err=%v", size.name, len(ids), err)
		}
		b.Run(size.name, func(b *testing.B) {
			b.SetBytes(int64(len(input)))
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				got, err := tok.Encode(input)
				if err != nil || len(got) == 0 {
					b.Fatal(err)
				}
			}
		})
	}
}
