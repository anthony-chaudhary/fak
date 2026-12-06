package tokenizer

import (
	"container/heap"
	"errors"
	"fmt"
	"reflect"
	"strings"
	"testing"
)

func pretokTestCorpus() []string {
	return []string{
		"",
		"a",
		"hello world",
		"Hello, world! It's a test: don't, we're, I've, I'm, they'll, he'd.",
		"UPPER'S DON'T WE'RE I'VE I'M THEY'LL HE'D 'x '",
		"camelCase PascalCase ALLCAPS HTTPServer XMLParser getURLs",
		"snake_case (n) _case \tand --flag=value //comment\n",
		"0 12 123 1234 1234567890  42   9999",
		"   ",
		"   a",
		"a   ",
		"a   b",
		" \t\n\r\n  \r\n",
		"\r\n\r\n",
		"a\r\n\r\nb",
		"  !!//\r\n  ??/\n",
		"\u00A0\u3000a\u00A0\u3000",
		"\u00A0\u3000",
		"\x00\x01\x7fabc\x00",
		"e\u0301 A\u0301 A\u0301b \u0301 a\u0300\u0301 cafe\u0301's",
		"日本語テスト ひらがな カタカナ 漢字12345漢字",
		"CJKExtI: \U0002EBF0\U0002EE5D sym:\u2FFC\u2FFF\u31EF",
		"emoji 😀🎉👩‍💻🇺🇸👍🏽 test",
		"arabic-digits ٠١٢٣٤ roman ⅫⅣ",
		"\xff",
		"\xff\xfe",
		"a\xffb",
		" \xff",
		"\xc3",
		"hello\x80\x81world",
		"\xed\xa0\x80",
		"123\xff\xfe456",
		" \xff\xfe  abc\x80\n\xff",
		"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789",
		"        \t\t\t\t\r\n\r\n        abcdefghijklmno",
		"!!!!!!!!@@@@@@@@########$$$$$$$$%%%%%%%%^^^^^^^^",
		"HTTPServerXMLParserCamelCaseLongIdentifierName1234567890",
		"abcdefgh\xffijklmnop\xfeqrstuvwx",
		"        \xff        \xfe\n",
		"!!!!!!!!\xff@@@@@@@@\xfe########",
		" \t\n\r\n  a\t\nb\u00A0\u3000c",
		"  ⅫⅣ  ٠١٢  123",
	}
}

func collectPieces(fn func(string, func(string) error) error, s string) ([]string, error) {
	var out []string
	err := fn(s, func(p string) error {
		out = append(out, p)
		return nil
	})
	return out, err
}

func TestPreTokStreamParity(t *testing.T) {
	cases := []struct {
		name   string
		slice  func(string) []string
		stream func(string, func(string) error) error
	}{
		{name: "qwen", slice: preTokenizeQwen, stream: forEachPieceQwen},
		{name: "glm4", slice: preTokenizeGLM4, stream: forEachPieceGLM4},
		{name: "o200k", slice: preTokenizeO200k, stream: forEachPieceO200k},
		{name: "deepseek3", slice: preTokenizeDeepSeek3, stream: forEachPieceDeepSeek3},
		{name: "bytelevel", slice: preTokenizeByteLevel, stream: forEachPieceByteLevel},
		{name: "hfbytelevel", slice: preTokenizeHFByteLevel, stream: forEachPieceHFByteLevel},
	}
	corpus := pretokTestCorpus()
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			for idx, input := range corpus {
				want := tc.slice(input)
				got, err := collectPieces(tc.stream, input)
				if err != nil {
					t.Fatalf("case %d (%q): unexpected err: %v", idx, input, err)
				}
				if len(want) == 0 && len(got) == 0 {
					continue
				}
				if !reflect.DeepEqual(got, want) {
					t.Fatalf("case %d (%q):\n got: %q\nwant: %q", idx, input, got, want)
				}
			}

			sentinel := errors.New("stop")
			sample := "hello world 12345 日本語 !!!"
			calls := 0
			err := tc.stream(sample, func(string) error {
				calls++
				if calls == 2 {
					return sentinel
				}
				return nil
			})
			if !errors.Is(err, sentinel) {
				t.Fatalf("early stop err = %v, want %v", err, sentinel)
			}
			if calls != 2 {
				t.Fatalf("early stop calls = %d, want 2", calls)
			}
		})
	}
}

func TestPreTokStreamOrdinaryPiecesParity(t *testing.T) {
	customCalls := 0
	customSplit := func(s string) []string {
		customCalls++
		return strings.Fields(s)
	}
	toks := []struct {
		name string
		tok  *Tokenizer
	}{
		{name: "metaspace", tok: &Tokenizer{metaspace: true}},
		{name: "prefix-whole", tok: &Tokenizer{hfByteLevel: hfByteLevelWhole, prefixSpace: true}},
		{name: "prefix-hfregex", tok: &Tokenizer{hfByteLevel: hfByteLevelRegex, prefixSpace: true}},
		{name: "hfregex", tok: &Tokenizer{hfByteLevel: hfByteLevelRegex}},
		{name: "nil-split", tok: &Tokenizer{}},
		{name: "bytelevel", tok: &Tokenizer{preTokKind: preTokByteLevel, split: preTokenizeByteLevel}},
		{name: "qwen", tok: &Tokenizer{preTokKind: preTokQwen, split: preTokenizeQwen}},
		{name: "glm4", tok: &Tokenizer{preTokKind: preTokGLM4, split: preTokenizeGLM4}},
		{name: "deepseek3", tok: &Tokenizer{preTokKind: preTokDeepSeek3, split: preTokenizeDeepSeek3}},
		{name: "o200k", tok: &Tokenizer{preTokKind: preTokO200k, split: preTokenizeO200k}},
		{name: "custom-split", tok: &Tokenizer{split: customSplit, customSplit: true}},
	}
	inputs := []string{"", "hello world 1234", " leading space", "日本語\U0002EBF0 cafe\u0301's"}
	for _, tc := range toks {
		t.Run(tc.name, func(t *testing.T) {
			for _, in := range inputs {
				want := tc.tok.ordinaryPieces(in)
				var got []string
				err := tc.tok.forEachOrdinaryPiece(in, func(p string) error {
					got = append(got, p)
					return nil
				})
				if err != nil {
					t.Fatalf("in=%q: unexpected err: %v", in, err)
				}
				if len(want) == 0 && len(got) == 0 {
					continue
				}
				if !reflect.DeepEqual(got, want) {
					t.Fatalf("in=%q:\n got: %q\nwant: %q", in, got, want)
				}
			}
		})
	}
	if customCalls == 0 {
		t.Fatalf("custom split wrapper was not called")
	}
}

func TestPreTokStreamZeroAllocs(t *testing.T) {
	sample := "Hello, world! Don't stop HTTPServer 123456   日本語\U0002EBF0 cafe\u0301 😀\r\n"
	noop := func(string) error { return nil }
	fns := []struct {
		name string
		fn   func(string, func(string) error) error
	}{
		{name: "qwen", fn: forEachPieceQwen},
		{name: "glm4", fn: forEachPieceGLM4},
		{name: "o200k", fn: forEachPieceO200k},
		{name: "deepseek3", fn: forEachPieceDeepSeek3},
		{name: "bytelevel", fn: forEachPieceByteLevel},
		{name: "hfbytelevel", fn: forEachPieceHFByteLevel},
	}
	for _, tc := range fns {
		t.Run(tc.name, func(t *testing.T) {
			allocs := testing.AllocsPerRun(100, func() {
				if err := tc.fn(sample, noop); err != nil {
					t.Fatal(err)
				}
			})
			if allocs != 0 {
				t.Fatalf("allocs = %v, want 0", allocs)
			}
		})
	}

	toks := []struct {
		name string
		tok  *Tokenizer
	}{
		{name: "ordinary-qwen", tok: &Tokenizer{preTokKind: preTokQwen, split: preTokenizeQwen}},
		{name: "ordinary-o200k", tok: &Tokenizer{preTokKind: preTokO200k, split: preTokenizeO200k}},
		{name: "ordinary-deepseek3", tok: &Tokenizer{preTokKind: preTokDeepSeek3, split: preTokenizeDeepSeek3}},
		{name: "ordinary-bytelevel", tok: &Tokenizer{preTokKind: preTokByteLevel, split: preTokenizeByteLevel}},
		{name: "ordinary-hfbytelevel", tok: &Tokenizer{hfByteLevel: hfByteLevelRegex}},
	}
	for _, tc := range toks {
		t.Run(tc.name, func(t *testing.T) {
			allocs := testing.AllocsPerRun(100, func() {
				if err := tc.tok.forEachOrdinaryPiece(sample, noop); err != nil {
					t.Fatal(err)
				}
			})
			if allocs != 0 {
				t.Fatalf("allocs = %v, want 0", allocs)
			}
		})
	}
}

func buildTestSPMTokenizer(t *testing.T) *Tokenizer {
	t.Helper()
	var tokens []string
	var scores []float32
	var types []int32
	add := func(tok string, score float32, typ int32) {
		tokens = append(tokens, tok)
		scores = append(scores, score)
		types = append(types, typ)
	}
	add("<unk>", 0, spmUnknown)
	add("<s>", 0, spmControl)
	add("</s>", 0, spmControl)
	for b := 0; b < 256; b++ {
		add(fmt.Sprintf("<0x%02X>", b), -100, spmByte)
	}
	normal := []struct {
		tok   string
		score float32
	}{
		{"▁", -1.0},
		{"h", -2.0},
		{"e", -2.0},
		{"l", -2.0},
		{"o", -2.0},
		{"w", -2.0},
		{"r", -2.0},
		{"d", -2.0},
		{"a", -2.0},
		{"b", -2.0},
		{"he", -0.5},
		{"ll", -0.5},
		{"lo", -0.6},
		{"hel", -0.4},
		{"hell", -0.3},
		{"hello", -0.1},
		{"▁hello", -0.05},
		{"wo", -0.7},
		{"wor", -0.6},
		{"worl", -0.4},
		{"world", -0.2},
		{"▁world", -0.1},
		{"ab", -0.5},
		{"ba", -0.5},
		{"aba", -0.2},
		{"日", -1.0},
		{"本", -1.0},
		{"日本", -0.2},
	}
	for _, n := range normal {
		add(n.tok, n.score, spmNormal)
	}
	tok, err := FromGGMLSPM(tokens, scores, types, SPMOptions{BOS: 1, EOS: 2})
	if err != nil {
		t.Fatalf("FromGGMLSPM: %v", err)
	}
	return tok
}

func TestSPMFastHeapOrdering(t *testing.T) {
	items := []spmBigram{
		{left: 5, right: 6, size: 2, score: -1.0},
		{left: 1, right: 2, size: 2, score: -0.5},
		{left: 0, right: 1, size: 2, score: -0.5},
		{left: 3, right: 4, size: 2, score: -0.1},
		{left: 2, right: 3, size: 2, score: -0.5},
		{left: 8, right: 9, size: 3, score: 0.0},
		{left: 4, right: 5, size: 2, score: -2.0},
		{left: 7, right: 8, size: 2, score: -0.1},
	}
	var stdQ spmQueue
	var fastH spmFastHeap
	for _, item := range items {
		heap.Push(&stdQ, item)
		fastH.push(item)
	}
	for stdQ.Len() > 0 {
		want := heap.Pop(&stdQ).(spmBigram)
		got := fastH.pop()
		if got != want {
			t.Fatalf("pop got %+v, want %+v", got, want)
		}
	}
	if len(fastH) != 0 {
		t.Fatalf("fastH len = %d, want 0", len(fastH))
	}
}

func TestSPMFastParity(t *testing.T) {
	tok := buildTestSPMTokenizer(t)
	inputs := []string{
		"",
		"▁hello▁world",
		"abababababa",
		"hello▁world▁hello▁world",
		"日本😀xyz",
		"▁hello\xffworld",
		strings.Repeat("▁hello▁world▁aba▁日本", 20),
	}
	for _, in := range inputs {
		want, err1 := tok.spmOrdinary(in)
		got, err2 := tok.spmOrdinaryFast(in)
		if err1 != nil || err2 != nil {
			t.Fatalf("in=%q: err1=%v err2=%v", in, err1, err2)
		}
		if !reflect.DeepEqual(got, want) {
			t.Fatalf("in=%q:\n got: %v\nwant: %v", in, got, want)
		}
	}

	warmInput := "▁hello▁world▁abababa▁日本"
	_, _ = tok.spmOrdinaryFast(warmInput)
	allocs := testing.AllocsPerRun(100, func() {
		ids, err := tok.spmOrdinaryFast(warmInput)
		if err != nil || len(ids) == 0 {
			t.Fatalf("unexpected err=%v len=%d", err, len(ids))
		}
	})
	if allocs > 1 {
		t.Fatalf("spmOrdinaryFast allocs = %v, want <= 1", allocs)
	}
}

func TestPreTokSWARScannerBoundaries(t *testing.T) {
	t.Run("letters", func(t *testing.T) {
		for n := 0; n <= 20; n++ {
			base := strings.Repeat("aZ", (n+1)/2)[:n]
			for _, term := range []string{"", " ", "0", "@", "[", "`", "{", "\x7f", "\x80", "\xff", "é"} {
				s := base + term
				if got := scanASCIILetterRun(s, 0, len(s)); got != n {
					t.Fatalf("scanASCIILetterRun(%q) = %d, want %d", s, got, n)
				}
			}
		}
	})
	t.Run("digits", func(t *testing.T) {
		for n := 0; n <= 20; n++ {
			base := strings.Repeat("09", (n+1)/2)[:n]
			for _, term := range []string{"", "/", ":", " ", "a", "\x7f", "\x80", "\xff", "٠"} {
				s := base + term
				if got := scanASCIIDigitRun(s, 0, len(s)); got != n {
					t.Fatalf("scanASCIIDigitRun(%q) = %d, want %d", s, got, n)
				}
			}
		}
	})
	t.Run("spaces", func(t *testing.T) {
		ws := " \t\n\v\f\r  "
		for n := 0; n <= 20; n++ {
			base := strings.Repeat(ws, 4)[:n]
			for _, term := range []string{"", "\x00", "\x08", "\x0e", "\x1f", "!", "a", "0", "\x7f", "\x80", "\u00A0"} {
				s := base + term
				if got := scanASCIISpaceRun(s, 0, len(s)); got != n {
					t.Fatalf("scanASCIISpaceRun(%q) = %d, want %d", s, got, n)
				}
			}
		}
	})
	t.Run("nonspace-alnum", func(t *testing.T) {
		punct := "!@#$/:=~\x00\x08\x0e\x1f\x7f"
		for n := 0; n <= 20; n++ {
			base := strings.Repeat(punct, 3)[:n]
			for _, term := range []string{"", " ", "\t", "\n", "\r", "A", "z", "0", "9", "\x80", "\xff", "é"} {
				s := base + term
				if got := scanASCIINonSpaceAlnumRun(s, 0, len(s)); got != n {
					t.Fatalf("scanASCIINonSpaceAlnumRun(%q) = %d, want %d", s, got, n)
				}
			}
		}
	})
}

func TestPreTokByteLevelWhitespaceAndNumberParity(t *testing.T) {
	cases := []struct {
		in   string
		want []string
	}{
		{"\n\nParis", []string{"\n", "\n", "Paris"}},
		{"\r\nline", []string{"\r", "\n", "line"}},
		{" \t\n\r\n  \r\n", []string{" \t\n\r\n  \r\n"}},
		{"\u00A0\u3000a\u00A0\u3000", []string{"\u00A0", "\u3000", "a", "\u00A0\u3000"}},
		{"   triple", []string{"  ", " triple"}},
		{" \t a", []string{" \t", " a"}},
		{"  123", []string{"  ", "1", "2", "3"}},
		{"  ⅫⅣ", []string{"  ", "Ⅻ", "Ⅳ"}},
		{" Ⅻ", []string{" ", "Ⅻ"}},
		{"٠١٢", []string{"٠", "١", "٢"}},
	}
	for _, tc := range cases {
		gotSlice := preTokenizeByteLevel(tc.in)
		gotStream, err := collectPieces(forEachPieceByteLevel, tc.in)
		if err != nil {
			t.Fatalf("in=%q: unexpected err: %v", tc.in, err)
		}
		if !reflect.DeepEqual(gotSlice, tc.want) {
			t.Fatalf("slice in=%q: got %q, want %q", tc.in, gotSlice, tc.want)
		}
		if !reflect.DeepEqual(gotStream, tc.want) {
			t.Fatalf("stream in=%q: got %q, want %q", tc.in, gotStream, tc.want)
		}
	}
}

func TestPreTokStreamZeroAllocsLongSWAR(t *testing.T) {
	sample := strings.Repeat("HelloWorldIdentifier 1234567890        !!!!!!!!@@@@@@@@   日本語\U0002EBF0 cafe\u0301\r\n", 8)
	noop := func(string) error { return nil }
	fns := []struct {
		name string
		fn   func(string, func(string) error) error
	}{
		{name: "qwen", fn: forEachPieceQwen},
		{name: "glm4", fn: forEachPieceGLM4},
		{name: "o200k", fn: forEachPieceO200k},
		{name: "deepseek3", fn: forEachPieceDeepSeek3},
		{name: "bytelevel", fn: forEachPieceByteLevel},
		{name: "hfbytelevel", fn: forEachPieceHFByteLevel},
	}
	for _, tc := range fns {
		t.Run(tc.name, func(t *testing.T) {
			allocs := testing.AllocsPerRun(100, func() {
				if err := tc.fn(sample, noop); err != nil {
					t.Fatal(err)
				}
			})
			if allocs != 0 {
				t.Fatalf("allocs = %v, want 0", allocs)
			}
		})
	}
}
