package tokenizer

import (
	"fmt"
	"math/rand"
	"strings"
	"testing"
	"unsafe"
)

func assertAddedMatcherParity(t *testing.T, tokens []specialToken, vocabLen int, texts []string) {
	t.Helper()
	tok := &Tokenizer{addedByContent: tokens}
	m := compileAddedMatcher(tokens, vocabLen)
	for _, text := range texts {
		wantPos, wantTok := tok.findAddedLiteral(text)
		gotPos, gotTok := m.find(text)
		if gotPos != wantPos || gotTok != wantTok {
			t.Fatalf("mismatch for text %q: got (%d, %+v), want (%d, %+v)", text, gotPos, gotTok, wantPos, wantTok)
		}
	}
}

func TestAddedMatcherEmptyAndEdgeCases(t *testing.T) {
	t.Run("nil_matcher", func(t *testing.T) {
		var m *addedMatcher
		pos, tok := m.find("hello")
		if pos != 5 || tok != (specialToken{}) {
			t.Fatalf("got (%d, %+v), want (5, zero)", pos, tok)
		}
		if m.isAddedID(0) {
			t.Fatalf("nil matcher reported added ID")
		}
	})

	t.Run("empty_tokens", func(t *testing.T) {
		assertAddedMatcherParity(t, nil, 16, []string{"", "a", "hello world"})
		assertAddedMatcherParity(t, []specialToken{}, 0, []string{"", "abc"})
	})

	t.Run("empty_token_content", func(t *testing.T) {
		assertAddedMatcherParity(t, []specialToken{
			{content: "", id: 1},
		}, 10, []string{"", "a", "hello"})

		assertAddedMatcherParity(t, []specialToken{
			{content: "ab", id: 1},
			{content: "", id: 2},
			{content: "a", id: 3},
		}, 10, []string{"", "a", "ab", "abc", "xab", "z"})

		assertAddedMatcherParity(t, []specialToken{
			{content: "b", id: 1},
			{content: "abc", id: 2},
			{content: "", id: 3},
		}, 10, []string{"", "a", "ab", "abd", "abc", "b", "bc"})
	})

	t.Run("overlapping_prefixes", func(t *testing.T) {
		tokens1 := []specialToken{
			{content: "a", id: 1},
			{content: "ab", id: 2},
			{content: "abc", id: 3},
		}
		tokens2 := []specialToken{
			{content: "abc", id: 3},
			{content: "ab", id: 2},
			{content: "a", id: 1},
		}
		texts := []string{"", "x", "xa", "xab", "xabc", "a", "ab", "abc", "zzza", "zzzab", "zzzabc"}
		assertAddedMatcherParity(t, tokens1, 10, texts)
		assertAddedMatcherParity(t, tokens2, 10, texts)
	})

	t.Run("nested_substrings", func(t *testing.T) {
		tokens := []specialToken{
			{content: "bc", id: 1},
			{content: "abcd", id: 2},
			{content: "cde", id: 3},
			{content: "d", id: 4},
			{content: "abcde", id: 5},
		}
		texts := []string{
			"", "a", "ab", "abc", "abcd", "abcde", "xbc", "xabcd", "abce", "abxd", "xxcde", "zabcde",
		}
		assertAddedMatcherParity(t, tokens, 16, texts)
	})

	t.Run("equal_length_duplicate_ties", func(t *testing.T) {
		tokens := []specialToken{
			{content: "<|end|>", id: 10, singleWord: false},
			{content: "<|end|>", id: 20, singleWord: true},
			{content: "<|end|>", id: 30, lstrip: true},
			{content: "<|end|>!", id: 40},
		}
		texts := []string{"", "<|end|>", "<|end|>!", "prefix <|end|> suffix", "prefix <|end|>! suffix"}
		assertAddedMatcherParity(t, tokens, 64, texts)
	})

	t.Run("multibyte_utf8", func(t *testing.T) {
		tokens := []specialToken{
			{content: "▁hello", id: 1},
			{content: "▁", id: 2},
			{content: "日本語", id: 3},
			{content: "本語", id: 4},
			{content: "🚀🔥", id: 5},
			{content: "🔥", id: 6},
		}
		texts := []string{
			"",
			"plain ascii",
			"prefix ▁hello world",
			"prefix ▁world",
			"test 日本語 test",
			"test 日本x本語",
			"emoji 🚀🔥 end",
			"emoji 🚀x🔥 end",
			string([]byte{0xe2, 0x96, 0x80, 0xe2, 0x96, 0x81}),
		}
		assertAddedMatcherParity(t, tokens, 16, texts)
	})

	t.Run("first_byte_fast_paths", func(t *testing.T) {
		oneByte := []specialToken{
			{content: "<|im_start|>", id: 1},
			{content: "<|im_end|>", id: 2},
			{content: "<|endoftext|>", id: 3},
		}
		twoBytes := []specialToken{
			{content: "<|im_start|>", id: 1},
			{content: "[INST]", id: 2},
			{content: "<|im_end|>", id: 3},
			{content: "[/INST]", id: 4},
		}
		manyBytes := []specialToken{
			{content: "<|im_start|>", id: 1},
			{content: "[INST]", id: 2},
			{content: "{tool}", id: 3},
			{content: "@user", id: 4},
		}
		texts := []string{
			"",
			"no special tokens at all in this longer text",
			"<|im_start|>hello",
			"prefix <|im_end|>",
			"prefix [INST] <|im_start|>",
			"prefix <|im_start|> [INST]",
			"prefix < not a match [ not a match [/INST] end",
			"prefix {tool} @user <|im_start|>",
			"almost <|[not] {too} @use end",
		}
		assertAddedMatcherParity(t, oneByte, 16, texts)
		assertAddedMatcherParity(t, twoBytes, 16, texts)
		assertAddedMatcherParity(t, manyBytes, 16, texts)
	})
}

func TestAddedMatcherLargeTokenSet(t *testing.T) {
	t.Run("shared_prefix_550", func(t *testing.T) {
		tokens := make([]specialToken, 0, 550)
		for i := 0; i < 550; i++ {
			tokens = append(tokens, specialToken{
				content: fmt.Sprintf("<|reserved_special_token_%03d|>", i),
				id:      1000 + i,
			})
		}
		texts := []string{
			"",
			"plain text without any tokens",
			"prefix <|reserved_special_token_000|> mid",
			"prefix <|reserved_special_token_255|> <|reserved_special_token_001|>",
			"prefix <|reserved_special_token_549|>",
			"false start <|reserved_special_token_999|> then <|reserved_special_token_512|>",
		}
		assertAddedMatcherParity(t, tokens, 1200, texts)
	})

	t.Run("diverse_prefix_600", func(t *testing.T) {
		tokens := make([]specialToken, 0, 600)
		for i := 0; i < 600; i++ {
			prefix := byte('!' + (i % 90))
			tokens = append(tokens, specialToken{
				content: fmt.Sprintf("%ctok_%03d", prefix, i),
				id:      i,
			})
		}
		texts := []string{
			"",
			"ordinary prose without matches",
			"abc !tok_000 def",
			"prefix ~tok_599 suffix",
			"near !tok_999 then \"tok_001 end",
		}
		assertAddedMatcherParity(t, tokens, 500, texts)
	})
}

func TestAddedMatcherRandomizedParity(t *testing.T) {
	rng := rand.New(rand.NewSource(42))
	alphabets := []string{"ab", "abc", "abcd<|[", "ab\xc3\xa9\xe2\x96\x81"}
	for trial := 0; trial < 200; trial++ {
		alpha := alphabets[trial%len(alphabets)]
		numTokens := 1 + rng.Intn(24)
		tokens := make([]specialToken, numTokens)
		for i := 0; i < numTokens; i++ {
			minLen := 1
			if trial%10 == 0 && i == numTokens-1 {
				minLen = 0
			}
			tLen := minLen + rng.Intn(6)
			buf := make([]byte, tLen)
			for j := 0; j < tLen; j++ {
				buf[j] = alpha[rng.Intn(len(alpha))]
			}
			tokens[i] = specialToken{
				content: string(buf),
				id:      i + 10,
			}
		}
		texts := make([]string, 25)
		for i := range texts {
			sLen := rng.Intn(32)
			buf := make([]byte, sLen)
			for j := 0; j < sLen; j++ {
				buf[j] = alpha[rng.Intn(len(alpha))]
			}
			texts[i] = string(buf)
		}
		assertAddedMatcherParity(t, tokens, 20, texts)
	}
}

func TestAddedMatcherIsAddedID(t *testing.T) {
	tokens := []specialToken{
		{content: "<a>", id: 0},
		{content: "<b>", id: 5},
		{content: "<c>", id: 10},
		{content: "<d>", id: 150},
		{content: "<e>", id: -1},
	}
	m := compileAddedMatcher(tokens, 10)
	want := map[int]bool{0: true, 5: true, 10: true, 150: true, -1: true}
	for id := -2; id <= 160; id++ {
		if got := m.isAddedID(id); got != want[id] {
			t.Fatalf("isAddedID(%d) = %v, want %v", id, got, want[id])
		}
	}
}

func TestAddedMatcherZeroAllocs(t *testing.T) {
	cases := []struct {
		name   string
		tokens []specialToken
		text   string
	}{
		{
			name: "one_first_byte_hit",
			tokens: []specialToken{
				{content: "<|im_start|>", id: 1},
				{content: "<|im_end|>", id: 2},
			},
			text: "some leading text before <|im_end|> and trailing text",
		},
		{
			name: "one_first_byte_miss",
			tokens: []specialToken{
				{content: "<|im_start|>", id: 1},
				{content: "<|im_end|>", id: 2},
			},
			text: "some leading text without any special tokens at all",
		},
		{
			name: "two_first_bytes_hit",
			tokens: []specialToken{
				{content: "<|im_start|>", id: 1},
				{content: "[INST]", id: 2},
			},
			text: "prefix text before [INST] and <|im_start|>",
		},
		{
			name: "many_first_bytes_hit",
			tokens: []specialToken{
				{content: "<|im_start|>", id: 1},
				{content: "[INST]", id: 2},
				{content: "{tool}", id: 3},
				{content: "@user", id: 4},
			},
			text: "prefix text before {tool} and @user",
		},
		{
			name: "empty_token",
			tokens: []specialToken{
				{content: "abc", id: 1},
				{content: "", id: 2},
			},
			text: "abx",
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			m := compileAddedMatcher(tc.tokens, 32)
			allocs := testing.AllocsPerRun(100, func() {
				pos, tok := m.find(tc.text)
				if pos < 0 || tok.id < 0 {
					t.Fatal("unreachable")
				}
			})
			if allocs != 0 {
				t.Fatalf("find allocated %v times/call, want 0", allocs)
			}
			idAllocs := testing.AllocsPerRun(100, func() {
				_ = m.isAddedID(1)
				_ = m.isAddedID(999)
			})
			if idAllocs != 0 {
				t.Fatalf("isAddedID allocated %v times/call, want 0", idAllocs)
			}
		})
	}
}

func spmNextMatchLinear(t *Tokenizer, text string, parseControl bool) (int, specialToken, bool) {
	at := -1
	var best specialToken
	for _, sp := range t.addedByContent {
		if !parseControl && t.spm.types[sp.id] != spmUserDefined {
			continue
		}
		i := strings.Index(text, sp.content)
		if i >= 0 && (at < 0 || i < at) {
			at, best = i, sp
		}
	}
	return at, best, at >= 0
}

func spmParityTokenizer(t *testing.T, extraTokens []string, extraTypes []int32) *Tokenizer {
	t.Helper()
	tokens := make([]string, 0, 256+len(extraTokens))
	scores := make([]float32, 0, 256+len(extraTokens))
	types := make([]int32, 0, 256+len(extraTokens))
	for b := 0; b < 256; b++ {
		tokens = append(tokens, fmt.Sprintf("<0x%02X>", b))
		scores = append(scores, 0)
		types = append(types, spmByte)
	}
	for i, piece := range extraTokens {
		tokens = append(tokens, piece)
		scores = append(scores, -float32(i+1))
		types = append(types, extraTypes[i])
	}
	tok, err := FromGGMLSPM(tokens, scores, types, SPMOptions{BOS: -1, EOS: -1})
	if err != nil {
		t.Fatal(err)
	}
	return tok
}

func TestSPMNextMatchParity(t *testing.T) {
	t.Run("mixed_user_control_unknown_overlapping", func(t *testing.T) {
		extraTokens := []string{
			"<unk>",
			"<s>",
			"</s>",
			"<|ctrl|>",
			"<|ctrl|>long",
			"<user>",
			"<user>longer",
			"<u",
			"user>",
			"▁special",
			"▁special_longer",
		}
		extraTypes := []int32{
			spmUnknown,
			spmControl,
			spmControl,
			spmControl,
			spmControl,
			spmUserDefined,
			spmUserDefined,
			spmUserDefined,
			spmUserDefined,
			spmUserDefined,
			spmUserDefined,
		}
		tok := spmParityTokenizer(t, extraTokens, extraTypes)
		texts := []string{
			"",
			"plain ordinary text with no specials",
			"<s>hello</s>",
			"<unk> then <user>",
			"prefix <|ctrl|>long and <user>longer suffix",
			"prefix <user>longer and <|ctrl|> suffix",
			"overlap <user> <u user>",
			"prefix ▁special_longer and ▁special",
			"prefix ▁special_other",
			"control first <|ctrl|> then <user>",
			"user first <user> then <|ctrl|>",
		}
		for _, parseControl := range []bool{false, true} {
			for _, text := range texts {
				wantAt, wantSp, wantOk := spmNextMatchLinear(tok, text, parseControl)
				gotAt, gotSp, gotOk := tok.spmNextMatch(text, parseControl)
				if gotAt != wantAt || gotSp != wantSp || gotOk != wantOk {
					t.Fatalf("parseControl=%t text=%q: got (%d, %+v, %t), want (%d, %+v, %t)",
						parseControl, text, gotAt, gotSp, gotOk, wantAt, wantSp, wantOk)
				}
			}
		}
	})

	t.Run("no_user_defined_tokens", func(t *testing.T) {
		tok := spmParityTokenizer(t, []string{"<unk>", "<s>", "</s>"}, []int32{spmUnknown, spmControl, spmControl})
		texts := []string{"", "hello", "<s>hello</s>", "<unk>"}
		for _, parseControl := range []bool{false, true} {
			for _, text := range texts {
				wantAt, wantSp, wantOk := spmNextMatchLinear(tok, text, parseControl)
				gotAt, gotSp, gotOk := tok.spmNextMatch(text, parseControl)
				if gotAt != wantAt || gotSp != wantSp || gotOk != wantOk {
					t.Fatalf("parseControl=%t text=%q: got (%d, %+v, %t), want (%d, %+v, %t)",
						parseControl, text, gotAt, gotSp, gotOk, wantAt, wantSp, wantOk)
				}
			}
		}
	})
}

func TestAddedMatcherCompactSlices(t *testing.T) {
	if got := unsafe.Sizeof(daState{}); got != 12 {
		t.Fatalf("sizeof(daState) = %d, want 12", got)
	}
	tokens := make([]specialToken, 0, 550)
	for i := 0; i < 550; i++ {
		tokens = append(tokens, specialToken{
			content: fmt.Sprintf("<|reserved_special_token_%03d|>", i),
			id:      1000 + i,
		})
	}
	m := compileAddedMatcher(tokens, 2000)
	if cap(m.da.states) != len(m.da.states) {
		t.Fatalf("da.states capacity %d != len %d", cap(m.da.states), len(m.da.states))
	}
}

func TestAddedMatcherMemoryReduction(t *testing.T) {
	const numTokens = 1024
	tokens := make([]specialToken, 0, numTokens)
	for i := 0; i < numTokens; i++ {
		prefix := byte('!' + (i % 90))
		mid := byte('a' + ((i / 90) % 26))
		tokens = append(tokens, specialToken{
			content: fmt.Sprintf("%c%c_added_token_%04d|>", prefix, mid, i),
			id:      2000 + i,
		})
	}
	m := compileAddedMatcher(tokens, 4000)
	if m.bigramMask == nil {
		t.Fatalf("expected 2-gram prefilter enabled for %d diverse tokens", numTokens)
	}
	const denseBytesPerState = 256*4 + 4 + 4
	denseBytes := m.da.trieNodes * denseBytesPerState
	daBytes := len(m.da.states) * int(unsafe.Sizeof(daState{}))
	ratio := float64(denseBytes) / float64(daBytes)
	t.Logf("trieNodes=%d daStates=%d denseBytes=%d daBytes=%d reduction=%.2fx",
		m.da.trieNodes, len(m.da.states), denseBytes, daBytes, ratio)
	if ratio < 20.0 {
		t.Fatalf("memory reduction %.2fx < 20x (dense=%d, da=%d)", ratio, denseBytes, daBytes)
	}
	texts := []string{
		"",
		"x",
		"ordinary prose with no matching tokens anywhere in the string",
		"prefix !a_added_token_0000|> suffix",
		"near !a_added_token_9999|> then ~l_added_token_1023|>",
		"trailing match at end " + tokens[511].content,
	}
	assertAddedMatcherParity(t, tokens, 4000, texts)
}

func TestAddedMatcherBigramPrefilterEdgeCases(t *testing.T) {
	t.Run("enabled_when_many_first_bytes_len_ge_2", func(t *testing.T) {
		tokens := []specialToken{
			{content: "ab", id: 1},
			{content: "cd", id: 2},
			{content: "efg", id: 3},
			{content: "xy", id: 4},
		}
		m := compileAddedMatcher(tokens, 16)
		if m.bigramMask == nil {
			t.Fatal("expected bigramMask != nil")
		}
		texts := []string{
			"", "a", "x", "zz", "zab", "zzcd", "ef", "zefg", "zzxy", "acde", "abefg",
		}
		assertAddedMatcherParity(t, tokens, 16, texts)
	})

	t.Run("disabled_when_single_byte_token_present", func(t *testing.T) {
		tokens := []specialToken{
			{content: "ab", id: 1},
			{content: "cd", id: 2},
			{content: "e", id: 3},
		}
		m := compileAddedMatcher(tokens, 16)
		if m.bigramMask != nil {
			t.Fatal("expected bigramMask == nil when minPatLen == 1")
		}
		texts := []string{"", "e", "ze", "zab", "zcd", "a", "c"}
		assertAddedMatcherParity(t, tokens, 16, texts)
	})

	t.Run("full_256_branching_node", func(t *testing.T) {
		tokens := make([]specialToken, 256)
		for b := 0; b < 256; b++ {
			tokens[b] = specialToken{
				content: string([]byte{'<', byte(b), '>'}),
				id:      b + 1,
			}
		}
		texts := []string{
			"",
			"no match",
			"hit <\x00> end",
			"hit <\xff> end",
			"hit <A> end",
			"false <x then <\x7f>",
		}
		assertAddedMatcherParity(t, tokens, 300, texts)
	})
}
