package tokenizer

import (
	"bytes"
	"fmt"
	"strings"
	"testing"
	"unicode/utf8"
)

func slowDecode(tok *Tokenizer, ids []int) (string, error) {
	var b strings.Builder
	for _, id := range ids {
		dt, err := tok.decodeToken(id)
		if err != nil {
			return "", err
		}
		if dt.isSpecial {
			b.WriteString(dt.special)
		} else {
			b.Write(dt.bytes)
		}
	}
	return b.String(), nil
}

func slowTokenBytes(tok *Tokenizer, id int) []byte {
	dt, err := tok.decodeToken(id)
	if err != nil {
		return nil
	}
	if dt.isSpecial {
		return append([]byte(nil), dt.special...)
	}
	return append([]byte(nil), dt.bytes...)
}

func slowByteLevelEncode(s string) string {
	var b strings.Builder
	for i := 0; i < len(s); i++ {
		b.WriteRune(byteLevelEncodeRune[s[i]])
	}
	return b.String()
}

func assertFastMatchesSlowAll(t *testing.T, tok *Tokenizer, v *decodedVocab, seqs [][]int) {
	t.Helper()
	for id := -2; id <= tok.Vocab()+2; id++ {
		wantBytes := slowTokenBytes(tok, id)
		gotBytes := v.tokenBytesFast(id)
		if (wantBytes == nil) != (gotBytes == nil) || !bytes.Equal(wantBytes, gotBytes) {
			t.Fatalf("id=%d tokenBytesFast=%#v want=%#v", id, gotBytes, wantBytes)
		}
		if len(gotBytes) > 0 {
			orig := gotBytes[0]
			gotBytes[0] ^= 0xff
			again := v.tokenBytesFast(id)
			if again[0] != orig {
				t.Fatalf("id=%d tokenBytesFast aliased arena", id)
			}
		}

		wantText, wantErr := slowDecode(tok, []int{id})
		gotText, gotErr := v.decodeFast(tok, []int{id})
		if (wantErr == nil) != (gotErr == nil) {
			t.Fatalf("id=%d decodeFast err=%v want=%v", id, gotErr, wantErr)
		}
		if wantErr != nil && gotErr.Error() != wantErr.Error() {
			t.Fatalf("id=%d decodeFast err=%q want=%q", id, gotErr.Error(), wantErr.Error())
		}
		if gotText != wantText {
			t.Fatalf("id=%d decodeFast=%q want=%q", id, gotText, wantText)
		}
	}

	for i, seq := range seqs {
		wantText, wantErr := slowDecode(tok, seq)
		gotText, gotErr := v.decodeFast(tok, seq)
		if (wantErr == nil) != (gotErr == nil) {
			t.Fatalf("seq[%d] decodeFast err=%v want=%v", i, gotErr, wantErr)
		}
		if wantErr != nil && gotErr.Error() != wantErr.Error() {
			t.Fatalf("seq[%d] decodeFast err=%q want=%q", i, gotErr.Error(), wantErr.Error())
		}
		if gotText != wantText {
			t.Fatalf("seq[%d] decodeFast=%q want=%q", i, gotText, wantText)
		}
		assertIncrementalParity(t, tok, v, seq)
	}
}

func assertIncrementalParity(t *testing.T, tok *Tokenizer, v *decodedVocab, seq []int) {
	t.Helper()
	var slowPending []byte
	var fastPending []byte

	flushReady := func(pending *[]byte) string {
		b := *pending
		n := readyUTF8PrefixLen(b)
		if n == 0 {
			return ""
		}
		delta := string(b[:n])
		copy(b, b[n:])
		*pending = b[:len(b)-n]
		return delta
	}
	flushAll := func(pending *[]byte) string {
		b := *pending
		if len(b) == 0 {
			return ""
		}
		delta := string(b)
		*pending = b[:0]
		return delta
	}

	for step, id := range seq {
		slowDT, wantErr := tok.decodeTokenInto(slowPending, id)
		var wantDelta string
		if wantErr == nil {
			if slowDT.isSpecial {
				wantDelta = flushAll(&slowPending) + slowDT.special
			} else {
				slowPending = slowDT.bytes
				wantDelta = flushReady(&slowPending)
			}
		}

		fastDT, gotErr := v.decodeTokenIntoFast(tok, fastPending, id)
		var gotDelta string
		if gotErr == nil {
			if fastDT.isSpecial {
				gotDelta = flushAll(&fastPending) + fastDT.special
			} else {
				fastPending = fastDT.bytes
				gotDelta = flushReady(&fastPending)
			}
		}
		if (wantErr == nil) != (gotErr == nil) {
			t.Fatalf("step=%d id=%d incremental err=%v want=%v", step, id, gotErr, wantErr)
		}
		if wantErr != nil {
			if gotErr.Error() != wantErr.Error() {
				t.Fatalf("step=%d id=%d incremental err=%q want=%q", step, id, gotErr.Error(), wantErr.Error())
			}
			return
		}
		if gotDelta != wantDelta {
			t.Fatalf("step=%d id=%d incremental delta=%q want=%q", step, id, gotDelta, wantDelta)
		}
	}

	wantTail := flushAll(&slowPending)
	gotTail := flushAll(&fastPending)
	if gotTail != wantTail {
		t.Fatalf("incremental tail=%q want=%q", gotTail, wantTail)
	}
}

func TestDecodeFastByteLevelTablesAndEncode(t *testing.T) {
	t.Run("decode table parity", func(t *testing.T) {
		for r := rune(-1); r <= 400; r++ {
			wantB, wantOK := byteLevelDecode[r]
			inRange := r >= 0 && int(r) < len(byteLevelDecodeTable)
			gotOK := inRange && byteLevelDecodeTable[r] >= 0
			if gotOK != wantOK {
				t.Fatalf("rune %U ok=%v want=%v", r, gotOK, wantOK)
			}
			if gotOK && byte(byteLevelDecodeTable[r]) != wantB {
				t.Fatalf("rune %U byte=%d want=%d", r, byteLevelDecodeTable[r], wantB)
			}
		}
	})

	t.Run("encode tables parity", func(t *testing.T) {
		for b := 0; b < 256; b++ {
			wantR := byteLevelEncodeRune[byte(b)]
			if byteLevelEncodeTable[b] != wantR {
				t.Fatalf("byte %d rune=%U want=%U", b, byteLevelEncodeTable[b], wantR)
			}
			var buf [utf8.UTFMax]byte
			n := utf8.EncodeRune(buf[:], wantR)
			if int(byteLevelEncodeLen[b]) != n {
				t.Fatalf("byte %d len=%d want=%d", b, byteLevelEncodeLen[b], n)
			}
			if !bytes.Equal(byteLevelEncodeUTF8[b][:n], buf[:n]) {
				t.Fatalf("byte %d utf8=%x want=%x", b, byteLevelEncodeUTF8[b][:n], buf[:n])
			}
		}
	})

	t.Run("byteLevelEncodeFast parity and allocs", func(t *testing.T) {
		allBytes := make([]byte, 256)
		for i := range allBytes {
			allBytes[i] = byte(i)
		}
		inputs := []string{
			"",
			"HelloWorld123!~",
			"hello world\n\t",
			string(allBytes),
			"caf\u00e9 \u4e2d\u6587 \U0001f600",
		}
		for _, in := range inputs {
			want := slowByteLevelEncode(in)
			if got := byteLevelEncodeFast(in); got != want {
				t.Fatalf("byteLevelEncodeFast(%q)=%q want=%q", in, got, want)
			}
			var buf [512]byte
			if got := string(byteLevelEncodeAppend(buf[:0], in)); got != want {
				t.Fatalf("byteLevelEncodeAppend(%q)=%q want=%q", in, got, want)
			}
		}
		asciiSample := "TheQuickBrownFox!~123"
		asciiAllocs := testing.AllocsPerRun(100, func() {
			_ = byteLevelEncodeFast(asciiSample)
		})
		if asciiAllocs != 0 {
			t.Fatalf("byteLevelEncodeFast pure ASCII allocs=%v want=0", asciiAllocs)
		}
		sample := "The quick brown fox jumps over the lazy dog.\n"
		allocs := testing.AllocsPerRun(100, func() {
			_ = byteLevelEncodeFast(sample)
		})
		if allocs > 1 {
			t.Fatalf("byteLevelEncodeFast allocs=%v want<=1", allocs)
		}
		var dst [256]byte
		appendAllocs := testing.AllocsPerRun(100, func() {
			_ = byteLevelEncodeAppend(dst[:0], sample)
		})
		if appendAllocs != 0 {
			t.Fatalf("byteLevelEncodeAppend allocs=%v want=0", appendAllocs)
		}
	})
}

func TestDecodeFastByteLevelFixture(t *testing.T) {
	tok := loadFixtureTokenizer(t)
	v := compileDecodedVocab(tok)

	seqs := [][]int{
		nil,
		{},
		{504, 260, 282, 198, 34, 30},
		{0, 1, 504, 260, 2, 198, 7042, 30, 2},
		{504, 123, 260},
		{504, -1},
		{504, 999999},
	}
	for _, seq := range seqs {
		wantText, wantErr := slowDecode(tok, seq)
		gotText, gotErr := v.decodeFast(tok, seq)
		if (wantErr == nil) != (gotErr == nil) {
			t.Fatalf("seq=%v err=%v want=%v", seq, gotErr, wantErr)
		}
		if wantErr != nil && gotErr.Error() != wantErr.Error() {
			t.Fatalf("seq=%v err=%q want=%q", seq, gotErr.Error(), wantErr.Error())
		}
		if gotText != wantText {
			t.Fatalf("seq=%v got=%q want=%q", seq, gotText, wantText)
		}
		assertIncrementalParity(t, tok, v, seq)
	}

	for _, id := range []int{-1, 0, 1, 2, 30, 34, 123, 198, 260, 282, 504, 7042, 999999} {
		want := slowTokenBytes(tok, id)
		got := v.tokenBytesFast(id)
		if (want == nil) != (got == nil) || !bytes.Equal(want, got) {
			t.Fatalf("id=%d tokenBytesFast=%#v want=%#v", id, got, want)
		}
	}

	hot := []int{1, 504, 260, 282, 198, 7042, 30, 2}
	allocs := testing.AllocsPerRun(100, func() {
		s, err := v.decodeFast(tok, hot)
		if err != nil || s == "" {
			t.Fatalf("decodeFast failed: %q, %v", s, err)
		}
	})
	if allocs > 1 {
		t.Fatalf("decodeFast allocs=%v want<=1", allocs)
	}
}

func TestDecodeFastByteLevelSyntheticAndAdded(t *testing.T) {
	tok := byteVocabTokenizer()
	tok.idToToken = append(tok.idToToken,
		"",
		"<|special|>",
		"<|literal|>",
		"bad\u4e2d",
		"<|end|>",
	)
	missingID := 256
	specialID := 257
	literalID := 258
	badRuneID := 259
	endID := 260
	tok.special = map[int]string{
		specialID: "<|special|>",
		endID:     "<|end|>",
	}
	tok.addedLiteral = map[int]string{
		literalID: "<|literal|>",
	}

	v := compileDecodedVocab(tok)
	seqs := [][]int{
		{},
		{int('h'), int('i'), specialID, literalID, endID},
		{0xe2, 0x82, 0xac},
		{0xe2, specialID, 0x82, 0xac, literalID, 0xc3, 0xa9},
		{0xf0, 0x9f, 0x98, 0x80, endID, 0xf0, 0x9f},
		{int('a'), missingID, int('b')},
		{int('a'), badRuneID, int('b')},
		{int('a'), -1},
		{int('a'), tok.Vocab()},
	}
	assertFastMatchesSlowAll(t, tok, v, seqs)
}

func TestDecodeFastMetaspaceParity(t *testing.T) {
	space := string(metaspaceRune)
	tok := &Tokenizer{
		idToToken: []string{
			"a",
			space + "world",
			space + "hello" + space,
			"<0xE2>",
			"<0x82>",
			"<0xAC>",
			"<bos>",
			"<lit>",
			"",
		},
		special:      map[int]string{6: "<bos>"},
		addedLiteral: map[int]string{7: "<lit>"},
		metaspace:    true,
	}
	v := compileDecodedVocab(tok)
	seqs := [][]int{
		{},
		{6, 0, 1, 2, 7},
		{3, 4, 5},
		{3, 6, 4, 5, 1, 7},
		{0, 8, 1},
		{0, -1},
		{0, 99},
	}
	assertFastMatchesSlowAll(t, tok, v, seqs)
}

func TestDecodeFastSPMParity(t *testing.T) {
	space := string(metaspaceRune)
	tokens := make([]string, 0, 264)
	scores := make([]float32, 0, 264)
	types := make([]int32, 0, 264)

	add := func(tok string, score float32, typ int32) int {
		id := len(tokens)
		tokens = append(tokens, tok)
		scores = append(scores, score)
		types = append(types, typ)
		return id
	}

	unkID := add("<unk>", 0, spmUnknown)
	bosID := add("<s>", 0, spmControl)
	eosID := add("</s>", 0, spmControl)
	usrID := add("<user>", 0, spmUserDefined)
	unusedID := add("<unused>", 0, spmUnused)
	normA := add(space+"hello", -1.0, spmNormal)
	normB := add(space+"world"+space, -2.0, spmNormal)
	byteBase := len(tokens)
	for b := 0; b < 256; b++ {
		add(fmt.Sprintf("<0x%02X>", b), 0, spmByte)
	}

	tok, err := FromGGMLSPM(tokens, scores, types, SPMOptions{
		BOS:            bosID,
		EOS:            eosID,
		AddBOS:         true,
		AddEOS:         true,
		AddSpacePrefix: true,
	})
	if err != nil {
		t.Fatalf("FromGGMLSPM: %v", err)
	}
	v := compileDecodedVocab(tok)

	seqs := [][]int{
		{},
		{bosID, normA, normB, usrID, unkID, eosID},
		{byteBase + 0xe2, byteBase + 0x82, byteBase + 0xac},
		{byteBase + 0xe2, bosID, byteBase + 0x82, byteBase + 0xac, normA, eosID},
		{normA, unusedID, normB},
		{normA, -1},
		{normA, len(tokens)},
	}
	assertFastMatchesSlowAll(t, tok, v, seqs)
}

func TestDecodeFastNilVocabFallback(t *testing.T) {
	tok := byteVocabTokenizer()
	var v *decodedVocab
	ids := []int{int('o'), int('k')}
	got, err := v.decodeFast(tok, ids)
	if err != nil {
		t.Fatalf("decodeFast nil vocab: %v", err)
	}
	want, err := slowDecode(tok, ids)
	if err != nil {
		t.Fatalf("Decode: %v", err)
	}
	if got != want {
		t.Fatalf("got=%q want=%q", got, want)
	}
	if b := v.tokenBytesFast(int('o')); b != nil {
		t.Fatalf("nil vocab tokenBytesFast=%v want nil", b)
	}
	dt, err := v.decodeTokenIntoFast(tok, []byte("x"), int('o'))
	if err != nil {
		t.Fatalf("decodeTokenIntoFast nil vocab: %v", err)
	}
	if string(dt.bytes) != "xo" {
		t.Fatalf("decodeTokenIntoFast nil vocab=%q want %q", string(dt.bytes), "xo")
	}
	if _, err := v.decodeFast(tok, []int{-1}); err == nil || !strings.Contains(err.Error(), "out of range") {
		t.Fatalf("decodeFast nil vocab invalid err=%v", err)
	}
}
