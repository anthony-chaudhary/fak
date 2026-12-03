package tokenizer

import (
	"bytes"
	"fmt"
	"reflect"
	"strconv"
	"strings"
	"testing"
)

// fak-test:runtime fast est=50ms lane=default
func TestIncrementalPendingBufferStreamingParity(t *testing.T) {
	baseTok, ids := newIncrementalBufferFixture(t)
	spmTok, _, _, _ := spmFixture(t)
	gemmaTok := newMetaspaceIncrementalFixture(t)

	t.Run("ordinary", func(t *testing.T) {
		stream := []int{ids.hello, ids.spaceWorld, ids.bang}
		assertIncrementalOracleSteps(t, baseTok, stream, []string{"Hello", " world", "!"}, "", "Hello world!")
	})

	t.Run("split_utf8", func(t *testing.T) {
		stream := []int{
			ids.byte0 + 0xc3, ids.byte0 + 0xa9,
			ids.byte0 + 0xe4, ids.byte0 + 0xb8, ids.byte0 + 0xad,
			ids.byte0 + 0xf0, ids.byte0 + 0x9f, ids.byte0 + 0x98, ids.byte0 + 0x80,
		}
		wantDeltas := []string{"", "é", "", "", "中", "", "", "", "😀"}
		assertIncrementalOracleSteps(t, baseTok, stream, wantDeltas, "", "é中😀")
	})

	t.Run("special_flushes_pending", func(t *testing.T) {
		stream := []int{ids.byte0 + 0xe2, ids.specialEnd, ids.hello}
		wantDeltas := []string{"", "\xe2<|end|>", "Hello"}
		assertIncrementalOracleSteps(t, baseTok, stream, wantDeltas, "", "\xe2<|end|>Hello")
	})

	t.Run("all_special", func(t *testing.T) {
		stream := []int{ids.specialStart, ids.specialSep, ids.specialEnd}
		wantDeltas := []string{"<|start|>", "<|sep|>", "<|end|>"}
		assertIncrementalOracleSteps(t, baseTok, stream, wantDeltas, "", "<|start|><|sep|><|end|>")
	})

	t.Run("invalid_bytes_and_dangling_tail", func(t *testing.T) {
		stream := []int{ids.byte0 + 0xff, ids.byte0 + 0xe2, ids.byte0 + 0x28, ids.byte0 + 0xf0, ids.byte0 + 0x9f}
		wantDeltas := []string{"\xff", "", "\xe2(", "", ""}
		wantJoined := "\xff\xe2(\xf0\x9f"
		assertIncrementalOracleSteps(t, baseTok, stream, wantDeltas, "\xf0\x9f", wantJoined)
	})

	t.Run("error_out_of_range_after_prefix", func(t *testing.T) {
		assertErrorPreservesPrefix(t, baseTok, ids.byte0+0xc3, -1, ids.byte0+0xa9, "é")
		assertErrorPreservesPrefix(t, baseTok, ids.byte0+0xc3, 999999, ids.byte0+0xa9, "é")
	})

	t.Run("error_missing_token_after_prefix", func(t *testing.T) {
		assertErrorPreservesPrefix(t, baseTok, ids.byte0+0xc3, ids.missing, ids.byte0+0xa9, "é")
	})

	t.Run("error_non_bytelevel_after_prefix", func(t *testing.T) {
		// Seed spare capacity first so decoding "a\u1234" writes 'a' past len(pending)
		// before failing on the second rune; pending[:len(pending)] must remain intact.
		dec := baseTok.NewIncrementalDecoder()
		ref := newTemporaryIncrementalReference(baseTok)
		if d1, err := dec.Push(ids.hello); err != nil || d1 != "Hello" {
			t.Fatalf("seed Push: delta=%q err=%v", d1, err)
		}
		_, _ = ref.Push(ids.hello)

		if d2, err := dec.Push(ids.byte0 + 0xc3); err != nil || d2 != "" {
			t.Fatalf("prefix Push: delta=%q err=%v", d2, err)
		}
		_, _ = ref.Push(ids.byte0 + 0xc3)

		gotDelta, gotErr := dec.Push(ids.midInvalidRune)
		refDelta, refErr := ref.Push(ids.midInvalidRune)
		if gotErr == nil || refErr == nil || gotErr.Error() != refErr.Error() || gotDelta != "" || refDelta != "" {
			t.Fatalf("invalid rune Push: got=(%q,%v) ref=(%q,%v)", gotDelta, gotErr, refDelta, refErr)
		}

		// Verify Finalize on an identical failed state still yields only the 1-byte prefix.
		decFin := baseTok.NewIncrementalDecoder()
		_, _ = decFin.Push(ids.hello)
		_, _ = decFin.Push(ids.byte0 + 0xc3)
		if _, err := decFin.Push(ids.midInvalidRune); err == nil {
			t.Fatal("expected mid-piece non-ByteLevel error")
		}
		if tail, err := decFin.Finalize(); err != nil || tail != "\xc3" {
			t.Fatalf("Finalize after failed Push = %q, %v; want %q", tail, err, "\xc3")
		}

		// And continuing the stream completes the retained UTF-8 rune cleanly.
		doneDelta, err := dec.Push(ids.byte0 + 0xa9)
		refDone, refDoneErr := ref.Push(ids.byte0 + 0xa9)
		if err != nil || refDoneErr != nil || doneDelta != "é" || refDone != "é" {
			t.Fatalf("completion after error: got=(%q,%v) ref=(%q,%v)", doneDelta, err, refDone, refDoneErr)
		}
	})

	t.Run("growth_with_retained_prefix", func(t *testing.T) {
		stream := []int{ids.ab, ids.byte0 + 0xf0, ids.byte0 + 0x9f, ids.emojiTailAndLong}
		wantTailChunk := "😀" + strings.Repeat("x", 4096)
		assertIncrementalOracleSteps(t, baseTok, stream, []string{"ab", "", "", wantTailChunk}, "", "ab"+wantTailChunk)
	})

	t.Run("encoded_piece_capacity_retention", func(t *testing.T) {
		dec := baseTok.NewIncrementalDecoder()
		delta, err := dec.Push(ids.spaces512)
		if err != nil {
			t.Fatalf("Push(spaces512): %v", err)
		}
		if delta != strings.Repeat(" ", 512) {
			t.Fatalf("spaces512 delta len=%d, want 512 spaces", len(delta))
		}
		encodedLen := len(baseTok.idToToken[ids.spaces512])
		if encodedLen != 1024 {
			t.Fatalf("fixture encoded piece len=%d, want 1024", encodedLen)
		}
		if len(dec.pending) != 0 || cap(dec.pending) < encodedLen {
			t.Fatalf("pending len=%d cap=%d; want len=0 cap>=%d", len(dec.pending), cap(dec.pending), encodedLen)
		}
	})

	t.Run("reset_and_emitted_string_ownership", func(t *testing.T) {
		dec := baseTok.NewIncrementalDecoder()
		d1, err := dec.Push(ids.hello)
		if err != nil || d1 != "Hello" {
			t.Fatalf("stream1 Push: %q, %v", d1, err)
		}
		if _, err := dec.Push(ids.byte0 + 0xe2); err != nil {
			t.Fatalf("stream1 dangling Push: %v", err)
		}
		tail1, err := dec.Finalize()
		if err != nil || tail1 != "\xe2" {
			t.Fatalf("stream1 Finalize: %q, %v", tail1, err)
		}
		// Leave a partial byte buffered, then Reset and overwrite with another stream.
		if _, err := dec.Push(ids.byte0 + 0xc3); err != nil {
			t.Fatalf("stream2 partial Push: %v", err)
		}
		capBeforeReset := cap(dec.pending)
		dec.Reset()
		if len(dec.pending) != 0 || cap(dec.pending) != capBeforeReset {
			t.Fatalf("Reset changed pending len=%d cap=%d (was %d)", len(dec.pending), cap(dec.pending), capBeforeReset)
		}
		d2, err := dec.Push(ids.overwrite5)
		if err != nil || d2 != "ZZZZZ" {
			t.Fatalf("stream2 Push: %q, %v", d2, err)
		}
		if d1 != "Hello" || tail1 != "\xe2" {
			t.Fatalf("emitted string mutated after buffer reuse: d1=%q tail1=%q", d1, tail1)
		}
	})

	t.Run("metaspace_normal_and_byte_fallback", func(t *testing.T) {
		// 0:"a", 1:"▁hello", 2:"▁▁", 3:"<0xE2>", 4:"<0x82>", 5:"<0xAC>", 6:"<bos>"(special)
		stream := []int{0, 1, 2, 3, 4, 5, 6, 1}
		wantDeltas := []string{"a", " hello", "  ", "", "", "€", "<bos>", " hello"}
		assertIncrementalOracleSteps(t, gemmaTok, stream, wantDeltas, "", "a hello  €<bos> hello")
		assertErrorPreservesPrefix(t, gemmaTok, 3, 999, 4, "")
	})

	t.Run("spm_normal_byte_special_and_unused_error", func(t *testing.T) {
		// spmFixture: 1="<s>"(control), 3="<ctl>"(control), 7="ab"(normal), 10="▁a"(normal),
		// 11="<unused>"(unused->error), 12+b="<0xNN>"(spmByte).
		byteBase := 12
		stream := []int{1, 10, 7, byteBase + 0xc3, byteBase + 0xa9, 3}
		wantDeltas := []string{"<s>", " a", "ab", "", "é", "<ctl>"}
		assertIncrementalOracleSteps(t, spmTok, stream, wantDeltas, "", "<s> aabé<ctl>")
		assertErrorPreservesPrefix(t, spmTok, byteBase+0xc3, 11, byteBase+0xa9, "é")
		assertErrorPreservesPrefix(t, spmTok, byteBase+0xc3, -1, byteBase+0xa9, "é")
	})
}

// fak-test:runtime fast est=20ms lane=default
func TestDecodeTokenOneShotWrapperOwnership(t *testing.T) {
	baseTok, ids := newIncrementalBufferFixture(t)
	gemmaTok := newMetaspaceIncrementalFixture(t)
	spmTok, _, _, _ := spmFixture(t)

	cases := []struct {
		name string
		tok  *Tokenizer
		id   int
		want []byte
	}{
		{"bytelevel_ordinary", baseTok, ids.spaceWorld, []byte(" world")},
		{"bytelevel_special", baseTok, ids.specialStart, []byte("<|start|>")},
		{"metaspace_normal", gemmaTok, 1, []byte(" hello")},
		{"metaspace_byte_fallback", gemmaTok, 3, []byte{0xe2}},
		{"spm_normal", spmTok, 10, []byte(" a")},
		{"spm_byte_fallback", spmTok, 12 + 0xa9, []byte{0xa9}},
		{"spm_control", spmTok, 1, []byte("<s>")},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			first := tc.tok.TokenBytes(tc.id)
			if !bytes.Equal(first, tc.want) {
				t.Fatalf("TokenBytes(%d) = %q, want %q", tc.id, first, tc.want)
			}
			first[0] ^= 0xff
			second := tc.tok.TokenBytes(tc.id)
			if !bytes.Equal(second, tc.want) {
				t.Fatalf("mutating TokenBytes(%d) leaked into second call: %q", tc.id, second)
			}
			decTok, err := tc.tok.decodeToken(tc.id)
			if err != nil {
				t.Fatalf("decodeToken(%d): %v", tc.id, err)
			}
			refTok, refErr := temporaryDecodeTokenReference(tc.tok, tc.id)
			if refErr != nil || !reflect.DeepEqual(decTok, refTok) {
				t.Fatalf("decodeToken(%d) = %+v, want %+v (refErr=%v)", tc.id, decTok, refTok, refErr)
			}
			if !decTok.isSpecial {
				decTok.bytes[0] ^= 0xff
				again, err := tc.tok.decodeToken(tc.id)
				if err != nil || !bytes.Equal(again.bytes, tc.want) {
					t.Fatalf("mutating decodeToken(%d).bytes leaked: %q, %v", tc.id, again.bytes, err)
				}
			}
		})
	}
}

// fak-test:runtime fast est=10ms lane=default
func TestIncrementalAdoptionMutantDuplicatesPrefix(t *testing.T) {
	tok, ids := newIncrementalBufferFixture(t)
	runMutant := func(stream []int) string {
		var pending []byte
		var out strings.Builder
		for _, id := range stream {
			decoded, err := tok.decodeTokenInto(pending, id)
			if err != nil {
				t.Fatalf("decodeTokenInto(%d): %v", id, err)
			}
			if decoded.isSpecial {
				if len(pending) > 0 {
					out.WriteString(string(pending))
					pending = pending[:0]
				}
				out.WriteString(decoded.special)
				continue
			}
			// Adoption mutant: appending decoded.bytes onto pending instead of
			// adopting pending = decoded.bytes duplicates any retained prefix.
			pending = append(pending, decoded.bytes...)
			if n := readyUTF8PrefixLen(pending); n > 0 {
				out.WriteString(string(pending[:n]))
				copy(pending, pending[n:])
				pending = pending[:len(pending)-n]
			}
		}
		if len(pending) > 0 {
			out.WriteString(string(pending))
		}
		return out.String()
	}

	// Ordinary complete-UTF-8 tokens flush pending to len 0 every step, so the
	// adoption mutant still passes ordinary.
	if got := runMutant([]int{ids.hello, ids.spaceWorld, ids.bang}); got != "Hello world!" {
		t.Fatalf("mutant ordinary = %q, want %q", got, "Hello world!")
	}
	// Split UTF-8 retains [0xc3] across steps: real IncrementalDecoder emits "é",
	// whereas the adoption mutant duplicates the prefix to "\xc3é".
	splitStream := []int{ids.byte0 + 0xc3, ids.byte0 + 0xa9}
	if realGot := decodeIncremental(t, tok, splitStream); realGot != "é" {
		t.Fatalf("real split_utf8 = %q, want %q", realGot, "é")
	}
	if mutantGot := runMutant(splitStream); mutantGot == "é" || mutantGot != "\xc3é" {
		t.Fatalf("adoption mutant split_utf8 = %q, want duplicated prefix %q", mutantGot, "\xc3é")
	}
}

// fak-test:runtime fast est=50ms lane=default
func TestIncrementalPendingBufferReducesOrdinaryAllocations(t *testing.T) {
	tok, ids := newIncrementalBufferFixture(t)
	ordinary256 := make([]int, 256)
	for i := range ordinary256 {
		ordinary256[i] = ids.hello
	}
	splitUTF8 := make([]int, 0, 768)
	for i := 0; i < 256; i++ {
		splitUTF8 = append(splitUTF8, ids.byte0+0xe4, ids.byte0+0xb8, ids.byte0+0xad)
	}

	for _, tc := range []struct {
		name     string
		stream   []int
		wantText string
		minSaved float64
	}{
		{"ordinary256", ordinary256, strings.Repeat("Hello", 256), 255},
		{"split_utf8", splitUTF8, strings.Repeat("中", 256), 760},
	} {
		t.Run(tc.name, func(t *testing.T) {
			tempAllocs := testing.AllocsPerRun(16, func() {
				got, err := runTemporaryIncrementalStream(tok, tc.stream)
				if err != nil || got != tc.wantText {
					t.Fatalf("temporary stream = %q, %v", got, err)
				}
			})
			reusableAllocs := testing.AllocsPerRun(16, func() {
				got, err := runReusableIncrementalStream(tok, tc.stream)
				if err != nil || got != tc.wantText {
					t.Fatalf("reusable stream = %q, %v", got, err)
				}
			})
			t.Logf("%s stream allocations: temporary=%.0f reusable=%.0f", tc.name, tempAllocs, reusableAllocs)
			if tempAllocs-reusableAllocs < tc.minSaved {
				t.Fatalf("%s expected at least %.0f fewer allocations: temporary=%v reusable=%v", tc.name, tc.minSaved, tempAllocs, reusableAllocs)
			}
		})
	}
}

var incrementalBenchSink string

// BenchmarkIncrementalBufferPairs measures full fixed-fixture streams across
// alternating temporary/reusable rounds, retaining single-token and all-special
// controls alongside multi-token ordinary, split-UTF-8 and late-long streams.
func BenchmarkIncrementalBufferPairs(b *testing.B) {
	tok, ids := newIncrementalBufferFixture(b)
	ordinary256 := make([]int, 256)
	special256 := make([]int, 256)
	for i := 0; i < 256; i++ {
		ordinary256[i] = ids.hello
		special256[i] = ids.specialShort
	}
	splitUTF8 := make([]int, 0, 768)
	for i := 0; i < 256; i++ {
		splitUTF8 = append(splitUTF8, ids.byte0+0xe4, ids.byte0+0xb8, ids.byte0+0xad)
	}

	fixtures := []struct {
		name   string
		stream []int
		want   string
	}{
		{"single_ordinary", []int{ids.hello}, "Hello"},
		{"single_special", []int{ids.specialShort}, "<x>"},
		{"ordinary256", ordinary256, strings.Repeat("Hello", 256)},
		{"special256", special256, strings.Repeat("<x>", 256)},
		{"split_utf8", splitUTF8, strings.Repeat("中", 256)},
		{"late_long", []int{ids.hello, ids.long8192}, "Hello" + strings.Repeat("x", 8192)},
	}

	for _, fixture := range fixtures {
		for round := 0; round < 4; round++ {
			arms := []string{"temporary", "reusable"}
			if round%2 != 0 {
				arms[0], arms[1] = arms[1], arms[0]
			}
			for _, arm := range arms {
				b.Run(fixture.name+"/round_"+strconv.Itoa(round)+"/"+arm, func(b *testing.B) {
					b.ReportAllocs()
					for i := 0; i < b.N; i++ {
						var got string
						var err error
						if arm == "reusable" {
							got, err = runReusableIncrementalStream(tok, fixture.stream)
						} else {
							got, err = runTemporaryIncrementalStream(tok, fixture.stream)
						}
						if err != nil || got != fixture.want {
							b.Fatalf("%s/%s: got len=%d err=%v, want len=%d", fixture.name, arm, len(got), err, len(fixture.want))
						}
						incrementalBenchSink = got
					}
				})
			}
		}
	}
}

type incrementalFixtureIDs struct {
	byte0            int
	hello            int
	spaceWorld       int
	bang             int
	ab               int
	overwrite5       int
	spaces512        int
	emojiTailAndLong int
	long8192         int
	specialStart     int
	specialSep       int
	specialEnd       int
	specialShort     int
	missing          int
	midInvalidRune   int
}

func newIncrementalBufferFixture(tb testing.TB) (*Tokenizer, incrementalFixtureIDs) {
	tb.Helper()
	var ids incrementalFixtureIDs
	tokens := make([]string, 0, 272)
	for i := 0; i < 256; i++ {
		tokens = append(tokens, byteLevelPiece(byte(i)))
	}
	add := func(piece string) int {
		id := len(tokens)
		tokens = append(tokens, piece)
		return id
	}
	ids.hello = add(byteLevelPiece([]byte("Hello")...))
	ids.spaceWorld = add(byteLevelPiece([]byte(" world")...))
	ids.bang = add(byteLevelPiece('!'))
	ids.ab = add(byteLevelPiece('a', 'b'))
	ids.overwrite5 = add(byteLevelPiece([]byte("ZZZZZ")...))
	ids.spaces512 = add(byteLevelPiece([]byte(strings.Repeat(" ", 512))...))
	emojiTail := append([]byte{0x98, 0x80}, []byte(strings.Repeat("x", 4096))...)
	ids.emojiTailAndLong = add(byteLevelPiece(emojiTail...))
	ids.long8192 = add(byteLevelPiece([]byte(strings.Repeat("x", 8192))...))
	ids.specialStart = add("<|start|>")
	ids.specialSep = add("<|sep|>")
	ids.specialEnd = add("<|end|>")
	ids.specialShort = add("<x>")
	ids.missing = add("")
	ids.midInvalidRune = add("a\u1234")

	special := map[int]string{
		ids.specialStart: "<|start|>",
		ids.specialSep:   "<|sep|>",
		ids.specialEnd:   "<|end|>",
		ids.specialShort: "<x>",
	}
	return &Tokenizer{
		idToToken: tokens,
		tokenToID: map[string]int{},
		special:   special,
		split:     preTokenizeByteLevel,
	}, ids
}

func newMetaspaceIncrementalFixture(t *testing.T) *Tokenizer {
	t.Helper()
	space := string(metaspaceRune)
	tokens := []string{"a", space + "hello", space + space, "<0xE2>", "<0x82>", "<0xAC>", "<bos>"}
	tok, err := FromGGML(tokens, []string{space + " " + space}, []int32{1, 1, 1, 6, 6, 6, 3}, "gemma4")
	if err != nil {
		t.Fatalf("FromGGML: %v", err)
	}
	return tok
}

func assertIncrementalOracleSteps(t *testing.T, tok *Tokenizer, stream []int, wantDeltas []string, wantTail, wantJoined string) {
	t.Helper()
	if len(stream) != len(wantDeltas) {
		t.Fatalf("stream len=%d != wantDeltas len=%d", len(stream), len(wantDeltas))
	}
	dec := tok.NewIncrementalDecoder()
	ref := newTemporaryIncrementalReference(tok)
	var gotJoined strings.Builder
	for i, id := range stream {
		got, err := dec.Push(id)
		refGot, refErr := ref.Push(id)
		if (err != nil) != (refErr != nil) || (err != nil && err.Error() != refErr.Error()) {
			t.Fatalf("step %d Push(%d) err=%v, refErr=%v", i, id, err, refErr)
		}
		if err != nil {
			t.Fatalf("step %d Push(%d) unexpected err: %v", i, id, err)
		}
		if got != refGot || got != wantDeltas[i] {
			t.Fatalf("step %d Push(%d) delta=%q ref=%q want=%q", i, id, got, refGot, wantDeltas[i])
		}
		gotJoined.WriteString(got)
	}
	tail, err := dec.Finalize()
	refTail, refErr := ref.Finalize()
	if err != nil || refErr != nil || tail != refTail || tail != wantTail {
		t.Fatalf("Finalize tail=%q err=%v; ref=%q refErr=%v; want=%q", tail, err, refTail, refErr, wantTail)
	}
	gotJoined.WriteString(tail)
	if gotJoined.String() != wantJoined {
		t.Fatalf("joined=%q, want %q", gotJoined.String(), wantJoined)
	}
}

func assertErrorPreservesPrefix(t *testing.T, tok *Tokenizer, prefixID, badID, nextID int, wantNextDelta string) {
	t.Helper()
	dec := tok.NewIncrementalDecoder()
	ref := newTemporaryIncrementalReference(tok)
	if d, err := dec.Push(prefixID); err != nil || d != "" {
		t.Fatalf("prefix Push(%d) = %q, %v; want empty delta", prefixID, d, err)
	}
	_, _ = ref.Push(prefixID)

	gotDelta, gotErr := dec.Push(badID)
	refDelta, refErr := ref.Push(badID)
	if gotErr == nil || refErr == nil || gotErr.Error() != refErr.Error() || gotDelta != "" || refDelta != "" {
		t.Fatalf("bad Push(%d): got=(%q,%v) ref=(%q,%v)", badID, gotDelta, gotErr, refDelta, refErr)
	}

	nextDelta, err := dec.Push(nextID)
	refNext, refNextErr := ref.Push(nextID)
	if err != nil || refNextErr != nil || nextDelta != refNext || nextDelta != wantNextDelta {
		t.Fatalf("post-error Push(%d): got=(%q,%v) ref=(%q,%v) want=%q", nextID, nextDelta, err, refNext, refNextErr, wantNextDelta)
	}
}

func runReusableIncrementalStream(tok *Tokenizer, ids []int) (string, error) {
	dec := tok.NewIncrementalDecoder()
	var out strings.Builder
	for _, id := range ids {
		delta, err := dec.Push(id)
		if err != nil {
			return "", err
		}
		out.WriteString(delta)
	}
	tail, err := dec.Finalize()
	if err != nil {
		return "", err
	}
	out.WriteString(tail)
	return out.String(), nil
}

func runTemporaryIncrementalStream(tok *Tokenizer, ids []int) (string, error) {
	dec := newTemporaryIncrementalReference(tok)
	var out strings.Builder
	for _, id := range ids {
		delta, err := dec.Push(id)
		if err != nil {
			return "", err
		}
		out.WriteString(delta)
	}
	tail, err := dec.Finalize()
	if err != nil {
		return "", err
	}
	out.WriteString(tail)
	return out.String(), nil
}

// temporaryIncrementalReference retains the exact pre-reuse temporary-buffer
// Push/decodeToken implementation as the streaming semantics and allocation oracle.
type temporaryIncrementalReference struct {
	tok     *Tokenizer
	pending []byte
}

func newTemporaryIncrementalReference(tok *Tokenizer) *temporaryIncrementalReference {
	return &temporaryIncrementalReference{tok: tok}
}

func (d *temporaryIncrementalReference) Push(id int) (string, error) {
	if d == nil || d.tok == nil {
		return "", fmt.Errorf("tokenizer: nil incremental decoder")
	}
	decoded, err := temporaryDecodeTokenReference(d.tok, id)
	if err != nil {
		return "", err
	}
	if decoded.isSpecial {
		return d.flushAll() + decoded.special, nil
	}
	d.pending = append(d.pending, decoded.bytes...)
	return d.flushReady(), nil
}

func (d *temporaryIncrementalReference) Finalize() (string, error) {
	if d == nil || d.tok == nil {
		return "", fmt.Errorf("tokenizer: nil incremental decoder")
	}
	return d.flushAll(), nil
}

func (d *temporaryIncrementalReference) flushReady() string {
	n := readyUTF8PrefixLen(d.pending)
	if n == 0 {
		return ""
	}
	delta := string(d.pending[:n])
	copy(d.pending, d.pending[n:])
	d.pending = d.pending[:len(d.pending)-n]
	return delta
}

func (d *temporaryIncrementalReference) flushAll() string {
	if len(d.pending) == 0 {
		return ""
	}
	delta := string(d.pending)
	d.pending = d.pending[:0]
	return delta
}

func temporaryDecodeTokenReference(t *Tokenizer, id int) (decodedToken, error) {
	if t.spm != nil {
		if id < 0 || id >= len(t.idToToken) {
			return decodedToken{}, fmt.Errorf("tokenizer: SPM id %d out of range", id)
		}
		piece := t.idToToken[id]
		switch t.spm.types[id] {
		case spmUnknown, spmControl, spmUserDefined:
			return decodedToken{special: piece, isSpecial: true}, nil
		case spmNormal:
			return decodedToken{bytes: []byte(strings.ReplaceAll(piece, string(metaspaceRune), " "))}, nil
		case spmByte:
			b, _ := byteFallback(piece)
			return decodedToken{bytes: []byte{b}}, nil
		default:
			return decodedToken{}, fmt.Errorf("tokenizer: SPM id %d is not emittable", id)
		}
	}
	if id < 0 || id >= len(t.idToToken) {
		return decodedToken{}, fmt.Errorf("tokenizer: id %d out of range", id)
	}
	piece := t.idToToken[id]
	if piece == "" {
		return decodedToken{}, fmt.Errorf("tokenizer: missing token for id %d", id)
	}
	if special, ok := t.special[id]; ok {
		return decodedToken{special: special, isSpecial: true}, nil
	}
	if t.metaspace {
		if b, ok := byteFallback(piece); ok {
			return decodedToken{bytes: []byte{b}}, nil
		}
		return decodedToken{bytes: []byte(strings.ReplaceAll(piece, string(metaspaceRune), " "))}, nil
	}
	out := make([]byte, 0, len(piece))
	for _, r := range piece {
		b, ok := byteLevelDecode[r]
		if !ok {
			return decodedToken{}, fmt.Errorf("tokenizer: token %q contains non-ByteLevel rune %U", piece, r)
		}
		out = append(out, b)
	}
	return decodedToken{bytes: out}, nil
}
