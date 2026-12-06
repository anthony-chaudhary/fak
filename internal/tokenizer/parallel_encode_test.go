package tokenizer

import (
	"fmt"
	"reflect"
	"strings"
	"sync"
	"testing"
)

func encodeSerialReference(t *Tokenizer, text string) ([]int, error) {
	if t.spm != nil {
		return t.EncodeSPM(text, false, true)
	}
	if t.mergeRank == nil {
		return nil, ErrEncodeUnsupported
	}
	var ids []int
	end := len(text)
	if end > 0 {
		ids = make([]int, 0, end/3+8)
	}
	for run, search := 0, 0; run < end || search < end; {
		match, found := t.nextAddedMatch(text, run, search, end)
		chunk := text[run:end]
		if found {
			chunk = text[run:match.start]
		}
		if chunk != "" {
			var err error
			ids, err = t.appendOrdinarySerial(ids, chunk, nil)
			if err != nil {
				return nil, err
			}
		}
		if !found {
			break
		}
		ids = append(ids, match.id)
		run, search = match.end, match.next
	}
	return ids, nil
}

// fak-test:runtime fast est=200ms lane=default
func TestParallelEncodeParitySizesAndAddedTokens(t *testing.T) {
	tok := bigOBenchBuildQwenTokenizer(t, 256)
	sizes := []int{16384, 65536, 262144}
	for _, sz := range sizes {
		t.Run(fmt.Sprintf("plain_%d", sz), func(t *testing.T) {
			input := bigOBenchGoProseText(sz)
			want, err := encodeSerialReference(tok, input)
			if err != nil {
				t.Fatalf("serial: %v", err)
			}
			got, err := tok.Encode(input)
			if err != nil {
				t.Fatalf("Encode: %v", err)
			}
			if !reflect.DeepEqual(got, want) {
				t.Fatalf("plain %d parity mismatch: got len=%d want len=%d", sz, len(got), len(want))
			}
		})
		t.Run(fmt.Sprintf("added_%d", sz), func(t *testing.T) {
			input := bigOBenchPeriodicSpecialText(sz, 256, 512)
			want, err := encodeSerialReference(tok, input)
			if err != nil {
				t.Fatalf("serial: %v", err)
			}
			got, err := tok.Encode(input)
			if err != nil {
				t.Fatalf("Encode: %v", err)
			}
			if !reflect.DeepEqual(got, want) {
				t.Fatalf("added %d parity mismatch: got len=%d want len=%d", sz, len(got), len(want))
			}
		})
		t.Run(fmt.Sprintf("singleline_%d", sz), func(t *testing.T) {
			input := strings.ReplaceAll(bigOBenchGoProseText(sz), "\n", " ")
			want, err := encodeSerialReference(tok, input)
			if err != nil {
				t.Fatalf("serial: %v", err)
			}
			got, err := tok.Encode(input)
			if err != nil {
				t.Fatalf("Encode: %v", err)
			}
			if !reflect.DeepEqual(got, want) {
				t.Fatalf("singleline %d parity mismatch: got len=%d want len=%d", sz, len(got), len(want))
			}
		})
	}
}

// fak-test:runtime fast est=200ms lane=default
func TestParallelEncodeParityPreTokenizers(t *testing.T) {
	input := bigOBenchMixedUnicodeText(65536)
	families := []struct {
		name string
		tok  *Tokenizer
	}{
		{"qwen", bigOBenchBuildQwenTokenizer(t, 64)},
		{"deepseek-v3", bigOBenchBuildGGMLTokenizer(t, "deepseek-v3")},
		{"inkling2", bigOBenchBuildGGMLTokenizer(t, "inkling2")},
		{"glm4", bigOBenchBuildGGMLTokenizer(t, "chatglm-bpe")},
		{"smollm", bigOBenchBuildGGMLTokenizer(t, "smollm")},
	}
	for _, fam := range families {
		t.Run(fam.name, func(t *testing.T) {
			want, err := encodeSerialReference(fam.tok, input)
			if err != nil {
				t.Fatalf("serial: %v", err)
			}
			got, err := fam.tok.Encode(input)
			if err != nil {
				t.Fatalf("Encode: %v", err)
			}
			if !reflect.DeepEqual(got, want) {
				t.Fatalf("%s parity mismatch: got len=%d want len=%d", fam.name, len(got), len(want))
			}
		})
	}
}

// fak-test:runtime fast est=100ms lane=default
func TestParallelEncodeSegmentsParity(t *testing.T) {
	tok := bigOBenchBuildQwenTokenizer(t, 64)
	body := bigOBenchGoProseText(40960)
	segs := []Segment{
		{Text: "<|tok_0001|>", Trusted: true},
		{Text: body, Trusted: false},
		{Text: "<|tok_0002|>", Trusted: true},
		{Text: body, Trusted: false},
	}
	got, err := tok.EncodeSegments(segs)
	if err != nil {
		t.Fatalf("EncodeSegments: %v", err)
	}
	addedCheck := tok.getAddedMatcher().isAddedID
	var want []int
	tok1, err := tok.Encode("<|tok_0001|>")
	if err != nil {
		t.Fatal(err)
	}
	tok2, err := tok.Encode("<|tok_0002|>")
	if err != nil {
		t.Fatal(err)
	}
	want = append(want, tok1...)
	want, err = tok.appendOrdinarySerial(want, body, addedCheck)
	if err != nil {
		t.Fatal(err)
	}
	want = append(want, tok2...)
	want, err = tok.appendOrdinarySerial(want, body, addedCheck)
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("EncodeSegments parity mismatch: got len=%d want len=%d", len(got), len(want))
	}
}

// fak-test:runtime fast est=150ms lane=default
func TestParallelEncodeConcurrentRaceFree(t *testing.T) {
	tok := bigOBenchBuildQwenTokenizer(t, 128)
	plain := bigOBenchGoProseText(49152)
	withAdded := bigOBenchPeriodicSpecialText(49152, 128, 512)
	wantPlain, err := encodeSerialReference(tok, plain)
	if err != nil {
		t.Fatal(err)
	}
	wantAdded, err := encodeSerialReference(tok, withAdded)
	if err != nil {
		t.Fatal(err)
	}
	var wg sync.WaitGroup
	for g := 0; g < 4; g++ {
		wg.Add(1)
		go func(id int) {
			defer wg.Done()
			for i := 0; i < 4; i++ {
				if (id+i)%2 == 0 {
					got, err := tok.Encode(plain)
					if err != nil || !reflect.DeepEqual(got, wantPlain) {
						t.Errorf("concurrent plain mismatch: err=%v", err)
						return
					}
				} else {
					got, err := tok.Encode(withAdded)
					if err != nil || !reflect.DeepEqual(got, wantAdded) {
						t.Errorf("concurrent added mismatch: err=%v", err)
						return
					}
				}
			}
		}(g)
	}
	wg.Wait()
}

func BenchmarkParallelEncode(b *testing.B) {
	tok := bigOBenchBuildQwenTokenizer(b, 256)
	for _, tc := range []struct {
		name  string
		input string
	}{
		{"64KB_plain", bigOBenchGoProseText(65536)},
		{"256KB_plain", bigOBenchGoProseText(262144)},
		{"64KB_added", bigOBenchPeriodicSpecialText(65536, 256, 512)},
	} {
		ids, err := tok.Encode(tc.input)
		if err != nil || len(ids) == 0 {
			b.Fatalf("%s warmup: %v", tc.name, err)
		}
		b.Run(tc.name, func(b *testing.B) {
			b.SetBytes(int64(len(tc.input)))
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				got, err := tok.Encode(tc.input)
				if err != nil || len(got) == 0 {
					b.Fatal(err)
				}
			}
		})
	}
}
