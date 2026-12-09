package tokenizer

import (
	"reflect"
	"testing"
)

func TestMatchQwenAtBytesCombiningMarks(t *testing.T) {
	cases := []struct {
		name string
		in   string
		want []string
	}{
		{
			name: "decomposed_acute",
			in:   "e\u0301",
			want: []string{"e\u0301"},
		},
		{
			name: "decomposed_word_and_contraction",
			in:   "cafe\u0301's",
			want: []string{"cafe\u0301", "'s"},
		},
		{
			name: "space_prefixed_decomposed_word",
			in:   " A\u0301b",
			want: []string{" A\u0301b"},
		},
		{
			name: "multiple_combining_marks",
			in:   "a\u0300\u0301",
			want: []string{"a\u0300\u0301"},
		},
		{
			name: "standalone_combining_mark",
			in:   "\u0301",
			want: []string{"\u0301"},
		},
		{
			name: "space_plus_combining_mark",
			in:   " \u0301",
			want: []string{" \u0301"},
		},
		{
			name: "leading_combining_mark_before_letter",
			in:   "\u0301a",
			want: []string{"\u0301a"},
		},
		{
			name: "devanagari_spacing_and_nonspacing_marks",
			in:   "\u0939\u093f\u0928\u094d\u0926\u0940",
			want: []string{"\u0939\u093f\u0928\u094d\u0926\u0940"},
		},
		{
			name: "enclosing_mark",
			in:   "a\u20dd",
			want: []string{"a\u20dd"},
		},
		{
			name: "single_punct_attaches_to_mark",
			in:   "!\u0301",
			want: []string{"!\u0301"},
		},
		{
			name: "multi_punct_splits_before_mark",
			in:   "!!\u0301a",
			want: []string{"!!", "\u0301a"},
		},
		{
			name: "newline_and_digit_before_mark",
			in:   "\n\u03011\u0301",
			want: []string{"\n", "\u0301", "1", "\u0301"},
		},
		{
			name: "mixed_sentence",
			in:   "e\u0301 A\u0301 A\u0301b \u0301 a\u0300\u0301 cafe\u0301's",
			want: []string{"e\u0301", " A\u0301", " A\u0301b", " \u0301", " a\u0300\u0301", " cafe\u0301", "'s"},
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			gotStream, err := collectPieces(forEachPieceQwen, tc.in)
			if err != nil {
				t.Fatalf("forEachPieceQwen(%q): %v", tc.in, err)
			}
			if !reflect.DeepEqual(gotStream, tc.want) {
				t.Fatalf("forEachPieceQwen(%q) = %q, want %q", tc.in, gotStream, tc.want)
			}
			gotSlice := preTokenizeQwen(tc.in)
			if !reflect.DeepEqual(gotSlice, tc.want) {
				t.Fatalf("preTokenizeQwen(%q) = %q, want %q", tc.in, gotSlice, tc.want)
			}
		})
	}
}
