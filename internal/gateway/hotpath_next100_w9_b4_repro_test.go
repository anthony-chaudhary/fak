package gateway

import (
	"testing"
	"unicode/utf8"
)

func TestHotPathNext100Bug88_CommonPrefixLenUTF8Split(t *testing.T) {
	cases := []struct {
		name     string
		streamed string
		cleaned  string
		wantPref int
		wantRem  string
	}{
		{
			name:     "two_byte_rune_divergence",
			streamed: "\u00e9",
			cleaned:  "\u00e8",
			wantPref: 0,
			wantRem:  "\u00e8",
		},
		{
			name:     "prefixed_two_byte_rune_divergence",
			streamed: "caf\u00e9",
			cleaned:  "caf\u00e8",
			wantPref: 3,
			wantRem:  "\u00e8",
		},
		{
			name:     "three_byte_rune_divergence_second_byte",
			streamed: "\u754c",
			cleaned:  "\u7537",
			wantPref: 0,
			wantRem:  "\u7537",
		},
		{
			name:     "three_byte_rune_divergence_third_byte",
			streamed: "\u20ac",
			cleaned:  "\u20b9",
			wantPref: 0,
			wantRem:  "\u20b9",
		},
		{
			name:     "four_byte_rune_divergence_fourth_byte",
			streamed: "ok \U0001f44d",
			cleaned:  "ok \U0001f44e",
			wantPref: 3,
			wantRem:  "\U0001f44e",
		},
		{
			name:     "shared_multibyte_prefix_then_four_byte_divergence",
			streamed: "a\u00e9\U0001f44d",
			cleaned:  "a\u00e9\U0001f44e",
			wantPref: 3,
			wantRem:  "\U0001f44e",
		},
		{
			name:     "truncated_prefix_vs_complete_rune",
			streamed: "ab\xc3foo",
			cleaned:  "ab\u00e9",
			wantPref: 2,
			wantRem:  "\u00e9",
		},
		{
			name:     "complete_rune_plus_invalid_byte_divergence",
			streamed: "a\u00e9x",
			cleaned:  "a\u00e9\x80",
			wantPref: 3,
			wantRem:  "\x80",
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if gotPref := commonPrefixLen(tc.streamed, tc.cleaned); gotPref != tc.wantPref {
				t.Fatalf("commonPrefixLen(%q, %q) = %d, want %d", tc.streamed, tc.cleaned, gotPref, tc.wantPref)
			}
			gotRem := liftRemainder(tc.streamed, tc.cleaned)
			if gotRem != tc.wantRem {
				t.Fatalf("liftRemainder(%q, %q) = %q (%x), want %q (%x)", tc.streamed, tc.cleaned, gotRem, []byte(gotRem), tc.wantRem, []byte(tc.wantRem))
			}
			if utf8.ValidString(tc.cleaned) && !utf8.ValidString(gotRem) {
				t.Fatalf("liftRemainder(%q, %q) emitted invalid UTF-8 %x", tc.streamed, tc.cleaned, []byte(gotRem))
			}
		})
	}
}
