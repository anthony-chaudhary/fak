package ggufload

import "testing"

// fak-test:runtime fast est=1ms lane=default
func TestGGMLPreForArchRemapsInkling2GPT4O(t *testing.T) {
	cases := []struct {
		name, pre, arch, want string
	}{
		{"inkling2 declares gpt-4o", "gpt-4o", "inkling2", "inkling2"},
		{"case-insensitive", "GPT-4o", "Inkling2", "inkling2"},
		{"other arch keeps gpt-4o", "gpt-4o", "gpt-oss", "gpt-4o"},
		{"inkling2 native hint unchanged", "inkling2", "inkling2", "inkling2"},
		{"qwen hint unchanged", "qwen35", "qwen35", "qwen35"},
	}
	for _, tc := range cases {
		if got := ggmlPreForArch(tc.pre, tc.arch); got != tc.want {
			t.Errorf("%s: ggmlPreForArch(%q,%q)=%q want %q", tc.name, tc.pre, tc.arch, got, tc.want)
		}
	}
}
