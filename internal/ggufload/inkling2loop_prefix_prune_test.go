package ggufload

import "testing"

func TestInkling2PrefixPruneKeepsExactMatching(t *testing.T) {
	prompt := []int{1, 2, 3, 4, 5, 6}
	shorter := []int{1, 2, 3, 9}
	longer := []int{1, 2, 3, 4, 9}
	decoy := []int{8, 2, 3, 4, 5, 6}
	longest := []int{1, 2, 3, 4, 5, 9}
	for _, tc := range []struct {
		name  string
		from  int
		peers [][]int
		entry []int
		want  int
	}{
		{name: "later_match_extends_best", peers: [][]int{prompt, shorter, longer, decoy, longest}, want: 5},
		{name: "equal_tail_cannot_hide_earlier_mismatch", from: 3, peers: [][]int{prompt, decoy}},
		{name: "short_match_cannot_extend_cursor", from: 3, peers: [][]int{prompt, shorter}},
		{name: "new_prefix_beyond_cursor", from: 3, peers: [][]int{prompt, shorter, longer}, want: 4},
		{name: "exact_entry_suppresses_branch", peers: [][]int{prompt, longest}, entry: prompt[:5]},
		{name: "different_entry_cannot_suppress_branch", peers: [][]int{prompt, longest}, entry: decoy[:5], want: 5},
	} {
		t.Run(tc.name, func(t *testing.T) {
			store := inkling2PrefixStore{minTokens: 2}
			if tc.entry != nil {
				store.entries = []*ink2PrefixEntry{{tokens: tc.entry}}
			}
			if got := store.branch(prompt, tc.from, tc.peers, 0); got != tc.want {
				t.Fatalf("branch=%d want %d", got, tc.want)
			}
		})
	}
	if !inkling2HasPrefix(nil, nil) || !inkling2HasPrefix(prompt, prompt[:4]) || inkling2HasPrefix(prompt[:4], prompt) || inkling2HasPrefix(prompt, decoy) {
		t.Fatal("prefix contract violated")
	}
}

func BenchmarkInkling2PrefixBranchRetainedSet(b *testing.B) {
	const prefix, suffix, entries, peers = 4096, 8, 128, 32
	prompt := fakeInk2SharedPrompt(prefix, suffix, 900)
	st := inkling2PrefixStore{minTokens: 64}
	for row := range entries {
		st.entries = append(st.entries, &ink2PrefixEntry{tokens: fakeInk2SharedPrompt(prefix, suffix+1, row)})
	}
	prompts := [][]int{prompt}
	for row := range peers - 1 {
		prompts = append(prompts, fakeInk2SharedPrompt(prefix, suffix, row+entries))
	}
	if st.branch(prompt, prefix, prompts, 0) != 0 {
		b.Fatal("branch must be absent after the lookup cursor")
	}
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if st.branch(prompt, prefix, prompts, 0) != 0 {
			b.Fatal("branch must be absent after the lookup cursor")
		}
	}
}
