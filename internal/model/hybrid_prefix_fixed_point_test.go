package model_test

import (
	"testing"

	"github.com/anthony-chaudhary/fak/internal/model"
	"github.com/anthony-chaudhary/fak/internal/radixkv"
)

type groupClamp func(candidate int) int

func assertClampWellFormed(t *testing.T, name string, g groupClamp, max int) {
	t.Helper()
	if got := g(0); got != 0 {
		t.Fatalf("%s: clamp(0) = %d, want 0", name, got)
	}
	prev := 0
	for c := 1; c <= max; c++ {
		got := g(c)
		if got > c {
			t.Fatalf("%s: clamp(%d) = %d > candidate", name, c, got)
		}
		if got < prev {
			t.Fatalf("%s: clamp not monotone: clamp(%d)=%d < clamp(%d)=%d", name, c, got, c-1, prev)
		}
		prev = got
	}
}

func jointlyValid(groups []groupClamp, L int) bool {
	for _, g := range groups {
		if g(L) != L {
			return false
		}
	}
	return true
}

func naiveSinglePassMin(groups []groupClamp, candidate int) int {
	best := candidate
	for _, g := range groups {
		if c := g(candidate); c < best {
			best = c
		}
	}
	return best
}

func fixedPointNarrow(groups []groupClamp, candidate int) (int, int) {
	cur := candidate
	narrowings := 0
	for {
		next := cur
		for _, g := range groups {
			if c := g(cur); c < next {
				next = c
			}
		}
		if next == cur {
			return cur, narrowings
		}
		cur = next
		narrowings++
	}
}

func productionGroupHit(groups []groupClamp, narrowingTurns *int) func(group, candidate int) int {
	return func(gi, candidate int) int {
		ans := groups[gi](candidate)
		if ans > candidate {
			ans = candidate
		}
		if ans < candidate {
			*narrowingTurns++
		}
		return ans
	}
}

func windowBandGroup(lo, hi, w int) groupClamp {
	top := hi + 1   // largest L with span end L-1 <= hi
	floor := lo + w // smallest L with span start L-w >= lo
	return func(candidate int) int {
		if candidate <= 0 {
			return 0
		}
		if candidate > top {
			candidate = top
		}
		if candidate < floor {
			return 0
		}
		return candidate
	}
}

func alignBlockGroup(tree *model.AlignRadixTree, toks []int) groupClamp {
	return func(candidate int) int {
		if candidate <= 0 {
			return 0
		}
		if candidate > len(toks) {
			candidate = len(toks)
		}
		_, matched, _ := tree.MatchLongestPrefix(toks[:candidate])
		return matched
	}
}

func TestHybridPrefixFixedPointJointValidity(t *testing.T) {
	const (
		l0      = 40 // structural candidate: the shared structure sees 40 tokens
		blockSz = 4  // dense group's restoration lattice (whole blocks only)
		wLo     = 17 // window group's trimmed row span [17, 38]
		wHi     = 38
		winW    = 16 // window width
	)

	toks := make([]int, l0)
	for i := range toks {
		toks[i] = 1000 + i*7
	}
	slabs := make([]*model.RecurrentStateSlab, l0/blockSz)
	for b := range slabs {
		slabs[b] = model.NewRecurrentStateSlab(b, blockSz, toks[b*blockSz:(b+1)*blockSz], nil)
	}
	tree := model.NewAlignRadixTree(blockSz)
	if err := tree.InsertSequence(toks, slabs); err != nil {
		t.Fatalf("InsertSequence: %v", err)
	}

	grpA := windowBandGroup(wLo, wHi, winW)
	grpB := alignBlockGroup(tree, toks)
	groups := []groupClamp{grpA, grpB}

	assertClampWellFormed(t, "window-band", grpA, l0)
	assertClampWellFormed(t, "align-block", grpB, l0)

	if got := grpB(32); got != 32 {
		t.Fatalf("setup: dense group must accept 32, clamp gave %d", got)
	}
	if got := grpA(32); got != 0 {
		t.Fatalf("setup: window band must invalidate 32, clamp gave %d", got)
	}

	t.Run("naive-single-pass-min-is-not-jointly-valid", func(t *testing.T) {
		naive := naiveSinglePassMin(groups, l0)
		if naive != 39 {
			t.Fatalf("naive single-pass min = %d, want 39 (A's clamp wins round 1)", naive)
		}
		if jointlyValid(groups, naive) {
			t.Fatal("fixture broken: naive answer unexpectedly jointly valid")
		}
		if _, m, _ := tree.MatchLongestPrefix(toks[:naive]); m != naive {
			t.Logf("characterized gap: naive answer %d is not jointly valid — the dense "+
				"group's real matcher restores only %d of it", naive, m)
		}
	})

	t.Run("production-matcher-reaches-the-fixed-point", func(t *testing.T) {
		turns := 0
		fp := radixkv.LongestJointPrefixHit(l0, len(groups), productionGroupHit(groups, &turns))
		if fp != 36 {
			t.Fatalf("production fixed point = %d, want 36", fp)
		}
		if turns < 2 {
			t.Fatalf("production narrowing settled in %d turn(s); the fixture needs >= 2 to distinguish the policies", turns)
		}
		if !jointlyValid(groups, fp) {
			t.Fatalf("fixed point %d is not jointly valid", fp)
		}
		if _, m, _ := tree.MatchLongestPrefix(toks[:fp]); m != fp {
			t.Fatalf("fixed point %d not served by dense group: matcher restores %d", fp, m)
		}
		for L := fp + 1; L <= l0; L++ {
			if jointlyValid(groups, L) {
				t.Fatalf("maximality broken: %d > fixed point %d is jointly valid", L, fp)
			}
		}
	})

	t.Run("reference-oracle-agrees-with-production", func(t *testing.T) {
		fpRef, rounds := fixedPointNarrow(groups, l0)
		turns := 0
		fpProd := radixkv.LongestJointPrefixHit(l0, len(groups), productionGroupHit(groups, &turns))
		if fpRef != fpProd {
			t.Fatalf("reference %d diverged from production %d", fpRef, fpProd)
		}
		if rounds < 2 || turns < 2 {
			t.Fatalf("settled too fast: ref=%d round(s), prod=%d turn(s); the fixture needs >= 2 each to distinguish the policies", rounds, turns)
		}
	})

	t.Run("downward-closed-groups-agree-in-one-round", func(t *testing.T) {
		capAt := func(n int) groupClamp {
			return func(c int) int {
				if c < n {
					return c
				}
				return n
			}
		}
		gs := []groupClamp{capAt(30), capAt(24)}
		naive := naiveSinglePassMin(gs, l0)
		fp, rounds := fixedPointNarrow(gs, l0)
		turns := 0
		fpProd := radixkv.LongestJointPrefixHit(l0, len(gs), productionGroupHit(gs, &turns))
		if naive != 24 || fp != 24 || fpProd != 24 {
			t.Fatalf("control: naive=%d ref=%d prod=%d, want 24/24/24", naive, fp, fpProd)
		}
		if rounds != 1 {
			t.Fatalf("control: downward-closed groups settled in %d reference rounds, want 1", rounds)
		}
	})

	t.Run("total-disagreement-settles-at-zero", func(t *testing.T) {
		tree16 := model.NewAlignRadixTree(16)
		slabs16 := make([]*model.RecurrentStateSlab, 40/16)
		for b := range slabs16 {
			slabs16[b] = model.NewRecurrentStateSlab(b, 16, toks[b*16:(b+1)*16], nil)
		}
		if err := tree16.InsertSequence(toks, slabs16); err != nil {
			t.Fatalf("InsertSequence(16): %v", err)
		}
		gs := []groupClamp{grpA, alignBlockGroup(tree16, toks)}
		assertClampWellFormed(t, "align-block-16", gs[1], l0)

		naive := naiveSinglePassMin(gs, l0)
		if naive != 32 {
			t.Fatalf("naive single-pass min = %d, want 32 (B's clamp wins round 1)", naive)
		}
		if jointlyValid(gs, naive) {
			t.Fatal("fixture broken: naive answer unexpectedly jointly valid")
		}
		turns := 0
		fpProd := radixkv.LongestJointPrefixHit(l0, len(gs), productionGroupHit(gs, &turns))
		fp, rounds := fixedPointNarrow(gs, l0)
		if fpProd != 0 || fp != 0 {
			t.Fatalf("fixed points: prod=%d ref=%d, want 0/0 (no positive jointly valid length)", fpProd, fp)
		}
		if turns < 2 || rounds < 2 {
			t.Fatalf("settled too fast: prod=%d turn(s), ref=%d round(s), want >= 2 each", turns, rounds)
		}
	})
}
