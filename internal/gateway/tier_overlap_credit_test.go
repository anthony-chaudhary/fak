package gateway

import (
	"math"
	"testing"
)

func TestTierWeightedOverlapCreditMonotone(t *testing.T) {
	w := DefaultTierWeights()

	prev := -1.0
	for _, blocks := range []int{0, 1, 2, 5, 10, 50, 100} {
		got := TierWeightedOverlapCredit(w, []TierHeldOverlap{{Tier: TierDevice, Blocks: blocks}})
		if got < prev {
			t.Fatalf("credit must be monotone non-decreasing in overlap: blocks=%d got=%g prev=%g", blocks, got, prev)
		}
		prev = got
	}

	short := TierWeightedOverlapCredit(w, []TierHeldOverlap{{Tier: TierHost, Blocks: 3}})
	long := TierWeightedOverlapCredit(w, []TierHeldOverlap{{Tier: TierHost, Blocks: 30}})
	if !(long > short) {
		t.Fatalf("longer overlap must earn more credit: short=%g long=%g", short, long)
	}
}

func TestTierWeightedOverlapCreditFasterTierWins(t *testing.T) {
	w := DefaultTierWeights()
	const blocks = 20

	device := TierWeightedOverlapCredit(w, []TierHeldOverlap{{Tier: TierDevice, Blocks: blocks}})
	host := TierWeightedOverlapCredit(w, []TierHeldOverlap{{Tier: TierHost, Blocks: blocks}})
	shared := TierWeightedOverlapCredit(w, []TierHeldOverlap{{Tier: TierShared, Blocks: blocks}})
	disk := TierWeightedOverlapCredit(w, []TierHeldOverlap{{Tier: TierDisk, Blocks: blocks}})

	if !(device > host && host > shared && shared > disk) {
		t.Fatalf("faster tier must earn more credit for equal length: device=%g host=%g shared=%g disk=%g",
			device, host, shared, disk)
	}

	creditA := TierWeightedOverlapCredit(w, []TierHeldOverlap{{Tier: TierDisk, Blocks: 20}})
	creditB := TierWeightedOverlapCredit(w, []TierHeldOverlap{{Tier: TierDevice, Blocks: 8}})
	const equalLoad = 3
	scoreA := ScoreWithTierWeightedOverlap(creditA, equalLoad)
	scoreB := ScoreWithTierWeightedOverlap(creditB, equalLoad)
	if !(scoreB > scoreA) {
		t.Fatalf("shorter on-device overlap must outscore longer on-disk overlap at equal load: A=%g B=%g", scoreA, scoreB)
	}

	if !(20 > 8) {
		t.Fatal("sanity: worker A holds the longer raw prefix")
	}
}

func TestTierWeightedOverlapCreditMultiTier(t *testing.T) {
	w := DefaultTierWeights()
	held := []TierHeldOverlap{
		{Tier: TierDevice, Blocks: 4}, // 4 * 1.0  = 4.0
		{Tier: TierHost, Blocks: 4},   // 4 * 0.75 = 3.0
		{Tier: TierDisk, Blocks: 4},   // 4 * 0.25 = 1.0
	}
	want := 4.0 + 3.0 + 1.0
	if got := TierWeightedOverlapCredit(w, held); math.Abs(got-want) > 1e-9 {
		t.Fatalf("multi-tier credit: got %g want %g", got, want)
	}
}

func TestTierWeightedOverlapCreditZero(t *testing.T) {
	w := DefaultTierWeights()
	if got := TierWeightedOverlapCredit(w, nil); got != 0 {
		t.Fatalf("empty held list must earn 0 credit, got %g", got)
	}
	if got := TierWeightedOverlapCredit(w, []TierHeldOverlap{{Tier: TierDevice, Blocks: 0}}); got != 0 {
		t.Fatalf("zero-block run must earn 0 credit, got %g", got)
	}
	if got := ScoreWithTierWeightedOverlap(0, 5); got != 0 {
		t.Fatalf("zero credit must score 0, got %g", got)
	}
}

func TestTierWeightedOverlapCreditFailsClosed(t *testing.T) {
	held := []TierHeldOverlap{{Tier: TierDevice, Blocks: 10}}

	bad := []struct {
		name string
		w    TierWeights
	}{
		{"negative device", TierWeights{Device: -1, Host: 0.75, Shared: 0.5, Disk: 0.25}},
		{"negative disk", TierWeights{Device: 1, Host: 0.75, Shared: 0.5, Disk: -0.25}},
		{"NaN host", TierWeights{Device: 1, Host: math.NaN(), Shared: 0.5, Disk: 0.25}},
		{"Inf shared", TierWeights{Device: 1, Host: 0.75, Shared: math.Inf(1), Disk: 0.25}},
	}
	for _, c := range bad {
		if got := TierWeightedOverlapCredit(c.w, held); got != 0 {
			t.Fatalf("%s: bad weight table must fail closed to 0 credit, got %g", c.name, got)
		}
	}

	unknown := TierWeightedOverlapCredit(DefaultTierWeights(), []TierHeldOverlap{{Tier: OverlapTier(99), Blocks: 10}})
	if unknown != 0 {
		t.Fatalf("unknown tier must contribute 0, got %g", unknown)
	}

	neg := TierWeightedOverlapCredit(DefaultTierWeights(), []TierHeldOverlap{{Tier: TierDevice, Blocks: -5}})
	if neg != 0 {
		t.Fatalf("negative block count must contribute 0, got %g", neg)
	}
}

func TestScoreWithTierWeightedOverlapComposes(t *testing.T) {
	credit := TierWeightedOverlapCredit(DefaultTierWeights(), []TierHeldOverlap{{Tier: TierDevice, Blocks: 12}})
	if credit != 12 {
		t.Fatalf("device-only credit should equal raw length: got %g want 12", credit)
	}

	if got := ScoreWithTierWeightedOverlap(credit, 0); got != credit {
		t.Fatalf("zero load must score the full credit: got %g want %g", got, credit)
	}

	light := ScoreWithTierWeightedOverlap(credit, 1)
	heavy := ScoreWithTierWeightedOverlap(credit, 9)
	if !(light > heavy) {
		t.Fatalf("higher load must discount the score: light=%g heavy=%g", light, heavy)
	}

	if got := ScoreWithTierWeightedOverlap(credit, -3); got != credit {
		t.Fatalf("negative load must clamp to 0: got %g want %g", got, credit)
	}

	if a, b := ScoreWithTierWeightedOverlap(credit, 4), ScoreWithTierWeightedOverlap(credit, 4); a != b {
		t.Fatalf("score must be pure: %g then %g", a, b)
	}
}

func TestTierOverlapCreditsMixedTierChainPerBlock(t *testing.T) {
	w := DefaultTierWeights()

	chain := []BlockTiers{
		{TierDevice},
		{TierDevice},
		{TierHost},
		{}, // miss: first break stops the scan
	}
	const want = 1.0 + 1.0 + 0.75
	if got := MixedTierChainCredit(w, chain); math.Abs(got-want) > 1e-9 {
		t.Fatalf("mixed-tier chain must score 1+1+0.75: got %g want %g", got, want)
	}

	brokenFirst := []BlockTiers{
		{},           // miss at block 0
		{TierDevice}, // held, but unreachable behind the break
		{TierDevice},
	}
	if got := MixedTierChainCredit(w, brokenFirst); got != 0 {
		t.Fatalf("chain starting with a miss must score 0: got %g", got)
	}

	dual := []BlockTiers{{TierDevice, TierHost}}
	if got := MixedTierChainCredit(w, dual); math.Abs(got-1.0) > 1e-9 {
		t.Fatalf("multi-tier-held block must take its best tier once: got %g want 1.0", got)
	}

	pastBreak := []BlockTiers{{TierDisk}, {}, {TierDevice}}
	if got := MixedTierChainCredit(w, pastBreak); math.Abs(got-0.25) > 1e-9 {
		t.Fatalf("only the pre-break block is credited: got %g want 0.25", got)
	}

	bad := TierWeights{Device: -1, Host: 0.75, Shared: 0.5, Disk: 0.25}
	if got := MixedTierChainCredit(bad, chain); got != 0 {
		t.Fatalf("bad weight table must fail closed to 0: got %g", got)
	}

	if got := MixedTierChainCredit(w, []BlockTiers{{TierHost, OverlapTier(99)}, {TierHost}}); math.Abs(got-1.5) > 1e-9 {
		t.Fatalf("unknown tags are ignored inside a held block: got %g want 1.5", got)
	}
	if got := MixedTierChainCredit(w, []BlockTiers{{OverlapTier(99)}, {TierDevice}}); got != 0 {
		t.Fatalf("block held only by unknown tiers must break the chain: got %g", got)
	}

	if got := MixedTierChainCredit(w, nil); got != 0 {
		t.Fatalf("empty chain must score 0: got %g", got)
	}
}
