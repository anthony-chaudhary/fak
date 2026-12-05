package model

import (
	"math"
	"testing"
)

func tpRand(n int, seed uint64) []float32 {
	v := make([]float32, n)
	s := seed
	for i := range v {
		s = s*6364136223846793005 + 1442695040888963407
		v[i] = float32(int64(s>>40))/float32(1<<23) - 0.5
	}
	return v
}

func TestColumnParallelMatMulBitExact(t *testing.T) {
	cases := []struct{ out, in int }{
		{576, 576}, {192, 576}, {1536, 576}, {49152, 576}, {7, 3}, {1, 1}, {8, 64},
	}
	for _, c := range cases {
		w := tpRand(c.out*c.in, uint64(c.out*131+c.in))
		x := tpRand(c.in, 99)
		ref := matRows(w, x, c.out, c.in)
		for _, ranks := range []int{1, 2, 3, 4, 8} {
			if ranks > c.out {
				continue
			}
			plan, err := NewTPPlan(c.out, ranks)
			if err != nil {
				t.Fatalf("NewTPPlan(out=%d, ranks=%d): %v", c.out, ranks, err)
			}
			got, err := ColumnParallelMatMul(w, x, c.out, c.in, plan, LocalCollective{})
			if err != nil {
				t.Fatalf("ColumnParallelMatMul[%dx%d] ranks=%d: %v", c.out, c.in, ranks, err)
			}
			if len(got) != c.out {
				t.Fatalf("ColumnParallelMatMul len = %d, want %d", len(got), c.out)
			}
			for o := 0; o < c.out; o++ {
				if math.Float32bits(got[o]) != math.Float32bits(ref[o]) {
					t.Fatalf("ColumnParallelMatMul[%dx%d] ranks=%d o=%d: %v != monolith %v (NOT bit-identical)",
						c.out, c.in, ranks, o, got[o], ref[o])
				}
			}
		}
	}
}

func TestRowParallelMatMulMatchesShardReference(t *testing.T) {
	cases := []struct{ out, in int }{
		{576, 576}, {192, 1536}, {64, 4096}, {1, 4096}, {8, 7},
	}
	for _, c := range cases {
		w := tpRand(c.out*c.in, uint64(c.out*977+c.in))
		x := tpRand(c.in, 7)
		mono := matRows(w, x, c.out, c.in)
		for _, ranks := range []int{1, 2, 3, 4, 8} {
			if ranks > c.in {
				continue
			}
			plan, err := NewTPPlan(c.in, ranks)
			if err != nil {
				t.Fatalf("NewTPPlan(in=%d, ranks=%d): %v", c.in, ranks, err)
			}
			got, err := RowParallelMatMul(w, x, c.out, c.in, plan, LocalCollective{})
			if err != nil {
				t.Fatalf("RowParallelMatMul[%dx%d] ranks=%d: %v", c.out, c.in, ranks, err)
			}
			ref, err := RowParallelReference(w, x, c.out, c.in, plan)
			if err != nil {
				t.Fatalf("RowParallelReference[%dx%d] ranks=%d: %v", c.out, c.in, ranks, err)
			}
			for o := 0; o < c.out; o++ {
				if math.Float32bits(got[o]) != math.Float32bits(ref[o]) {
					t.Fatalf("RowParallelMatMul[%dx%d] ranks=%d o=%d: %v != shard reference %v (NOT bit-identical)",
						c.out, c.in, ranks, o, got[o], ref[o])
				}
			}
			if ranks == 1 {
				for o := 0; o < c.out; o++ {
					if math.Float32bits(got[o]) != math.Float32bits(mono[o]) {
						t.Fatalf("RowParallelMatMul[%dx%d] ranks=1 o=%d not bit-identical to monolith", c.out, c.in, o)
					}
				}
			}
			var maxAbsSmall, maxRel float64
			for o := 0; o < c.out; o++ {
				d := math.Abs(float64(got[o] - mono[o]))
				den := math.Abs(float64(mono[o]))
				if den > 1e-6 {
					if r := d / den; r > maxRel {
						maxRel = r
					}
				} else if d > maxAbsSmall {
					maxAbsSmall = d
				}
			}
			if maxRel > 1e-4 || maxAbsSmall > 1e-3 {
				t.Fatalf("RowParallelMatMul[%dx%d] ranks=%d drift rel %.2e absSmall %.2e vs monolith exceeds round-off bound",
					c.out, c.in, ranks, maxRel, maxAbsSmall)
			}
		}
	}
}

func TestTensorParallelFFNMatchesMonolith(t *testing.T) {
	cases := []struct{ h, inter int }{
		{64, 256}, {128, 512}, {16, 48}, {576, 1536},
	}
	for _, c := range cases {
		gateW := tpRand(c.inter*c.h, uint64(c.inter*31+c.h+1))
		upW := tpRand(c.inter*c.h, uint64(c.inter*37+c.h+2))
		downW := tpRand(c.h*c.inter, uint64(c.h*41+c.inter+3))
		x := tpRand(c.h, 5)

		g := matRows(gateW, x, c.inter, c.h)
		u := matRows(upW, x, c.inter, c.h)
		act := make([]float32, c.inter)
		for i := 0; i < c.inter; i++ {
			act[i] = silu(g[i]) * u[i]
		}
		monoOut := matRows(downW, act, c.h, c.inter)

		for _, ranks := range []int{1, 2, 4, 8} {
			if ranks > c.inter {
				continue
			}
			plan, err := NewTPPlan(c.inter, ranks)
			if err != nil {
				t.Fatalf("NewTPPlan(inter=%d, ranks=%d): %v", c.inter, ranks, err)
			}
			for _, s := range plan.Shards {
				gSh := matRows(shardWeightRows(gateW, c.h, s.Lo, s.Hi), x, s.Width(), c.h)
				uSh := matRows(shardWeightRows(upW, c.h, s.Lo, s.Hi), x, s.Width(), c.h)
				for i := 0; i < s.Width(); i++ {
					a := silu(gSh[i]) * uSh[i]
					if math.Float32bits(a) != math.Float32bits(act[s.Lo+i]) {
						t.Fatalf("TP FFN[h=%d,I=%d] ranks=%d rank %d act i=%d not bit-identical to monolith",
							c.h, c.inter, ranks, s.Rank, i)
					}
				}
			}
			out, err := TensorParallelFFN(gateW, upW, downW, x, c.h, c.inter, plan, LocalCollective{})
			if err != nil {
				t.Fatalf("TensorParallelFFN[h=%d,I=%d] ranks=%d: %v", c.h, c.inter, ranks, err)
			}
			if len(out) != c.h {
				t.Fatalf("TensorParallelFFN out len = %d, want %d", len(out), c.h)
			}
			ref, err := TensorParallelFFNReference(gateW, upW, downW, x, c.h, c.inter, plan)
			if err != nil {
				t.Fatalf("TensorParallelFFNReference[h=%d,I=%d] ranks=%d: %v", c.h, c.inter, ranks, err)
			}
			for o := 0; o < c.h; o++ {
				if math.Float32bits(out[o]) != math.Float32bits(ref[o]) {
					t.Fatalf("TP FFN[h=%d,I=%d] ranks=%d o=%d: %v != rank-order reference %v (AllReduce order not pinned)",
						c.h, c.inter, ranks, o, out[o], ref[o])
				}
			}
			if ranks == 1 {
				for o := 0; o < c.h; o++ {
					if math.Float32bits(out[o]) != math.Float32bits(monoOut[o]) {
						t.Fatalf("TP FFN[h=%d,I=%d] ranks=1 o=%d not bit-identical to monolith", c.h, c.inter, o)
					}
				}
			}
			var maxRel, maxAbsSmall float64
			for o := 0; o < c.h; o++ {
				d := math.Abs(float64(out[o] - monoOut[o]))
				den := math.Abs(float64(monoOut[o]))
				if den > 1e-6 {
					if r := d / den; r > maxRel {
						maxRel = r
					}
				} else if d > maxAbsSmall {
					maxAbsSmall = d
				}
			}
			if maxRel > 1e-4 || maxAbsSmall > 1e-3 {
				t.Fatalf("TP FFN[h=%d,I=%d] ranks=%d drift rel %.2e absSmall %.2e exceeds round-off bound", c.h, c.inter, ranks, maxRel, maxAbsSmall)
			}
		}
	}
}

func TestTPPlanValidate(t *testing.T) {
	p, err := NewTPPlan(10, 3)
	if err != nil {
		t.Fatalf("NewTPPlan(10,3): %v", err)
	}
	wantWidths := []int{4, 3, 3}
	if len(p.Shards) != 3 {
		t.Fatalf("got %d shards, want 3", len(p.Shards))
	}
	lo := 0
	for r, s := range p.Shards {
		if s.Rank != r {
			t.Fatalf("shard %d Rank = %d", r, s.Rank)
		}
		if s.Width() != wantWidths[r] {
			t.Fatalf("shard %d width = %d, want %d", r, s.Width(), wantWidths[r])
		}
		if s.Lo != lo {
			t.Fatalf("shard %d Lo = %d, want %d (gap/overlap)", r, s.Lo, lo)
		}
		lo = s.Hi
	}
	if lo != 10 {
		t.Fatalf("coverage ends at %d, want 10", lo)
	}

	if _, err := NewTPPlan(4, 0); err == nil {
		t.Fatalf("NewTPPlan(4,0) should fail (zero ranks)")
	}
	if _, err := NewTPPlan(4, 5); err == nil {
		t.Fatalf("NewTPPlan(4,5) should fail (more ranks than dim)")
	}
	if _, err := NewTPPlan(0, 1); err == nil {
		t.Fatalf("NewTPPlan(0,1) should fail (empty dim)")
	}

	bad := TPPlan{Dim: 10, Shards: []TPShard{{Rank: 0, Lo: 0, Hi: 4}, {Rank: 1, Lo: 5, Hi: 10}}}
	if err := bad.Validate(); err == nil {
		t.Fatalf("Validate should reject a gap between shards")
	}
	short := TPPlan{Dim: 10, Shards: []TPShard{{Rank: 0, Lo: 0, Hi: 4}, {Rank: 1, Lo: 4, Hi: 8}}}
	if err := short.Validate(); err == nil {
		t.Fatalf("Validate should reject incomplete coverage")
	}
}

func TestLocalCollectiveFailsClosed(t *testing.T) {
	plan, err := NewTPPlan(6, 3) // widths 2,2,2
	if err != nil {
		t.Fatalf("NewTPPlan: %v", err)
	}
	c := LocalCollective{}
	got, err := c.AllGather([][]float32{{1, 2}, {3, 4}, {5, 6}}, plan)
	if err != nil {
		t.Fatalf("AllGather: %v", err)
	}
	want := []float32{1, 2, 3, 4, 5, 6}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("AllGather[%d] = %v, want %v", i, got[i], want[i])
		}
	}
	if _, err := c.AllGather([][]float32{{1, 2}, {3}, {5, 6}}, plan); err == nil {
		t.Fatalf("AllGather should reject a rank output whose width != shard width")
	}
	if _, err := c.AllGather([][]float32{{1, 2}, {3, 4}}, plan); err == nil {
		t.Fatalf("AllGather should reject a part count != shard count")
	}
	sum, err := c.AllReduceSum([][]float32{{1, 2, 3}, {10, 20, 30}})
	if err != nil {
		t.Fatalf("AllReduceSum: %v", err)
	}
	for i, w := range []float32{11, 22, 33} {
		if sum[i] != w {
			t.Fatalf("AllReduceSum[%d] = %v, want %v", i, sum[i], w)
		}
	}
	if _, err := c.AllReduceSum([][]float32{{1, 2, 3}, {10, 20}}); err == nil {
		t.Fatalf("AllReduceSum should reject ragged partials")
	}
}
