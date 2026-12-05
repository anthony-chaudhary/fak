package model

import "fmt"

type TPShard struct {
	Rank   int
	Lo, Hi int
}

// Width is the number of indices this shard owns.
func (s TPShard) Width() int { return s.Hi - s.Lo }

type TPPlan struct {
	Dim    int
	Shards []TPShard
}

func NewTPPlan(dim, ranks int) (TPPlan, error) {
	if dim <= 0 {
		return TPPlan{}, fmt.Errorf("model: TPPlan dim = %d, want > 0", dim)
	}
	if ranks <= 0 {
		return TPPlan{}, fmt.Errorf("model: TPPlan ranks = %d, want > 0", ranks)
	}
	if ranks > dim {
		return TPPlan{}, fmt.Errorf("model: TPPlan ranks = %d > dim = %d (would leave a rank with no work)", ranks, dim)
	}
	base := dim / ranks
	extra := dim % ranks
	shards := make([]TPShard, ranks)
	lo := 0
	for r := 0; r < ranks; r++ {
		w := base
		if r < extra {
			w++
		}
		shards[r] = TPShard{Rank: r, Lo: lo, Hi: lo + w}
		lo += w
	}
	p := TPPlan{Dim: dim, Shards: shards}
	if err := p.Validate(); err != nil {
		return TPPlan{}, err
	}
	return p, nil
}

func (p TPPlan) Validate() error {
	if p.Dim <= 0 {
		return fmt.Errorf("model: TPPlan Dim = %d, want > 0", p.Dim)
	}
	if len(p.Shards) == 0 {
		return fmt.Errorf("model: TPPlan has no shards")
	}
	for i, s := range p.Shards {
		if s.Rank != i {
			return fmt.Errorf("model: TPPlan shard %d has Rank = %d, want %d (rank order drives AllGather concat)", i, s.Rank, i)
		}
		if s.Lo < 0 || s.Hi <= s.Lo || s.Hi > p.Dim {
			return fmt.Errorf("model: TPPlan shard %d band [%d,%d) invalid for dim %d", i, s.Lo, s.Hi, p.Dim)
		}
		if i == 0 {
			if s.Lo != 0 {
				return fmt.Errorf("model: TPPlan first shard starts at %d, want 0", s.Lo)
			}
		} else if s.Lo != p.Shards[i-1].Hi {
			return fmt.Errorf("model: TPPlan shard %d starts at %d but shard %d ends at %d (gap or overlap)", i, s.Lo, i-1, p.Shards[i-1].Hi)
		}
	}
	if last := p.Shards[len(p.Shards)-1].Hi; last != p.Dim {
		return fmt.Errorf("model: TPPlan last shard ends at %d, want %d (incomplete coverage)", last, p.Dim)
	}
	return nil
}

type Collective interface {
	AllGather(parts [][]float32, p TPPlan) ([]float32, error)
	AllReduceSum(parts [][]float32) ([]float32, error)
}

type LocalCollective struct{}

func (LocalCollective) AllGather(parts [][]float32, p TPPlan) ([]float32, error) {
	if len(parts) != len(p.Shards) {
		return nil, fmt.Errorf("model: AllGather got %d parts, plan has %d shards", len(parts), len(p.Shards))
	}
	out := make([]float32, 0, p.Dim)
	for r, s := range p.Shards {
		if len(parts[r]) != s.Width() {
			return nil, fmt.Errorf("model: AllGather rank %d part len = %d, want shard width %d", r, len(parts[r]), s.Width())
		}
		out = append(out, parts[r]...)
	}
	if len(out) != p.Dim {
		return nil, fmt.Errorf("model: AllGather produced %d elements, want dim %d", len(out), p.Dim)
	}
	return out, nil
}

func (LocalCollective) AllReduceSum(parts [][]float32) ([]float32, error) {
	if len(parts) == 0 {
		return nil, fmt.Errorf("model: AllReduceSum has no parts")
	}
	n := len(parts[0])
	acc := make([]float32, n)
	copy(acc, parts[0])
	for r := 1; r < len(parts); r++ {
		if len(parts[r]) != n {
			return nil, fmt.Errorf("model: AllReduceSum part %d len = %d, want %d (ragged partials)", r, len(parts[r]), n)
		}
		for i := 0; i < n; i++ {
			acc[i] += parts[r][i]
		}
	}
	return acc, nil
}

func shardWeightRows(w []float32, in, lo, hi int) []float32 {
	return w[lo*in : hi*in]
}

func shardWeightColumns(w []float32, out, in, lo, hi int) []float32 {
	wsh := hi - lo
	dst := make([]float32, out*wsh)
	for o := 0; o < out; o++ {
		copy(dst[o*wsh:(o+1)*wsh], w[o*in+lo:o*in+hi])
	}
	return dst
}

func ColumnParallelMatMul(w, x []float32, out, in int, plan TPPlan, coll Collective) ([]float32, error) {
	if err := plan.Validate(); err != nil {
		return nil, err
	}
	if plan.Dim != out {
		return nil, fmt.Errorf("model: ColumnParallelMatMul plan.Dim = %d, want out = %d", plan.Dim, out)
	}
	if len(x) != in {
		return nil, fmt.Errorf("model: ColumnParallelMatMul x len = %d, want in = %d", len(x), in)
	}
	if len(w) != out*in {
		return nil, fmt.Errorf("model: ColumnParallelMatMul w len = %d, want out*in = %d", len(w), out*in)
	}
	if coll == nil {
		coll = LocalCollective{}
	}
	parts := make([][]float32, len(plan.Shards))
	for r, s := range plan.Shards {
		wsh := shardWeightRows(w, in, s.Lo, s.Hi)
		parts[r] = matRows(wsh, x, s.Width(), in)
	}
	return coll.AllGather(parts, plan)
}

func RowParallelMatMul(w, x []float32, out, in int, plan TPPlan, coll Collective) ([]float32, error) {
	if err := plan.Validate(); err != nil {
		return nil, err
	}
	if plan.Dim != in {
		return nil, fmt.Errorf("model: RowParallelMatMul plan.Dim = %d, want in = %d", plan.Dim, in)
	}
	if len(x) != in {
		return nil, fmt.Errorf("model: RowParallelMatMul x len = %d, want in = %d", len(x), in)
	}
	if len(w) != out*in {
		return nil, fmt.Errorf("model: RowParallelMatMul w len = %d, want out*in = %d", len(w), out*in)
	}
	if coll == nil {
		coll = LocalCollective{}
	}
	parts := make([][]float32, len(plan.Shards))
	for r, s := range plan.Shards {
		wsh := shardWeightColumns(w, out, in, s.Lo, s.Hi)
		parts[r] = matRows(wsh, x[s.Lo:s.Hi], out, s.Width())
	}
	return coll.AllReduceSum(parts)
}

func RowParallelReference(w, x []float32, out, in int, plan TPPlan) ([]float32, error) {
	if err := plan.Validate(); err != nil {
		return nil, err
	}
	if plan.Dim != in {
		return nil, fmt.Errorf("model: RowParallelReference plan.Dim = %d, want in = %d", plan.Dim, in)
	}
	y := make([]float32, out)
	for o := 0; o < out; o++ {
		row := w[o*in : o*in+in]
		var acc float32
		for _, s := range plan.Shards {
			acc += fdot(row[s.Lo:s.Hi], x[s.Lo:s.Hi])
		}
		y[o] = acc
	}
	return y, nil
}

func TensorParallelFFN(gateW, upW, downW, x []float32, h, inter int, plan TPPlan, coll Collective) ([]float32, error) {
	if err := plan.Validate(); err != nil {
		return nil, err
	}
	if plan.Dim != inter {
		return nil, fmt.Errorf("model: TensorParallelFFN plan.Dim = %d, want intermediate = %d", plan.Dim, inter)
	}
	if len(x) != h {
		return nil, fmt.Errorf("model: TensorParallelFFN x len = %d, want hidden = %d", len(x), h)
	}
	if len(gateW) != inter*h || len(upW) != inter*h {
		return nil, fmt.Errorf("model: TensorParallelFFN gate/up len = %d/%d, want inter*hidden = %d", len(gateW), len(upW), inter*h)
	}
	if len(downW) != h*inter {
		return nil, fmt.Errorf("model: TensorParallelFFN down len = %d, want hidden*inter = %d", len(downW), h*inter)
	}
	if coll == nil {
		coll = LocalCollective{}
	}
	return coll.AllReduceSum(tensorParallelFFNPartials(gateW, upW, downW, x, h, inter, plan))
}

func tensorParallelFFNPartials(gateW, upW, downW, x []float32, h, inter int, plan TPPlan) [][]float32 {
	parts := make([][]float32, len(plan.Shards))
	for r, s := range plan.Shards {
		w := s.Width()
		gShard := matRows(shardWeightRows(gateW, h, s.Lo, s.Hi), x, w, h)
		uShard := matRows(shardWeightRows(upW, h, s.Lo, s.Hi), x, w, h)
		for i := 0; i < w; i++ {
			gShard[i] = silu(gShard[i]) * uShard[i]
		}
		downShard := shardWeightColumns(downW, h, inter, s.Lo, s.Hi)
		parts[r] = matRows(downShard, gShard, h, w)
	}
	return parts
}

func sumPartialsRankOrder(parts [][]float32) []float32 {
	if len(parts) == 0 {
		return nil
	}
	acc := append([]float32(nil), parts[0]...)
	for r := 1; r < len(parts); r++ {
		for i := range acc {
			acc[i] += parts[r][i]
		}
	}
	return acc
}

func TensorParallelFFNReference(gateW, upW, downW, x []float32, h, inter int, plan TPPlan) ([]float32, error) {
	if err := plan.Validate(); err != nil {
		return nil, err
	}
	if plan.Dim != inter {
		return nil, fmt.Errorf("model: TensorParallelFFNReference plan.Dim = %d, want intermediate = %d", plan.Dim, inter)
	}
	if len(x) != h {
		return nil, fmt.Errorf("model: TensorParallelFFNReference x len = %d, want hidden = %d", len(x), h)
	}
	if len(gateW) != inter*h || len(upW) != inter*h || len(downW) != h*inter {
		return nil, fmt.Errorf("model: TensorParallelFFNReference weight shape mismatch")
	}
	return sumPartialsRankOrder(tensorParallelFFNPartials(gateW, upW, downW, x, h, inter, plan)), nil
}
