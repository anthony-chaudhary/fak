package model

import "fmt"

func LoadBalancedExpertBands(load []int, ranks int) (TPPlan, error) {
	n := len(load)
	if n <= 0 {
		return TPPlan{}, fmt.Errorf("model: LoadBalancedExpertBands load is empty (not an MoE config?)")
	}
	if ranks <= 0 {
		return TPPlan{}, fmt.Errorf("model: LoadBalancedExpertBands ranks = %d, want > 0", ranks)
	}
	if ranks > n {
		return TPPlan{}, fmt.Errorf("model: LoadBalancedExpertBands ranks = %d > experts = %d (would leave a rank with no work)", ranks, n)
	}
	for e, w := range load {
		if w < 0 {
			return TPPlan{}, fmt.Errorf("model: LoadBalancedExpertBands load[%d] = %d, want >= 0 (a routed-pick histogram is a count)", e, w)
		}
	}

	// prefix[i] = sum of load[0..i). Band [a,b)'s load is prefix[b]-prefix[a] in O(1).
	prefix := make([]int, n+1)
	for i := 0; i < n; i++ {
		if load[i] > int(^uint(0)>>1)-prefix[i] {
			return TPPlan{}, fmt.Errorf("model: LoadBalancedExpertBands total load overflows int at expert %d", i)
		}
		prefix[i+1] = prefix[i] + load[i]
	}
	bandLoad := func(a, b int) int { return prefix[b] - prefix[a] }

	const inf = int(^uint(0) >> 1)
	best := make([][]int, ranks+1)
	cut := make([][]int, ranks+1)
	for k := 0; k <= ranks; k++ {
		best[k] = make([]int, n+1)
		cut[k] = make([]int, n+1)
		for i := range best[k] {
			best[k][i] = inf
		}
	}
	for i := 1; i <= n; i++ {
		best[1][i] = bandLoad(0, i)
		cut[1][i] = 0
	}
	for k := 2; k <= ranks; k++ {
		// A k-band split of [0,i) needs i >= k experts; the last band [j,i) needs j >= k-1.
		for i := k; i <= n; i++ {
			for j := k - 1; j < i; j++ {
				cand := best[k-1][j]
				if tail := bandLoad(j, i); tail > cand {
					cand = tail
				}
				if cut[k][i] == 0 || cand < best[k][i] {
					best[k][i] = cand
					cut[k][i] = j
				}
			}
		}
	}

	// Reconstruct the band boundaries by walking cut[] back from (ranks, n).
	bounds := make([]int, ranks+1)
	bounds[ranks] = n
	i := n
	for k := ranks; k >= 1; k-- {
		j := cut[k][i]
		bounds[k-1] = j
		i = j
	}

	shards := make([]TPShard, ranks)
	for r := 0; r < ranks; r++ {
		shards[r] = TPShard{Rank: r, Lo: bounds[r], Hi: bounds[r+1]}
	}
	p := TPPlan{Dim: n, Shards: shards}
	if err := p.Validate(); err != nil {
		return TPPlan{}, err
	}
	return p, nil
}

func RankLoads(load []int, p TPPlan) ([]int, error) {
	if err := p.Validate(); err != nil {
		return nil, err
	}
	if p.Dim != len(load) {
		return nil, fmt.Errorf("model: RankLoads plan.Dim = %d, want experts = %d", p.Dim, len(load))
	}
	loads := make([]int, len(p.Shards))
	for r, s := range p.Shards {
		sum := 0
		for e := s.Lo; e < s.Hi; e++ {
			sum += load[e]
		}
		loads[r] = sum
	}
	return loads, nil
}

func Balancedness(load []int, p TPPlan) (float64, error) {
	loads, err := RankLoads(load, p)
	if err != nil {
		return 0, err
	}
	total, max := 0, 0
	for _, l := range loads {
		total += l
		if l > max {
			max = l
		}
	}
	if max == 0 {
		return 0, fmt.Errorf("model: Balancedness total load is 0 (no routed traffic to balance)")
	}
	mean := float64(total) / float64(len(loads))
	return mean / float64(max), nil
}
