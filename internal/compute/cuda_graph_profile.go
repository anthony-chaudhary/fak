package compute

import (
	"errors"
	"fmt"
	"math"
	"sort"
)

const MaxCUDAGraphProfileNodes = 65536

var (
	ErrCUDAGraphProfileEmptyNodeID      = errors.New("compute: cuda graph profile node id is empty")
	ErrCUDAGraphProfileDuplicateNode    = errors.New("compute: cuda graph profile duplicate node id")
	ErrCUDAGraphProfileUnknownDep       = errors.New("compute: cuda graph profile unknown dependency")
	ErrCUDAGraphProfileNegativeDuration = errors.New("compute: cuda graph profile negative or non-finite duration")
	ErrCUDAGraphProfileCycle            = errors.New("compute: cuda graph profile contains a cycle")
	ErrCUDAGraphProfileNodeCapExceeded  = errors.New("compute: cuda graph profile exceeds maximum node count")
)

type CUDAGraphNodeProfile struct {
	NodeID     string   `json:"node_id"`
	Kernel     string   `json:"kernel"`
	OpClass    string   `json:"op_class,omitempty"`
	DurationUs float64  `json:"duration_us"`
	StartUs    float64  `json:"start_us,omitempty"`
	EndUs      float64  `json:"end_us,omitempty"`
	Deps       []string `json:"deps,omitempty"`
	Stream     string   `json:"stream,omitempty"`
	Stage      string   `json:"stage,omitempty"`
	Untimed    bool     `json:"untimed,omitempty"`
}

type CUDAGraphNodeTiming struct {
	NodeID         string   `json:"node_id"`
	Kernel         string   `json:"kernel"`
	OpClass        string   `json:"op_class"`
	Stream         string   `json:"stream,omitempty"`
	Stage          string   `json:"stage,omitempty"`
	DurationUs     float64  `json:"duration_us"`
	StartUs        float64  `json:"start_us,omitempty"`
	EndUs          float64  `json:"end_us,omitempty"`
	Deps           []string `json:"deps,omitempty"`
	Untimed        bool     `json:"untimed,omitempty"`
	EarliestStart  float64  `json:"earliest_start_us"`
	EarliestFinish float64  `json:"earliest_finish_us"`
	LatestStart    float64  `json:"latest_start_us"`
	LatestFinish   float64  `json:"latest_finish_us"`
	Slack          float64  `json:"slack_us"`
	IsCritical     bool     `json:"is_critical"`
}

type CUDAGraphOpAttribution struct {
	OpClass           string  `json:"op_class"`
	KernelCount       int     `json:"kernel_count"`
	CriticalNodeCount int     `json:"critical_node_count"`
	TotalWorkUs       float64 `json:"total_work_us"`
	CriticalPathUs    float64 `json:"critical_path_us"`
	CriticalPathShare float64 `json:"critical_path_share"`
	TotalWorkShare    float64 `json:"total_work_share"`
}

type CUDAGraphProfileReport struct {
	NodeCount      int                      `json:"node_count"`
	EdgeCount      int                      `json:"edge_count"`
	UntimedNodes   int                      `json:"untimed_nodes"`
	CriticalPathUs float64                  `json:"critical_path_us"`
	TotalWorkUs    float64                  `json:"total_work_us"`
	OverlapRatio   float64                  `json:"overlap_ratio"`
	CriticalPath   []string                 `json:"critical_path"`
	Nodes          []CUDAGraphNodeTiming    `json:"nodes"`
	OpBreakdown    []CUDAGraphOpAttribution `json:"op_breakdown"`
}

func AnalyzeCUDAGraphProfile(nodes []CUDAGraphNodeProfile) (*CUDAGraphProfileReport, error) {
	n := len(nodes)
	if n > MaxCUDAGraphProfileNodes {
		return nil, fmt.Errorf("%w: %d > %d", ErrCUDAGraphProfileNodeCapExceeded, n, MaxCUDAGraphProfileNodes)
	}
	if n == 0 {
		return &CUDAGraphProfileReport{}, nil
	}

	idToIdx := make(map[string]int, n)
	durations := make([]float64, n)
	opClasses := make([]string, n)
	totalWork := 0.0
	untimedCount := 0

	for i, node := range nodes {
		if node.NodeID == "" {
			return nil, fmt.Errorf("%w: index %d", ErrCUDAGraphProfileEmptyNodeID, i)
		}
		if _, dup := idToIdx[node.NodeID]; dup {
			return nil, fmt.Errorf("%w: %q", ErrCUDAGraphProfileDuplicateNode, node.NodeID)
		}
		if !finiteNonnegative(node.DurationUs) || !finiteNonnegative(node.StartUs) || !finiteNonnegative(node.EndUs) {
			return nil, fmt.Errorf("%w: node %q", ErrCUDAGraphProfileNegativeDuration, node.NodeID)
		}
		if node.EndUs > 0 && node.StartUs > node.EndUs {
			return nil, fmt.Errorf("%w: node %q start_us=%g > end_us=%g", ErrCUDAGraphProfileNegativeDuration, node.NodeID, node.StartUs, node.EndUs)
		}
		dur := node.DurationUs
		if dur == 0 && node.EndUs > node.StartUs {
			dur = node.EndUs - node.StartUs
		}
		idToIdx[node.NodeID] = i
		durations[i] = dur
		totalWork += dur
		if node.Untimed {
			untimedCount++
		}
		if node.OpClass != "" {
			opClasses[i] = node.OpClass
		} else {
			opClasses[i] = KernelOpClass(node.Kernel)
		}
	}

	succ := make([][]int, n)
	pred := make([][]int, n)
	inDegree := make([]int, n)
	seenStamp := make([]int, n)
	edgeCount := 0

	for u, node := range nodes {
		stamp := u + 1
		for _, depID := range node.Deps {
			v, ok := idToIdx[depID]
			if !ok {
				return nil, fmt.Errorf("%w: node %q depends on %q", ErrCUDAGraphProfileUnknownDep, node.NodeID, depID)
			}
			if v == u {
				return nil, fmt.Errorf("%w: self-loop on node %q", ErrCUDAGraphProfileCycle, node.NodeID)
			}
			if seenStamp[v] == stamp {
				continue
			}
			seenStamp[v] = stamp
			succ[v] = append(succ[v], u)
			pred[u] = append(pred[u], v)
			inDegree[u]++
			edgeCount++
		}
	}

	queue := make([]int, 0, n)
	for i := 0; i < n; i++ {
		if inDegree[i] == 0 {
			queue = append(queue, i)
		}
	}

	topo := make([]int, 0, n)
	for head := 0; head < len(queue); head++ {
		u := queue[head]
		topo = append(topo, u)
		for _, w := range succ[u] {
			inDegree[w]--
			if inDegree[w] == 0 {
				queue = append(queue, w)
			}
		}
	}
	if len(topo) != n {
		return nil, fmt.Errorf("%w: resolved %d of %d nodes", ErrCUDAGraphProfileCycle, len(topo), n)
	}

	es := make([]float64, n)
	ef := make([]float64, n)
	bestPred := make([]int, n)
	for i := range bestPred {
		bestPred[i] = -1
	}

	makespan := 0.0
	endNode := -1
	for _, u := range topo {
		maxPredEF := 0.0
		bp := -1
		for _, v := range pred[u] {
			if ef[v] > maxPredEF || (ef[v] == maxPredEF && (bp == -1 || nodes[v].NodeID < nodes[bp].NodeID)) {
				maxPredEF = ef[v]
				bp = v
			}
		}
		es[u] = maxPredEF
		ef[u] = es[u] + durations[u]
		bestPred[u] = bp
		if endNode == -1 || ef[u] > makespan || (ef[u] == makespan && nodes[u].NodeID < nodes[endNode].NodeID) {
			makespan = ef[u]
			endNode = u
		}
	}

	ls := make([]float64, n)
	lf := make([]float64, n)
	slack := make([]float64, n)
	isCritical := make([]bool, n)
	eps := math.Max(1e-9, makespan*1e-12)

	for i := n - 1; i >= 0; i-- {
		u := topo[i]
		if len(succ[u]) == 0 {
			lf[u] = makespan
		} else {
			minSuccLS := ls[succ[u][0]]
			for _, w := range succ[u][1:] {
				if ls[w] < minSuccLS {
					minSuccLS = ls[w]
				}
			}
			lf[u] = minSuccLS
		}
		ls[u] = lf[u] - durations[u]
		s := ls[u] - es[u]
		if math.Abs(s) <= eps {
			s = 0
		}
		slack[u] = s
		isCritical[u] = s == 0
	}

	var critIndices []int
	onCritPath := make([]bool, n)
	for cur := endNode; cur != -1; cur = bestPred[cur] {
		critIndices = append(critIndices, cur)
		onCritPath[cur] = true
	}
	critPath := make([]string, len(critIndices))
	for i := 0; i < len(critIndices); i++ {
		critPath[i] = nodes[critIndices[len(critIndices)-1-i]].NodeID
	}

	opMap := make(map[string]*CUDAGraphOpAttribution, len(KernelOpClasses))
	timings := make([]CUDAGraphNodeTiming, n)
	for i, node := range nodes {
		var depsCopy []string
		if len(pred[i]) > 0 {
			depsCopy = make([]string, len(pred[i]))
			for j, p := range pred[i] {
				depsCopy[j] = nodes[p].NodeID
			}
			sort.Strings(depsCopy)
		}
		timings[i] = CUDAGraphNodeTiming{
			NodeID:         node.NodeID,
			Kernel:         node.Kernel,
			OpClass:        opClasses[i],
			Stream:         node.Stream,
			Stage:          node.Stage,
			DurationUs:     durations[i],
			StartUs:        node.StartUs,
			EndUs:          node.EndUs,
			Deps:           depsCopy,
			Untimed:        node.Untimed,
			EarliestStart:  es[i],
			EarliestFinish: ef[i],
			LatestStart:    ls[i],
			LatestFinish:   lf[i],
			Slack:          slack[i],
			IsCritical:     isCritical[i],
		}
		op := opMap[opClasses[i]]
		if op == nil {
			op = &CUDAGraphOpAttribution{OpClass: opClasses[i]}
			opMap[opClasses[i]] = op
		}
		op.KernelCount++
		op.TotalWorkUs += durations[i]
		if onCritPath[i] {
			op.CriticalNodeCount++
			op.CriticalPathUs += durations[i]
		}
	}

	sort.Slice(timings, func(i, j int) bool {
		a, b := timings[i], timings[j]
		if a.EarliestStart != b.EarliestStart {
			return a.EarliestStart < b.EarliestStart
		}
		if a.EarliestFinish != b.EarliestFinish {
			return a.EarliestFinish < b.EarliestFinish
		}
		return a.NodeID < b.NodeID
	})

	opBreakdown := make([]CUDAGraphOpAttribution, 0, len(opMap))
	for _, op := range opMap {
		if makespan > 0 {
			op.CriticalPathShare = op.CriticalPathUs / makespan
		}
		if totalWork > 0 {
			op.TotalWorkShare = op.TotalWorkUs / totalWork
		}
		opBreakdown = append(opBreakdown, *op)
	}
	sort.Slice(opBreakdown, func(i, j int) bool {
		a, b := opBreakdown[i], opBreakdown[j]
		if a.CriticalPathUs != b.CriticalPathUs {
			return a.CriticalPathUs > b.CriticalPathUs
		}
		if a.TotalWorkUs != b.TotalWorkUs {
			return a.TotalWorkUs > b.TotalWorkUs
		}
		return a.OpClass < b.OpClass
	})

	overlapRatio := 0.0
	if makespan > 0 {
		overlapRatio = totalWork / makespan
	}

	return &CUDAGraphProfileReport{
		NodeCount:      n,
		EdgeCount:      edgeCount,
		UntimedNodes:   untimedCount,
		CriticalPathUs: makespan,
		TotalWorkUs:    totalWork,
		OverlapRatio:   overlapRatio,
		CriticalPath:   critPath,
		Nodes:          timings,
		OpBreakdown:    opBreakdown,
	}, nil
}

func KernelProfileFromCUDAGraph(backend string, report *CUDAGraphProfileReport) *KernelProfile {
	if report == nil {
		return nil
	}
	if backend == "" {
		backend = "cuda"
	}
	agg := make(map[string]KernelRow)
	var timedOps uint64
	for _, node := range report.Nodes {
		if node.Untimed {
			continue
		}
		timedOps++
		row := agg[node.Kernel]
		row.Kernel = node.Kernel
		row.Calls++
		row.NS += node.DurationUs * 1e3
		agg[node.Kernel] = row
	}
	rows := make([]KernelRow, 0, len(agg))
	for _, row := range agg {
		rows = append(rows, row)
	}
	sortKernelRows(rows)
	return &KernelProfile{
		Backend:        backend,
		Batches:        1,
		Ops:            timedOps,
		UntimedCompute: uint64(report.UntimedNodes),
		GPUNS:          report.TotalWorkUs * 1e3,
		WallNS:         report.CriticalPathUs * 1e3,
		Rows:           rows,
	}
}
