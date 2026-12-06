package sassprobe

import (
	"errors"
	"fmt"
	"math"
	"sort"
	"strings"
)

const (
	L2FlushMultiplier         = 32
	L2FlushDefaultFillPattern = uint32(0xA5A5A5A5)
	L2FlushLoadInstruction    = "ld.global.cg"
	L2DefaultChaseStrideBytes = int64(128)
	MinMicrobenchSASSInsns    = 50
)

var (
	ErrInvalidL2FlushPlan = errors.New("sassprobe: invalid L2 read-flush plan")
	ErrSASSFolded         = errors.New("sassprobe: microbenchmark SASS instruction count below fold threshold")
)

type GPCCluster struct {
	ClusterID         int     `json:"cluster_id"`
	SMIndices         []int   `json:"sm_indices"`
	IntraMedianCycles float64 `json:"intra_median_cycles"`
	CrossMedianCycles float64 `json:"cross_median_cycles,omitempty"`
}

type L2TopologySummary struct {
	NumSMs               int          `json:"num_sms"`
	Clusters             []GPCCluster `json:"clusters"`
	LocalL2MedianCycles  float64      `json:"local_l2_median_cycles"`
	RemoteL2MedianCycles float64      `json:"remote_l2_median_cycles,omitempty"`
	CrossDiePenaltyRatio float64      `json:"cross_die_penalty_ratio"`
}

type SML2DistanceMatrix struct {
	TargetArch           string       `json:"target_arch"`
	NumSMs               int          `json:"num_sms"`
	NumGPCs              int          `json:"num_gpcs"`
	NumL2Partitions      int          `json:"num_l2_partitions"`
	LatenciesCycles      [][]float64  `json:"latencies_cycles"`
	Clusters             []GPCCluster `json:"clusters"`
	LocalL2MedianCycles  float64      `json:"local_l2_median_cycles"`
	RemoteL2MedianCycles float64      `json:"remote_l2_median_cycles,omitempty"`
	CrossDiePenaltyRatio float64      `json:"cross_die_penalty_ratio"`
}

func DiscoverGPCTopology(latencies [][]float64, localThresholdRatio float64) (*L2TopologySummary, error) {
	n := len(latencies)
	if n == 0 {
		return nil, errors.New("sassprobe: empty SM-to-SM L2 latency matrix")
	}
	if localThresholdRatio <= 1.0 {
		localThresholdRatio = 1.25
	}

	minLat := math.Inf(1)
	for i := 0; i < n; i++ {
		if len(latencies[i]) != n {
			return nil, fmt.Errorf("sassprobe: non-square latency matrix row %d len=%d want=%d", i, len(latencies[i]), n)
		}
		for j := 0; j < n; j++ {
			v := latencies[i][j]
			if v <= 0 || math.IsNaN(v) || math.IsInf(v, 0) {
				return nil, fmt.Errorf("sassprobe: invalid latency at [%d][%d]=%v", i, j, v)
			}
			if v < minLat {
				minLat = v
			}
		}
	}

	threshold := minLat * localThresholdRatio
	visited := make([]bool, n)
	var clusters []GPCCluster

	for i := 0; i < n; i++ {
		if visited[i] {
			continue
		}
		queue := []int{i}
		visited[i] = true
		var members []int
		for len(queue) > 0 {
			cur := queue[0]
			queue = queue[1:]
			members = append(members, cur)
			for nb := 0; nb < n; nb++ {
				if visited[nb] {
					continue
				}
				sym := 0.5 * (latencies[cur][nb] + latencies[nb][cur])
				if sym <= threshold {
					visited[nb] = true
					queue = append(queue, nb)
				}
			}
		}
		sort.Ints(members)
		clusters = append(clusters, GPCCluster{
			ClusterID: len(clusters),
			SMIndices: members,
		})
	}

	clusterOf := make([]int, n)
	for cid, c := range clusters {
		for _, sm := range c.SMIndices {
			clusterOf[sm] = cid
		}
	}

	var allLocal, allRemote []float64
	for cid := range clusters {
		var intra, cross []float64
		for _, i := range clusters[cid].SMIndices {
			for j := 0; j < n; j++ {
				v := latencies[i][j]
				if clusterOf[j] == cid {
					intra = append(intra, v)
					allLocal = append(allLocal, v)
				} else {
					cross = append(cross, v)
					allRemote = append(allRemote, v)
				}
			}
		}
		clusters[cid].IntraMedianCycles = medianFloat64(intra)
		if len(cross) > 0 {
			clusters[cid].CrossMedianCycles = medianFloat64(cross)
		}
	}

	localMed := medianFloat64(allLocal)
	remoteMed := 0.0
	penalty := 1.0
	if len(allRemote) > 0 {
		remoteMed = medianFloat64(allRemote)
		if localMed > 0 {
			penalty = math.Round((remoteMed/localMed)*1000) / 1000
		}
	}

	return &L2TopologySummary{
		NumSMs:               n,
		Clusters:             clusters,
		LocalL2MedianCycles:  math.Round(localMed*100) / 100,
		RemoteL2MedianCycles: math.Round(remoteMed*100) / 100,
		CrossDiePenaltyRatio: penalty,
	}, nil
}

func BuildSyntheticSML2Matrix(arch string, numSMs, numGPCs int) (*SML2DistanceMatrix, error) {
	if numSMs <= 0 {
		return nil, errors.New("sassprobe: numSMs must be positive")
	}
	if numGPCs <= 0 {
		numGPCs = 1
	}

	partitions := 1
	baseLocal := 236.0
	crossGPCDelta := 14.0
	crossDieDelta := 0.0

	switch arch {
	case "sm_100":
		partitions = 2
		baseLocal = 258.0
		crossGPCDelta = 12.0
		crossDieDelta = 152.0
	case "sm_120":
		partitions = 1
		baseLocal = 234.0
		crossGPCDelta = 12.0
		crossDieDelta = 0.0
	case "sm_90", "sm_89", "sm_80":
		partitions = 1
		baseLocal = 228.0
		crossGPCDelta = 10.0
		crossDieDelta = 0.0
	default:
		return nil, fmt.Errorf("%w: %q", ErrUnsupportedArch, arch)
	}

	lat := make([][]float64, numSMs)
	for i := 0; i < numSMs; i++ {
		lat[i] = make([]float64, numSMs)
		partI := (i * partitions) / numSMs
		gpcI := (i * numGPCs) / numSMs
		for j := 0; j < numSMs; j++ {
			partJ := (j * partitions) / numSMs
			gpcJ := (j * numGPCs) / numSMs
			c := baseLocal
			if gpcI != gpcJ {
				c += crossGPCDelta
			}
			if partI != partJ {
				c += crossDieDelta
			}
			lat[i][j] = c
		}
	}

	summary, err := DiscoverGPCTopology(lat, 1.25)
	if err != nil {
		return nil, err
	}

	return &SML2DistanceMatrix{
		TargetArch:           arch,
		NumSMs:               numSMs,
		NumGPCs:              numGPCs,
		NumL2Partitions:      partitions,
		LatenciesCycles:      lat,
		Clusters:             summary.Clusters,
		LocalL2MedianCycles:  summary.LocalL2MedianCycles,
		RemoteL2MedianCycles: summary.RemoteL2MedianCycles,
		CrossDiePenaltyRatio: summary.CrossDiePenaltyRatio,
	}, nil
}

type L2FlushPlan struct {
	L2SizeBytes               int64  `json:"l2_size_bytes"`
	FlushBufferBytes          int64  `json:"flush_buffer_bytes"`
	Multiplier                int    `json:"multiplier"`
	NonZeroFillPattern        uint32 `json:"non_zero_fill_pattern"`
	RequiresReadReduction     bool   `json:"requires_read_reduction"`
	RequiresHostReadbackFence bool   `json:"requires_host_readback_fence"`
	LoadInstruction           string `json:"load_instruction"`
	PointerChaseStrideBytes   int64  `json:"pointer_chase_stride_bytes"`
}

func PlanL2ReadFlush(l2SizeBytes int64) (L2FlushPlan, error) {
	if l2SizeBytes <= 0 {
		return L2FlushPlan{}, fmt.Errorf("%w: l2_size_bytes must be positive", ErrInvalidL2FlushPlan)
	}
	return L2FlushPlan{
		L2SizeBytes:               l2SizeBytes,
		FlushBufferBytes:          l2SizeBytes * L2FlushMultiplier,
		Multiplier:                L2FlushMultiplier,
		NonZeroFillPattern:        L2FlushDefaultFillPattern,
		RequiresReadReduction:     true,
		RequiresHostReadbackFence: true,
		LoadInstruction:           L2FlushLoadInstruction,
		PointerChaseStrideBytes:   L2DefaultChaseStrideBytes,
	}, nil
}

func ValidateL2FlushPlan(plan L2FlushPlan) error {
	if plan.L2SizeBytes <= 0 {
		return fmt.Errorf("%w: non-positive L2 size %d", ErrInvalidL2FlushPlan, plan.L2SizeBytes)
	}
	minBytes := plan.L2SizeBytes * L2FlushMultiplier
	if plan.FlushBufferBytes < minBytes {
		return fmt.Errorf("%w: flush buffer %d bytes < 32x L2 (%d bytes)", ErrInvalidL2FlushPlan, plan.FlushBufferBytes, minBytes)
	}
	if plan.NonZeroFillPattern == 0 {
		return fmt.Errorf("%w: zero fill pattern rejected (use non-zero fill to defeat zero-compression)", ErrInvalidL2FlushPlan)
	}
	if !plan.RequiresReadReduction {
		return fmt.Errorf("%w: read-reduction kernel is mandatory after non-zero fill", ErrInvalidL2FlushPlan)
	}
	if !plan.RequiresHostReadbackFence {
		return fmt.Errorf("%w: synchronous host readback fence is mandatory before timed chase", ErrInvalidL2FlushPlan)
	}
	if plan.LoadInstruction != L2FlushLoadInstruction {
		return fmt.Errorf("%w: load instruction %q, want %q", ErrInvalidL2FlushPlan, plan.LoadInstruction, L2FlushLoadInstruction)
	}
	if plan.PointerChaseStrideBytes <= 0 {
		return fmt.Errorf("%w: non-positive pointer-chase stride %d", ErrInvalidL2FlushPlan, plan.PointerChaseStrideBytes)
	}
	return nil
}

type SASSFoldCheckResult struct {
	KernelName       string   `json:"kernel_name"`
	InstructionCount int      `json:"instruction_count"`
	MinRequired      int      `json:"min_required"`
	Folded           bool     `json:"folded"`
	SuspiciousOps    []string `json:"suspicious_ops,omitempty"`
}

func VerifySASS(kernelName, sassDump string) (SASSFoldCheckResult, error) {
	count := 0
	nopCount := 0
	for _, rawLine := range strings.Split(sassDump, "\n") {
		line := strings.TrimSpace(rawLine)
		if line == "" {
			continue
		}
		if strings.HasPrefix(line, "//") || strings.HasPrefix(line, ".") || strings.HasPrefix(line, "Function :") || strings.HasPrefix(line, "Fatbin") || strings.HasPrefix(line, "code for") {
			continue
		}
		body := line
		if strings.HasPrefix(body, "/*") {
			idx := strings.Index(body, "*/")
			if idx < 0 {
				continue
			}
			body = strings.TrimSpace(body[idx+2:])
		}
		if body == "" || strings.HasPrefix(body, "0x") || strings.HasSuffix(body, ":") {
			continue
		}
		if idx := strings.Index(body, ";"); idx >= 0 {
			body = strings.TrimSpace(body[:idx])
		}
		fields := strings.Fields(body)
		if len(fields) == 0 {
			continue
		}
		op := fields[0]
		if strings.HasPrefix(op, "@") {
			if len(fields) < 2 {
				continue
			}
			op = fields[1]
		}
		if !isSASSOpcodeToken(op) {
			continue
		}
		count++
		if op == "NOP" {
			nopCount++
		}
	}

	res := SASSFoldCheckResult{
		KernelName:       kernelName,
		InstructionCount: count,
		MinRequired:      MinMicrobenchSASSInsns,
		Folded:           count < MinMicrobenchSASSInsns,
	}
	if count > 0 && nopCount*2 >= count {
		res.SuspiciousOps = append(res.SuspiciousOps, "excessive_nop_ratio")
	}
	if res.Folded {
		return res, fmt.Errorf("%w: kernel %q has %d SASS instructions (want >= %d)",
			ErrSASSFolded, kernelName, count, MinMicrobenchSASSInsns)
	}
	return res, nil
}

func isSASSOpcodeToken(tok string) bool {
	if len(tok) < 2 {
		return false
	}
	for i := 0; i < len(tok); i++ {
		c := tok[i]
		isUpper := c >= 'A' && c <= 'Z'
		isDigit := c >= '0' && c <= '9'
		if !isUpper && !isDigit && c != '.' && c != '_' {
			return false
		}
	}
	return tok[0] >= 'A' && tok[0] <= 'Z'
}

func medianFloat64(vals []float64) float64 {
	if len(vals) == 0 {
		return 0
	}
	cp := make([]float64, len(vals))
	copy(cp, vals)
	sort.Float64s(cp)
	mid := len(cp) / 2
	if len(cp)%2 == 1 {
		return cp[mid]
	}
	return 0.5 * (cp[mid-1] + cp[mid])
}
