package amdgpu

import (
	"errors"
	"fmt"
	"math"
	"sort"
)

const (
	ERTDefaultHistogramBins = 10000
	ERTDefaultBandFactor    = 1.05
	ERTDefaultMinBinCount   = 6
	ERTDefaultMergeRatio    = 1.15

	ERTInitA     = -1.0
	ERTInitAlpha = 2.0
	ERTInitBeta  = 1.0
)

type ERTPlateauConfig struct {
	NumBins     int     `json:"num_bins"`
	BandFactor  float64 `json:"band_factor"`
	MinBinCount int     `json:"min_bin_count"`
	MergeRatio  float64 `json:"merge_ratio"`
	AllowSparse bool    `json:"allow_sparse"`
}

func DefaultERTPlateauConfig() ERTPlateauConfig {
	return ERTPlateauConfig{
		NumBins:     ERTDefaultHistogramBins,
		BandFactor:  ERTDefaultBandFactor,
		MinBinCount: ERTDefaultMinBinCount,
		MergeRatio:  ERTDefaultMergeRatio,
		AllowSparse: false,
	}
}

type ERTPlateau struct {
	Tier          string  `json:"tier"`
	BandwidthGBps float64 `json:"bandwidth_gbps"`
	PeakBinCount  int     `json:"peak_bin_count"`
	SampleCount   int     `json:"sample_count"`
	MinSizeMB     int     `json:"min_size_mb"`
	MaxSizeMB     int     `json:"max_size_mb"`
	MinSizeBytes  int64   `json:"min_size_bytes"`
	MaxSizeBytes  int64   `json:"max_size_bytes"`
}

type ertCandidate struct {
	bw    float64
	count int
}

func normalizeERTConfig(cfg ERTPlateauConfig) ERTPlateauConfig {
	if cfg.NumBins <= 1 {
		cfg.NumBins = ERTDefaultHistogramBins
	}
	if cfg.BandFactor <= 1.0 {
		cfg.BandFactor = ERTDefaultBandFactor
	}
	if cfg.MinBinCount < 0 {
		cfg.MinBinCount = ERTDefaultMinBinCount
	}
	if cfg.MergeRatio <= 1.0 {
		cfg.MergeRatio = ERTDefaultMergeRatio
	}
	return cfg
}

func sweepPointSizeBytes(p SweepPoint) int64 {
	if p.SizeBytes > 0 {
		return p.SizeBytes
	}
	if p.SizeMB > 0 {
		return int64(p.SizeMB) * 1024 * 1024
	}
	return 0
}

func DetectERTPlateaus(points []SweepPoint, cfg ERTPlateauConfig) ([]ERTPlateau, error) {
	cfg = normalizeERTConfig(cfg)

	valid := make([]SweepPoint, 0, len(points))
	for _, p := range points {
		if p.BandwidthGBps > 0 && !math.IsNaN(p.BandwidthGBps) && !math.IsInf(p.BandwidthGBps, 0) {
			valid = append(valid, p)
		}
	}
	if len(valid) < 2 {
		return nil, errors.New("amdgpu: at least two positive-bandwidth sweep points required for ERT plateau detection")
	}

	sort.Slice(valid, func(i, j int) bool {
		si, sj := sweepPointSizeBytes(valid[i]), sweepPointSizeBytes(valid[j])
		if si != sj {
			return si < sj
		}
		return valid[i].SizeMB < valid[j].SizeMB
	})

	minBW, maxBW := valid[0].BandwidthGBps, valid[0].BandwidthGBps
	for _, p := range valid[1:] {
		if p.BandwidthGBps < minBW {
			minBW = p.BandwidthGBps
		}
		if p.BandwidthGBps > maxBW {
			maxBW = p.BandwidthGBps
		}
	}

	if maxBW/minBW < cfg.MergeRatio {
		var sum float64
		for _, p := range valid {
			sum += p.BandwidthGBps
		}
		return []ERTPlateau{{
			Tier:          "DRAM",
			BandwidthGBps: sum / float64(len(valid)),
			PeakBinCount:  len(valid),
			SampleCount:   len(valid),
			MinSizeMB:     valid[0].SizeMB,
			MaxSizeMB:     valid[len(valid)-1].SizeMB,
			MinSizeBytes:  sweepPointSizeBytes(valid[0]),
			MaxSizeBytes:  sweepPointSizeBytes(valid[len(valid)-1]),
		}}, nil
	}

	step := (maxBW - minBW) / float64(cfg.NumBins-1)
	diff := make([]int, cfg.NumBins+1)
	for _, p := range valid {
		lo := p.BandwidthGBps / cfg.BandFactor
		hi := p.BandwidthGBps * cfg.BandFactor
		idxLo := int(math.Ceil((lo - minBW) / step))
		idxHi := int(math.Floor((hi - minBW) / step))
		if idxLo < 0 {
			idxLo = 0
		}
		if idxHi >= cfg.NumBins {
			idxHi = cfg.NumBins - 1
		}
		if idxLo <= idxHi {
			diff[idxLo]++
			diff[idxHi+1]--
		}
	}

	counts := make([]int, cfg.NumBins)
	running := 0
	for i := 0; i < cfg.NumBins; i++ {
		running += diff[i]
		counts[i] = running
	}

	threshold := cfg.MinBinCount
	if cfg.AllowSparse && len(valid) <= cfg.MinBinCount {
		threshold = 0
	}

	candidates := extractHistogramPeaks(counts, minBW, step, threshold)
	if len(candidates) == 0 && cfg.AllowSparse && threshold > 0 {
		candidates = extractHistogramPeaks(counts, minBW, step, 0)
	}
	if len(candidates) == 0 {
		return nil, fmt.Errorf("amdgpu: no ERT histogram plateau exceeded count > %d", threshold)
	}

	sort.Slice(candidates, func(i, j int) bool {
		return candidates[i].bw > candidates[j].bw
	})

	merged := make([]ertCandidate, 0, len(candidates))
	for _, c := range candidates {
		if len(merged) == 0 {
			merged = append(merged, c)
			continue
		}
		last := &merged[len(merged)-1]
		if last.bw/c.bw <= cfg.MergeRatio {
			totalWeight := last.count + c.count
			last.bw = (last.bw*float64(last.count) + c.bw*float64(c.count)) / float64(totalWeight)
			if c.count > last.count {
				last.count = c.count
			}
		} else {
			merged = append(merged, c)
		}
	}

	groups := make([][]SweepPoint, len(merged))
	for _, p := range valid {
		bestIdx := 0
		bestDist := math.Abs(math.Log(p.BandwidthGBps / merged[0].bw))
		for i := 1; i < len(merged); i++ {
			d := math.Abs(math.Log(p.BandwidthGBps / merged[i].bw))
			if d < bestDist {
				bestDist = d
				bestIdx = i
			}
		}
		groups[bestIdx] = append(groups[bestIdx], p)
	}

	plateaus := make([]ERTPlateau, 0, len(merged))
	for i, grp := range groups {
		if len(grp) == 0 {
			continue
		}
		var sum float64
		minMB, maxMB := grp[0].SizeMB, grp[0].SizeMB
		minB, maxB := sweepPointSizeBytes(grp[0]), sweepPointSizeBytes(grp[0])
		for _, p := range grp {
			sum += p.BandwidthGBps
			if p.SizeMB < minMB {
				minMB = p.SizeMB
			}
			if p.SizeMB > maxMB {
				maxMB = p.SizeMB
			}
			sb := sweepPointSizeBytes(p)
			if sb < minB {
				minB = sb
			}
			if sb > maxB {
				maxB = sb
			}
		}
		plateaus = append(plateaus, ERTPlateau{
			BandwidthGBps: sum / float64(len(grp)),
			PeakBinCount:  merged[i].count,
			SampleCount:   len(grp),
			MinSizeMB:     minMB,
			MaxSizeMB:     maxMB,
			MinSizeBytes:  minB,
			MaxSizeBytes:  maxB,
		})
	}

	sort.Slice(plateaus, func(i, j int) bool {
		return plateaus[i].BandwidthGBps > plateaus[j].BandwidthGBps
	})
	assignERTPlateauTiers(plateaus)
	return plateaus, nil
}

func extractHistogramPeaks(counts []int, minBW, step float64, threshold int) []ertCandidate {
	var out []ertCandidate
	n := len(counts)
	for i := 0; i < n; {
		if counts[i] <= threshold {
			i++
			continue
		}
		start := i
		maxCnt := counts[i]
		for i < n && counts[i] > threshold {
			if counts[i] > maxCnt {
				maxCnt = counts[i]
			}
			i++
		}
		end := i - 1

		var idxSum float64
		var idxCnt int
		for k := start; k <= end; k++ {
			if counts[k] == maxCnt {
				idxSum += float64(k)
				idxCnt++
			}
		}
		mid := idxSum / float64(idxCnt)
		out = append(out, ertCandidate{
			bw:    minBW + mid*step,
			count: maxCnt,
		})
	}
	return out
}

func assignERTPlateauTiers(plateaus []ERTPlateau) {
	n := len(plateaus)
	if n == 0 {
		return
	}
	if n == 1 {
		plateaus[0].Tier = "DRAM"
		return
	}
	if n == 2 {
		plateaus[0].Tier = "MALL"
		plateaus[1].Tier = "DRAM"
		return
	}
	for i := 0; i < n-1; i++ {
		plateaus[i].Tier = fmt.Sprintf("L%d", i+1)
	}
	plateaus[n-1].Tier = "DRAM"
}

func ERTLogFootprintIntegral(points []SweepPoint) float64 {
	if len(points) < 2 {
		return 0
	}
	sorted := make([]SweepPoint, 0, len(points))
	for _, p := range points {
		if sweepPointSizeBytes(p) > 0 && p.BandwidthGBps > 0 {
			sorted = append(sorted, p)
		}
	}
	if len(sorted) < 2 {
		return 0
	}
	sort.Slice(sorted, func(i, j int) bool {
		return sweepPointSizeBytes(sorted[i]) < sweepPointSizeBytes(sorted[j])
	})
	var area float64
	for i := 0; i < len(sorted)-1; i++ {
		s0 := float64(sweepPointSizeBytes(sorted[i]))
		s1 := float64(sweepPointSizeBytes(sorted[i+1]))
		if s1 <= s0 {
			continue
		}
		area += 0.5 * (sorted[i].BandwidthGBps + sorted[i+1].BandwidthGBps) * (math.Log(s1) - math.Log(s0))
	}
	return area
}

func detectMALLInflectionERT(points []SweepPoint) (boundaryMB int, mallBW float64, dramBW float64, err error) {
	if len(points) < 2 {
		return 0, 0, 0, errors.New("amdgpu: at least two sweep points required for boundary detection")
	}
	cfg := DefaultERTPlateauConfig()
	cfg.AllowSparse = true
	plateaus, err := DetectERTPlateaus(points, cfg)
	if err != nil {
		return 0, 0, 0, err
	}
	if len(plateaus) < 2 {
		return 0, 0, 0, fmt.Errorf("amdgpu: no clear MALL boundary identified (ERT detected %d plateau, want >= 2)", len(plateaus))
	}
	top := plateaus[0]
	bottom := plateaus[len(plateaus)-1]
	return top.MaxSizeMB, top.BandwidthGBps, bottom.BandwidthGBps, nil
}

type ERTFMALadderConfig struct {
	Elements int     `json:"elements"`
	FMACount int     `json:"fma_count"`
	InitA    float64 `json:"init_a"`
	Alpha    float64 `json:"alpha"`
	Beta     float64 `json:"beta"`
}

func DefaultERTFMALadderConfig(elements, fmaCount int) ERTFMALadderConfig {
	return ERTFMALadderConfig{
		Elements: elements,
		FMACount: fmaCount,
		InitA:    ERTInitA,
		Alpha:    ERTInitAlpha,
		Beta:     ERTInitBeta,
	}
}

type ERTFMALadderResult struct {
	Elements            int     `json:"elements"`
	FMACount            int     `json:"fma_count"`
	TotalFLOPs          int64   `json:"total_flops"`
	TotalBytes          int64   `json:"total_bytes"`
	ArithmeticIntensity float64 `json:"arithmetic_intensity"`
	InvariantPreserved  bool    `json:"invariant_preserved"`
	MaxAbsDrift         float64 `json:"max_abs_drift"`
	Checksum            float64 `json:"checksum"`
}

func RunERTFMALadder(cfg ERTFMALadderConfig) (ERTFMALadderResult, error) {
	if cfg.Elements <= 0 {
		return ERTFMALadderResult{}, errors.New("amdgpu: ERT FMA ladder requires elements > 0")
	}
	if cfg.FMACount <= 0 {
		return ERTFMALadderResult{}, errors.New("amdgpu: ERT FMA ladder requires fma_count > 0")
	}
	if cfg.InitA == 0 && cfg.Alpha == 0 && cfg.Beta == 0 {
		cfg.InitA = ERTInitA
		cfg.Alpha = ERTInitAlpha
		cfg.Beta = ERTInitBeta
	}

	buf := make([]float64, cfg.Elements)
	for i := range buf {
		buf[i] = cfg.InitA
	}

	var maxDrift float64
	var checksum float64
	invariant := true
	for i := range buf {
		x := buf[i]
		for k := 0; k < cfg.FMACount; k++ {
			x = math.FMA(x, cfg.Alpha, cfg.Beta)
		}
		buf[i] = x
		if math.IsNaN(x) || math.IsInf(x, 0) {
			invariant = false
			maxDrift = math.Inf(1)
			continue
		}
		drift := math.Abs(x - cfg.InitA)
		if drift > maxDrift {
			maxDrift = drift
		}
		if drift > 0 {
			invariant = false
		}
		checksum += x
	}

	totalFLOPs := int64(cfg.Elements) * int64(cfg.FMACount) * 2
	totalBytes := int64(cfg.Elements) * 8 * 2
	ai := float64(totalFLOPs) / float64(totalBytes)

	return ERTFMALadderResult{
		Elements:            cfg.Elements,
		FMACount:            cfg.FMACount,
		TotalFLOPs:          totalFLOPs,
		TotalBytes:          totalBytes,
		ArithmeticIntensity: ai,
		InvariantPreserved:  invariant,
		MaxAbsDrift:         maxDrift,
		Checksum:            checksum,
	}, nil
}
