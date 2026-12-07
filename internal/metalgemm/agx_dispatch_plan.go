package metalgemm

const (
	agxDefaultSIMDWidth        = 32
	agxDefaultMaxThreadsPerTG  = 1024
	agxDefaultTGMemBytes       = 32768
	agxDefaultMaxGPR32         = 128
	agxHalfStagingGPRThreshold = 64
	agxSplitKVMinTokens        = 512
	agxSplitKVDefaultChunk     = 512
	agxSplitKVMinSplits        = 1
	agxSplitKVMaxSplits        = 64
	agxSplitKVCoreMultiplier   = 8
	agxBankPadBytes            = 16
)

type AGXDispatchProfile struct {
	Label             string
	GPUCores          int
	SIMDWidth         int
	MaxThreadsPerTG   int
	TGMemBytes        int
	MaxGPR32PerThread int
	DynamicCaching    bool
}

func DefaultAGXDispatchProfile(gpuCores int) AGXDispatchProfile {
	if gpuCores <= 0 {
		gpuCores = 8
	}
	return AGXDispatchProfile{
		Label:             "agx-generic",
		GPUCores:          gpuCores,
		SIMDWidth:         agxDefaultSIMDWidth,
		MaxThreadsPerTG:   agxDefaultMaxThreadsPerTG,
		TGMemBytes:        agxDefaultTGMemBytes,
		MaxGPR32PerThread: agxDefaultMaxGPR32,
		DynamicCaching:    gpuCores >= 18,
	}
}

func (p AGXDispatchProfile) normalized() AGXDispatchProfile {
	if p.GPUCores <= 0 {
		p.GPUCores = 8
	}
	if p.SIMDWidth <= 0 {
		p.SIMDWidth = agxDefaultSIMDWidth
	}
	if p.MaxThreadsPerTG <= 0 {
		p.MaxThreadsPerTG = agxDefaultMaxThreadsPerTG
	}
	if p.TGMemBytes <= 0 {
		p.TGMemBytes = agxDefaultTGMemBytes
	}
	if p.MaxGPR32PerThread <= 0 {
		p.MaxGPR32PerThread = agxDefaultMaxGPR32
	}
	return p
}

type AGXSplitKVPlan struct {
	Active       bool
	NumSplits    int
	ChunkSize    int
	BaseGridTGs  int
	TotalGridTGs int
	ThreadsPerTG int
	Reason       string
}

func PlanAGXSplitKV(profile AGXDispatchProfile, numQueryHeads, batch, kvTokens, chunkSize int) AGXSplitKVPlan {
	p := profile.normalized()
	if numQueryHeads <= 0 {
		numQueryHeads = 1
	}
	if batch <= 0 {
		batch = 1
	}
	if chunkSize <= 0 {
		chunkSize = agxSplitKVDefaultChunk
	}
	baseGrid := numQueryHeads * batch
	plan := AGXSplitKVPlan{
		Active:       false,
		NumSplits:    agxSplitKVMinSplits,
		ChunkSize:    chunkSize,
		BaseGridTGs:  baseGrid,
		TotalGridTGs: baseGrid,
		ThreadsPerTG: p.SIMDWidth,
	}
	if kvTokens < agxSplitKVMinTokens {
		plan.Reason = "kv_below_min_split_tokens"
		return plan
	}
	if baseGrid >= p.GPUCores*agxSplitKVCoreMultiplier {
		plan.Reason = "base_grid_saturates_cores"
		return plan
	}
	splits := (kvTokens + chunkSize - 1) / chunkSize
	if splits < agxSplitKVMinSplits {
		splits = agxSplitKVMinSplits
	}
	if splits > agxSplitKVMaxSplits {
		splits = agxSplitKVMaxSplits
	}
	if splits <= 1 {
		plan.Reason = "single_chunk"
		return plan
	}
	plan.Active = true
	plan.NumSplits = splits
	plan.TotalGridTGs = baseGrid * splits
	plan.Reason = "underfilled_grid_split_kv"
	return plan
}

type AGXGEMVDispatchPlan struct {
	ThreadsPerTG      int
	SIMDgroupsPerTG   int
	RowsPerSIMDgroup  int
	GridTGs           int
	EstGPR32          int
	PreferHalfStaging bool
	EstOccupancy      float64
}

func PlanAGXGEMVDispatch(profile AGXDispatchProfile, outRows, cols, estGPR32 int) AGXGEMVDispatchPlan {
	p := profile.normalized()
	if outRows <= 0 {
		outRows = 1
	}
	if cols <= 0 {
		cols = 256
	}
	if estGPR32 <= 0 {
		estGPR32 = 48
	}

	sgPerTG := 2
	rowsPerSG := 2
	if estGPR32 > agxHalfStagingGPRThreshold {
		sgPerTG = 2
		rowsPerSG = 1
	} else if outRows >= p.GPUCores*16 && cols >= 1024 {
		sgPerTG = 4
		rowsPerSG = 2
	}
	if outRows < p.GPUCores*4 {
		sgPerTG = 1
		rowsPerSG = 1
	}

	rowsPerTG := sgPerTG * rowsPerSG
	gridTGs := (outRows + rowsPerTG - 1) / rowsPerTG
	threadsPerTG := sgPerTG * p.SIMDWidth

	maxSGsPerCore := 32
	if p.DynamicCaching {
		maxSGsPerCore = 48
	}
	cappedGPR := estGPR32
	if cappedGPR > p.MaxGPR32PerThread {
		cappedGPR = p.MaxGPR32PerThread
	}
	rfBudget := p.MaxGPR32PerThread * maxSGsPerCore / 2
	roundedGPR := ((cappedGPR + 7) / 8) * 8
	fitSGs := rfBudget / roundedGPR
	if fitSGs > maxSGsPerCore {
		fitSGs = maxSGsPerCore
	}
	tgsPerCore := fitSGs / sgPerTG
	if tgsPerCore > 16 {
		tgsPerCore = 16
	}
	estOcc := float64(tgsPerCore*sgPerTG) / float64(maxSGsPerCore)
	if estOcc > 1.0 {
		estOcc = 1.0
	}

	return AGXGEMVDispatchPlan{
		ThreadsPerTG:      threadsPerTG,
		SIMDgroupsPerTG:   sgPerTG,
		RowsPerSIMDgroup:  rowsPerSG,
		GridTGs:           gridTGs,
		EstGPR32:          estGPR32,
		PreferHalfStaging: estGPR32 > agxHalfStagingGPRThreshold,
		EstOccupancy:      estOcc,
	}
}

type AGXPrefillTilePlan struct {
	BM             int
	BN             int
	BK             int
	ThreadsPerTG   int
	TGMemBytes     int
	UseHalfWeights bool
	FitsTGMem      bool
}

func agxPrefillTGBytes(bm, bn, bk int, halfWeights bool) int {
	wElem := 4
	if halfWeights {
		wElem = 2
	}
	wPitch := bk + agxBankPadBytes/wElem
	xPitch := bk + agxBankPadBytes/4
	return bn*wPitch*wElem + bm*xPitch*4
}

func PlanAGXPrefillTile(profile AGXDispatchProfile, promptTokens, outRows int, exactHalfWeights bool) AGXPrefillTilePlan {
	p := profile.normalized()
	if promptTokens <= 0 {
		promptTokens = 1
	}
	if outRows <= 0 {
		outRows = 1
	}

	candidates := [][3]int{
		{64, 64, 32},
		{32, 64, 32},
		{32, 32, 32},
		{16, 32, 32},
		{16, 16, 16},
	}
	for _, c := range candidates {
		bm, bn, bk := c[0], c[1], c[2]
		if promptTokens < bm && bm > 16 {
			continue
		}
		if outRows < bn && bn > 16 {
			continue
		}
		bytes := agxPrefillTGBytes(bm, bn, bk, exactHalfWeights)
		if bytes <= p.TGMemBytes {
			return AGXPrefillTilePlan{
				BM:             bm,
				BN:             bn,
				BK:             bk,
				ThreadsPerTG:   4 * p.SIMDWidth,
				TGMemBytes:     bytes,
				UseHalfWeights: exactHalfWeights,
				FitsTGMem:      true,
			}
		}
	}

	fallbackBytes := agxPrefillTGBytes(16, 16, 16, exactHalfWeights)
	return AGXPrefillTilePlan{
		BM:             16,
		BN:             16,
		BK:             16,
		ThreadsPerTG:   4 * p.SIMDWidth,
		TGMemBytes:     fallbackBytes,
		UseHalfWeights: exactHalfWeights,
		FitsTGMem:      fallbackBytes <= p.TGMemBytes,
	}
}
