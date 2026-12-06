package sassmodel

import (
	"fmt"
	"math"
	"sort"
	"strings"

	"github.com/anthony-chaudhary/fak/internal/compute/sassaudit"
)

type Bottleneck string

const (
	BottleneckHBM     Bottleneck = "HBM"
	BottleneckCompute Bottleneck = "COMPUTE"
	BottleneckPipe    Bottleneck = "PIPE"
	BottleneckDep     Bottleneck = "DEP"
)

type DiagnosisCode string

const (
	DiagMemHBM         DiagnosisCode = "MEM_HBM"
	DiagMemWidthNarrow DiagnosisCode = "MEM_WIDTH_NARROW"
	DiagComputeALU     DiagnosisCode = "COMPUTE_ALU"
	DiagPipeI2FU64     DiagnosisCode = "PIPE_I2F_U64"
	DiagPipeSpecial    DiagnosisCode = "PIPE_SPECIAL"
	DiagDepStall       DiagnosisCode = "DEP_STALL"
	DiagLocalSpill     DiagnosisCode = "LOCAL_SPILL"
)

type InstructionMix struct {
	KernelName        string  `json:"kernel_name,omitempty"`
	Arch              string  `json:"arch,omitempty"`
	TotalInsns        int     `json:"total_insns"`
	FP32              int     `json:"fp32"`
	FP16              int     `json:"fp16"`
	HFMA2             int     `json:"hfma2"`
	BF16              int     `json:"bf16"`
	FP64              int     `json:"fp64"`
	I2FU64            int     `json:"i2f_u64"`
	I2FU32            int     `json:"i2f_u32"`
	INT32             int     `json:"int32"`
	UDP               int     `json:"udp"`
	SFU               int     `json:"sfu"`
	LDG32             int     `json:"ldg32"`
	LDG64             int     `json:"ldg64"`
	LDG128            int     `json:"ldg128"`
	STG32             int     `json:"stg32"`
	STG64             int     `json:"stg64"`
	STG128            int     `json:"stg128"`
	LDS               int     `json:"lds"`
	STS               int     `json:"sts"`
	LDL               int     `json:"ldl"`
	STL               int     `json:"stl"`
	HMMA              int     `json:"hmma"`
	GMMA              int     `json:"gmma"`
	GMMAN             int     `json:"gmma_n,omitempty"`
	TCGen05           int     `json:"tcgen05"`
	MMASyncF8F6F4     int     `json:"mma_sync_f8f6f4"`
	BarrierSync       int     `json:"barrier_sync"`
	TotalStallCycles  int     `json:"total_stall_cycles"`
	WaitBarrierCount  int     `json:"wait_barrier_count"`
	WriteBarrierCount int     `json:"write_barrier_count"`
	ReadBarrierCount  int     `json:"read_barrier_count"`
	YieldCount        int     `json:"yield_count"`
	CtrlDecodedCount  int     `json:"ctrl_decoded_count"`
	WarpsPerSM        int     `json:"warps_per_sm,omitempty"`
	LoopIterations    int     `json:"loop_iterations,omitempty"`
	L2HitRate         float64 `json:"l2_hit_rate,omitempty"`
}

func (m InstructionMix) effectiveTotalInsns() int {
	if m.TotalInsns > 0 {
		return m.TotalInsns
	}
	return m.FP32 + m.FP16 + m.HFMA2 + m.BF16 + m.FP64 + m.I2FU64 + m.I2FU32 +
		m.INT32 + m.UDP + m.SFU + m.LDG32 + m.LDG64 + m.LDG128 +
		m.STG32 + m.STG64 + m.STG128 + m.LDS + m.STS + m.LDL + m.STL +
		m.HMMA + m.GMMA + m.TCGen05 + m.MMASyncF8F6F4 + m.BarrierSync
}

type BoundTerm struct {
	Bottleneck Bottleneck `json:"bottleneck"`
	Cycles     float64    `json:"cycles"`
	Share      float64    `json:"share"`
}

type I2FU64Diagnosis struct {
	Count               int     `json:"count"`
	PipeCycles          float64 `json:"pipe_cycles"`
	ReplacedCycles      float64 `json:"replaced_cycles"`
	BaselineTotalCycles float64 `json:"baseline_total_cycles"`
	FixedTotalCycles    float64 `json:"fixed_total_cycles"`
	PredictedSpeedup    float64 `json:"predicted_speedup"`
	IsDominant          bool    `json:"is_dominant"`
}

type Prediction struct {
	Arch              string                `json:"arch"`
	KernelName        string                `json:"kernel_name,omitempty"`
	THBM              float64               `json:"t_hbm"`
	TCompute          float64               `json:"t_compute"`
	TPipe             float64               `json:"t_pipe"`
	TDep              float64               `json:"t_dep"`
	TotalCycles       float64               `json:"total_cycles"`
	TotalNS           float64               `json:"total_ns"`
	Dominant          Bottleneck            `json:"dominant"`
	Diagnosis         DiagnosisCode         `json:"diagnosis"`
	DominantPipe      PipeClass             `json:"dominant_pipe,omitempty"`
	DominantLoadWidth int                   `json:"dominant_load_width,omitempty"`
	EffectiveBWGBps   float64               `json:"effective_bw_gbps"`
	BWUtilization     float64               `json:"bw_utilization"`
	HBMBytesPerWarp   int64                 `json:"hbm_bytes_per_warp"`
	SpillInsns        int                   `json:"spill_insns"`
	PipeCycles        map[PipeClass]float64 `json:"pipe_cycles"`
	RankedBounds      []BoundTerm           `json:"ranked_bounds"`
	I2FU64Penalty     *I2FU64Diagnosis      `json:"i2f_u64_penalty,omitempty"`
}

func ParseCtrl(hi uint64) sassaudit.ControlWord {
	return sassaudit.ParseCtrl(hi)
}

func ParseSASS(disasm string) (InstructionMix, error) {
	kernels, err := sassaudit.ParseDisasm(disasm)
	if err != nil {
		return InstructionMix{}, fmt.Errorf("sassmodel: parse sass: %w", err)
	}
	if len(kernels) == 0 {
		return InstructionMix{}, ErrEmptyMix
	}
	k := kernels[0]
	mix := InstructionMix{
		KernelName: k.Name,
		Arch:       NormalizeArch(k.Arch),
		TotalInsns: len(k.Instructions),
	}
	for _, ins := range k.Instructions {
		classifyInstruction(&mix, ins)
		if ins.HasCtrl {
			mix.CtrlDecodedCount++
			mix.TotalStallCycles += int(ins.Ctrl.Stall)
			if ins.Ctrl.Yield {
				mix.YieldCount++
			}
			if ins.Ctrl.HasWriteBarrier() {
				mix.WriteBarrierCount++
			}
			if ins.Ctrl.HasReadBarrier() {
				mix.ReadBarrierCount++
			}
			if ins.Ctrl.WaitMask != 0 {
				mix.WaitBarrierCount++
			}
		}
	}
	return mix, nil
}

func PredictSASS(profile ArchProfile, disasm string) (Prediction, error) {
	mix, err := ParseSASS(disasm)
	if err != nil {
		return Prediction{}, err
	}
	return PredictKernel(profile, mix), nil
}

func PredictKernel(profile ArchProfile, mix InstructionMix) Prediction {
	pred := predictCore(profile, mix)
	if mix.I2FU64 > 0 {
		fixedMix := mix
		fixedMix.I2FU32 += fixedMix.I2FU64
		fixedMix.I2FU64 = 0
		fixedPred := predictCore(profile, fixedMix)
		speedup := 1.0
		if fixedPred.TotalCycles > 0 {
			speedup = pred.TotalCycles / fixedPred.TotalCycles
		}
		replacedCyc := 0.0
		if spec, ok := profile.Pipe(PipeINT32); ok {
			subCores := maxInt(profile.SubCoresPerSM, 1)
			warps := resolveWarps(profile, mix)
			iters := maxInt(mix.LoopIterations, 1)
			replacedCyc = (float64(mix.I2FU64) * float64(warps) * float64(iters) * float64(spec.InitiationInterval)) / float64(subCores)
		}
		pred.I2FU64Penalty = &I2FU64Diagnosis{
			Count:               mix.I2FU64,
			PipeCycles:          pred.PipeCycles[PipeI2FU64],
			ReplacedCycles:      replacedCyc,
			BaselineTotalCycles: pred.TotalCycles,
			FixedTotalCycles:    fixedPred.TotalCycles,
			PredictedSpeedup:    speedup,
			IsDominant:          pred.Dominant == BottleneckPipe && pred.DominantPipe == PipeI2FU64,
		}
	}
	return pred
}

func predictCore(profile ArchProfile, mix InstructionMix) Prediction {
	subCores := maxInt(profile.SubCoresPerSM, 1)
	numSMs := maxInt(profile.NumSMs, 1)
	clockGHz := profile.ClockGHz
	if clockGHz <= 0 {
		clockGHz = 2.0
	}
	warps := resolveWarps(profile, mix)
	iters := maxInt(mix.LoopIterations, 1)
	l2Hit := mix.L2HitRate
	if l2Hit <= 0 {
		l2Hit = profile.DefaultL2HitRate
	}
	if l2Hit < 0 {
		l2Hit = 0
	}
	if l2Hit > 0.99 {
		l2Hit = 0.99
	}
	missFrac := 1.0 - l2Hit
	warpsPerSubCore := math.Max(float64(warps)/float64(subCores), 1.0)

	b32 := int64(mix.LDG32+mix.STG32+mix.LDL+mix.STL) * 128
	b64 := int64(mix.LDG64+mix.STG64) * 256
	b128 := int64(mix.LDG128+mix.STG128) * 512
	totalBytesPerWarp := b32 + b64 + b128

	var tHBMNS float64
	addHBM := func(bytesPerWarp int64, widthBits int) {
		if bytesPerWarp <= 0 {
			return
		}
		bw := profile.BandwidthForWidth(widthBits)
		if bw <= 0 {
			return
		}
		perSMBW := bw / float64(numSMs)
		bytesSM := float64(bytesPerWarp) * float64(warps) * float64(iters) * missFrac
		tHBMNS += bytesSM / perSMBW
	}
	addHBM(b32, 32)
	addHBM(b64, 64)
	addHBM(b128, 128)
	tHBM := tHBMNS * clockGHz

	var effBW float64
	if tHBMNS > 0 {
		totalBytesSM := float64(totalBytesPerWarp) * float64(warps) * float64(iters) * missFrac
		effBW = (totalBytesSM / tHBMNS) * float64(numSMs)
	}
	var bwUtil float64
	if profile.PeakHBMGBps > 0 && effBW > 0 {
		bwUtil = effBW / profile.PeakHBMGBps
	}

	pipeCycles := make(map[PipeClass]float64)
	calcPipe := func(p PipeClass, count int) float64 {
		if count <= 0 {
			return 0
		}
		ii := resolvePipeII(profile, p, mix)
		cyc := (float64(count) * float64(warps) * float64(iters) * float64(ii)) / float64(subCores)
		pipeCycles[p] = cyc
		return cyc
	}

	tCompute := 0.0
	tCompute += calcPipe(PipeFP32, mix.FP32)
	tCompute += calcPipe(PipeFP16, mix.FP16)
	tCompute += calcPipe(PipeHFMA2, mix.HFMA2)
	tCompute += calcPipe(PipeBF16, mix.BF16)
	tCompute += calcPipe(PipeINT32, mix.INT32+mix.I2FU32)
	tCompute += calcPipe(PipeHMMA, mix.HMMA)
	tCompute += calcPipe(PipeGMMA, mix.GMMA)
	tCompute += calcPipe(PipeTCGen05, mix.TCGen05)
	tCompute += calcPipe(PipeMMASyncF8F6F4, mix.MMASyncF8F6F4)

	specialCounts := []struct {
		pipe  PipeClass
		count int
	}{
		{PipeI2FU64, mix.I2FU64},
		{PipeFP64, mix.FP64},
		{PipeSFU, mix.SFU},
		{PipeLDS, mix.LDS},
		{PipeSTS, mix.STS},
		{PipeUDP, mix.UDP},
		{PipeLDL, mix.LDL},
		{PipeSTL, mix.STL},
		{PipeLDG, mix.LDG32 + mix.LDG64 + mix.LDG128},
		{PipeSTG, mix.STG32 + mix.STG64 + mix.STG128},
	}

	tPipe := 0.0
	var dominantSpecialPipe PipeClass
	for _, sc := range specialCounts {
		cyc := calcPipe(sc.pipe, sc.count)
		if cyc > tPipe {
			tPipe = cyc
			dominantSpecialPipe = sc.pipe
		}
	}

	barrierWaitLat := resolveBarrierWaitLatency(profile, mix, l2Hit)
	const barrierSyncLat = 20.0
	warpDepCycles := (float64(mix.TotalStallCycles) +
		float64(mix.WaitBarrierCount)*barrierWaitLat +
		float64(mix.BarrierSync)*barrierSyncLat) * float64(iters)

	insns := mix.effectiveTotalInsns()
	unhiddenStall := 0.0
	if insns > 0 && mix.TotalStallCycles > 0 {
		avgStall := float64(mix.TotalStallCycles) / float64(insns)
		if avgStall > warpsPerSubCore {
			unhiddenStall = (avgStall - warpsPerSubCore) * float64(insns) * warpsPerSubCore * float64(iters)
		}
	}
	syncSerialized := float64(mix.BarrierSync) * barrierSyncLat * warpsPerSubCore * float64(iters)
	tDep := math.Max(warpDepCycles, unhiddenStall+syncSerialized)

	bounds := []BoundTerm{
		{Bottleneck: BottleneckHBM, Cycles: tHBM},
		{Bottleneck: BottleneckCompute, Cycles: tCompute},
		{Bottleneck: BottleneckPipe, Cycles: tPipe},
		{Bottleneck: BottleneckDep, Cycles: tDep},
	}
	sort.SliceStable(bounds, func(i, j int) bool {
		return bounds[i].Cycles > bounds[j].Cycles
	})

	totalCycles := bounds[0].Cycles
	if totalCycles > 0 {
		for i := range bounds {
			bounds[i].Share = bounds[i].Cycles / totalCycles
		}
	}

	dominant := bounds[0].Bottleneck
	domLoadWidth := resolveDominantLoadWidth(mix)
	diagnosis := classifyDiagnosis(dominant, dominantSpecialPipe, domLoadWidth, mix, totalBytesPerWarp)

	dominantPipe := dominantSpecialPipe
	if dominant == BottleneckCompute {
		dominantPipe = maxPipeFrom(pipeCycles,
			PipeFP32, PipeFP16, PipeHFMA2, PipeBF16, PipeINT32,
			PipeHMMA, PipeGMMA, PipeTCGen05, PipeMMASyncF8F6F4)
	}

	return Prediction{
		Arch:              profile.Arch,
		KernelName:        mix.KernelName,
		THBM:              tHBM,
		TCompute:          tCompute,
		TPipe:             tPipe,
		TDep:              tDep,
		TotalCycles:       totalCycles,
		TotalNS:           totalCycles / clockGHz,
		Dominant:          dominant,
		Diagnosis:         diagnosis,
		DominantPipe:      dominantPipe,
		DominantLoadWidth: domLoadWidth,
		EffectiveBWGBps:   effBW,
		BWUtilization:     bwUtil,
		HBMBytesPerWarp:   totalBytesPerWarp,
		SpillInsns:        mix.LDL + mix.STL,
		PipeCycles:        pipeCycles,
		RankedBounds:      bounds,
	}
}

func resolveWarps(profile ArchProfile, mix InstructionMix) int {
	if mix.WarpsPerSM > 0 {
		return mix.WarpsPerSM
	}
	if profile.DefaultWarpsPerSM > 0 {
		return profile.DefaultWarpsPerSM
	}
	return 32
}

func resolvePipeII(profile ArchProfile, p PipeClass, mix InstructionMix) int {
	if p == PipeGMMA && mix.GMMAN > 0 {
		return LookupGMMA(mix.GMMAN).InitiationInterval
	}
	if spec, ok := profile.Pipe(p); ok && spec.InitiationInterval > 0 {
		return spec.InitiationInterval
	}
	switch p {
	case PipeI2FU64, PipeFP64:
		return 64
	case PipeSFU:
		return 8
	case PipeHFMA2, PipeUDP:
		return 1
	case PipeHMMA, PipeLDG, PipeSTG, PipeLDL, PipeSTL:
		return 4
	default:
		return 2
	}
}

func resolvePipeLatency(profile ArchProfile, p PipeClass) int {
	if spec, ok := profile.Pipe(p); ok && spec.Latency > 0 {
		return spec.Latency
	}
	switch p {
	case PipeLDG, PipeSTG, PipeLDL, PipeSTL:
		return 260
	case PipeLDS, PipeSTS, PipeFP64, PipeI2FU64:
		return 24
	case PipeSFU:
		return 23
	default:
		return 4
	}
}

func resolveBarrierWaitLatency(profile ArchProfile, mix InstructionMix, l2Hit float64) float64 {
	if mix.LDG32+mix.LDG64+mix.LDG128+mix.LDL > 0 {
		ldgLat := float64(resolvePipeLatency(profile, PipeLDG))
		l1Lat := 32.0
		if profile.LDGL1Latency > 0 {
			l1Lat = float64(profile.LDGL1Latency)
		}
		return ldgLat*(1.0-l2Hit) + l1Lat*l2Hit
	}
	if mix.LDS > 0 {
		return float64(resolvePipeLatency(profile, PipeLDS))
	}
	if mix.TCGen05 > 0 {
		return float64(resolvePipeLatency(profile, PipeTCGen05))
	}
	if mix.GMMA > 0 {
		if mix.GMMAN > 0 {
			return float64(LookupGMMA(mix.GMMAN).Latency)
		}
		return float64(resolvePipeLatency(profile, PipeGMMA))
	}
	if mix.I2FU64 > 0 {
		return float64(resolvePipeLatency(profile, PipeI2FU64))
	}
	if mix.SFU > 0 {
		return float64(resolvePipeLatency(profile, PipeSFU))
	}
	return 16.0
}

func resolveDominantLoadWidth(mix InstructionMix) int {
	b32 := int64(mix.LDG32) * 128
	b64 := int64(mix.LDG64) * 256
	b128 := int64(mix.LDG128) * 512
	if b32 == 0 && b64 == 0 && b128 == 0 {
		b32 = int64(mix.STG32) * 128
		b64 = int64(mix.STG64) * 256
		b128 = int64(mix.STG128) * 512
	}
	if b32 == 0 && b64 == 0 && b128 == 0 {
		return 0
	}
	if b128 >= b64 && b128 >= b32 {
		return 128
	}
	if b64 >= b32 {
		return 64
	}
	return 32
}

func classifyDiagnosis(dominant Bottleneck, dominantPipe PipeClass, domLoadWidth int, mix InstructionMix, totalBytesPerWarp int64) DiagnosisCode {
	switch dominant {
	case BottleneckPipe:
		if dominantPipe == PipeI2FU64 {
			return DiagPipeI2FU64
		}
		if dominantPipe == PipeLDL || dominantPipe == PipeSTL {
			return DiagLocalSpill
		}
		return DiagPipeSpecial
	case BottleneckHBM:
		spillBytes := int64(mix.LDL+mix.STL) * 128
		if spillBytes > 0 && totalBytesPerWarp > 0 && spillBytes*2 >= totalBytesPerWarp {
			return DiagLocalSpill
		}
		if domLoadWidth == 32 && mix.LDG32 > 0 {
			return DiagMemWidthNarrow
		}
		return DiagMemHBM
	case BottleneckCompute:
		return DiagComputeALU
	default:
		return DiagDepStall
	}
}

func maxPipeFrom(pipeCycles map[PipeClass]float64, candidates ...PipeClass) PipeClass {
	var best PipeClass
	bestVal := -1.0
	for _, p := range candidates {
		if v := pipeCycles[p]; v > bestVal && v > 0 {
			bestVal = v
			best = p
		}
	}
	return best
}

func classifyInstruction(mix *InstructionMix, ins sassaudit.Instruction) {
	classifyInstructionN(mix, ins, 1)
}

func classifyInstructionN(mix *InstructionMix, ins sassaudit.Instruction, n int) {
	if n <= 0 {
		return
	}
	base := ins.BaseOp
	switch base {
	case "I2F", "I2FP":
		if ins.HasModifier("U64") || ins.HasModifier("S64") || ins.HasModifier("F64") {
			mix.I2FU64 += n
		} else {
			mix.I2FU32 += n
		}
	case "F2I":
		if ins.HasModifier("U64") || ins.HasModifier("S64") || ins.HasModifier("F64") {
			mix.FP64 += n
		} else {
			mix.FP32 += n
		}
	case "DFMA", "DADD", "DMUL", "DSETP", "DMNMX":
		mix.FP64 += n
	case "HFMA2":
		if ins.HasModifier("BF16") {
			mix.BF16 += n
		} else {
			mix.HFMA2 += n
		}
	case "HADD2", "HMUL2", "HSETP2", "HSET2", "HMNMX2":
		if ins.HasModifier("BF16") {
			mix.BF16 += n
		} else {
			mix.FP16 += n
		}
	case "FFMA", "FADD", "FMUL", "FSETP", "FSEL", "FMNMX", "F2F", "FCHK":
		if ins.HasModifier("F64") {
			mix.FP64 += n
		} else if ins.HasModifier("BF16") {
			mix.BF16 += n
		} else {
			mix.FP32 += n
		}
	case "MUFU":
		mix.SFU += n
	case "LDG":
		switch {
		case ins.HasModifier("128"):
			mix.LDG128 += n
		case ins.HasModifier("64"):
			mix.LDG64 += n
		default:
			mix.LDG32 += n
		}
	case "STG":
		switch {
		case ins.HasModifier("128"):
			mix.STG128 += n
		case ins.HasModifier("64"):
			mix.STG64 += n
		default:
			mix.STG32 += n
		}
	case "LDS":
		mix.LDS += n
	case "STS":
		mix.STS += n
	case "LDL":
		mix.LDL += n
	case "STL":
		mix.STL += n
	case "HMMA":
		if ins.HasModifier("F8F6F4") || ins.HasModifier("E2M1") {
			mix.MMASyncF8F6F4 += n
		} else {
			mix.HMMA += n
		}
	case "GMMA", "WGMMA":
		mix.GMMA += n
	case "UTCOMMA", "TCGEN05", "UMMA", "UTC":
		mix.TCGen05 += n
	case "QGMMA", "OMMA", "IMMA":
		if ins.HasModifier("F8F6F4") || ins.HasModifier("E2M1") || ins.HasModifier("SF") {
			mix.MMASyncF8F6F4 += n
		} else {
			mix.HMMA += n
		}
	case "BAR", "BSYNC", "MEMBAR", "DEPBAR", "WARPSYNC":
		mix.BarrierSync += n
	case "IADD3", "IADD", "IMAD", "IDP", "SHFL", "ISETP", "LOP3", "SHF", "LEA", "PRMT", "MOV", "SEL", "POPC", "FLO", "BREV", "CS2R", "S2R":
		mix.INT32 += n
	default:
		if strings.HasPrefix(base, "U") || base == "LDCU" || base == "LDC" || base == "S2UR" || base == "R2UR" {
			mix.UDP += n
		} else if strings.HasPrefix(base, "MMA") {
			if ins.HasModifier("F8F6F4") || strings.Contains(ins.RawOpcode, "F8F6F4") {
				mix.MMASyncF8F6F4 += n
			} else {
				mix.HMMA += n
			}
		} else if strings.HasPrefix(base, "TCGEN05") {
			mix.TCGen05 += n
		}
	}
}

func maxInt(a, b int) int {
	if a > b {
		return a
	}
	return b
}
