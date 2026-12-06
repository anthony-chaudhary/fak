package sassmodel

import (
	"errors"
	"fmt"
	"math"
	"strconv"
	"strings"

	"github.com/anthony-chaudhary/fak/internal/compute/sassaudit"
	"github.com/anthony-chaudhary/fak/internal/compute/sasscorpus"
)

var (
	ErrNilCorpus      = errors.New("sassmodel: nil sasscorpus")
	ErrKernelNotFound = errors.New("sassmodel: kernel not found in corpus")
)

func ArchProfileFromEmbeddedCorpus(arch string) (ArchProfile, error) {
	corpus, err := sasscorpus.LoadEmbedded()
	if err != nil {
		return ArchProfile{}, fmt.Errorf("sassmodel: load embedded corpus: %w", err)
	}
	return ArchProfileFromCorpus(corpus, arch)
}

func ArchProfileFromCorpus(corpus *sasscorpus.Corpus, arch string) (ArchProfile, error) {
	if corpus == nil {
		return ArchProfile{}, ErrNilCorpus
	}
	base, err := LookupArchProfile(arch)
	if err != nil {
		return ArchProfile{}, err
	}
	rawArch := strings.ToLower(strings.TrimSpace(arch))
	normArch := NormalizeArch(arch)
	archTag := strings.ReplaceAll(normArch, "_", "")

	for _, rec := range corpus.Microarch {
		if !strings.EqualFold(strings.TrimSpace(rec.ProvenanceTag), "measured") {
			continue
		}
		if !microarchMatchesArch(rec.ArchOrScope, rawArch, normArch) {
			continue
		}
		applyMeasuredMicroarch(&base, rec, archTag)
	}
	if base.LoadWidthBWGBps != nil {
		if bw128 := base.LoadWidthBWGBps[128]; bw128 > base.PeakHBMGBps {
			base.PeakHBMGBps = bw128
		}
	}
	return base, nil
}

func InstructionMixFromCorpusKernel(rec sasscorpus.KernelRecord) InstructionMix {
	mix := InstructionMix{
		KernelName: rec.KernelName,
		Arch:       NormalizeArch(rec.ArchFloor),
	}

	totalInsns := launchInt(rec.Launch, "nvdisasm_sm120_instrs")
	if totalInsns <= 0 {
		for k, v := range rec.Launch {
			if strings.HasPrefix(k, "nvdisasm_") && strings.HasSuffix(k, "_instrs") {
				if n := anyToInt(v); n > totalInsns {
					totalInsns = n
				}
			}
		}
	}
	if totalInsns <= 0 {
		totalInsns = launchInt(rec.Launch, "total_insns")
	}

	nOps := len(rec.SASSOrISAMix)
	if nOps > 0 {
		if totalInsns <= 0 {
			totalInsns = nOps
		}
		weightSum := nOps * (nOps + 1) / 2
		assigned := 0
		counts := make([]int, nOps)
		for i := 0; i < nOps; i++ {
			w := nOps - i
			c := (totalInsns * w) / weightSum
			if c == 0 && totalInsns >= nOps {
				c = 1
			}
			counts[i] = c
			assigned += c
		}
		if rem := totalInsns - assigned; rem > 0 {
			counts[0] += rem
		}
		for i, rawOp := range rec.SASSOrISAMix {
			if counts[i] > 0 {
				classifyInstructionN(&mix, parseCorpusOpcode(rawOp), counts[i])
			}
		}
		mix.TotalInsns = totalInsns
	} else if totalInsns > 0 {
		mix.TotalInsns = totalInsns
	}

	if hist := launchIntSlice(rec.Launch, "nvdisasm_sm120_delay_hist"); len(hist) > 0 {
		for delay, cnt := range hist {
			if cnt > 0 {
				mix.TotalStallCycles += delay * cnt
				mix.CtrlDecodedCount += cnt
			}
		}
	}
	if y := launchInt(rec.Launch, "nvdisasm_sm120_yield_b109_zero"); y > 0 {
		mix.YieldCount = y
	}
	if regs := launchInt(rec.Launch, "registers_per_thread"); regs > 0 {
		warps := 65536 / (regs * 32)
		if warps > 48 {
			warps = 48
		}
		warps = (warps / 4) * 4
		if warps < 4 {
			warps = 4
		}
		mix.WarpsPerSM = warps
	}
	spillBytes := launchInt(rec.Launch, "local_bytes") + launchInt(rec.Launch, "stack_bytes")
	if spillBytes > 0 && mix.LDL == 0 && mix.STL == 0 {
		spillWords := maxInt(1, spillBytes/4)
		mix.LDL += spillWords
		mix.STL += spillWords
		if mix.TotalInsns > 0 {
			mix.TotalInsns += spillWords * 2
		}
	}
	if barriers := launchInt(rec.Launch, "barriers"); barriers > 0 {
		mix.BarrierSync += barriers
	}
	return mix
}

func PredictFromCorpusKernel(corpus *sasscorpus.Corpus, kernelIDOrName, arch string) (Prediction, error) {
	if corpus == nil {
		return Prediction{}, ErrNilCorpus
	}
	rec, ok := findCorpusKernel(corpus.Kernels, kernelIDOrName)
	if !ok {
		return Prediction{}, fmt.Errorf("%w: %q", ErrKernelNotFound, kernelIDOrName)
	}
	targetArch := strings.TrimSpace(arch)
	if targetArch == "" {
		targetArch = rec.ArchFloor
	}
	profile, err := ArchProfileFromCorpus(corpus, targetArch)
	if err != nil {
		return Prediction{}, err
	}
	mix := InstructionMixFromCorpusKernel(rec)
	if mix.effectiveTotalInsns() == 0 {
		return Prediction{}, ErrEmptyMix
	}
	return PredictKernel(profile, mix), nil
}

func findCorpusKernel(kernels []sasscorpus.KernelRecord, key string) (sasscorpus.KernelRecord, bool) {
	q := strings.TrimSpace(key)
	if q == "" {
		return sasscorpus.KernelRecord{}, false
	}
	for _, k := range kernels {
		if k.ID == q {
			return k, true
		}
	}
	for _, k := range kernels {
		if k.SymbolMangled != "" && k.SymbolMangled == q {
			return k, true
		}
	}
	var fallback sasscorpus.KernelRecord
	foundFallback := false
	for _, k := range kernels {
		if k.KernelName == q {
			if k.SASSDisasmStatus == "verified_nvdisasm" {
				return k, true
			}
			if !foundFallback {
				fallback = k
				foundFallback = true
			}
		}
	}
	return fallback, foundFallback
}

func applyMeasuredMicroarch(p *ArchProfile, rec sasscorpus.MicroarchRecord, archTag string) {
	if p.Pipes == nil {
		p.Pipes = make(map[PipeClass]PipeSpec)
	}

	if rec.RecordType == "sm_arch_spec" {
		if v, ok := lookupNumericForArch(rec.NumericFields, "measured_fp64_inverse_ratio", archTag); ok && v > 0 {
			setPipeII(p, PipeFP64, roundPos(v))
		}
		for k, v := range rec.NumericFields {
			if v <= 0 {
				continue
			}
			if strings.HasPrefix(k, "measured_sm_count_") {
				p.NumSMs = roundPos(v)
			} else if strings.HasPrefix(k, "measured_clock_mhz_") {
				p.ClockGHz = v / 1000.0
			}
		}
		return
	}

	if rec.RecordType != "sm_pipe_envelope" {
		return
	}

	pipeName := strings.ToUpper(strings.TrimSpace(rec.StringFields["pipe"]))

	if v, ok := lookupNumericForArch(rec.NumericFields, "load_width_32_gbps", archTag); ok && v > 0 {
		setLoadWidthBW(p, 32, v)
	}
	if v, ok := lookupNumericForArch(rec.NumericFields, "load_width_64_gbps", archTag); ok && v > 0 {
		setLoadWidthBW(p, 64, v)
	}
	if v, ok := lookupNumericForArch(rec.NumericFields, "load_width_128_gbps", archTag); ok && v > 0 {
		setLoadWidthBW(p, 128, v)
	}
	if v, ok := lookupNumericForArch(rec.NumericFields, "peak_hbm_gbps", archTag); ok && v > 0 {
		p.PeakHBMGBps = v
	}

	switch pipeName {
	case "FMA_FP32":
		if v, ok := lookupNumericForArch(rec.NumericFields, "measured_latency_cycles", archTag); ok && v > 0 {
			setPipeLat(p, PipeFP32, roundPos(v))
		}
		if v, ok := lookupNumericForArch(rec.NumericFields, "initiation_interval", archTag); ok && v > 0 {
			setPipeII(p, PipeFP32, roundPos(v))
		}
	case "FMA_FP16":
		if v, ok := lookupNumericForArch(rec.NumericFields, "measured_latency_cycles", archTag); ok && v > 0 {
			setPipeLat(p, PipeHFMA2, roundPos(v))
		}
		if v, ok := lookupNumericForArch(rec.NumericFields, "initiation_interval", archTag); ok && v > 0 {
			setPipeII(p, PipeHFMA2, roundPos(v))
		}
	case "FP64_CONSUMER", "FP64_DC":
		if v, ok := lookupNumericForArch(rec.NumericFields, "measured_dfma_latency_cycles", archTag); ok && v > 0 {
			setPipeLat(p, PipeFP64, roundPos(v))
		} else if v, ok := lookupNumericForArch(rec.NumericFields, "latency_cycles", archTag); ok && v > 0 {
			setPipeLat(p, PipeFP64, roundPos(v))
		}
		if v, ok := lookupNumericForArch(rec.NumericFields, "measured_dadd_latency_cycles", archTag); ok && v > 0 {
			p.DADDLatency = roundPos(v)
		}
		if v, ok := lookupNumericForArch(rec.NumericFields, "measured_fp64_inverse_ratio", archTag); ok && v > 0 {
			setPipeII(p, PipeFP64, roundPos(v))
		} else if v, ok := lookupNumericForArch(rec.NumericFields, "initiation_interval", archTag); ok && v > 0 {
			setPipeII(p, PipeFP64, roundPos(v))
		}
	case "CVT_64_SLOW":
		if v, ok := lookupNumericForArch(rec.NumericFields, "measured_i2f_u32_latency_cycles", archTag); ok && v > 0 {
			setPipeLat(p, PipeINT32, roundPos(v))
		}
		if v, ok := lookupNumericForArch(rec.NumericFields, "measured_i2f_u64_latency_cycles", archTag); ok && v > 0 {
			setPipeLat(p, PipeI2FU64, roundPos(v))
		} else if v, ok := lookupNumericForArch(rec.NumericFields, "latency_cycles", archTag); ok && v > 0 {
			setPipeLat(p, PipeI2FU64, roundPos(v))
		}
		if v, ok := lookupNumericForArch(rec.NumericFields, "measured_i2f_u64_ops_per_cycle", archTag); ok && v > 0 {
			setPipeII(p, PipeI2FU64, roundPos(128.0/v))
		} else if v, ok := lookupNumericForArch(rec.NumericFields, "initiation_interval", archTag); ok && v > 0 {
			setPipeII(p, PipeI2FU64, roundPos(v))
		}
	case "XU_SFU":
		if v, ok := lookupNumericForArch(rec.NumericFields, "measured_mufu_ex2_latency_cycles", archTag); ok && v > 0 {
			setPipeLat(p, PipeSFU, roundPos(v))
		} else if v, ok := lookupNumericForArch(rec.NumericFields, "latency_cycles", archTag); ok && v > 0 {
			setPipeLat(p, PipeSFU, roundPos(v))
		}
		if v, ok := lookupNumericForArch(rec.NumericFields, "measured_mufu_ex2_ops_per_cycle", archTag); ok && v > 0 {
			setPipeII(p, PipeSFU, roundPos(128.0/v))
		} else if v, ok := lookupNumericForArch(rec.NumericFields, "initiation_interval", archTag); ok && v > 0 {
			setPipeII(p, PipeSFU, roundPos(v))
		}
	case "SMEM_LDS":
		if v, ok := lookupNumericForArch(rec.NumericFields, "measured_lds_latency_cycles", archTag); ok && v > 0 {
			lat := roundPos(v)
			setPipeLat(p, PipeLDS, lat)
			setPipeLat(p, PipeSTS, lat)
		}
	case "LSU_L1", "LSU_L2", "LSU_DRAM", "LSU_ASYNC", "TMA_UNIT", "L2_ATOM":
		if v, ok := lookupNumericForArch(rec.NumericFields, "measured_ldg_e128_l1_latency_cycles", archTag); ok && v > 0 {
			p.LDGL1Latency = roundPos(v)
		}
		if v, ok := lookupNumericForArch(rec.NumericFields, "measured_ldg_e128_l2_latency_cycles", archTag); ok && v > 0 {
			lat := roundPos(v)
			setPipeLat(p, PipeLDG, lat)
			setPipeLat(p, PipeSTG, lat)
			setPipeLat(p, PipeLDL, lat)
			setPipeLat(p, PipeSTL, lat)
		}
		if pipeName == "LSU_DRAM" {
			if pt := rec.StringFields["peak_throughput"]; pt != "" {
				if bw, ok := parseLeadingGBps(pt); ok && bw > 0 {
					low := strings.ToLower(pt)
					if strings.Contains(low, "theoretical") {
						p.PeakHBMGBps = bw
					} else if strings.Contains(low, "achieved") {
						setLoadWidthBW(p, 128, bw)
						if p.LoadWidthBWGBps[64] <= 0 || p.LoadWidthBWGBps[64] > bw {
							setLoadWidthBW(p, 64, math.Round(bw*0.55))
						}
						if p.LoadWidthBWGBps[32] <= 0 || p.LoadWidthBWGBps[32] > bw {
							setLoadWidthBW(p, 32, math.Round(bw*0.25))
						}
					}
				}
			}
		}
	default:
		if pc, ok := mapPipeClassName(pipeName); ok {
			if v, ok := lookupNumericForArch(rec.NumericFields, "latency_cycles", archTag); ok && v > 0 {
				setPipeLat(p, pc, roundPos(v))
			}
			if v, ok := lookupNumericForArch(rec.NumericFields, "initiation_interval", archTag); ok && v > 0 {
				setPipeII(p, pc, roundPos(v))
			}
		}
	}
}

func mapPipeClassName(name string) (PipeClass, bool) {
	switch PipeClass(name) {
	case PipeFP32, PipeFP16, PipeHFMA2, PipeBF16, PipeFP64, PipeI2FU64,
		PipeINT32, PipeUDP, PipeSFU, PipeLDG, PipeSTG, PipeLDS, PipeSTS,
		PipeLDL, PipeSTL, PipeHMMA, PipeGMMA, PipeTCGen05, PipeMMASyncF8F6F4:
		return PipeClass(name), true
	default:
		return "", false
	}
}

func lookupNumericForArch(fields map[string]float64, baseKey, archTag string) (float64, bool) {
	if len(fields) == 0 {
		return 0, false
	}
	if archTag != "" {
		if v, ok := fields[baseKey+"_"+archTag]; ok {
			return v, true
		}
	}
	if v, ok := fields[baseKey]; ok {
		return v, true
	}
	return 0, false
}

func setPipeLat(p *ArchProfile, c PipeClass, lat int) {
	if lat <= 0 {
		return
	}
	spec := p.Pipes[c]
	spec.Latency = lat
	p.Pipes[c] = spec
}

func setPipeII(p *ArchProfile, c PipeClass, ii int) {
	if ii <= 0 {
		return
	}
	spec := p.Pipes[c]
	spec.InitiationInterval = ii
	p.Pipes[c] = spec
}

func setLoadWidthBW(p *ArchProfile, width int, bw float64) {
	if bw <= 0 {
		return
	}
	if p.LoadWidthBWGBps == nil {
		p.LoadWidthBWGBps = make(map[int]float64)
	}
	p.LoadWidthBWGBps[width] = bw
}

func roundPos(v float64) int {
	n := int(math.Round(v))
	if n < 1 {
		return 1
	}
	return n
}

func parseLeadingGBps(s string) (float64, bool) {
	fields := strings.Fields(s)
	for i := 0; i+1 < len(fields); i++ {
		unit := strings.ToLower(strings.TrimRight(fields[i+1], ",.;)"))
		if unit == "gb/s" || unit == "gbps" {
			v, err := strconv.ParseFloat(fields[i], 64)
			if err == nil && v > 0 {
				return v, true
			}
		}
	}
	return 0, false
}

func microarchMatchesArch(scope, rawArch, normArch string) bool {
	s := strings.ToLower(strings.TrimSpace(scope))
	if s == "" {
		return false
	}
	targetNum, ok := parseSMNumber(normArch)
	if !ok {
		return false
	}
	if strings.Contains(s, "..") {
		parts := strings.SplitN(s, "..", 2)
		lo, okLo := parseSMNumber(parts[0])
		hi, okHi := parseSMNumber(parts[1])
		if okLo && okHi {
			return targetNum >= lo && targetNum <= hi
		}
	}
	tokens := strings.FieldsFunc(s, func(r rune) bool {
		return r == '/' || r == ' ' || r == ',' || r == '(' || r == ')'
	})
	for _, tok := range tokens {
		if !strings.HasPrefix(tok, "sm_") {
			continue
		}
		if tok == rawArch || tok == normArch {
			return true
		}
		if rawArch != normArch && NormalizeArch(tok) == normArch {
			return true
		}
	}
	return false
}

func parseSMNumber(token string) (int, bool) {
	t := strings.ToLower(strings.TrimSpace(token))
	idx := strings.Index(t, "sm_")
	if idx < 0 {
		return 0, false
	}
	rest := t[idx+3:]
	end := 0
	for end < len(rest) && rest[end] >= '0' && rest[end] <= '9' {
		end++
	}
	if end == 0 {
		return 0, false
	}
	n, err := strconv.Atoi(rest[:end])
	return n, err == nil
}

func parseCorpusOpcode(raw string) sassaudit.Instruction {
	trimmed := strings.ToUpper(strings.TrimSpace(raw))
	parts := strings.Split(trimmed, ".")
	ins := sassaudit.Instruction{
		RawOpcode: trimmed,
		BaseOp:    parts[0],
	}
	if len(parts) > 1 {
		ins.Modifiers = parts[1:]
	}
	return ins
}

func launchInt(m map[string]any, key string) int {
	if m == nil {
		return 0
	}
	return anyToInt(m[key])
}

func anyToInt(v any) int {
	switch x := v.(type) {
	case int:
		return x
	case int64:
		return int(x)
	case float64:
		return int(x)
	case float32:
		return int(x)
	default:
		return 0
	}
}

func launchIntSlice(m map[string]any, key string) []int {
	if m == nil {
		return nil
	}
	raw, ok := m[key]
	if !ok || raw == nil {
		return nil
	}
	switch xs := raw.(type) {
	case []int:
		return xs
	case []any:
		out := make([]int, len(xs))
		for i, item := range xs {
			out[i] = anyToInt(item)
		}
		return out
	default:
		return nil
	}
}
