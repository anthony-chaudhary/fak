package compute

import (
	"errors"
	"fmt"
	"strings"
)

type AGXFamily uint8

const (
	AGXUnknown AGXFamily = iota
	AGXG13
	AGXG14
	AGXG15
	AGXG16
	AGXG17
)

func (f AGXFamily) String() string {
	switch f {
	case AGXG13:
		return "G13"
	case AGXG14:
		return "G14"
	case AGXG15:
		return "G15"
	case AGXG16:
		return "G16"
	case AGXG17:
		return "G17"
	default:
		return "unknown"
	}
}

func (f AGXFamily) HasDynamicCaching() bool {
	return f >= AGXG15
}

func (f AGXFamily) HasNAX() bool {
	return f >= AGXG17
}

type AGXArch struct {
	Target               string
	Label                string
	Family               AGXFamily
	GPUCores             int
	SIMDWidth            int
	MaxThreadsPerTG      int
	MaxGPR32PerThread    int
	MaxUniform32         int
	TGMemBytes           int
	MaxTGPerCore         int
	MaxSIMDgroupsPerCore int
	AsyncScoreboardSlots int
	BandwidthGBps        float64
	DynamicCaching       bool
}

var agxArches = []AGXArch{
	{
		Target: "g13g", Label: "M1", Family: AGXG13, GPUCores: 8,
		SIMDWidth: 32, MaxThreadsPerTG: 1024, MaxGPR32PerThread: 128, MaxUniform32: 256,
		TGMemBytes: 32768, MaxTGPerCore: 16, MaxSIMDgroupsPerCore: 32,
		AsyncScoreboardSlots: 2, BandwidthGBps: 68.25, DynamicCaching: false,
	},
	{
		Target: "g13s", Label: "M1 Pro", Family: AGXG13, GPUCores: 16,
		SIMDWidth: 32, MaxThreadsPerTG: 1024, MaxGPR32PerThread: 128, MaxUniform32: 256,
		TGMemBytes: 32768, MaxTGPerCore: 16, MaxSIMDgroupsPerCore: 32,
		AsyncScoreboardSlots: 2, BandwidthGBps: 200.0, DynamicCaching: false,
	},
	{
		Target: "g13c", Label: "M1 Max", Family: AGXG13, GPUCores: 32,
		SIMDWidth: 32, MaxThreadsPerTG: 1024, MaxGPR32PerThread: 128, MaxUniform32: 256,
		TGMemBytes: 32768, MaxTGPerCore: 16, MaxSIMDgroupsPerCore: 32,
		AsyncScoreboardSlots: 2, BandwidthGBps: 400.0, DynamicCaching: false,
	},
	{
		Target: "g13d", Label: "M1 Ultra", Family: AGXG13, GPUCores: 64,
		SIMDWidth: 32, MaxThreadsPerTG: 1024, MaxGPR32PerThread: 128, MaxUniform32: 256,
		TGMemBytes: 32768, MaxTGPerCore: 16, MaxSIMDgroupsPerCore: 32,
		AsyncScoreboardSlots: 2, BandwidthGBps: 800.0, DynamicCaching: false,
	},
	{
		Target: "g14g", Label: "M2", Family: AGXG14, GPUCores: 10,
		SIMDWidth: 32, MaxThreadsPerTG: 1024, MaxGPR32PerThread: 128, MaxUniform32: 256,
		TGMemBytes: 32768, MaxTGPerCore: 16, MaxSIMDgroupsPerCore: 32,
		AsyncScoreboardSlots: 2, BandwidthGBps: 100.0, DynamicCaching: false,
	},
	{
		Target: "g14s", Label: "M2 Pro", Family: AGXG14, GPUCores: 19,
		SIMDWidth: 32, MaxThreadsPerTG: 1024, MaxGPR32PerThread: 128, MaxUniform32: 256,
		TGMemBytes: 32768, MaxTGPerCore: 16, MaxSIMDgroupsPerCore: 32,
		AsyncScoreboardSlots: 2, BandwidthGBps: 200.0, DynamicCaching: false,
	},
	{
		Target: "g14c", Label: "M2 Max", Family: AGXG14, GPUCores: 38,
		SIMDWidth: 32, MaxThreadsPerTG: 1024, MaxGPR32PerThread: 128, MaxUniform32: 256,
		TGMemBytes: 32768, MaxTGPerCore: 16, MaxSIMDgroupsPerCore: 32,
		AsyncScoreboardSlots: 2, BandwidthGBps: 400.0, DynamicCaching: false,
	},
	{
		Target: "g14d", Label: "M2 Ultra", Family: AGXG14, GPUCores: 76,
		SIMDWidth: 32, MaxThreadsPerTG: 1024, MaxGPR32PerThread: 128, MaxUniform32: 256,
		TGMemBytes: 32768, MaxTGPerCore: 16, MaxSIMDgroupsPerCore: 32,
		AsyncScoreboardSlots: 2, BandwidthGBps: 800.0, DynamicCaching: false,
	},
	{
		Target: "g15g", Label: "M3", Family: AGXG15, GPUCores: 10,
		SIMDWidth: 32, MaxThreadsPerTG: 1024, MaxGPR32PerThread: 128, MaxUniform32: 256,
		TGMemBytes: 32768, MaxTGPerCore: 16, MaxSIMDgroupsPerCore: 48,
		AsyncScoreboardSlots: 2, BandwidthGBps: 100.0, DynamicCaching: true,
	},
	{
		Target: "g15s", Label: "M3 Pro", Family: AGXG15, GPUCores: 18,
		SIMDWidth: 32, MaxThreadsPerTG: 1024, MaxGPR32PerThread: 128, MaxUniform32: 256,
		TGMemBytes: 32768, MaxTGPerCore: 16, MaxSIMDgroupsPerCore: 48,
		AsyncScoreboardSlots: 2, BandwidthGBps: 150.0, DynamicCaching: true,
	},
	{
		Target: "g15c", Label: "M3 Max", Family: AGXG15, GPUCores: 40,
		SIMDWidth: 32, MaxThreadsPerTG: 1024, MaxGPR32PerThread: 128, MaxUniform32: 256,
		TGMemBytes: 32768, MaxTGPerCore: 16, MaxSIMDgroupsPerCore: 48,
		AsyncScoreboardSlots: 2, BandwidthGBps: 400.0, DynamicCaching: true,
	},
	{
		Target: "g15d", Label: "M3 Ultra", Family: AGXG15, GPUCores: 80,
		SIMDWidth: 32, MaxThreadsPerTG: 1024, MaxGPR32PerThread: 128, MaxUniform32: 256,
		TGMemBytes: 32768, MaxTGPerCore: 16, MaxSIMDgroupsPerCore: 48,
		AsyncScoreboardSlots: 2, BandwidthGBps: 800.0, DynamicCaching: true,
	},
	{
		Target: "g16g", Label: "M4", Family: AGXG16, GPUCores: 10,
		SIMDWidth: 32, MaxThreadsPerTG: 1024, MaxGPR32PerThread: 128, MaxUniform32: 256,
		TGMemBytes: 32768, MaxTGPerCore: 16, MaxSIMDgroupsPerCore: 48,
		AsyncScoreboardSlots: 2, BandwidthGBps: 120.0, DynamicCaching: true,
	},
	{
		Target: "g16s", Label: "M4 Pro", Family: AGXG16, GPUCores: 20,
		SIMDWidth: 32, MaxThreadsPerTG: 1024, MaxGPR32PerThread: 128, MaxUniform32: 256,
		TGMemBytes: 32768, MaxTGPerCore: 16, MaxSIMDgroupsPerCore: 48,
		AsyncScoreboardSlots: 2, BandwidthGBps: 273.0, DynamicCaching: true,
	},
	{
		Target: "g16c", Label: "M4 Max", Family: AGXG16, GPUCores: 40,
		SIMDWidth: 32, MaxThreadsPerTG: 1024, MaxGPR32PerThread: 128, MaxUniform32: 256,
		TGMemBytes: 32768, MaxTGPerCore: 16, MaxSIMDgroupsPerCore: 48,
		AsyncScoreboardSlots: 2, BandwidthGBps: 546.0, DynamicCaching: true,
	},
	{
		Target: "g17g", Label: "M5", Family: AGXG17, GPUCores: 20,
		SIMDWidth: 32, MaxThreadsPerTG: 1024, MaxGPR32PerThread: 128, MaxUniform32: 256,
		TGMemBytes: 32768, MaxTGPerCore: 16, MaxSIMDgroupsPerCore: 48,
		AsyncScoreboardSlots: 2, BandwidthGBps: 300.0, DynamicCaching: true,
	},
}

var agxByKey = func() map[string]AGXArch {
	m := make(map[string]AGXArch, len(agxArches)*2)
	for _, a := range agxArches {
		m[normalizeAGXKey(a.Target)] = a
		m[normalizeAGXKey(a.Label)] = a
	}
	return m
}()

func normalizeAGXKey(s string) string {
	s = strings.TrimSpace(strings.ToLower(s))
	s = strings.TrimPrefix(s, "apple_")
	s = strings.TrimPrefix(s, "apple ")
	s = strings.TrimPrefix(s, "agx_")
	s = strings.TrimPrefix(s, "agx-")
	var b strings.Builder
	b.Grow(len(s))
	for i := 0; i < len(s); i++ {
		c := s[i]
		if c == ' ' || c == '_' || c == '-' || c == '\t' {
			continue
		}
		b.WriteByte(c)
	}
	return b.String()
}

func LookupAGXArch(id string) (AGXArch, bool) {
	a, ok := agxByKey[normalizeAGXKey(id)]
	return a, ok
}

func KnownAGXArches() []AGXArch {
	out := make([]AGXArch, len(agxArches))
	copy(out, agxArches)
	return out
}

func EffectiveGPR32(full32, half16 int) int {
	if full32 < 0 {
		full32 = 0
	}
	if half16 < 0 {
		half16 = 0
	}
	return full32 + (half16+1)/2
}

type AGXLaunch struct {
	Kernel         string
	ThreadsPerTG   int
	GPR32PerThread int
	Uniform32      int
	TGMemBytes     int
	GridTGs        int
}

type AGXOccupancy struct {
	Arch            string
	Kernel          string
	GPUCores        int
	SIMDgroupsPerTG int
	TGsPerCore      int
	BindingLimiter  string
	TheoreticalOcc  float64
	GridTGs         int
	TotalSlots      int
	IdleCores       int
	Waves           int
	WaveQuantWaste  float64
	DeviceOcc       float64
	GPRSpill        bool
	UniformSpill    bool
}

const (
	agxRegAllocUnit       = 8
	agxTGMemAllocUnit     = 256
	agxMaxBlocksSentinel  = 1 << 30
	agxRFMultiplierG13G14 = 32
	agxRFMultiplierG15Up  = 48
)

func (a AGXArch) coreGPR32Budget() int {
	if a.DynamicCaching {
		return a.MaxGPR32PerThread * agxRFMultiplierG15Up / 2
	}
	return a.MaxGPR32PerThread * agxRFMultiplierG13G14 / 2
}

func (a AGXArch) Occupancy(l AGXLaunch) (AGXOccupancy, error) {
	if a.SIMDWidth <= 0 || a.GPUCores <= 0 || a.MaxThreadsPerTG <= 0 || a.MaxSIMDgroupsPerCore <= 0 {
		return AGXOccupancy{}, errors.New("compute: invalid AGX architecture profile")
	}
	if l.ThreadsPerTG <= 0 || l.ThreadsPerTG > a.MaxThreadsPerTG {
		return AGXOccupancy{}, fmt.Errorf("compute: invalid ThreadsPerTG %d (max %d)", l.ThreadsPerTG, a.MaxThreadsPerTG)
	}
	if l.TGMemBytes < 0 || l.TGMemBytes > a.TGMemBytes {
		return AGXOccupancy{}, fmt.Errorf("compute: invalid TGMemBytes %d (max %d)", l.TGMemBytes, a.TGMemBytes)
	}
	if l.GridTGs <= 0 {
		return AGXOccupancy{}, fmt.Errorf("compute: invalid GridTGs %d", l.GridTGs)
	}

	sgPerTG := (l.ThreadsPerTG + a.SIMDWidth - 1) / a.SIMDWidth
	tgsBySIMD := a.MaxSIMDgroupsPerCore / sgPerTG
	tgsByTG := a.MaxTGPerCore

	tgsByReg := agxMaxBlocksSentinel
	gprSpill := false
	if l.GPR32PerThread > 0 {
		effective := l.GPR32PerThread
		if effective > a.MaxGPR32PerThread {
			gprSpill = true
			effective = a.MaxGPR32PerThread
		}
		rounded := ((effective + agxRegAllocUnit - 1) / agxRegAllocUnit) * agxRegAllocUnit
		fitSGs := a.coreGPR32Budget() / rounded
		if fitSGs > a.MaxSIMDgroupsPerCore {
			fitSGs = a.MaxSIMDgroupsPerCore
		}
		tgsByReg = fitSGs / sgPerTG
	}

	tgsByTGMem := agxMaxBlocksSentinel
	if l.TGMemBytes > 0 {
		perTG := ((l.TGMemBytes + agxTGMemAllocUnit - 1) / agxTGMemAllocUnit) * agxTGMemAllocUnit
		tgsByTGMem = a.TGMemBytes / perTG
	}

	tgsPerCore := tgsByReg
	limiter := "register"
	if tgsByTGMem < tgsPerCore {
		tgsPerCore = tgsByTGMem
		limiter = "tgmem"
	}
	if tgsBySIMD < tgsPerCore {
		tgsPerCore = tgsBySIMD
		limiter = "simdgroup"
	}
	if tgsByTG < tgsPerCore {
		tgsPerCore = tgsByTG
		limiter = "tg"
	}
	if tgsPerCore < 0 {
		tgsPerCore = 0
	}

	theoreticalOcc := float64(tgsPerCore*sgPerTG) / float64(a.MaxSIMDgroupsPerCore)
	if theoreticalOcc > 1.0 {
		theoreticalOcc = 1.0
	}

	totalSlots := a.GPUCores * tgsPerCore
	idleCores := 0
	if l.GridTGs < a.GPUCores {
		idleCores = a.GPUCores - l.GridTGs
	}

	waves := 0
	waveQuantWaste := 0.0
	deviceOcc := 0.0
	if totalSlots > 0 {
		waves = (l.GridTGs + totalSlots - 1) / totalSlots
		waveQuantWaste = 1.0 - float64(l.GridTGs)/float64(waves*totalSlots)
		residentTGs := l.GridTGs
		if residentTGs > totalSlots {
			residentTGs = totalSlots
		}
		deviceOcc = float64(residentTGs*sgPerTG) / float64(a.GPUCores*a.MaxSIMDgroupsPerCore)
		if deviceOcc > 1.0 {
			deviceOcc = 1.0
		}
	}

	return AGXOccupancy{
		Arch:            a.Target,
		Kernel:          l.Kernel,
		GPUCores:        a.GPUCores,
		SIMDgroupsPerTG: sgPerTG,
		TGsPerCore:      tgsPerCore,
		BindingLimiter:  limiter,
		TheoreticalOcc:  theoreticalOcc,
		GridTGs:         l.GridTGs,
		TotalSlots:      totalSlots,
		IdleCores:       idleCores,
		Waves:           waves,
		WaveQuantWaste:  waveQuantWaste,
		DeviceOcc:       deviceOcc,
		GPRSpill:        gprSpill,
		UniformSpill:    l.Uniform32 > a.MaxUniform32,
	}, nil
}
