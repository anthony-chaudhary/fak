package sassmodel

import (
	"errors"
	"fmt"
	"strings"

	"github.com/anthony-chaudhary/fak/internal/compute/sassprobe"
)

var (
	ErrUnsupportedArch = errors.New("sassmodel: unsupported CUDA target architecture")
	ErrEmptyMix        = errors.New("sassmodel: empty instruction mix")
)

type PipeClass string

const (
	PipeFP32          PipeClass = "FP32"
	PipeFP16          PipeClass = "FP16"
	PipeHFMA2         PipeClass = "HFMA2"
	PipeBF16          PipeClass = "BF16"
	PipeFP64          PipeClass = "FP64"
	PipeI2FU64        PipeClass = "I2F.U64"
	PipeINT32         PipeClass = "INT32"
	PipeUDP           PipeClass = "UDP"
	PipeSFU           PipeClass = "SFU"
	PipeLDG           PipeClass = "LDG"
	PipeSTG           PipeClass = "STG"
	PipeLDS           PipeClass = "LDS"
	PipeSTS           PipeClass = "STS"
	PipeLDL           PipeClass = "LDL"
	PipeSTL           PipeClass = "STL"
	PipeHMMA          PipeClass = "HMMA"
	PipeGMMA          PipeClass = "GMMA"
	PipeTCGen05       PipeClass = "TCGEN05"
	PipeMMASyncF8F6F4 PipeClass = "MMA_SYNC_F8F6F4"
)

type PipeSpec struct {
	Latency            int `json:"latency"`
	InitiationInterval int `json:"initiation_interval"`
}

type ArchProfile struct {
	Arch              string                 `json:"arch"`
	Name              string                 `json:"name"`
	NumSMs            int                    `json:"num_sms"`
	SubCoresPerSM     int                    `json:"sub_cores_per_sm"`
	ClockGHz          float64                `json:"clock_ghz"`
	DefaultWarpsPerSM int                    `json:"default_warps_per_sm"`
	PeakHBMGBps       float64                `json:"peak_hbm_gbps"`
	LoadWidthBWGBps   map[int]float64        `json:"load_width_bw_gbps"`
	DefaultL2HitRate  float64                `json:"default_l2_hit_rate"`
	LDGL1Latency      int                    `json:"ldg_l1_latency,omitempty"`
	DADDLatency       int                    `json:"dadd_latency,omitempty"`
	HasTMEM           bool                   `json:"has_tmem"`
	HasTCGen05        bool                   `json:"has_tcgen05"`
	MMAMode           string                 `json:"mma_mode"`
	Pipes             map[PipeClass]PipeSpec `json:"pipes"`
}

func (p ArchProfile) Pipe(c PipeClass) (PipeSpec, bool) {
	spec, ok := p.Pipes[c]
	return spec, ok
}

func (p ArchProfile) BandwidthForWidth(widthBits int) float64 {
	if p.LoadWidthBWGBps != nil {
		if bw, ok := p.LoadWidthBWGBps[widthBits]; ok && bw > 0 {
			return bw
		}
	}
	if p.PeakHBMGBps <= 0 {
		return 0
	}
	switch widthBits {
	case 32:
		return p.PeakHBMGBps * 0.25
	case 64:
		return p.PeakHBMGBps * 0.55
	default:
		return p.PeakHBMGBps * 0.92
	}
}

func LookupGMMA(n int) PipeSpec {
	switch {
	case n >= 256:
		return PipeSpec{Latency: 128, InitiationInterval: 32}
	case n >= 128:
		return PipeSpec{Latency: 64, InitiationInterval: 16}
	case n >= 64:
		return PipeSpec{Latency: 32, InitiationInterval: 8}
	case n >= 32:
		return PipeSpec{Latency: 20, InitiationInterval: 4}
	default:
		return PipeSpec{Latency: 18, InitiationInterval: 18}
	}
}

func NormalizeArch(arch string) string {
	norm := strings.ToLower(strings.TrimSpace(arch))
	norm = strings.TrimSuffix(norm, "a")
	norm = strings.TrimSuffix(norm, "f")
	return norm
}

func LookupArchProfile(arch string) (ArchProfile, error) {
	switch NormalizeArch(arch) {
	case "sm_89":
		return sm89Profile(), nil
	case "sm_90":
		return sm90Profile(), nil
	case "sm_100":
		return sm100Profile(), nil
	case "sm_120":
		return sm120Profile(), nil
	default:
		return ArchProfile{}, fmt.Errorf("%w: %q", ErrUnsupportedArch, arch)
	}
}

func FromMicroarchProfile(mp *sassprobe.MicroarchProfile) (ArchProfile, error) {
	if mp == nil {
		return ArchProfile{}, fmt.Errorf("%w: nil microarch profile", ErrUnsupportedArch)
	}
	base, err := LookupArchProfile(mp.TargetArch)
	if err != nil {
		return ArchProfile{}, err
	}
	base.HasTMEM = mp.Capabilities.HasTMEM
	base.HasTCGen05 = mp.Capabilities.HasTCGen05
	if mp.Capabilities.MMAMode != "" {
		base.MMAMode = mp.Capabilities.MMAMode
	}
	for _, pt := range mp.PipeThroughputs {
		if pc, ok := mapProbeOpcodeToPipe(pt.Opcode); ok && pt.InitiationInterval > 0 {
			lat := pt.LatencyCycles
			if lat <= 0 {
				if existing, exists := base.Pipes[pc]; exists {
					lat = existing.Latency
				} else {
					lat = pt.InitiationInterval
				}
			}
			base.Pipes[pc] = PipeSpec{
				Latency:            lat,
				InitiationInterval: pt.InitiationInterval,
			}
		}
	}
	if len(mp.LoadWidthCeilings) > 0 {
		if base.LoadWidthBWGBps == nil {
			base.LoadWidthBWGBps = make(map[int]float64, len(mp.LoadWidthCeilings))
		}
		var maxBW float64
		for _, c := range mp.LoadWidthCeilings {
			if c.WidthBits > 0 && c.BandwidthGBps > 0 {
				base.LoadWidthBWGBps[c.WidthBits] = c.BandwidthGBps
				if c.BandwidthGBps > maxBW {
					maxBW = c.BandwidthGBps
				}
			}
		}
		if maxBW > base.PeakHBMGBps {
			base.PeakHBMGBps = maxBW
		}
	}
	return base, nil
}

func mapProbeOpcodeToPipe(opcode string) (PipeClass, bool) {
	op := strings.ToUpper(strings.TrimSpace(opcode))
	switch {
	case op == "FFMA" || op == "FADD" || op == "FMUL":
		return PipeFP32, true
	case op == "HFMA2":
		return PipeHFMA2, true
	case op == "HADD2" || op == "HMUL2":
		return PipeFP16, true
	case op == "I2F.U64":
		return PipeI2FU64, true
	case op == "I2F.U32" || op == "IADD3" || op == "IMAD":
		return PipeINT32, true
	case op == "DFMA" || op == "DADD" || op == "DMUL":
		return PipeFP64, true
	case strings.HasPrefix(op, "TCGEN05"):
		return PipeTCGen05, true
	case strings.HasPrefix(op, "MMA.SYNC.ALIGNED.KIND::F8F6F4"):
		return PipeMMASyncF8F6F4, true
	case strings.HasPrefix(op, "HMMA"):
		return PipeHMMA, true
	case strings.HasPrefix(op, "GMMA") || strings.HasPrefix(op, "WGMMA"):
		return PipeGMMA, true
	default:
		return "", false
	}
}

func basePipes() map[PipeClass]PipeSpec {
	return map[PipeClass]PipeSpec{
		PipeFP32:  {Latency: 4, InitiationInterval: 2},
		PipeFP16:  {Latency: 4, InitiationInterval: 2},
		PipeHFMA2: {Latency: 4, InitiationInterval: 1},
		PipeBF16:  {Latency: 4, InitiationInterval: 2},
		PipeINT32: {Latency: 4, InitiationInterval: 2},
		PipeUDP:   {Latency: 4, InitiationInterval: 1},
		PipeSFU:   {Latency: 23, InitiationInterval: 8},
		PipeLDG:   {Latency: 260, InitiationInterval: 4},
		PipeSTG:   {Latency: 260, InitiationInterval: 4},
		PipeLDS:   {Latency: 24, InitiationInterval: 2},
		PipeSTS:   {Latency: 24, InitiationInterval: 2},
		PipeLDL:   {Latency: 260, InitiationInterval: 4},
		PipeSTL:   {Latency: 260, InitiationInterval: 4},
		PipeHMMA:  {Latency: 12, InitiationInterval: 4},
	}
}

func sm89Profile() ArchProfile {
	pipes := basePipes()
	pipes[PipeFP64] = PipeSpec{Latency: 24, InitiationInterval: 64}
	pipes[PipeI2FU64] = PipeSpec{Latency: 24, InitiationInterval: 64}
	pipes[PipeLDG] = PipeSpec{Latency: 280, InitiationInterval: 4}
	pipes[PipeSTG] = PipeSpec{Latency: 280, InitiationInterval: 4}
	pipes[PipeLDL] = PipeSpec{Latency: 280, InitiationInterval: 4}
	pipes[PipeSTL] = PipeSpec{Latency: 280, InitiationInterval: 4}
	return ArchProfile{
		Arch:              "sm_89",
		Name:              "NVIDIA Ada (sm_89)",
		NumSMs:            128,
		SubCoresPerSM:     4,
		ClockGHz:          2.52,
		DefaultWarpsPerSM: 32,
		PeakHBMGBps:       1008.0,
		LoadWidthBWGBps: map[int]float64{
			32:  252.0,
			64:  560.0,
			128: 940.0,
		},
		DefaultL2HitRate: 0.0,
		HasTMEM:          false,
		HasTCGen05:       false,
		MMAMode:          "mma.sync.aligned",
		Pipes:            pipes,
	}
}

func sm90Profile() ArchProfile {
	pipes := basePipes()
	pipes[PipeFP64] = PipeSpec{Latency: 8, InitiationInterval: 2}
	pipes[PipeI2FU64] = PipeSpec{Latency: 10, InitiationInterval: 4}
	pipes[PipeGMMA] = LookupGMMA(64)
	return ArchProfile{
		Arch:              "sm_90",
		Name:              "NVIDIA Hopper H100 (sm_90)",
		NumSMs:            132,
		SubCoresPerSM:     4,
		ClockGHz:          1.98,
		DefaultWarpsPerSM: 32,
		PeakHBMGBps:       3350.0,
		LoadWidthBWGBps: map[int]float64{
			32:  840.0,
			64:  1850.0,
			128: 3100.0,
		},
		DefaultL2HitRate: 0.0,
		HasTMEM:          false,
		HasTCGen05:       false,
		MMAMode:          "wgmma.mma_async",
		Pipes:            pipes,
	}
}

func sm100Profile() ArchProfile {
	pipes := basePipes()
	pipes[PipeFP64] = PipeSpec{Latency: 8, InitiationInterval: 2}
	pipes[PipeI2FU64] = PipeSpec{Latency: 10, InitiationInterval: 4}
	pipes[PipeLDG] = PipeSpec{Latency: 250, InitiationInterval: 4}
	pipes[PipeSTG] = PipeSpec{Latency: 250, InitiationInterval: 4}
	pipes[PipeLDS] = PipeSpec{Latency: 22, InitiationInterval: 2}
	pipes[PipeSTS] = PipeSpec{Latency: 22, InitiationInterval: 2}
	pipes[PipeLDL] = PipeSpec{Latency: 250, InitiationInterval: 4}
	pipes[PipeSTL] = PipeSpec{Latency: 250, InitiationInterval: 4}
	pipes[PipeTCGen05] = PipeSpec{Latency: 32, InitiationInterval: 8}
	return ArchProfile{
		Arch:              "sm_100",
		Name:              "NVIDIA Blackwell B200 (sm_100)",
		NumSMs:            148,
		SubCoresPerSM:     4,
		ClockGHz:          1.96,
		DefaultWarpsPerSM: 32,
		PeakHBMGBps:       8000.0,
		LoadWidthBWGBps: map[int]float64{
			32:  1848.0,
			64:  4312.0,
			128: 7392.0,
		},
		DefaultL2HitRate: 0.0,
		HasTMEM:          true,
		HasTCGen05:       true,
		MMAMode:          "tcgen05.mma",
		Pipes:            pipes,
	}
}

func sm120Profile() ArchProfile {
	pipes := basePipes()
	pipes[PipeFP32] = PipeSpec{Latency: 4, InitiationInterval: 2}
	pipes[PipeHFMA2] = PipeSpec{Latency: 4, InitiationInterval: 1}
	pipes[PipeINT32] = PipeSpec{Latency: 4, InitiationInterval: 2}
	pipes[PipeSFU] = PipeSpec{Latency: 18, InitiationInterval: 8}
	pipes[PipeFP64] = PipeSpec{Latency: 49, InitiationInterval: 74}
	pipes[PipeI2FU64] = PipeSpec{Latency: 43, InitiationInterval: 64}
	pipes[PipeLDG] = PipeSpec{Latency: 368, InitiationInterval: 4}
	pipes[PipeSTG] = PipeSpec{Latency: 368, InitiationInterval: 4}
	pipes[PipeLDL] = PipeSpec{Latency: 368, InitiationInterval: 4}
	pipes[PipeSTL] = PipeSpec{Latency: 368, InitiationInterval: 4}
	pipes[PipeLDS] = PipeSpec{Latency: 34, InitiationInterval: 2}
	pipes[PipeSTS] = PipeSpec{Latency: 34, InitiationInterval: 2}
	pipes[PipeMMASyncF8F6F4] = PipeSpec{Latency: 16, InitiationInterval: 4}
	return ArchProfile{
		Arch:              "sm_120",
		Name:              "NVIDIA Blackwell RTX 5090 (sm_120)",
		NumSMs:            170,
		SubCoresPerSM:     4,
		ClockGHz:          2.41,
		DefaultWarpsPerSM: 32,
		PeakHBMGBps:       1792.0,
		LoadWidthBWGBps: map[int]float64{
			32:  420.0,
			64:  980.0,
			128: 1680.0,
		},
		DefaultL2HitRate: 0.0,
		LDGL1Latency:     62,
		DADDLatency:      45,
		HasTMEM:          false,
		HasTCGen05:       false,
		MMAMode:          "mma.sync.aligned.kind::f8f6f4",
		Pipes:            pipes,
	}
}
