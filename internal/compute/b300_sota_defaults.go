package compute

import (
	"fmt"
	"strings"

	"github.com/anthony-chaudhary/fak/internal/fp4meta"
)

const CUDASOTADefaultsKillSwitch = "FAK_CUDA_SOTA_DEFAULTS"

type CUDASOTADefaults struct {
	Major                int                     `json:"major"`
	Minor                int                     `json:"minor"`
	SM                   int                     `json:"sm"`
	Arch                 string                  `json:"arch"`
	CUBLASVersion        int                     `json:"cublas_version"`
	KillSwitched         bool                    `json:"kill_switched"`
	Coverage             CUDACoverage            `json:"coverage"`
	Blackwell            bool                    `json:"blackwell"`
	Q4KPrefillArm        CUDAQ4KPrefillArm       `json:"q4k_prefill_arm"`
	PagedPrefillPath     CUDAPagedPrefillPath    `json:"paged_prefill_path"`
	PrefillAttention     CUDAAttentionKernel     `json:"prefill_attention"`
	DecodeAttention      CUDAAttentionKernel     `json:"decode_attention"`
	SupportsFP8KV        bool                    `json:"supports_fp8_kv"`
	NVFP4Eligible        bool                    `json:"nvfp4_eligible"`
	SkipAlgo66           bool                    `json:"skip_algo66"`
	ArchEvidenceDefaults []ArchDefaultResolution `json:"arch_evidence_defaults"`
	OccupancyProfile     NVArch                  `json:"occupancy_profile"`
	HasOccupancyProfile  bool                    `json:"has_occupancy_profile"`
	RooflineProfile      HardwareProfile         `json:"roofline_profile"`
	HasRooflineProfile   bool                    `json:"has_roofline_profile"`
}

type cudaSOTATableEntry struct {
	occupancyCap NVCompute
	rooflineKey  string
}

var cudaSOTATable = map[int]cudaSOTATableEntry{
	80:  {occupancyCap: SM80, rooflineKey: "a100"},
	89:  {occupancyCap: SM89, rooflineKey: "l4"},
	90:  {occupancyCap: SM90, rooflineKey: "h100"},
	100: {occupancyCap: SM100},
	103: {occupancyCap: SM100},
	120: {occupancyCap: SM120},
}

var archEvidenceEnvKeys = []string{
	"FAK_INKLING2_RESIDENT",
	"FAK_INKLING2_GRAPH",
}

// ResolveCUDASOTADefaults resolves SOTA defaults for (major, minor) and cublasVersion.
func ResolveCUDASOTADefaults(major, minor, cublasVersion int, lookup func(string) (string, bool)) CUDASOTADefaults {
	if lookup == nil {
		lookup = func(string) (string, bool) { return "", false }
	}
	sm := major*10 + minor
	arch := "sm_unknown"
	if major > 0 && minor >= 0 {
		arch = fmt.Sprintf("sm_%d%d", major, minor)
	}
	cov := ClassifyCUDAArch(major, minor)
	blackwell := IsBlackwellCUDAArch(major, minor)

	out := CUDASOTADefaults{
		Major:         major,
		Minor:         minor,
		SM:            sm,
		Arch:          arch,
		CUBLASVersion: cublasVersion,
		Coverage:      cov,
		Blackwell:     blackwell,
	}

	if entry, ok := cudaSOTATable[sm]; ok {
		if entry.occupancyCap != NVUnknown {
			out.OccupancyProfile, out.HasOccupancyProfile = LookupNVArch(entry.occupancyCap)
		}
		if entry.rooflineKey != "" {
			out.RooflineProfile, out.HasRooflineProfile = LookupHardwareProfile(entry.rooflineKey)
		}
	}

	if v, ok := lookup(CUDASOTADefaultsKillSwitch); ok && strings.TrimSpace(v) == "0" {
		out.KillSwitched = true
		out.Q4KPrefillArm = CUDAQ4KPrefillCompensated
		out.PagedPrefillPath = CUDAPagedPrefillGeneric
		if cov != CUDAUncovered {
			out.PrefillAttention = CUDAAttentionScalarGeneric
			out.DecodeAttention = CUDAAttentionFlashDecode
		}
		out.ArchEvidenceDefaults = resolveArchEvidenceDefaults(sm, lookup, true)
		return out
	}

	out.Q4KPrefillArm = DefaultCUDAQ4KPrefillArm(sm)
	if v, ok := lookup(CUDAQ4KPrefillEnv); ok && strings.TrimSpace(v) != "" {
		if arm, err := ParseCUDAQ4KPrefillArm(strings.TrimSpace(v)); err == nil && CheckCUDAQ4KPrefillArm(arm, sm) == nil {
			out.Q4KPrefillArm = arm
		}
	}

	out.PagedPrefillPath = SelectCUDAPagedPrefillPath(major, minor)
	if v, ok := lookup("FAK_CUDA_PAGED_PREFILL_PATH"); ok {
		switch strings.ToLower(strings.TrimSpace(v)) {
		case string(CUDAPagedPrefillGeneric):
			out.PagedPrefillPath = CUDAPagedPrefillGeneric
		case string(CUDAPagedPrefillFP8):
			out.PagedPrefillPath = CUDAPagedPrefillFP8
		}
	}

	prefillSel := ResolveCUDAAttentionSelection(major, minor, CUDARegimePrefill, CUDAAttentionOptions{
		HeadDim: 128,
		Tokens:  512,
		Paged:   true,
	})
	decodeSel := ResolveCUDAAttentionSelection(major, minor, CUDARegimeDecode, CUDAAttentionOptions{
		HeadDim: 128,
		Tokens:  1,
	})
	out.PrefillAttention = prefillSel.Backend
	out.DecodeAttention = decodeSel.Backend
	out.SupportsFP8KV = prefillSel.SupportsFP8KV

	if v, ok := lookup("FAK_CUDA_FP8_KV"); ok {
		switch strings.ToLower(strings.TrimSpace(v)) {
		case "0", "false":
			out.SupportsFP8KV = false
		case "1", "true":
			out.SupportsFP8KV = true
		}
	}

	out.NVFP4Eligible, out.SkipAlgo66 = fp4meta.CUBLASLtNVFP4Policy(sm, cublasVersion)
	if v, ok := lookup("FAK_CUDA_NVFP4_SKIP_ALGO66"); ok {
		switch strings.ToLower(strings.TrimSpace(v)) {
		case "1", "true":
			out.SkipAlgo66 = true
		case "0", "false":
			out.SkipAlgo66 = false
		}
	}

	out.ArchEvidenceDefaults = resolveArchEvidenceDefaults(sm, lookup, false)
	return out
}

func resolveArchEvidenceDefaults(sm int, lookup func(string) (string, bool), killed bool) []ArchDefaultResolution {
	res := make([]ArchDefaultResolution, 0, len(archEvidenceEnvKeys))
	for _, env := range archEvidenceEnvKeys {
		if killed {
			res = append(res, ArchDefaultResolution{Env: env, Source: ArchDefaultFromKilled})
			continue
		}
		res = append(res, ResolveArchDefault(sm, env, lookup))
	}
	return res
}
