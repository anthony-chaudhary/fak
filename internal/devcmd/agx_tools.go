package devcmd

import (
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"strings"

	"github.com/anthony-chaudhary/fak/internal/compute"
	"github.com/anthony-chaudhary/fak/internal/compute/mslaudit"
)

func RunMSLAudit(stdout, stderr io.Writer, args []string) int {
	fs := flag.NewFlagSet("fak-dev msl-audit", flag.ContinueOnError)
	fs.SetOutput(stderr)
	dir := fs.String("dir", "internal/metalgemm", "directory of MSL sources to audit")
	file := fs.String("file", "", "single MSL source file to audit")
	maxRegs := fs.Int("max-regs", 64, "maximum estimated FP32 registers per kernel")
	maxTGBytes := fs.Int("max-tg-bytes", 32768, "maximum static threadgroup memory bytes per kernel")
	strict := fs.Bool("strict", false, "fail on advisory warnings")
	asJSON := fs.Bool("json", false, "emit JSON output")
	if err := fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return 0
		}
		return 2
	}
	if fs.NArg() != 0 {
		fmt.Fprintln(stderr, "usage: fak-dev msl-audit [--dir DIR | --file FILE] [--max-regs N] [--max-tg-bytes N] [--strict] [--json]")
		return 2
	}

	cfg := mslaudit.AuditConfig{
		MaxEstFP32Regs: *maxRegs,
		MaxTGMemBytes:  *maxTGBytes,
		FailOnWarning:  *strict,
	}

	var (
		report *mslaudit.AuditReport
		err    error
	)
	if strings.TrimSpace(*file) != "" {
		report, err = mslaudit.AuditFile(*file, cfg)
	} else {
		report, err = mslaudit.AuditDir(*dir, cfg)
	}
	if err != nil {
		fmt.Fprintf(stderr, "fak-dev msl-audit: %v\n", err)
		return 2
	}

	if *asJSON {
		raw, err := report.JSON()
		if err != nil {
			fmt.Fprintf(stderr, "fak-dev msl-audit: encode json: %v\n", err)
			return 2
		}
		if _, err := stdout.Write(append(raw, '\n')); err != nil {
			fmt.Fprintf(stderr, "fak-dev msl-audit: write output: %v\n", err)
			return 2
		}
	} else {
		_, _ = io.WriteString(stdout, report.FormatText())
	}

	if !report.Passed {
		return 1
	}
	return 0
}

type agxArchSummary struct {
	Target               string  `json:"target"`
	Label                string  `json:"label"`
	Family               string  `json:"family"`
	GPUCores             int     `json:"gpu_cores"`
	SIMDWidth            int     `json:"simd_width"`
	MaxThreadsPerTG      int     `json:"max_threads_per_tg"`
	MaxGPR32PerThread    int     `json:"max_gpr32_per_thread"`
	MaxUniform32         int     `json:"max_uniform32"`
	TGMemBytes           int     `json:"tg_mem_bytes"`
	MaxTGPerCore         int     `json:"max_tg_per_core"`
	MaxSIMDgroupsPerCore int     `json:"max_simdgroups_per_core"`
	BandwidthGBps        float64 `json:"bandwidth_gbps"`
	DynamicCaching       bool    `json:"dynamic_caching"`
}

func RunAGXOccupancy(stdout, stderr io.Writer, args []string) int {
	fs := flag.NewFlagSet("fak-dev agx-occupancy", flag.ContinueOnError)
	fs.SetOutput(stderr)
	archID := fs.String("arch", "", "target Apple AGX architecture (e.g. m3-pro, g15s)")
	listArches := fs.Bool("list", false, "list all known Apple AGX architectures")
	threads := fs.Int("threads", 64, "threads per threadgroup")
	gpr32 := fs.Int("gpr32", 32, "32-bit general purpose registers per thread")
	half16 := fs.Int("half16", 0, "16-bit half registers per thread")
	uniform32 := fs.Int("uniform32", 0, "32-bit uniform registers per threadgroup")
	tgBytes := fs.Int("tg-bytes", 0, "threadgroup memory bytes per threadgroup")
	gridTGs := fs.Int("grid-tgs", 0, "total threadgroups in dispatch grid (0 uses full-device default)")
	asJSON := fs.Bool("json", false, "emit JSON output")
	if err := fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return 0
		}
		return 2
	}
	if fs.NArg() != 0 {
		fmt.Fprintln(stderr, "usage: fak-dev agx-occupancy (--arch ARCH | --list) [--threads N] [--gpr32 N] [--half16 N] [--uniform32 N] [--tg-bytes N] [--grid-tgs N] [--json]")
		return 2
	}

	if *listArches {
		arches := compute.KnownAGXArches()
		if *asJSON {
			out := make([]agxArchSummary, 0, len(arches))
			for _, a := range arches {
				out = append(out, agxArchSummary{
					Target:               a.Target,
					Label:                a.Label,
					Family:               a.Family.String(),
					GPUCores:             a.GPUCores,
					SIMDWidth:            a.SIMDWidth,
					MaxThreadsPerTG:      a.MaxThreadsPerTG,
					MaxGPR32PerThread:    a.MaxGPR32PerThread,
					MaxUniform32:         a.MaxUniform32,
					TGMemBytes:           a.TGMemBytes,
					MaxTGPerCore:         a.MaxTGPerCore,
					MaxSIMDgroupsPerCore: a.MaxSIMDgroupsPerCore,
					BandwidthGBps:        a.BandwidthGBps,
					DynamicCaching:       a.DynamicCaching,
				})
			}
			enc := json.NewEncoder(stdout)
			enc.SetIndent("", "  ")
			if err := enc.Encode(out); err != nil {
				fmt.Fprintf(stderr, "fak-dev agx-occupancy: encode json: %v\n", err)
				return 2
			}
			return 0
		}
		for _, a := range arches {
			fmt.Fprintf(stdout, "%-6s %-10s family=%-3s cores=%-2d max_sg=%-2d bw=%.2fGB/s dyn_cache=%v\n",
				a.Target, a.Label, a.Family.String(), a.GPUCores, a.MaxSIMDgroupsPerCore, a.BandwidthGBps, a.DynamicCaching)
		}
		return 0
	}

	if strings.TrimSpace(*archID) == "" {
		fmt.Fprintln(stderr, "usage: fak-dev agx-occupancy (--arch ARCH | --list) [--threads N] [--gpr32 N] [--half16 N] [--uniform32 N] [--tg-bytes N] [--grid-tgs N] [--json]")
		return 2
	}

	arch, ok := compute.LookupAGXArch(*archID)
	if !ok {
		fmt.Fprintf(stderr, "fak-dev agx-occupancy: unknown AGX architecture %q (use --list)\n", *archID)
		return 2
	}

	grid := *gridTGs
	if grid == 0 {
		grid = arch.GPUCores * arch.MaxTGPerCore
	}

	launch := compute.AGXLaunch{
		ThreadsPerTG:   *threads,
		GPR32PerThread: compute.EffectiveGPR32(*gpr32, *half16),
		Uniform32:      *uniform32,
		TGMemBytes:     *tgBytes,
		GridTGs:        grid,
	}

	occ, err := arch.Occupancy(launch)
	if err != nil {
		fmt.Fprintf(stderr, "fak-dev agx-occupancy: %v\n", err)
		return 2
	}

	if *asJSON {
		enc := json.NewEncoder(stdout)
		enc.SetIndent("", "  ")
		if err := enc.Encode(occ); err != nil {
			fmt.Fprintf(stderr, "fak-dev agx-occupancy: encode json: %v\n", err)
			return 2
		}
		return 0
	}

	fmt.Fprintf(stdout, "arch=%s (%s) cores=%d sg_per_tg=%d tgs_per_core=%d limiter=%s theo_occ=%.1f%% device_occ=%.1f%% grid_tgs=%d slots=%d waves=%d idle_cores=%d gpr_spill=%v uniform_spill=%v\n",
		occ.Arch, arch.Label, occ.GPUCores, occ.SIMDgroupsPerTG, occ.TGsPerCore, occ.BindingLimiter,
		occ.TheoreticalOcc*100, occ.DeviceOcc*100, occ.GridTGs, occ.TotalSlots, occ.Waves, occ.IdleCores,
		occ.GPRSpill, occ.UniformSpill)
	return 0
}
