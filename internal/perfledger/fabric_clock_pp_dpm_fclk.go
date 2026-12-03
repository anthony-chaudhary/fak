package perfledger

import (
	"fmt"
	"strconv"
	"strings"
)

// DPMPerformanceLevelManual is the sysfs power_dpm_force_performance_level value
// required before writing a pp_dpm_fclk level index.
const DPMPerformanceLevelManual = "manual"

// FabricClockLevel represents one entry in sysfs pp_dpm_fclk.
type FabricClockLevel struct {
	Index  int
	MHz    int
	Active bool
}

// FabricClockSysfsPlan describes the sysfs writes required to pin the fabric clock.
type FabricClockSysfsPlan struct {
	PerformanceLevel string
	FclkIndex        int
	TargetMHz        int
}

// ParsePPDPMFclk parses sysfs pp_dpm_fclk output (e.g. "0: 400Mhz\n1: 800Mhz *\n").
func ParsePPDPMFclk(raw string) ([]FabricClockLevel, error) {
	lines := strings.Split(raw, "\n")
	levels := make([]FabricClockLevel, 0, len(lines))

	for _, line := range lines {
		trimmed := strings.TrimSpace(line)
		if trimmed == "" {
			continue
		}
		colonIdx := strings.IndexByte(trimmed, ':')
		if colonIdx <= 0 {
			return nil, fmt.Errorf("malformed pp_dpm_fclk line %q: missing index ':'", trimmed)
		}
		idxStr := strings.TrimSpace(trimmed[:colonIdx])
		idx, err := strconv.Atoi(idxStr)
		if err != nil || idx < 0 {
			return nil, fmt.Errorf("malformed pp_dpm_fclk index in %q", trimmed)
		}

		rest := strings.TrimSpace(trimmed[colonIdx+1:])
		active := false
		if strings.HasSuffix(rest, "*") {
			active = true
			rest = strings.TrimSpace(strings.TrimSuffix(rest, "*"))
		}

		lower := strings.ToLower(rest)
		if !strings.HasSuffix(lower, "mhz") {
			return nil, fmt.Errorf("malformed pp_dpm_fclk frequency in %q: expected Mhz", trimmed)
		}
		mhzStr := strings.TrimSpace(rest[:len(rest)-3])
		mhz, err := strconv.Atoi(mhzStr)
		if err != nil || mhz <= 0 {
			return nil, fmt.Errorf("invalid pp_dpm_fclk MHz value in %q", trimmed)
		}

		levels = append(levels, FabricClockLevel{
			Index:  idx,
			MHz:    mhz,
			Active: active,
		})
	}

	if len(levels) == 0 {
		return nil, fmt.Errorf("pp_dpm_fclk input contains no clock levels")
	}
	return levels, nil
}

// SelectFabricClockLevel picks the lowest level >= targetMHz, or the highest available level if targetMHz <= 0.
func SelectFabricClockLevel(levels []FabricClockLevel, targetMHz int) (FabricClockLevel, error) {
	if len(levels) == 0 {
		return FabricClockLevel{}, fmt.Errorf("no fabric clock levels available")
	}

	if targetMHz <= 0 {
		best := levels[0]
		for _, lvl := range levels[1:] {
			if lvl.MHz > best.MHz {
				best = lvl
			}
		}
		return best, nil
	}

	found := false
	var best FabricClockLevel
	for _, lvl := range levels {
		if lvl.MHz >= targetMHz && (!found || lvl.MHz < best.MHz) {
			best = lvl
			found = true
		}
	}
	if !found {
		return FabricClockLevel{}, fmt.Errorf("no pp_dpm_fclk level >= %d MHz", targetMHz)
	}
	return best, nil
}

// BuildFabricClockSysfsPlan parses pp_dpm_fclk and produces the manual DPM + fclk index plan.
func BuildFabricClockSysfsPlan(ppDPMFclkRaw string, targetMHz int) (FabricClockSysfsPlan, error) {
	levels, err := ParsePPDPMFclk(ppDPMFclkRaw)
	if err != nil {
		return FabricClockSysfsPlan{}, err
	}
	chosen, err := SelectFabricClockLevel(levels, targetMHz)
	if err != nil {
		return FabricClockSysfsPlan{}, err
	}
	return FabricClockSysfsPlan{
		PerformanceLevel: DPMPerformanceLevelManual,
		FclkIndex:        chosen.Index,
		TargetMHz:        chosen.MHz,
	}, nil
}
