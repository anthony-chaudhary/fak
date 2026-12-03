//go:build !(darwin && arm64 && cgo)

package hil

import (
	"context"
	"fmt"
	"os/exec"
	"runtime"
	"strconv"
	"strings"
	"sync/atomic"
	"time"
)

const nvidiaSMIProbeTimeout = 1500 * time.Millisecond

// cudaProbeDisabledForTest allows host-reference tests to bypass local GPU
// discovery deterministically without adding new environment variables.
var cudaProbeDisabledForTest atomic.Bool

func disableCUDAForTest() func() {
	prev := cudaProbeDisabledForTest.Swap(true)
	return func() {
		cudaProbeDisabledForTest.Store(prev)
	}
}

type nvidiaSMIInfo struct {
	Name          string
	MemoryMiB     uint64
	ComputeCap    string
	DriverVersion string
	UUID          string
}

var runNVIDIASMIQuery = func(ctx context.Context) (string, error) {
	bin, err := exec.LookPath("nvidia-smi")
	if err != nil {
		return "", err
	}
	cmd := exec.CommandContext(
		ctx,
		bin,
		"--query-gpu=name,memory.total,compute_cap,driver_version,uuid",
		"--format=csv,noheader,nounits",
	)
	out, err := cmd.Output()
	if err != nil {
		return "", err
	}
	return string(out), nil
}

func probeCUDAHardware() (HardwareInfo, bool) {
	if cudaProbeDisabledForTest.Load() {
		return HardwareInfo{}, false
	}

	ctx, cancel := context.WithTimeout(context.Background(), nvidiaSMIProbeTimeout)
	defer cancel()

	raw, err := runNVIDIASMIQuery(ctx)
	if err != nil {
		return HardwareInfo{}, false
	}

	parsed, ok := parseNVIDIASMICSV(raw)
	if !ok {
		return HardwareInfo{}, false
	}

	arch := formatComputeCapSM(parsed.ComputeCap)
	if arch == "" {
		arch = runtime.GOARCH
	}

	info := baseHardwareInfo()
	info.Kind = HardwareCUDA
	info.DeviceName = parsed.Name
	info.Architecture = arch
	info.Platform = runtime.GOOS
	info.MemoryTotalBytes = parsed.MemoryMiB * 1024 * 1024
	info.MemoryUnified = false
	info.PhysicalAvailable = true
	info.Details["execution_mode"] = "cuda_physical"
	if parsed.DriverVersion != "" {
		info.Details["driver_version"] = parsed.DriverVersion
	}
	if parsed.ComputeCap != "" {
		info.Details["compute_cap"] = parsed.ComputeCap
	}
	if parsed.UUID != "" {
		info.Details["gpu_uuid"] = parsed.UUID
	}
	return info, true
}

func parseNVIDIASMICSV(raw string) (nvidiaSMIInfo, bool) {
	for _, line := range strings.Split(raw, "\n") {
		line = strings.TrimSpace(line)
		if line == "" {
			continue
		}
		parts := strings.Split(line, ",")
		if len(parts) < 5 {
			continue
		}
		name := strings.TrimSpace(parts[0])
		if name == "" || strings.EqualFold(name, "[N/A]") {
			continue
		}

		memStr := strings.TrimSpace(parts[1])
		var memMiB uint64
		if memStr != "" && !strings.EqualFold(memStr, "[N/A]") {
			if v, err := strconv.ParseUint(memStr, 10, 64); err == nil {
				memMiB = v
			} else if f, err := strconv.ParseFloat(memStr, 64); err == nil && f > 0 {
				memMiB = uint64(f)
			}
		}

		computeCap := cleanNVIDIASMIField(parts[2])
		driverVer := cleanNVIDIASMIField(parts[3])
		uuid := cleanNVIDIASMIField(parts[4])

		return nvidiaSMIInfo{
			Name:          name,
			MemoryMiB:     memMiB,
			ComputeCap:    computeCap,
			DriverVersion: driverVer,
			UUID:          uuid,
		}, true
	}
	return nvidiaSMIInfo{}, false
}

func cleanNVIDIASMIField(s string) string {
	s = strings.TrimSpace(s)
	if s == "" || strings.EqualFold(s, "[N/A]") || strings.EqualFold(s, "N/A") {
		return ""
	}
	return s
}

func formatComputeCapSM(computeCap string) string {
	computeCap = cleanNVIDIASMIField(computeCap)
	if computeCap == "" {
		return ""
	}
	parts := strings.Split(computeCap, ".")
	if len(parts) != 2 {
		return ""
	}
	major, err1 := strconv.Atoi(strings.TrimSpace(parts[0]))
	minor, err2 := strconv.Atoi(strings.TrimSpace(parts[1]))
	if err1 != nil || err2 != nil || major < 0 || minor < 0 {
		return ""
	}
	return fmt.Sprintf("sm_%d%d", major, minor)
}
