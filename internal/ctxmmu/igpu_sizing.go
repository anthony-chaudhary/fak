package ctxmmu

import (
	"math"
	"os"
	"runtime"
	"strconv"
	"strings"
)

const EnvIGPU = "FAK_IGPU"

// memInfoPath is the kernel memory report the MemAvailable probe parses.
const memInfoPath = "/proc/meminfo"

// nvidiaDriverMarker marks a discrete NVIDIA GPU driver on the host.
const nvidiaDriverMarker = "/proc/driver/nvidia"

const memInfoKilobyte = int64(1024)

var memInfoReader = func() (string, error) {
	data, err := os.ReadFile(memInfoPath)
	return string(data), err
}

func ParseMemAvailable(text string) (int64, bool) {
	for _, line := range strings.Split(text, "\n") {
		kv := strings.SplitN(line, ":", 2)
		if len(kv) != 2 || strings.TrimSpace(kv[0]) != "MemAvailable" {
			continue
		}
		fields := strings.Fields(kv[1])
		if len(fields) == 0 {
			continue
		}
		v, err := strconv.ParseUint(fields[0], 10, 64)
		if err != nil {
			return 0, false
		}
		if v > uint64(math.MaxInt64)/uint64(memInfoKilobyte) {
			return 0, false
		}
		return int64(v) * memInfoKilobyte, true
	}
	return 0, false
}

func ProbeMemAvailable() (int64, bool) {
	text, err := memInfoReader()
	if err != nil {
		return 0, false
	}
	return ParseMemAvailable(text)
}

var integratedDetector = detectIntegratedDevice

func IsIntegratedDevice() bool {
	d := integratedDetector
	if d == nil {
		d = detectIntegratedDevice
	}
	return d()
}

func detectIntegratedDevice() bool {
	switch strings.ToLower(strings.TrimSpace(os.Getenv(EnvIGPU))) {
	case "1", "true", "on", "yes":
		return true
	case "0", "false", "off", "no":
		return false
	}
	if runtime.GOOS != "linux" {
		return false
	}
	if _, err := os.Stat(nvidiaDriverMarker); err == nil {
		return false
	}
	_, err := os.Stat(memInfoPath)
	return err == nil
}

func EffectiveFreeForIntegratedDevice(cudaFree, memAvailable, total int64) int64 {
	candidate := memAvailable
	if candidate > total {
		candidate = total
	}
	if cudaFree > candidate {
		return cudaFree
	}
	return candidate
}

func FitIntegratedKVPool(p *SharedTokenPool, cudaFree int64) int {
	if p == nil {
		return 0
	}
	if !IsIntegratedDevice() {
		return p.EffectiveMaxTokens()
	}
	memAvailable, ok := ProbeMemAvailable()
	if !ok {
		memAvailable = cudaFree
	}
	return p.FitPoolToAvailableMemory(EffectiveFreeForIntegratedDevice(cudaFree, memAvailable, p.TotalGTTBytes()))
}
