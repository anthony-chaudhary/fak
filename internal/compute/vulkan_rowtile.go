package compute

import (
	"fmt"
	"strings"
)

type RowtileArch struct {
	GFX           string `json:"gfx"`
	Family        string `json:"family"`
	WavefrontSize int    `json:"wavefront_size"`
	ComputeUnits  int    `json:"compute_units"`
	LDSBytesPerCU int    `json:"lds_bytes_per_cu"`
	MaxVGPRs      int    `json:"max_vgprs"`
	BusWidthBits  int    `json:"bus_width_bits"`
	Description   string `json:"description"`
}

var knownRowtileArches = map[string]RowtileArch{
	"gfx1102": {
		GFX:           "gfx1102",
		Family:        "RDNA3",
		WavefrontSize: 32,
		ComputeUnits:  32,
		LDSBytesPerCU: 65536,
		MaxVGPRs:      512,
		BusWidthBits:  128,
		Description:   "AMD Radeon RX 7600 (RDNA3 discrete GPU)",
	},
	"gfx1151": {
		GFX:           "gfx1151",
		Family:        "RDNA3.5",
		WavefrontSize: 32,
		ComputeUnits:  40,
		LDSBytesPerCU: 65536,
		MaxVGPRs:      512,
		BusWidthBits:  256,
		Description:   "AMD Strix Halo / Ryzen AI Max+ 395 (RDNA3.5 APU)",
	},
	"gfx1100": {
		GFX:           "gfx1100",
		Family:        "RDNA3",
		WavefrontSize: 32,
		ComputeUnits:  84,
		LDSBytesPerCU: 65536,
		MaxVGPRs:      512,
		BusWidthBits:  384,
		Description:   "AMD Radeon RX 7900 XTX (RDNA3 discrete GPU)",
	},
}

func LookupRowtileArch(gfx string) (RowtileArch, bool) {
	norm := strings.ToLower(strings.TrimSpace(gfx))
	if idx := strings.IndexByte(norm, ':'); idx != -1 {
		norm = norm[:idx]
	}
	arch, ok := knownRowtileArches[norm]
	return arch, ok
}

type RowtileParams struct {
	GFX                string  `json:"gfx"`
	WavefrontSize      int     `json:"wavefront_size"`
	TileM              int     `json:"tile_m"`
	TileN              int     `json:"tile_n"`
	TileK              int     `json:"tile_k"`
	WaveM              int     `json:"wave_m"`
	WaveN              int     `json:"wave_n"`
	WaveK              int     `json:"wave_k"`
	WavesPerWorkgroup  int     `json:"waves_per_workgroup"`
	WorkgroupThreads   int     `json:"workgroup_threads"`
	LDSBytes           int     `json:"lds_bytes"`
	QuantFormat        string  `json:"quant_format"`
	PackedPairEncoding string  `json:"packed_pair_encoding"`
	RegistersPerThread int     `json:"registers_per_thread"`
	EstimatedOccupancy float64 `json:"estimated_occupancy"`
}

func CalculateRowtileParams(gfx string, m, n, k int, quantFormat string) (RowtileParams, error) {
	arch, ok := LookupRowtileArch(gfx)
	if !ok {
		return RowtileParams{}, fmt.Errorf("%w: unsupported gfx target %q for rowtile optimization", ErrVulkanInvalidGeometry, gfx)
	}
	if arch.WavefrontSize != 32 {
		return RowtileParams{}, fmt.Errorf("%w: target %s wavefront size %d != 32 (expected Wave32)", ErrVulkanInvalidGeometry, gfx, arch.WavefrontSize)
	}
	if m <= 0 || n <= 0 || k <= 0 {
		return RowtileParams{}, fmt.Errorf("%w: dimensions m=%d, n=%d, k=%d must be positive", ErrVulkanInvalidGeometry, m, n, k)
	}

	normFmt := strings.ToUpper(strings.TrimSpace(quantFormat))
	blockSize := 32
	elementBytes := 1
	var packedEncoding string

	switch normFmt {
	case "Q8_0":
		blockSize = 32
		elementBytes = 1
		packedEncoding = "symmetric-int8"
	case "Q4_K":
		blockSize = 32
		elementBytes = 1
		packedEncoding = "unequal-packed-pair"
	case "Q5_K":
		blockSize = 32
		elementBytes = 1
		packedEncoding = "unequal-packed-pair"
	case "Q6_K":
		blockSize = 32
		elementBytes = 1
		packedEncoding = "unequal-packed-pair"
	case "FP16":
		blockSize = 16
		elementBytes = 2
		packedEncoding = "packed-half2"
	case "BF16":
		blockSize = 16
		elementBytes = 2
		packedEncoding = "packed-bf16_2"
	case "FP32":
		blockSize = 8
		elementBytes = 4
		packedEncoding = "float32-direct"
	default:
		return RowtileParams{}, fmt.Errorf("%w: unsupported quant format %q", ErrVulkanInvalidGeometry, quantFormat)
	}

	if k%blockSize != 0 {
		return RowtileParams{}, fmt.Errorf("%w: k dimension %d must be divisible by quant block size %d", ErrVulkanInvalidGeometry, k, blockSize)
	}

	var tileM, tileN, tileK int
	var waveM, waveN, waveK int
	var wavesPerWg int

	if arch.GFX == "gfx1151" || arch.GFX == "gfx1100" {
		if m <= 16 {
			tileM = 1
			tileN = 64
			tileK = 32
			waveM = 1
			waveN = 32
			waveK = 32
			wavesPerWg = 2
		} else {
			tileM = 64
			tileN = 64
			tileK = 32
			waveM = 32
			waveN = 32
			waveK = 32
			wavesPerWg = 4
		}
	} else {
		if m <= 16 {
			tileM = 1
			tileN = 64
			tileK = 32
			waveM = 1
			waveN = 32
			waveK = 32
			wavesPerWg = 2
		} else {
			tileM = 32
			tileN = 64
			tileK = 32
			waveM = 32
			waveN = 32
			waveK = 32
			wavesPerWg = 2
		}
	}

	workgroupThreads := wavesPerWg * arch.WavefrontSize

	ldsA := tileM * tileK * elementBytes
	ldsB := tileN * tileK * elementBytes
	ldsBytes := (ldsA + ldsB) * 2
	if ldsBytes > arch.LDSBytesPerCU {
		return RowtileParams{}, fmt.Errorf("%w: required LDS %d exceeds CU capacity %d", ErrVulkanResourceExhausted, ldsBytes, arch.LDSBytesPerCU)
	}

	regsPerThread := 48
	if tileM > 32 {
		regsPerThread = 64
	}

	maxWgByLDS := arch.LDSBytesPerCU / (ldsBytes + 256)
	if maxWgByLDS > 8 {
		maxWgByLDS = 8
	}
	estimatedOccupancy := float64(maxWgByLDS*wavesPerWg) / 32.0
	if estimatedOccupancy > 1.0 {
		estimatedOccupancy = 1.0
	}

	return RowtileParams{
		GFX:                arch.GFX,
		WavefrontSize:      arch.WavefrontSize,
		TileM:              tileM,
		TileN:              tileN,
		TileK:              tileK,
		WaveM:              waveM,
		WaveN:              waveN,
		WaveK:              waveK,
		WavesPerWorkgroup:  wavesPerWg,
		WorkgroupThreads:   workgroupThreads,
		LDSBytes:           ldsBytes,
		QuantFormat:        normFmt,
		PackedPairEncoding: packedEncoding,
		RegistersPerThread: regsPerThread,
		EstimatedOccupancy: estimatedOccupancy,
	}, nil
}

func RowtileGrid(params RowtileParams, m, n int) [3]int {
	if params.TileN <= 0 || params.TileM <= 0 {
		return [3]int{1, 1, 1}
	}
	gridX := (n + params.TileN - 1) / params.TileN
	gridY := (m + params.TileM - 1) / params.TileM
	if gridX < 1 {
		gridX = 1
	}
	if gridY < 1 {
		gridY = 1
	}
	return [3]int{gridX, gridY, 1}
}
