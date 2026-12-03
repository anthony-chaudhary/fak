package metalgemm

import (
	"fmt"
	"math"
)

// AppleDeviceClass identifies an Apple Silicon GPU family for qmv -> qmm crossover routing.
type AppleDeviceClass string

const (
	DeviceM3           AppleDeviceClass = "m3"
	DeviceM3Pro        AppleDeviceClass = "m3_pro"
	DeviceM3Max        AppleDeviceClass = "m3_max"
	DeviceM3Ultra      AppleDeviceClass = "m3_ultra"
	DeviceM4           AppleDeviceClass = "m4"
	DeviceM4Pro        AppleDeviceClass = "m4_pro"
	DeviceM4Max        AppleDeviceClass = "m4_max"
	DeviceM4Ultra      AppleDeviceClass = "m4_ultra"
	DeviceM3M4NonUltra AppleDeviceClass = "m3_m4_non_ultra"
)

// QuantizedMatmulRoute selects between single-vector qmv, small-M qmv_wide, and tiled qmm.
type QuantizedMatmulRoute string

const (
	RouteQMV     QuantizedMatmulRoute = "qmv"
	RouteQMVWide QuantizedMatmulRoute = "qmv_wide"
	RouteQMM     QuantizedMatmulRoute = "qmm"

	// QMVWideMaxVectorsPerTile is the maximum activation vector count amortized per weight decode.
	QMVWideMaxVectorsPerTile = 5
	// QMVWideWeightGroupSize is the number of quantized weights decoded once per reuse tile.
	QMVWideWeightGroupSize = 8
)

// DeviceQMVQMMCrossover returns the M threshold where dispatch switches from qmv_wide to qmm.
// M3/M4 non-Ultra families use the 13 / 15 / 13 crossover table.
func DeviceQMVQMMCrossover(dev AppleDeviceClass) int {
	switch dev {
	case DeviceM3, DeviceM3Pro, DeviceM3Max:
		return 13
	case DeviceM4, DeviceM4Pro, DeviceM4Max:
		return 15
	case DeviceM3M4NonUltra:
		return 13
	case DeviceM3Ultra, DeviceM4Ultra:
		return 16
	default:
		return 13
	}
}

// SelectQuantizedMatmulRoute chooses qmv (M==1), qmv_wide (2 <= M < crossover), or qmm (M >= crossover).
func SelectQuantizedMatmulRoute(dev AppleDeviceClass, m int) (QuantizedMatmulRoute, error) {
	if m <= 0 {
		return "", fmt.Errorf("metalgemm: route selection requires m > 0, got %d", m)
	}
	if m == 1 {
		return RouteQMV, nil
	}
	if m < DeviceQMVQMMCrossover(dev) {
		return RouteQMVWide, nil
	}
	return RouteQMM, nil
}

// QMVWideReceipt records weight-decode amortization across small-M vectors.
type QMVWideReceipt struct {
	VectorsProcessed    int
	Tiles               int
	WeightGroupsDecoded int
	NaiveWeightDecodes  int
	ReuseFactor         float64
}

// QMVWideReuse8 computes Y[M][Out] = X[M][In] * dequant(codes, scales, zeros)^T
// by decoding 8 quantized 4-bit weights once and reusing them across up to 5 activation vectors.
//
// Weight layout: [Out][nGroups] where nGroups = ceil(In/8); each group packs 8 4-bit codes
// into 4 bytes (low nibble first) with per-group f32 scale and zero-point (bias).
func QMVWideReuse8(
	outDim, inDim, m int,
	codes []byte,
	scales, zeros []float32,
	x []float32,
) ([]float32, QMVWideReceipt, error) {
	var rcpt QMVWideReceipt
	if outDim <= 0 || inDim <= 0 || m <= 0 {
		return nil, rcpt, fmt.Errorf("metalgemm: qmv_wide dims must be positive: out=%d in=%d m=%d", outDim, inDim, m)
	}
	nGroups := (inDim + QMVWideWeightGroupSize - 1) / QMVWideWeightGroupSize
	wantCodes := outDim * nGroups * (QMVWideWeightGroupSize / 2)
	if len(codes) != wantCodes {
		return nil, rcpt, fmt.Errorf("metalgemm: qmv_wide codes len %d != %d", len(codes), wantCodes)
	}
	if len(scales) != outDim*nGroups || len(zeros) != outDim*nGroups {
		return nil, rcpt, fmt.Errorf("metalgemm: qmv_wide scales/zeros len (%d,%d) != %d", len(scales), len(zeros), outDim*nGroups)
	}
	if len(x) != m*inDim {
		return nil, rcpt, fmt.Errorf("metalgemm: qmv_wide x len %d != %d", len(x), m*inDim)
	}

	y := make([]float32, m*outDim)
	tiles := 0
	groupsDecoded := 0

	for mBase := 0; mBase < m; mBase += QMVWideMaxVectorsPerTile {
		tileM := m - mBase
		if tileM > QMVWideMaxVectorsPerTile {
			tileM = QMVWideMaxVectorsPerTile
		}
		tiles++

		for o := 0; o < outDim; o++ {
			var acc [QMVWideMaxVectorsPerTile]float64
			for g := 0; g < nGroups; g++ {
				gIdx := o*nGroups + g
				scale := float64(scales[gIdx])
				zero := float64(zeros[gIdx])
				cBase := gIdx * 4

				// Decode 8 weights once into registers and reuse across all tileM vectors.
				var wDec [QMVWideWeightGroupSize]float64
				for j := 0; j < 4; j++ {
					b := codes[cBase+j]
					wDec[2*j] = float64(b&0x0f)*scale + zero
					wDec[2*j+1] = float64((b>>4)&0x0f)*scale + zero
				}
				groupsDecoded++

				kStart := g * QMVWideWeightGroupSize
				kLimit := QMVWideWeightGroupSize
				if kStart+kLimit > inDim {
					kLimit = inDim - kStart
				}

				for v := 0; v < tileM; v++ {
					xRow := x[(mBase+v)*inDim+kStart:]
					var partial float64
					for k := 0; k < kLimit; k++ {
						xv := xRow[k]
						if math.IsNaN(float64(xv)) || math.IsInf(float64(xv), 0) {
							return nil, rcpt, fmt.Errorf("metalgemm: qmv_wide non-finite activation at vec=%d k=%d", mBase+v, kStart+k)
						}
						partial += wDec[k] * float64(xv)
					}
					acc[v] += partial
				}
			}

			for v := 0; v < tileM; v++ {
				y[(mBase+v)*outDim+o] = float32(acc[v])
			}
		}
	}

	naiveDecodes := m * outDim * nGroups
	rcpt = QMVWideReceipt{
		VectorsProcessed:    m,
		Tiles:               tiles,
		WeightGroupsDecoded: groupsDecoded,
		NaiveWeightDecodes:  naiveDecodes,
		ReuseFactor:         float64(naiveDecodes) / float64(groupsDecoded),
	}
	return y, rcpt, nil
}
