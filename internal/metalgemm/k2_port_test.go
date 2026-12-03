package metalgemm

import (
	"math"
	"math/rand"
	"testing"
)

func TestK2DeviceCrossoverTableAndRouting(t *testing.T) {
	cases := []struct {
		dev       AppleDeviceClass
		crossover int
	}{
		{DeviceM3, 13},
		{DeviceM3Pro, 13},
		{DeviceM3Max, 13},
		{DeviceM4, 15},
		{DeviceM4Pro, 15},
		{DeviceM4Max, 15},
		{DeviceM3M4NonUltra, 13},
	}
	for _, tc := range cases {
		if got := DeviceQMVQMMCrossover(tc.dev); got != tc.crossover {
			t.Fatalf("device %s crossover=%d want %d", tc.dev, got, tc.crossover)
		}
		if r, err := SelectQuantizedMatmulRoute(tc.dev, 1); err != nil || r != RouteQMV {
			t.Fatalf("device %s m=1 route=%q err=%v", tc.dev, r, err)
		}
		if r, err := SelectQuantizedMatmulRoute(tc.dev, tc.crossover-1); err != nil || r != RouteQMVWide {
			t.Fatalf("device %s m=%d route=%q err=%v", tc.dev, tc.crossover-1, r, err)
		}
		if r, err := SelectQuantizedMatmulRoute(tc.dev, tc.crossover); err != nil || r != RouteQMM {
			t.Fatalf("device %s m=%d route=%q err=%v", tc.dev, tc.crossover, r, err)
		}
	}
}

func TestK2QMVWideReuse8ParityAndAmortization(t *testing.T) {
	rng := rand.New(rand.NewSource(20261010))
	outDim, inDim := 6, 13 // non-multiple of 8
	nGroups := (inDim + 7) / 8

	codes := make([]byte, outDim*nGroups*4)
	scales := make([]float32, outDim*nGroups)
	zeros := make([]float32, outDim*nGroups)
	for i := range codes {
		codes[i] = byte(rng.Intn(256))
	}
	for i := range scales {
		scales[i] = float32(0.05 + rng.Float64()*0.2)
		zeros[i] = float32(-0.5 + rng.Float64())
	}

	for _, m := range []int{1, 2, 4, 5, 8, 12} {
		x := make([]float32, m*inDim)
		for i := range x {
			x[i] = float32(rng.NormFloat64())
		}

		got, rcpt, err := QMVWideReuse8(outDim, inDim, m, codes, scales, zeros, x)
		if err != nil {
			t.Fatalf("m=%d QMVWideReuse8 failed: %v", m, err)
		}

		wantTiles := (m + 4) / 5
		if rcpt.Tiles != wantTiles {
			t.Fatalf("m=%d tiles=%d want %d", m, rcpt.Tiles, wantTiles)
		}
		if rcpt.WeightGroupsDecoded != wantTiles*outDim*nGroups {
			t.Fatalf("m=%d decoded=%d want %d", m, rcpt.WeightGroupsDecoded, wantTiles*outDim*nGroups)
		}
		if m <= 5 && math.Abs(rcpt.ReuseFactor-float64(m)) > 1e-9 {
			t.Fatalf("m=%d reuse=%.3f want %d", m, rcpt.ReuseFactor, m)
		}

		// Reference per-vector dequant + dot.
		for v := 0; v < m; v++ {
			for o := 0; o < outDim; o++ {
				var ref float64
				for k := 0; k < inDim; k++ {
					g := k / 8
					inG := k % 8
					b := codes[(o*nGroups+g)*4+inG/2]
					var q byte
					if inG%2 == 0 {
						q = b & 0x0f
					} else {
						q = (b >> 4) & 0x0f
					}
					w := float64(q)*float64(scales[o*nGroups+g]) + float64(zeros[o*nGroups+g])
					ref += w * float64(x[v*inDim+k])
				}
				diff := math.Abs(float64(got[v*outDim+o]) - ref)
				if diff > 1e-4 {
					t.Fatalf("m=%d vec=%d out=%d: got %v want %v", m, v, o, got[v*outDim+o], ref)
				}
			}
		}
	}
}
