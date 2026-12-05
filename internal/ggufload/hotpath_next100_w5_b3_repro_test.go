package ggufload

import (
	"math"
	"strings"
	"testing"
)

func TestHotPathNext100Bug48_EstimateLoadBytesOverflow(t *testing.T) {
	cases := []struct {
		name    string
		tensors []TensorInfo
	}{
		{
			name: "wraps_to_zero",
			tensors: []TensorInfo{
				{Name: "t0", Dims: []uint64{1 << 61}, Type: TensorF32},
				{Name: "t1", Dims: []uint64{1 << 61}, Type: TensorF32},
			},
		},
		{
			name: "wraps_past_zero",
			tensors: []TensorInfo{
				{Name: "t0", Dims: []uint64{1 << 61}, Type: TensorF32},
				{Name: "t1", Dims: []uint64{1 << 61}, Type: TensorF32},
				{Name: "t2", Dims: []uint64{1}, Type: TensorF32},
			},
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			ws, err := NewWeightSource(&File{Tensors: tc.tensors}, nil, 0)
			if err != nil {
				t.Fatalf("NewWeightSource: %v", err)
			}
			got, err := ws.EstimateLoadBytes()
			if err == nil {
				t.Fatalf("EstimateLoadBytes() = (%d, nil), want overflow error", got)
			}
		})
	}
}

func TestHotPathNext100Bug49_SplitGLMMoeDsaExpertsRawQuantOverflow(t *testing.T) {
	cases := []struct {
		name         string
		shape        []int
		blockWeights int
		blockBytes   int
	}{
		{
			name:         "out_times_in_wraps_zero",
			shape:        []int{2, (math.MaxInt/256 + 1) * 2, 256},
			blockWeights: 256,
			blockBytes:   144,
		},
		{
			name:         "out_times_in_wraps_negative",
			shape:        []int{2, math.MaxInt/256 + 1, 256},
			blockWeights: 256,
			blockBytes:   144,
		},
		{
			name:         "blocks_times_blockBytes_wraps_zero",
			shape:        []int{2, (math.MaxInt/1024 + 1) * 2, 256},
			blockWeights: 256,
			blockBytes:   1024,
		},
		{
			name:         "experts_times_perBytes_wraps_zero",
			shape:        []int{8, (math.MaxInt/256 + 1) / 4, 256},
			blockWeights: 256,
			blockBytes:   256,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			_, _, err := splitGLMMoeDsaExpertsRawQuant("glm_moe_dsa", 0, "gate_proj", tc.shape, []byte{}, tc.blockWeights, tc.blockBytes)
			if err == nil || !strings.Contains(err.Error(), "overflow") {
				t.Fatalf("splitGLMMoeDsaExpertsRawQuant(%v) err = %v, want overflow error", tc.shape, err)
			}
		})
	}
}

func TestHotPathNext100Bug50_HostRAMNeededForAllHeadroom100(t *testing.T) {
	cases := []struct {
		name  string
		avail int64
		hPct  int64
	}{
		{name: "pct_100_divide_by_zero", avail: 500, hPct: 100},
		{name: "pct_over_100_negative_denom", avail: 800, hPct: 120},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			info := HostRAMBudgetInfo{
				Known:     true,
				Total:     1000,
				Available: tc.avail,
				Budget:    0,
			}
			got := HostRAMNeededForAll(info, 600, 100, tc.hPct)
			if got != 600 {
				t.Fatalf("HostRAMNeededForAll(headroomPct=%d) = %d, want 600", tc.hPct, got)
			}
		})
	}
}
