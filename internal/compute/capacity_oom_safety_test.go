package compute

import (
	"math"
	"testing"
)

func TestBudgetAfterHeadroomFloor(t *testing.T) {
	const giB = int64(1 << 30)
	tests := []struct {
		name       string
		budget     int64
		headroom   float64
		floorBytes int64
		want       int64
	}{
		{
			name:       "normal-15pct-above-1GiB-floor",
			budget:     100 * giB,
			headroom:   DefaultDeviceHeadroomFraction,
			floorBytes: DefaultDeviceHeadroomFloorBytes,
			want:       BudgetAfterHeadroom(100*giB, DefaultDeviceHeadroomFraction),
		},
		{
			name:       "small-device-hits-1GiB-floor",
			budget:     4 * giB,
			headroom:   DefaultDeviceHeadroomFraction,
			floorBytes: DefaultDeviceHeadroomFloorBytes,
			want:       3 * giB,
		},
		{
			name:       "host-hits-16GiB-floor",
			budget:     32 * giB,
			headroom:   DefaultHostHeadroomFraction,
			floorBytes: DefaultHostHeadroomFloorBytes,
			want:       16 * giB,
		},
		{
			name:       "budget-equal-floor-returns-zero",
			budget:     16 * giB,
			headroom:   DefaultHostHeadroomFraction,
			floorBytes: DefaultHostHeadroomFloorBytes,
			want:       0,
		},
		{
			name:       "budget-below-floor-returns-zero",
			budget:     8 * giB,
			headroom:   DefaultHostHeadroomFraction,
			floorBytes: DefaultHostHeadroomFloorBytes,
			want:       0,
		},
		{
			name:       "zero-and-negative-budget",
			budget:     0,
			headroom:   DefaultDeviceHeadroomFraction,
			floorBytes: DefaultDeviceHeadroomFloorBytes,
			want:       0,
		},
		{
			name:       "negative-budget",
			budget:     -5 * giB,
			headroom:   DefaultDeviceHeadroomFraction,
			floorBytes: DefaultDeviceHeadroomFloorBytes,
			want:       0,
		},
		{
			name:       "invalid-headroom-still-enforces-floor",
			budget:     4 * giB,
			headroom:   1.5,
			floorBytes: DefaultDeviceHeadroomFloorBytes,
			want:       3 * giB,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got := BudgetAfterHeadroomFloor(tc.budget, tc.headroom, tc.floorBytes)
			if got != tc.want {
				t.Fatalf("BudgetAfterHeadroomFloor(%d, %v, %d) = %d, want %d", tc.budget, tc.headroom, tc.floorBytes, got, tc.want)
			}
		})
	}
}

func TestLiveBudgetBase(t *testing.T) {
	const giB = int64(1 << 30)
	tests := []struct {
		name        string
		total       int64
		free        int64
		ownResident int64
		known       bool
		want        int64
	}{
		{
			name:        "live-free-below-total",
			total:       96 * giB,
			free:        80 * giB,
			ownResident: 0,
			known:       true,
			want:        80 * giB,
		},
		{
			name:        "live-free-plus-own-resident-avoids-double-subtract",
			total:       96 * giB,
			free:        50 * giB,
			ownResident: 20 * giB,
			known:       true,
			want:        70 * giB,
		},
		{
			name:        "clamps-to-total",
			total:       96 * giB,
			free:        80 * giB,
			ownResident: 30 * giB,
			known:       true,
			want:        96 * giB,
		},
		{
			name:        "negative-own-resident-treated-as-zero",
			total:       96 * giB,
			free:        80 * giB,
			ownResident: -10 * giB,
			known:       true,
			want:        80 * giB,
		},
		{
			name:        "free-unknown-falls-back-to-total",
			total:       96 * giB,
			free:        FreeUnknown,
			ownResident: 10 * giB,
			known:       true,
			want:        96 * giB,
		},
		{
			name:        "unknown-capacity-returns-zero",
			total:       96 * giB,
			free:        80 * giB,
			ownResident: 0,
			known:       false,
			want:        0,
		},
		{
			name:        "overflow-safe-add",
			total:       100 * giB,
			free:        math.MaxInt64 - 10,
			ownResident: 100,
			known:       true,
			want:        100 * giB,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got := LiveBudgetBase(tc.total, tc.free, tc.ownResident, tc.known)
			if got != tc.want {
				t.Fatalf("LiveBudgetBase(%d, %d, %d, %v) = %d, want %d", tc.total, tc.free, tc.ownResident, tc.known, got, tc.want)
			}
		})
	}
}
