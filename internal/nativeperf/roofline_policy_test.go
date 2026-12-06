package nativeperf

import "testing"

func TestClassifyPerfRegime(t *testing.T) {
	cases := []struct {
		name       string
		physicsPct float64
		nominalPct float64
		want       PerfRegime
	}{
		{name: "exceeds_physics_ceiling", physicsPct: 108.0, nominalPct: 120.0, want: PerfRegimeExceedsPhysicsCeiling},
		{name: "early_bringup_low_physics", physicsPct: 7.1, nominalPct: 45.0, want: PerfRegimeEarlyBringup},
		{name: "early_bringup_low_nominal", physicsPct: 18.0, nominalPct: 14.3, want: PerfRegimeEarlyBringup},
		{name: "sub_nominal_physics", physicsPct: 28.0, nominalPct: 60.0, want: PerfRegimeSubNominal},
		{name: "sub_nominal_nominal", physicsPct: 42.0, nominalPct: 45.0, want: PerfRegimeSubNominal},
		{name: "approaching_nominal", physicsPct: 50.0, nominalPct: 72.0, want: PerfRegimeApproachingNominal},
		{name: "nominal", physicsPct: 62.0, nominalPct: 88.0, want: PerfRegimeNominal},
		{name: "near_roofline", physicsPct: 78.0, nominalPct: 95.0, want: PerfRegimeNearRoofline},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if got := ClassifyPerfRegime(tc.physicsPct, tc.nominalPct); got != tc.want {
				t.Fatalf("ClassifyPerfRegime(%v, %v) = %q, want %q", tc.physicsPct, tc.nominalPct, got, tc.want)
			}
		})
	}
}
