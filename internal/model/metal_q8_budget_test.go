package model

import (
	"errors"
	"testing"
)

func TestQ8UploadFits(t *testing.T) {
	const GiB = int64(1) << 30
	cases := []struct {
		name         string
		resident, q8 int64
		deviceTotal  int64
		forceEnv     string
		want         bool
	}{
		{
			name: "27b_on_36g_mac_declines", resident: 23 * GiB, q8: 4 * GiB,
			deviceTotal: 27 * GiB, want: false,
		},
		{
			name: "roomy_device_allows", resident: 23 * GiB, q8: 4 * GiB,
			deviceTotal: 96 * GiB, want: true,
		},
		{
			name: "at_boundary_fits", resident: 23 * GiB, q8: 4 * GiB,
			deviceTotal: 30 * GiB, want: true,
		},
		{
			name: "one_over_boundary_declines", resident: 23 * GiB, q8: 4*GiB + 1,
			deviceTotal: 30 * GiB, want: false,
		},
		{
			name: "unknown_device_declines", resident: 1 * GiB, q8: 1 * GiB,
			deviceTotal: 0, want: false,
		},
		{
			name: "force_on_overrides_over_budget", resident: 23 * GiB, q8: 4 * GiB,
			deviceTotal: 27 * GiB, forceEnv: "1", want: true,
		},
		{
			name: "force_off_overrides_fit", resident: 1 * GiB, q8: 1 * GiB,
			deviceTotal: 96 * GiB, forceEnv: "0", want: false,
		},
		{
			name: "force_on_with_unknown_device", resident: 1 * GiB, q8: 1 * GiB,
			deviceTotal: 0, forceEnv: "on", want: true,
		},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			if got := q8UploadFits(c.resident, c.q8, c.deviceTotal, c.forceEnv); got != c.want {
				t.Fatalf("q8UploadFits(resident=%d, q8=%d, dev=%d, env=%q) = %v, want %v",
					c.resident, c.q8, c.deviceTotal, c.forceEnv, got, c.want)
			}
		})
	}
}

func TestQ6KAliasFitsAdmitsUnifiedResidentBand(t *testing.T) {
	const GiB = int64(1) << 30
	gib := float64(GiB)
	resident := int64(15.92 * gib)
	q6 := int64(5.89 * gib)
	device := int64(36 * GiB)
	if q6kUploadFits(resident, q6, int64(24*GiB)) {
		t.Fatal("additive q6kUploadFits admitted 15.92+5.89 GiB on a 24 GiB budget; want refusal")
	}
	if err := q6kAliasFits(resident, device); err != nil {
		t.Fatalf("q6kAliasFits(resident=%.2fGiB, device=36GiB) = %v, want nil (aliased band is not additive)", float64(resident)/gib, err)
	}
	err := q6kAliasFits(int64(35.5*gib), device)
	if err == nil {
		t.Fatal("q6kAliasFits admitted a 35.5/36 GiB owner; want headroom refusal")
	}
	var unavailable *MetalQ6ResidencyUnavailableError
	if !errors.As(err, &unavailable) || unavailable.Reason == "" {
		t.Fatalf("q6kAliasFits decline = %#v, want *MetalQ6ResidencyUnavailableError with a reason", err)
	}
	if err := q6kAliasFits(resident, 0); err == nil {
		t.Fatal("q6kAliasFits admitted an unknown device budget; want fail-closed refusal")
	}
}

func TestQ6KAdditiveGateStillGuardsCopies(t *testing.T) {
	const GiB = int64(1) << 30
	gib := float64(GiB)
	resident := int64(15.92 * gib)
	q6 := int64(5.89 * gib)
	if q6kUploadFits(resident, q6, 36*GiB) == false {
		t.Fatal("additive copy with room on a 36 GiB budget should fit")
	}
	if q6kUploadFits(resident, q6, int64(24*GiB)) == true {
		t.Fatal("additive copy must be refused when resident+copy breaches 0.90*device")
	}
	if q6kUploadFits(resident, q6, 0) == true {
		t.Fatal("additive copy must be refused when the device budget is unknown")
	}
}
