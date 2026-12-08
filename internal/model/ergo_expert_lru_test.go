package model

import "testing"

// fak-test:runtime fast est=10ms
func TestErgoExpertLRUSlotsKnob(t *testing.T) {
	const pair, layers = int64(1) << 20, 4
	for _, tc := range []struct {
		v          string
		ring, free int64
		slots      int
		auto, on   bool
		wantErr    bool
	}{
		{v: "", on: false},
		{v: "off", on: false},
		{v: "0", on: false},
		{v: "12", slots: 12, on: true},
		{v: "auto", ring: 4 * layers * pair, slots: 4, auto: true, on: true},
		{v: "auto", free: 8 << 30, slots: int(((8 << 30) - (2 << 30)) / (layers * pair)), auto: true, on: true},
		{v: "auto", auto: true, wantErr: true},
		{v: "-3", wantErr: true},
		{v: "lots", wantErr: true},
	} {
		slots, auto, on, err := ergoExpertLRUSlots(tc.v, tc.ring, tc.free, pair, layers)
		if (err != nil) != tc.wantErr || slots != tc.slots || auto != tc.auto || on != tc.on {
			t.Errorf("%q ring=%d free=%d: got slots=%d auto=%v on=%v err=%v, want slots=%d auto=%v on=%v err=%v",
				tc.v, tc.ring, tc.free, slots, auto, on, err, tc.slots, tc.auto, tc.on, tc.wantErr)
		}
	}
}

// fak-test:runtime fast est=10ms
func TestErgoDetectsOwnMoEFamily(t *testing.T) {
	if got := DetectMoEFamily(Config{ModelType: "ergo", NumExperts: 256}); got != MoEFamilyErgo {
		t.Fatalf("DetectMoEFamily(ergo) = %q, want %q", got, MoEFamilyErgo)
	}
}
