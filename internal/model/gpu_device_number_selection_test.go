package model

import "testing"

func TestParseGPUDeviceSelection(t *testing.T) {
	tests := []struct {
		name    string
		raw     string
		wantIdx int
		wantAll bool
		wantUn  bool
		wantErr bool
	}{
		{name: "empty defaults to 0 unset", raw: "", wantIdx: 0, wantUn: true},
		{name: "whitespace defaults to 0 unset", raw: "   ", wantIdx: 0, wantUn: true},
		{name: "zero", raw: "0", wantIdx: 0},
		{name: "positive index", raw: " 2 ", wantIdx: 2},
		{name: "all lowercase", raw: "all", wantAll: true},
		{name: "all uppercase", raw: "ALL", wantAll: true},
		{name: "negative", raw: "-1", wantErr: true},
		{name: "non-numeric", raw: "gpu0", wantErr: true},
		{name: "comma list rejected", raw: "0,1", wantErr: true},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got, err := ParseGPUDeviceSelection(tc.raw)
			if tc.wantErr {
				if err == nil {
					t.Fatalf("expected error for %q, got %+v", tc.raw, got)
				}
				return
			}
			if err != nil {
				t.Fatalf("unexpected error for %q: %v", tc.raw, err)
			}
			if got.Index != tc.wantIdx || got.All != tc.wantAll || got.Unset != tc.wantUn {
				t.Fatalf("got %+v, want idx=%d all=%v unset=%v", got, tc.wantIdx, tc.wantAll, tc.wantUn)
			}
		})
	}
}

func TestValidateAndSelectGPUDeviceFromEnv(t *testing.T) {
	env := func(val string) func(string) string {
		return func(k string) string {
			if k == EnvHalogenGPUDevice {
				return val
			}
			return ""
		}
	}

	sel, err := SelectGPUDeviceFromEnv(env("1"), 2)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	indices, err := SelectedDeviceIndices(sel, 2)
	if err != nil || len(indices) != 1 || indices[0] != 1 {
		t.Fatalf("got indices=%v err=%v, want [1]", indices, err)
	}

	selAll, err := SelectGPUDeviceFromEnv(env("all"), 3)
	if err != nil {
		t.Fatalf("unexpected error for all: %v", err)
	}
	indices, err = SelectedDeviceIndices(selAll, 3)
	if err != nil || len(indices) != 3 || indices[0] != 0 || indices[2] != 2 {
		t.Fatalf("got indices=%v err=%v, want [0 1 2]", indices, err)
	}

	if _, err := SelectGPUDeviceFromEnv(env("2"), 2); err == nil {
		t.Fatalf("expected out-of-range error for index 2 with 2 devices")
	}
	if _, err := SelectGPUDeviceFromEnv(env("0"), 0); err == nil {
		t.Fatalf("expected error when availableDevices == 0")
	}
}
