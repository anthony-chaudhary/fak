package compute

import "testing"

// fak-test:runtime fast est=1ms
func TestSelectCUDAPagedPrefillPath(t *testing.T) {
	cases := []struct {
		name  string
		major int
		minor int
		want  CUDAPagedPrefillPath
	}{
		{name: "blackwell_sm100", major: 10, minor: 0, want: CUDAPagedPrefillFP8},
		{name: "blackwell_sm103", major: 10, minor: 3, want: CUDAPagedPrefillFP8},
		{name: "blackwell_sm120", major: 12, minor: 0, want: CUDAPagedPrefillFP8},
		{name: "hopper_sm90", major: 9, minor: 0, want: CUDAPagedPrefillGeneric},
		{name: "ada_sm89", major: 8, minor: 9, want: CUDAPagedPrefillGeneric},
		{name: "ampere_sm80", major: 8, minor: 0, want: CUDAPagedPrefillGeneric},
		{name: "zero_major", major: 0, minor: 0, want: CUDAPagedPrefillGeneric},
		{name: "negative_major", major: -1, minor: 0, want: CUDAPagedPrefillGeneric},
		{name: "negative_minor_10", major: 10, minor: -1, want: CUDAPagedPrefillGeneric},
		{name: "negative_minor_12", major: 12, minor: -1, want: CUDAPagedPrefillGeneric},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if got := SelectCUDAPagedPrefillPath(tc.major, tc.minor); got != tc.want {
				t.Fatalf("SelectCUDAPagedPrefillPath(%d, %d) = %q, want %q", tc.major, tc.minor, got, tc.want)
			}
		})
	}
}

// fak-test:runtime fast est=1ms
func TestNewCUDABlockTableForArchByteAccounting(t *testing.T) {
	for _, tc := range []struct {
		name      string
		major     int
		minor     int
		wantPath  CUDAPagedPrefillPath
		wantBytes int64
	}{
		{name: "sm103_fp8", major: 10, minor: 3, wantPath: CUDAPagedPrefillFP8, wantBytes: 32 * 64 * 1},
		{name: "sm100_fp8", major: 10, minor: 0, wantPath: CUDAPagedPrefillFP8, wantBytes: 32 * 64 * 1},
		{name: "sm120_fp8", major: 12, minor: 0, wantPath: CUDAPagedPrefillFP8, wantBytes: 32 * 64 * 1},
		{name: "sm90_generic", major: 9, minor: 0, wantPath: CUDAPagedPrefillGeneric, wantBytes: 32 * 64 * 4},
	} {
		t.Run(tc.name, func(t *testing.T) {
			bt := NewCUDABlockTableForArch(16, 64, tc.major, tc.minor)
			defer bt.Release()
			if bt.PagedPrefillPath() != tc.wantPath {
				t.Fatalf("PagedPrefillPath() = %q, want %q", bt.PagedPrefillPath(), tc.wantPath)
			}
			bt.AppendLogicalTokens(32)
			if bt.TotalBytes() != tc.wantBytes {
				t.Fatalf("TotalBytes() = %d, want %d", bt.TotalBytes(), tc.wantBytes)
			}
		})
	}
}
