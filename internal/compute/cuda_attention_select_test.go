package compute

import "testing"

// fak-test:runtime fast est=1ms
func TestSelectCUDAAttentionKernelBlackwellPagedPrefill(t *testing.T) {
	cases := []struct {
		name      string
		major     int
		minor     int
		opts      CUDAAttentionOptions
		want      CUDAAttentionKernel
		blackwell bool
		mma       bool
	}{
		{
			name:      "sm103_paged_prefill",
			major:     10,
			minor:     3,
			opts:      CUDAAttentionOptions{HeadDim: 128, Tokens: 512, Paged: true},
			want:      CUDAAttentionPagedFP8Prefill,
			blackwell: true,
			mma:       true,
		},
		{
			name:      "sm100_paged_prefill",
			major:     10,
			minor:     0,
			opts:      CUDAAttentionOptions{HeadDim: 128, Tokens: 512, Paged: true},
			want:      CUDAAttentionPagedFP8Prefill,
			blackwell: true,
			mma:       true,
		},
		{
			name:      "sm120_paged_prefill",
			major:     12,
			minor:     0,
			opts:      CUDAAttentionOptions{HeadDim: 128, Tokens: 512, Paged: true},
			want:      CUDAAttentionPagedFP8Prefill,
			blackwell: true,
			mma:       true,
		},
		{
			name:      "sm90_paged_prefill_without_fp8_dtype",
			major:     9,
			minor:     0,
			opts:      CUDAAttentionOptions{HeadDim: 128, Tokens: 512, Paged: true},
			want:      CUDAAttentionFlashPrefillPanel,
			blackwell: false,
			mma:       false,
		},
		{
			name:      "sm89_paged_prefill_without_fp8_dtype",
			major:     8,
			minor:     9,
			opts:      CUDAAttentionOptions{HeadDim: 128, Tokens: 512, Paged: true},
			want:      CUDAAttentionFlashPrefillPanel,
			blackwell: false,
			mma:       false,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			sel := ResolveCUDAAttentionSelection(tc.major, tc.minor, CUDARegimePrefill, tc.opts)
			if sel.Backend != tc.want {
				t.Fatalf("Backend = %s, want %s", sel.Backend, tc.want)
			}
			if sel.Blackwell != tc.blackwell {
				t.Fatalf("Blackwell = %v, want %v", sel.Blackwell, tc.blackwell)
			}
			if sel.UsesTensorCoreMMA != tc.mma {
				t.Fatalf("UsesTensorCoreMMA = %v, want %v", sel.UsesTensorCoreMMA, tc.mma)
			}
		})
	}
}
