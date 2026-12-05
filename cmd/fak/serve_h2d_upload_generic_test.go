package main

import (
	"strings"
	"testing"
)

func TestServeH2DUploadSummaryMultiModel(t *testing.T) {
	cases := []struct {
		family string
		direct uint64
		total  uint64
		staged string
	}{
		{family: "qwen3.8", direct: 1024, total: 4096, staged: "h2d_staged=3072"},
		{family: "llama4", direct: 2048, total: 2048, staged: "h2d_staged=0"},
	}

	for _, tc := range cases {
		t.Run(tc.family, func(t *testing.T) {
			s := ServeH2DUploadSummary{
				ModelFamily: tc.family,
				DirectBytes: tc.direct,
				TotalBytes:  tc.total,
			}
			got := s.Format()
			if !strings.Contains(got, "model_family="+tc.family) {
				t.Fatalf("missing family in %q", got)
			}
			if !strings.Contains(got, tc.staged) {
				t.Fatalf("missing %q in %q", tc.staged, got)
			}
		})
	}
}
