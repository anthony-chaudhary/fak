package gateway

import "testing"

func TestApplyDefaultReasoningEffort(t *testing.T) {
	tests := []struct {
		name    string
		request string
		def     string
		want    string
	}{
		{name: "unset request takes server default", request: "", def: "high", want: "high"},
		{name: "explicit none survives", request: "none", def: "high", want: "none"},
		{name: "explicit low survives", request: "low", def: "high", want: "low"},
		{name: "empty default is a no-op", request: "", def: "", want: ""},
		{name: "explicit value with empty default unchanged", request: "medium", def: "", want: "medium"},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got := tc.request
			applyDefaultReasoningEffort(&got, tc.def)
			if got != tc.want {
				t.Fatalf("applyDefaultReasoningEffort(%q, %q) = %q, want %q", tc.request, tc.def, got, tc.want)
			}
		})
	}
}
