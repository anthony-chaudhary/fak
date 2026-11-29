package ggufload

import "testing"

func TestGGMLRecheckWave2SelectQ4KMatDispatch(t *testing.T) {
	t.Parallel()
	cases := []struct {
		ne11 int
		want Q4KMatDispatchKind
	}{
		{0, Q4KDispatchInvalid},
		{1, Q4KDispatchMVSingle},
		{2, Q4KDispatchMVExtSmallBatch},
		{8, Q4KDispatchMVExtSmallBatch},
		{9, Q4KDispatchMatMul},
	}
	for _, tc := range cases {
		if got := SelectQ4KMatDispatch(tc.ne11); got != tc.want {
			t.Fatalf("ne11=%d: got %v, want %v", tc.ne11, got, tc.want)
		}
	}
}
