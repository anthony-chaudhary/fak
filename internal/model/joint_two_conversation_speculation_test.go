package model

import "testing"

func TestJointTwoConversationSpeculationPolicy(t *testing.T) {
	p := DefaultJointTwoConversationSpeculationPolicy()

	cases := []struct {
		active int
		want   bool
	}{
		{-1, false},
		{0, false},
		{1, true},
		{2, true},
		{3, false},
		{16, false},
	}

	for _, tc := range cases {
		if got := p.ShouldSpeculate(tc.active); got != tc.want {
			t.Errorf("ShouldSpeculate(%d) = %v, want %v", tc.active, got, tc.want)
		}
	}

	zeroPolicy := JointTwoConversationSpeculationPolicy{}
	if !zeroPolicy.ShouldSpeculate(2) || zeroPolicy.ShouldSpeculate(3) {
		t.Errorf("zero-value policy did not fall back to default maxActive=2")
	}

	custom := JointTwoConversationSpeculationPolicy{MaxActiveForSpeculation: 3}
	if !custom.ShouldSpeculate(3) || custom.ShouldSpeculate(4) {
		t.Errorf("custom policy MaxActiveForSpeculation=3 failed boundary check")
	}
}
