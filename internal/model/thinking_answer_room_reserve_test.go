package model

import "testing"

func TestThinkingAnswerRoomReserve(t *testing.T) {
	cfg := DefaultThinkingAnswerRoomConfig()

	cases := []struct {
		maxTokens    int
		wantReserve  int
		wantThinking int
	}{
		{0, 0, 0},
		{-10, 0, 0},
		{512, 512, 0},
		{1024, 1024, 0},
		{2048, 1024, 1024},
		{4096, 1024, 3072},
		{10000, 1500, 8500},
		{20000, 3000, 17000},
	}

	for _, tc := range cases {
		got := cfg.Allocate(tc.maxTokens)
		if got.ReservedAnswer != tc.wantReserve || got.ThinkingBudget != tc.wantThinking {
			t.Errorf("Allocate(%d) = %+v, want reserve=%d thinking=%d",
				tc.maxTokens, got, tc.wantReserve, tc.wantThinking)
		}
		if tc.maxTokens > 0 && got.ReservedAnswer+got.ThinkingBudget != tc.maxTokens {
			t.Errorf("Allocate(%d) sum %d != %d", tc.maxTokens, got.ReservedAnswer+got.ThinkingBudget, tc.maxTokens)
		}
	}
}
