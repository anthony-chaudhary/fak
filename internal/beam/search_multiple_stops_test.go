package beam

import (
	"context"
	"slices"
	"testing"
)

// fak-test:runtime fast est=20ms lane=default
func TestSearchRetainsLiveContinuationWhenStopIDsLead(t *testing.T) {
	cfg := SearchConfig{Width: 1, MaxTokens: 2, VocabSize: 4, LengthPenalty: 1, EOS: []int{0, 1}}
	result, err := Search(context.Background(), []int{2}, cfg, func(_ context.Context, ids []int) ([]float32, error) {
		if len(ids) == 1 {
			return []float32{2, 1.9, 1.8, -8}, nil
		}
		if ids[1] != 2 {
			t.Fatalf("unexpected live token %d", ids[1])
		}
		return []float32{8, -8, -8, -8}, nil
	})
	if err != nil {
		t.Fatal(err)
	}
	best := result.Sequences[0]
	if best.FinishReason != "stop" || best.GeneratedTokens != 2 || !slices.Equal(best.TokenIDs, []int{2}) {
		t.Fatalf("best=%+v, forwards=%d", best, result.ForwardCalls)
	}
}
