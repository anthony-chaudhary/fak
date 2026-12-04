package spec

import "testing"

func TestVerifyTreeLosslessNilRNG(t *testing.T) {
	tree := DraftTree{
		Nodes: []DraftNode{
			{
				Token:      0,
				Parent:     -1,
				Depth:      1,
				DraftProbs: []float64{0.8, 0.2},
			},
		},
	}
	eval := TargetTreeEval{
		TargetProbs: [][]float64{{0.4, 0.6}},
		BonusProbs:  [][]float64{{0.5, 0.5}},
	}
	res, err := VerifyTreeLossless(tree, eval, false, nil)
	if err != nil {
		t.Fatalf("VerifyTreeLossless error: %v", err)
	}
	if len(res.EmittedTokens) == 0 {
		t.Fatalf("expected emitted tokens, got 0")
	}
}
