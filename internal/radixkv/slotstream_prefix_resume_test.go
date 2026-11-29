package radixkv

import "testing"

func TestSlotstreamPrefixResumeRule(t *testing.T) {
	req := PrefixResumeKey{
		ModelID:       "qwen3.8-30b",
		PassSize:      256,
		DraftMode:     "dspark",
		ArithmeticTag: "fp16-q8",
	}

	valid := PrefixResumeCandidate{
		Key:                req,
		TokenCount:         1024,
		AllTokensPrefilled: true,
	}
	if !CanResumePrefixState(req, []int{512, 1024, 1536}, valid) {
		t.Fatal("expected valid pass-boundary prefilled candidate to resume")
	}

	// Reject state that includes decoded-one-at-a-time tokens.
	decoded := valid
	decoded.AllTokensPrefilled = false
	if CanResumePrefixState(req, []int{512, 1024, 1536}, decoded) {
		t.Fatal("expected decoded-token state to be rejected")
	}

	// Reject non-boundary length.
	offBoundary := valid
	offBoundary.TokenCount = 1025
	if CanResumePrefixState(req, []int{512, 1024, 1536}, offBoundary) {
		t.Fatal("expected non-boundary length to be rejected")
	}

	// Reject mismatched arithmetic or pass size.
	mismatch := valid
	mismatch.Key.ArithmeticTag = "bf16-q4"
	if CanResumePrefixState(req, nil, mismatch) {
		t.Fatal("expected arithmetic mismatch to be rejected")
	}
}
