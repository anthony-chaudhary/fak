package modelaccept

import "testing"

func TestRecurrentReadinessRequiresNativeParity(t *testing.T) {
	const (
		modelID     = "qwen3.8-recurrent-test"
		arch        = "qwen3_next_recurrent"
		artifactSHA = "1111111111111111111111111111111111111111111111111111111111111111"
		configSHA   = "2222222222222222222222222222222222222222222222222222222222222222"
	)

	baseReq := RecurrentReadinessRequest{
		ModelID:                modelID,
		Architecture:           arch,
		LoaderImplemented:      true,
		ExpectedArtifactSHA256: artifactSHA,
		ExpectedConfigSHA256:   configSHA,
		MinCosineSimilarity:    0.999,
	}

	absent := EvaluateRecurrentReadiness(baseReq)
	if absent.Verdict != Hold || absent.Status != RecurrentStatusImplementedUnverified || absent.CellStatus != ReadinessCellUnwitnessed {
		t.Fatalf("absent receipt = %+v, want HOLD implemented_unverified UNWITNESSED", absent)
	}

	skippedRefReq := baseReq
	skippedRefReq.Receipt = &RecurrentParityReceipt{
		Schema:           RecurrentParityReceiptSchema,
		ModelID:          modelID,
		Architecture:     arch,
		EngineIdentity:   "llama.cpp",
		ArtifactSHA256:   artifactSHA,
		ConfigSHA256:     configSHA,
		ParityStatus:     "skipped",
		TokenCount:       0,
		CosineSimilarity: 0,
	}
	skippedRef := EvaluateRecurrentReadiness(skippedRefReq)
	if skippedRef.Verdict != Hold || skippedRef.Status != RecurrentStatusSkippedParity {
		t.Fatalf("skipped reference receipt = %+v, want HOLD skipped_parity", skippedRef)
	}

	nonNativeReq := baseReq
	nonNativeReq.Receipt = &RecurrentParityReceipt{
		Schema:           RecurrentParityReceiptSchema,
		ModelID:          modelID,
		Architecture:     arch,
		EngineIdentity:   "llama.cpp",
		ArtifactSHA256:   artifactSHA,
		ConfigSHA256:     configSHA,
		ParityStatus:     "passed",
		TokenCount:       64,
		CosineSimilarity: 0.9999,
	}
	nonNative := EvaluateRecurrentReadiness(nonNativeReq)
	if nonNative.Verdict != Hold || nonNative.Status != RecurrentStatusNonNativeEngine {
		t.Fatalf("non-native passed receipt = %+v, want HOLD non_native_engine", nonNative)
	}

	mismatchReq := baseReq
	mismatchReq.Receipt = &RecurrentParityReceipt{
		Schema:           RecurrentParityReceiptSchema,
		ModelID:          modelID,
		Architecture:     arch,
		EngineIdentity:   NativeEngineIdentity,
		ArtifactSHA256:   "ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff",
		ConfigSHA256:     configSHA,
		ParityStatus:     "passed",
		TokenCount:       64,
		CosineSimilarity: 0.9999,
	}
	mismatch := EvaluateRecurrentReadiness(mismatchReq)
	if mismatch.Verdict != Hold || mismatch.Status != RecurrentStatusArtifactMismatch {
		t.Fatalf("artifact mismatch receipt = %+v, want HOLD artifact_mismatch", mismatch)
	}

	validReq := baseReq
	validReq.Receipt = &RecurrentParityReceipt{
		Schema:           RecurrentParityReceiptSchema,
		ModelID:          modelID,
		Architecture:     arch,
		EngineIdentity:   NativeEngineIdentity,
		ArtifactSHA256:   artifactSHA,
		ConfigSHA256:     configSHA,
		ParityStatus:     "passed",
		TokenCount:       64,
		CosineSimilarity: 0.99995,
		MaxAbsError:      0.0005,
	}
	valid := EvaluateRecurrentReadiness(validReq)
	if valid.Verdict != Pass || valid.Status != RecurrentStatusNativeReady || valid.CellStatus != ReadinessCellPass || len(valid.Reasons) != 0 {
		t.Fatalf("valid native receipt = %+v, want PASS native_ready PASS", valid)
	}
}
