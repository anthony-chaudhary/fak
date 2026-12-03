package mtpbench

import (
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestB18LoadIdentitySealAndWindowVerification(t *testing.T) {
	dir := t.TempDir()
	weightsPath := filepath.Join(dir, "model.gguf")
	if err := os.WriteFile(weightsPath, []byte("weights-payload-v1"), 0o600); err != nil {
		t.Fatalf("WriteFile failed: %v", err)
	}

	seal1, err := NewLoadIdentitySealFromFile(1, "qwen3.8-27b", weightsPath, 1700000000)
	if err != nil {
		t.Fatalf("NewLoadIdentitySealFromFile failed: %v", err)
	}

	t.Run("matching_seal_passes", func(t *testing.T) {
		if err := VerifyWindowSeal(seal1, seal1); err != nil {
			t.Fatalf("VerifyWindowSeal failed on identical seal: %v", err)
		}
	})

	t.Run("refuses_epoch_change_within_window", func(t *testing.T) {
		seal2 := seal1
		seal2.LoadEpoch = 2
		err := VerifyWindowSeal(seal1, seal2)
		if !errors.Is(err, ErrLoadEpochChanged) {
			t.Fatalf("err = %v, want ErrLoadEpochChanged", err)
		}
	})

	t.Run("refuses_weights_content_digest_change_within_window", func(t *testing.T) {
		if err := os.WriteFile(weightsPath, []byte("weights-payload-v2"), 0o600); err != nil {
			t.Fatalf("WriteFile v2 failed: %v", err)
		}
		sealV2, err := NewLoadIdentitySealFromFile(1, "qwen3.8-27b", weightsPath, 1700000010)
		if err != nil {
			t.Fatalf("NewLoadIdentitySealFromFile v2 failed: %v", err)
		}
		err = VerifyWindowSeal(seal1, sealV2)
		if !errors.Is(err, ErrWeightsDigestChanged) {
			t.Fatalf("err = %v, want ErrWeightsDigestChanged", err)
		}
	})

	t.Run("rejects_invalid_seal_fields", func(t *testing.T) {
		badEpoch := LoadIdentitySeal{LoadEpoch: 0, WeightsContentSHA256: strings.Repeat("a", 64)}
		if err := badEpoch.Validate(); !errors.Is(err, ErrInvalidLoadSeal) {
			t.Fatalf("badEpoch err = %v, want ErrInvalidLoadSeal", err)
		}
		badDigest := LoadIdentitySeal{LoadEpoch: 1, WeightsContentSHA256: "not-a-sha256"}
		if err := badDigest.Validate(); !errors.Is(err, ErrInvalidLoadSeal) {
			t.Fatalf("badDigest err = %v, want ErrInvalidLoadSeal", err)
		}
	})
}
