package mtpbench

import (
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"os"
	"strings"
)

var (
	// ErrInvalidLoadSeal is returned when a LoadIdentitySeal has a zero epoch or malformed content digest.
	ErrInvalidLoadSeal = errors.New("mtpbench: invalid load identity seal")
	// ErrLoadEpochChanged is returned when load_epoch changes within a benchmark window.
	ErrLoadEpochChanged = errors.New("mtpbench: load_epoch changed within benchmark window")
	// ErrWeightsDigestChanged is returned when weights content digest changes within a benchmark window.
	ErrWeightsDigestChanged = errors.New("mtpbench: weights content digest changed within benchmark window")
)

// LoadIdentitySeal binds a benchmark receipt or serve health report to a
// specific model load generation (load_epoch) and weights content SHA-256.
type LoadIdentitySeal struct {
	LoadEpoch            uint64 `json:"load_epoch"`
	WeightsContentSHA256 string `json:"weights_content_sha256"`
	ModelID              string `json:"model_id,omitempty"`
	LoadedAtUnix         int64  `json:"loaded_at_unix,omitempty"`
}

// Validate checks that LoadEpoch >= 1 and WeightsContentSHA256 is a valid 64-hex SHA-256 digest.
func (s LoadIdentitySeal) Validate() error {
	if s.LoadEpoch == 0 {
		return fmt.Errorf("%w: load_epoch must be >= 1", ErrInvalidLoadSeal)
	}
	if !validSHA256(s.WeightsContentSHA256) {
		return fmt.Errorf("%w: weights_content_sha256 must be a 64-char hex digest", ErrInvalidLoadSeal)
	}
	return nil
}

// VerifyWindowSeal ensures that neither load_epoch nor weights_content_sha256
// changed between the start and end of a benchmark window.
func VerifyWindowSeal(before, after LoadIdentitySeal) error {
	if err := before.Validate(); err != nil {
		return fmt.Errorf("before seal: %w", err)
	}
	if err := after.Validate(); err != nil {
		return fmt.Errorf("after seal: %w", err)
	}
	if before.LoadEpoch != after.LoadEpoch {
		return fmt.Errorf("%w: before=%d after=%d", ErrLoadEpochChanged, before.LoadEpoch, after.LoadEpoch)
	}
	if !strings.EqualFold(before.WeightsContentSHA256, after.WeightsContentSHA256) {
		return fmt.Errorf("%w: before=%s after=%s", ErrWeightsDigestChanged, before.WeightsContentSHA256, after.WeightsContentSHA256)
	}
	return nil
}

// ComputeWeightsContentSHA256 hashes the full weights stream from r and returns
// the lowercase hex SHA-256 digest.
func ComputeWeightsContentSHA256(r io.Reader) (string, error) {
	if r == nil {
		return "", errors.New("mtpbench: nil reader for weights content digest")
	}
	h := sha256.New()
	if _, err := io.Copy(h, r); err != nil {
		return "", fmt.Errorf("mtpbench: hash weights content: %w", err)
	}
	return hex.EncodeToString(h.Sum(nil)), nil
}

// NewLoadIdentitySealFromFile hashes the weights file at path and constructs a
// validated LoadIdentitySeal.
func NewLoadIdentitySealFromFile(epoch uint64, modelID, path string, loadedAtUnix int64) (LoadIdentitySeal, error) {
	f, err := os.Open(path)
	if err != nil {
		return LoadIdentitySeal{}, fmt.Errorf("mtpbench: open weights %q: %w", path, err)
	}
	defer f.Close()

	digest, err := ComputeWeightsContentSHA256(f)
	if err != nil {
		return LoadIdentitySeal{}, err
	}
	seal := LoadIdentitySeal{
		LoadEpoch:            epoch,
		WeightsContentSHA256: digest,
		ModelID:              modelID,
		LoadedAtUnix:         loadedAtUnix,
	}
	if err := seal.Validate(); err != nil {
		return LoadIdentitySeal{}, err
	}
	return seal, nil
}
