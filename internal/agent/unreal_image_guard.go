package agent

import (
	"bytes"
	"encoding/base64"
	"errors"
	"fmt"
	"image"
	_ "image/png"
)

var (
	ErrImageTooManyPixels = errors.New("agent: image exceeds maximum pixel budget")
	ErrImagePayloadTooBig = errors.New("agent: encoded image exceeds byte budget")
)

// CheckUnrealImageDecodeBomb inspects image headers via image.DecodeConfig
// without allocating pixel buffers, using overflow-safe division (w > max/h).
func CheckUnrealImageDecodeBomb(raw []byte, maxPixels int) (image.Config, error) {
	cfg, _, err := image.DecodeConfig(bytes.NewReader(raw))
	if err != nil {
		return image.Config{}, err
	}
	if cfg.Width <= 0 || cfg.Height <= 0 || maxPixels <= 0 {
		return image.Config{}, fmt.Errorf("%w: invalid dimensions %dx%d", ErrImageTooManyPixels, cfg.Width, cfg.Height)
	}
	if cfg.Width > maxPixels/cfg.Height {
		return image.Config{}, fmt.Errorf("%w: %dx%d > %d", ErrImageTooManyPixels, cfg.Width, cfg.Height, maxPixels)
	}
	return cfg, nil
}

// DecodeUnrealBase64ImageBounded checks the encoded size before decoding and
// enforces the pixel-budget pre-check.
func DecodeUnrealBase64ImageBounded(b64 string, maxEncodedBytes, maxPixels int) ([]byte, image.Config, error) {
	if len(b64) > maxEncodedBytes {
		return nil, image.Config{}, fmt.Errorf("%w: %d > %d", ErrImagePayloadTooBig, len(b64), maxEncodedBytes)
	}
	raw, err := base64.StdEncoding.DecodeString(b64)
	if err != nil {
		return nil, image.Config{}, err
	}
	cfg, err := CheckUnrealImageDecodeBomb(raw, maxPixels)
	if err != nil {
		return nil, image.Config{}, err
	}
	return raw, cfg, nil
}
