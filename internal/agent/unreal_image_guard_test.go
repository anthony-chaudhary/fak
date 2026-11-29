package agent

import (
	"bytes"
	"encoding/base64"
	"errors"
	"image"
	"image/png"
	"testing"
)

func TestUnrealImageDecodeBombGuard(t *testing.T) {
	img := image.NewRGBA(image.Rect(0, 0, 10, 10))
	var buf bytes.Buffer
	if err := png.Encode(&buf, img); err != nil {
		t.Fatalf("encode png: %v", err)
	}
	b64 := base64.StdEncoding.EncodeToString(buf.Bytes())

	// 100 pixels passes budget 100.
	raw, cfg, err := DecodeUnrealBase64ImageBounded(b64, 4096, 100)
	if err != nil || len(raw) == 0 || cfg.Width != 10 || cfg.Height != 10 {
		t.Fatalf("expected valid 10x10 decode, got cfg=%+v err=%v", cfg, err)
	}

	// 100 pixels fails budget 99.
	if _, _, err := DecodeUnrealBase64ImageBounded(b64, 4096, 99); !errors.Is(err, ErrImageTooManyPixels) {
		t.Fatalf("expected ErrImageTooManyPixels, got %v", err)
	}

	// Byte budget cap fails before base64 decode.
	if _, _, err := DecodeUnrealBase64ImageBounded(b64, 8, 1000); !errors.Is(err, ErrImagePayloadTooBig) {
		t.Fatalf("expected ErrImagePayloadTooBig, got %v", err)
	}
}
