package agent

import (
	"errors"
	"strings"
	"testing"
)

func TestUnrealWave3ViewImageResult(t *testing.T) {
	// Unmodified image produces only input_image part.
	parts, err := FormatUnrealViewImageResult("image/png", []byte{1, 2, 3}, 100, 100, 100, 100, false)
	if err != nil || len(parts) != 1 || parts[0].Type != "input_image" {
		t.Fatalf("expected 1 image part, got %+v err=%v", parts, err)
	}

	// Downscaled image includes coordinate multiplier note.
	scaled, err := FormatUnrealViewImageResult("image/png", []byte{1, 2, 3}, 4000, 2000, 2000, 1000, false)
	if err != nil || len(scaled) != 2 || !strings.Contains(scaled[1].Text, "2.00") {
		t.Fatalf("expected downscale note with 2.00x multiplier, got %+v err=%v", scaled, err)
	}

	// Oversized image is rejected.
	big := make([]byte, MaxViewImageBytes+1)
	if _, err := FormatUnrealViewImageResult("image/png", big, 10, 10, 10, 10, false); !errors.Is(err, ErrViewImageTooLarge) {
		t.Fatalf("expected ErrViewImageTooLarge, got %v", err)
	}
}
