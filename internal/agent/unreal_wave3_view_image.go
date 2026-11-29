package agent

import (
	"encoding/base64"
	"errors"
	"fmt"
)

const (
	MaxViewImageBytes = 5 * 1024 * 1024
	MaxViewImageDim   = 2000
)

var ErrViewImageTooLarge = errors.New("agent: image exceeds 5 MB limit")

type UnrealImagePart struct {
	Type     string `json:"type"` // "input_image" or "input_text"
	ImageURL string `json:"image_url,omitempty"`
	Text     string `json:"text,omitempty"`
}

// FormatUnrealViewImageResult builds a mixed image+text tool result:
// always emits the data-URL image part, and emits an accompanying text part
// only when informative (format converted or downscaled with coordinate scale).
func FormatUnrealViewImageResult(mime string, raw []byte, origW, origH, outW, outH int, converted bool) ([]UnrealImagePart, error) {
	if len(raw) > MaxViewImageBytes {
		return nil, fmt.Errorf("%w: %d > %d", ErrViewImageTooLarge, len(raw), MaxViewImageBytes)
	}
	parts := []UnrealImagePart{
		{
			Type:     "input_image",
			ImageURL: "data:" + mime + ";base64," + base64.StdEncoding.EncodeToString(raw),
		},
	}
	var note string
	if outW > 0 && origW > outW {
		scale := float64(origW) / float64(outW)
		note = fmt.Sprintf("Image downscaled from %dx%d to %dx%d; multiply coordinates by %.2f.", origW, origH, outW, outH, scale)
	} else if converted {
		note = fmt.Sprintf("Image converted to %s (%dx%d).", mime, outW, outH)
	}
	if note != "" {
		parts = append(parts, UnrealImagePart{Type: "input_text", Text: note})
	}
	return parts, nil
}
