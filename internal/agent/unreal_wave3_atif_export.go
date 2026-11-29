package agent

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
)

// UnrealATIFObservation records an async observation in ATIF-v1.7 shape with
// sequence ordering, turn availability, content-addressed image ref, and
// honest nullable cost_usd.
type UnrealATIFObservation struct {
	Schema              string   `json:"schema"`
	Sequence            int      `json:"sequence"`
	AvailableBeforeTurn int      `json:"available_before_turn"`
	ImageSHA256         string   `json:"image_sha256,omitempty"`
	CostUSD             *float64 `json:"cost_usd"`
	Payload             string   `json:"payload"`
}

func BuildUnrealATIFObservation(seq, availTurn int, imageBytes []byte, payload string) UnrealATIFObservation {
	var imgRef string
	if len(imageBytes) > 0 {
		sum := sha256.Sum256(imageBytes)
		imgRef = hex.EncodeToString(sum[:])
	}
	return UnrealATIFObservation{
		Schema:              "atif/1.7",
		Sequence:            seq,
		AvailableBeforeTurn: availTurn,
		ImageSHA256:         imgRef,
		CostUSD:             nil,
		Payload:             payload,
	}
}

func (o UnrealATIFObservation) MarshalJSONLine() ([]byte, error) {
	return json.Marshal(o)
}
