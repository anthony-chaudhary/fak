//go:build ignore

package main

import (
	"encoding/json"
	"os"
)

type kernelRequest struct {
	Prompt    string            `json:"prompt"`
	MaxTokens int               `json:"max_tokens"`
	Config    map[string]string `json:"config,omitempty"`
	BatchSize int               `json:"batch_size,omitempty"`
	KVTier    string            `json:"kv_tier,omitempty"`
}

type kernelResponse struct {
	Text        string  `json:"text"`
	Tokens      int     `json:"tokens"`
	TauMsPerTok float64 `json:"tau_ms_per_tok"`
	TTFTMs      float64 `json:"ttft_ms"`
	KVPressure  float64 `json:"kv_pressure"`
}

func main() {
	var req kernelRequest
	if err := json.NewDecoder(os.Stdin).Decode(&req); err != nil {
		os.Exit(2)
	}
	tokens := req.MaxTokens
	if tokens <= 0 {
		tokens = 16
	}
	resp := kernelResponse{
		Text:        "cuda-kernel:" + req.Prompt,
		Tokens:      tokens,
		TauMsPerTok: 6.5,
		TTFTMs:      12.0,
		KVPressure:  0.12,
	}
	if err := json.NewEncoder(os.Stdout).Encode(resp); err != nil {
		os.Exit(1)
	}
}
