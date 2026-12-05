package model

import (
	"encoding/json"
	"testing"
)

func TestDeepSeekV4CompressionRatesParseFromHFConfig(t *testing.T) {
	const js = `{
		"hidden_size": 7168,
		"num_hidden_layers": 4,
		"num_attention_heads": 128,
		"csa_compression_rate": 4,
		"hca_compression_rate": 128
	}`
	var cfg Config
	if err := json.Unmarshal([]byte(js), &cfg); err != nil {
		t.Fatalf("unmarshal: %v", err)
	}
	if cfg.CSACompressionRate != 4 || cfg.HCACompressionRate != 128 {
		t.Fatalf("rates = csa:%d hca:%d, want 4/128", cfg.CSACompressionRate, cfg.HCACompressionRate)
	}
	csa, hca, ok := cfg.V4CompressionRates()
	if !ok || csa != 4 || hca != 128 {
		t.Fatalf("V4CompressionRates() = (%d, %d, %v), want (4, 128, true)", csa, hca, ok)
	}
}

func TestV4CompressionRatesValidation(t *testing.T) {
	cases := []struct {
		name     string
		csa, hca int
		wantOK   bool
	}{
		{"documented V4 (4/128)", 4, 128, true},
		{"both unset (non-V4 default)", 0, 0, false},
		{"csa set, hca unset", 4, 0, false},
		{"csa unset, hca set", 0, 128, false},
		{"equal rates (no extra compression)", 4, 4, false},
		{"hca less compressed than csa (inverted)", 128, 4, false},
		{"csa==1 (not actually compressed)", 1, 128, false},
		{"minimal valid (2/4)", 2, 4, true},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			cfg := Config{CSACompressionRate: tc.csa, HCACompressionRate: tc.hca}
			csa, hca, ok := cfg.V4CompressionRates()
			if ok != tc.wantOK {
				t.Fatalf("V4CompressionRates() ok = %v, want %v", ok, tc.wantOK)
			}
			if csa != tc.csa || hca != tc.hca {
				t.Fatalf("rate passthrough = (%d, %d), want (%d, %d)", csa, hca, tc.csa, tc.hca)
			}
		})
	}
}

func TestV4CompressionRatesInertForNonV4Config(t *testing.T) {
	var cfg Config // zero value = the shape a non-V4 unmarshal leaves these fields in
	if _, _, ok := cfg.V4CompressionRates(); ok {
		t.Fatal("zero-value config reported a V4 two-tier declaration; want inert (ok=false)")
	}
}
