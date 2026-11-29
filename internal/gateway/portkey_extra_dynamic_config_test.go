package gateway

import (
	"errors"
	"testing"
)

func TestPortkeyExtraDynamicConfig(t *testing.T) {
	sel := NewDynamicProviderSelector(map[string]ProviderFamilyConfig{
		"anthropic.claude-3": {Family: "claude3", SupportsSys: true, MaxTokens: 4096},
		"anthropic.":         {Family: "claude-legacy", SupportsSys: false, MaxTokens: 2048},
		"meta.llama3":        {Family: "llama3", SupportsSys: true, MaxTokens: 8192},
	})

	cfg, err := sel.SelectConfig("anthropic.claude-3-5-sonnet")
	if err != nil {
		t.Fatalf("SelectConfig: %v", err)
	}
	if cfg.Family != "claude3" || !cfg.SupportsSys {
		t.Fatalf("got %+v, want claude3", cfg)
	}

	_, err = sel.SelectConfig("unknown.model")
	if !errors.Is(err, ErrUnknownModelFamily) {
		t.Fatalf("err = %v, want ErrUnknownModelFamily", err)
	}
}
