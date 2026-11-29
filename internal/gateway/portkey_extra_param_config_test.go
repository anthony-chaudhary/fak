package gateway

import (
	"errors"
	"testing"
)

func floatPtr(v float64) *float64 { return &v }

func TestPortkeyExtraParamConfig(t *testing.T) {
	rules := map[string]ParamRule{
		"max_tokens":  {TargetName: "max_completion_tokens", Default: 256, Min: floatPtr(1), Max: floatPtr(4096)},
		"temperature": {TargetName: "temperature", Min: floatPtr(0), Max: floatPtr(2)},
		"model":       {Required: true},
	}

	got, err := NormalizeProviderParams(map[string]any{"model": "gpt-4o", "temperature": 0.7}, rules)
	if err != nil {
		t.Fatalf("NormalizeProviderParams: %v", err)
	}
	if got["max_completion_tokens"] != 256 || got["model"] != "gpt-4o" || got["temperature"] != 0.7 {
		t.Fatalf("unexpected normalized params: %+v", got)
	}

	_, err = NormalizeProviderParams(map[string]any{"model": "gpt-4o", "temperature": 3.5}, rules)
	if !errors.Is(err, ErrParamValidation) {
		t.Fatalf("err = %v, want ErrParamValidation", err)
	}
}
