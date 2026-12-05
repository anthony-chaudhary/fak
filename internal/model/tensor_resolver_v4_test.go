package model

import "testing"

func v4Globals() map[string]tensorMeta {
	return manifestKeys("model.embed_tokens.weight", "model.norm.weight")
}

func TestResolverDeepSeekV4RoutesByArchKey(t *testing.T) {
	res, err := ResolveTensorNames(Config{NumLayers: 0, ModelType: "deepseek_v4"}, v4Globals())
	if err != nil {
		t.Fatalf("deepseek-v4 scaffold globals must resolve: %v", err)
	}
	if res.Family != "deepseek-v4" {
		t.Fatalf("family = %q, want deepseek-v4", res.Family)
	}
}

func TestResolverDeepSeekV4RoutesByCompressionRates(t *testing.T) {
	cfg := Config{NumLayers: 0, ModelType: "deepseek", CSACompressionRate: 4, HCACompressionRate: 128}
	res, err := ResolveTensorNames(cfg, v4Globals())
	if err != nil {
		t.Fatalf("deepseek-v4 (rate-signalled) globals must resolve: %v", err)
	}
	if res.Family != "deepseek-v4" {
		t.Fatalf("family = %q, want deepseek-v4 (routed by CSA/HCA rates)", res.Family)
	}
}

func TestResolverDeepSeekV3StaysMLASpec(t *testing.T) {
	res, err := ResolveTensorNames(Config{NumLayers: 0, ModelType: "deepseek_v3"}, v4Globals())
	if err != nil {
		t.Fatalf("deepseek-mla scaffold globals must resolve: %v", err)
	}
	if res.Family != "deepseek-mla" {
		t.Fatalf("family = %q, want deepseek-mla (V3 must not capture the V4 branch)", res.Family)
	}
}
