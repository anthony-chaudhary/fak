package quantmatrix

import (
	"os"
	"path/filepath"
	"testing"
)

func TestModelOptimizer12ParseAndImportOverride(t *testing.T) {
	dir := t.TempDir()
	basePath := filepath.Join(dir, "base_nvfp4.yaml")
	childPath := filepath.Join(dir, "qwen3_nvfp4.yaml")

	baseYAML := `
schema: modelopt/recipe/v1
name: base-nvfp4
algorithm: max
quant_cfg:
  - pattern: "*weight_quantizer*"
    num_bits: 4
    enable: true
    block_sizes: {-1: 16}
  - pattern: "*lm_head*"
    enable: false
`
	childYAML := `
$import: base_nvfp4.yaml
name: qwen3-nvfp4
algorithm: nvfp4_act_headroom
quant_cfg:
  - pattern: "*weight_quantizer*"
    num_bits: 4
    block_sizes:
      -1: 32
  - pattern: "*input_quantizer*"
    num_bits: 4
    enable: true
`
	if err := os.WriteFile(basePath, []byte(baseYAML), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(childPath, []byte(childYAML), 0o600); err != nil {
		t.Fatal(err)
	}

	rec, err := LoadRecipeFile(childPath, nil)
	if err != nil {
		t.Fatalf("LoadRecipeFile failed: %v", err)
	}
	if rec.Schema != "modelopt/recipe/v1" {
		t.Fatalf("expected inherited schema, got %q", rec.Schema)
	}
	if rec.Name != "qwen3-nvfp4" || rec.Algorithm != "nvfp4_act_headroom" {
		t.Fatalf("expected child overrides on name/algorithm, got %+v", rec)
	}
	if len(rec.QuantCfg) != 3 {
		t.Fatalf("expected 3 merged quant_cfg rules, got %d", len(rec.QuantCfg))
	}
	if rec.QuantCfg[0].BlockSizes[-1] != 32 || !rec.QuantCfg[0].Enable {
		t.Fatalf("expected child block_sizes override=32 with inherited enable=true, got %+v", rec.QuantCfg[0])
	}
}

func TestModelOptimizer12CycleDetectionAndWildcards(t *testing.T) {
	dir := t.TempDir()
	aPath := filepath.Join(dir, "a.yaml")
	bPath := filepath.Join(dir, "b.yaml")
	if err := os.WriteFile(aPath, []byte("$import: b.yaml\nname: a\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(bPath, []byte("$import: a.yaml\nname: b\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	if _, err := LoadRecipeFile(aPath, nil); err == nil {
		t.Fatal("expected cycle error for mutual $import")
	}

	if !MatchRecipePattern("*weight_quantizer*", "model.layers.0.mlp.weight_quantizer") {
		t.Fatal("expected wildcard match on weight_quantizer")
	}
	if MatchRecipePattern("*weight_quantizer*", "model.layers.0.mlp.input_quantizer") {
		t.Fatal("unexpected wildcard match on input_quantizer")
	}
}
