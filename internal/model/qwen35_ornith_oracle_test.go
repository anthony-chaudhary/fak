package model

import (
	"encoding/json"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
)

const ornithOracleDirEnv = "FAK_ORNITH_ORACLE_DIR"

const ornithOracleDir = ".cache/oracle-ornith"

const ornithOracleModel = ".cache/ornith-tiny"
const ornithOraclePromptIDsJSON = `[[785,6722,315,9621,374],[16,11,220,17,11,220,18,11,220,19,11],[750,912,2877,11,293,982,262,470]]`

const ornithOracleExportHint = "from fak/: python3 internal/model/make_qwen35_tiny.py " + ornithOracleModel +
	" --ornith && python3 internal/model/export_oracle.py --online --model " + ornithOracleModel +
	" --out internal/model/" + ornithOracleDir + " --prompt-ids-json '" + ornithOraclePromptIDsJSON + "'"

func TestOrnithOracleExportHintUsesRealBuilderContract(t *testing.T) {
	if strings.Contains(ornithOracleExportHint, "python ") ||
		!strings.Contains(ornithOracleExportHint, "python3 internal/model/make_qwen35_tiny.py") ||
		!strings.Contains(ornithOracleExportHint, " --ornith") {
		t.Fatalf("Ornith regeneration hint does not use the python3 --ornith builder contract: %s", ornithOracleExportHint)
	}
	builder, err := os.ReadFile("make_qwen35_tiny.py")
	if err != nil {
		t.Fatal(err)
	}
	for _, option := range []string{`add_argument("--ornith"`, `add_argument("--describe"`} {
		if !strings.Contains(string(builder), option) {
			t.Fatalf("Ornith regeneration hint names an unavailable builder option %q", option)
		}
	}
	if !strings.Contains(string(builder), `Qwen3_5TextConfig(**spec["config_kwargs"])`) {
		t.Fatal("Ornith Qwen3_5TextConfig construction is not fed by the described shared spec")
	}
}

func TestOrnithOracleBuilderContract(t *testing.T) {
	python := "python3"
	if runtime.GOOS == "windows" {
		python = "python"
	}
	out, err := exec.Command(python, "-S", "make_qwen35_tiny.py", "--ornith", "--describe").CombinedOutput()
	if err != nil {
		t.Fatalf("describe Ornith builder contract: %v\n%s", err, out)
	}
	var got struct {
		Schema               string `json:"schema"`
		Scope                string `json:"scope"`
		PublishedWrapperType string `json:"published_wrapper_model_type"`
		BuilderConfigType    string `json:"builder_config_model_type"`
		TextOnly             bool   `json:"text_only"`
		RotaryDim            int    `json:"rotary_dim"`
		ConfigKwargs         struct {
			HeadDim             int  `json:"head_dim"`
			AttentionOutputGate bool `json:"attn_output_gate"`
			RopeParameters      struct {
				MROPEInterleaved    bool    `json:"mrope_interleaved"`
				MROPESection        []int   `json:"mrope_section"`
				PartialRotaryFactor float64 `json:"partial_rotary_factor"`
			} `json:"rope_parameters"`
		} `json:"config_kwargs"`
	}
	if err := json.Unmarshal(out, &got); err != nil {
		t.Fatalf("decode Ornith builder contract: %v\n%s", err, out)
	}
	if got.Schema != "fak.model.ornith-tiny-builder/1" ||
		got.Scope != "dense-9b-text-oracle-builder-not-parity-evidence" ||
		got.PublishedWrapperType != "qwen3_5" || got.BuilderConfigType != "qwen3_5_text" ||
		!got.TextOnly || got.ConfigKwargs.HeadDim != 256 ||
		got.ConfigKwargs.RopeParameters.PartialRotaryFactor != 0.25 || got.RotaryDim != 64 ||
		!got.ConfigKwargs.RopeParameters.MROPEInterleaved || !got.ConfigKwargs.AttentionOutputGate {
		t.Fatalf("Ornith builder contract drifted: %+v", got)
	}
	wantSection := []int{11, 11, 10}
	section := got.ConfigKwargs.RopeParameters.MROPESection
	if len(section) != len(wantSection) {
		t.Fatalf("mrope_section = %v, want %v", section, wantSection)
	}
	for i := range wantSection {
		if section[i] != wantSection[i] {
			t.Fatalf("mrope_section = %v, want %v", section, wantSection)
		}
	}
}

func ornithFixtureDir() string {
	return ornithFixtureDirFrom(os.Getenv(ornithOracleDirEnv), ornithOracleDir)
}

func ornithMissingFixtureMaySkip() bool {
	_, configured := os.LookupEnv(ornithOracleDirEnv)
	return !configured
}

func ornithFixtureDirFrom(override, defaultDir string) string {
	if override != "" {
		return override
	}
	return defaultDir
}

func TestOrnithFixtureDirResolution(t *testing.T) {
	t.Run("absent override uses missing default", func(t *testing.T) {
		defaultDir := filepath.Join(t.TempDir(), "missing")
		got := ornithFixtureDirFrom("", defaultDir)
		if got != defaultDir {
			t.Fatalf("ornithFixtureDirFrom() = %q, want default %q", got, defaultDir)
		}
		if resolved, ok := resolveOracleDir(got); ok {
			t.Fatalf("resolveOracleDir(%q) = %q, true; want absent fixture", got, resolved)
		}
	})

	t.Run("override wins", func(t *testing.T) {
		override := filepath.Join(t.TempDir(), "override")
		t.Setenv(ornithOracleDirEnv, override)
		if got := ornithFixtureDir(); got != override {
			t.Fatalf("ornithFixtureDir() = %q, want override %q", got, override)
		}
	})

	t.Run("present default fixture resolves", func(t *testing.T) {
		defaultDir := t.TempDir()
		if err := os.WriteFile(filepath.Join(defaultDir, "weights.f32"), nil, 0o600); err != nil {
			t.Fatalf("write fixture marker: %v", err)
		}
		got := ornithFixtureDirFrom("", defaultDir)
		resolved, ok := resolveOracleDir(got)
		if !ok {
			t.Fatalf("resolveOracleDir(%q) did not find present fixture", got)
		}
		if resolved != defaultDir {
			t.Fatalf("resolveOracleDir(%q) = %q, want %q", got, resolved, defaultDir)
		}
	})
}

func TestOrnithExplicitFixtureOverrideIsRequired(t *testing.T) {
	missing := filepath.Join(t.TempDir(), "missing")
	cmd := exec.Command(os.Args[0], "-test.run=^TestOptionalOrnithOracleForwardMatchesHF$", "-test.count=1")
	cmd.Env = append(envWithout(cmd.Environ(), ornithOracleDirEnv), ornithOracleDirEnv+"="+missing)
	out, err := cmd.CombinedOutput()
	if err == nil {
		t.Fatalf("explicit missing Ornith fixture silently skipped; want failure\n%s", out)
	}
	want := "no exported weights in " + missing
	if !strings.Contains(string(out), want) {
		t.Fatalf("explicit missing Ornith fixture failed without %q:\n%s", want, out)
	}
}

func envWithout(env []string, name string) []string {
	prefix := name + "="
	out := make([]string, 0, len(env))
	for _, entry := range env {
		if !strings.HasPrefix(entry, prefix) {
			out = append(out, entry)
		}
	}
	return out
}

func TestOptionalOrnithOracleForwardMatchesHF(t *testing.T) {
	dir := ornithFixtureDir()
	m, doc := loadFixtureDir(t, dir, ornithMissingFixtureMaySkip())
	cfg := m.Cfg

	if !cfg.IsQwen35Hybrid() {
		t.Fatalf("%s did not load as a qwen3_5 Ornith hybrid (layer_types=%v); regenerate: %s",
			dir, cfg.LayerTypes, ornithOracleExportHint)
	}

	if !cfg.AttnOutputGate {
		t.Fatalf("%s attn_output_gate not derived (full-attention readout gate); regenerate: %s",
			dir, ornithOracleExportHint)
	}
	nFull, nLinear := 0, 0
	for l := 0; l < cfg.NumLayers; l++ {
		if cfg.isLinearAttnLayer(l) {
			nLinear++
		} else {
			nFull++
		}
	}
	if nFull == 0 || nLinear == 0 {
		t.Fatalf("%s layer mix is vacuous for the Ornith witness: %d full / %d linear of %d (need both)",
			dir, nFull, nLinear, cfg.NumLayers)
	}

	if rd := cfg.RopeDimPerLayer; len(rd) > 0 {
		for l := 1; l < len(rd); l++ {
			if rd[l] != rd[0] {
				t.Fatalf("%s M-RoPE did not collapse to text-only: rope_dim_per_layer non-uniform %v "+
					"(mrope section interleave leaked into the text path)", dir, rd)
			}
		}
	}

	if !cfg.dropsMtpAndVisualAtLoad() {
		t.Fatalf("%s dropsMtpAndVisualAtLoad=false; Ornith vision/MTP skip not gated", dir)
	}
	for name := range m.manifest {
		if isQwen35DroppedTensor(name) {
			t.Fatalf("%s vision/MTP tensor %q survived into the loaded manifest (should be skipped)", dir, name)
		}
	}

	resolved, _ := resolveOracleDir(dir)
	assertForwardMatchesHFOracle(t, resolved, m, doc)
}

func isQwen35DroppedTensor(name string) bool {
	return strings.HasPrefix(name, "model.visual.") || strings.HasPrefix(name, "mtp.")
}
