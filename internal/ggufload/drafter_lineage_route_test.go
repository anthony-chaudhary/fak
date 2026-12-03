package ggufload

import (
	"errors"
	"os"
	"path/filepath"
	"testing"
)

func TestClassifyDrafterConfigLineages(t *testing.T) {
	cases := []struct {
		name     string
		ref      string
		cfg      string
		wantMode string
		wantLin  DrafterLineage
	}{
		{
			name:     "gguf scheme routes to dspark",
			ref:      "gguf:org/model-dspark.gguf",
			cfg:      `{"architectures":["DFlashDraftModel"]}`,
			wantMode: DrafterLoopDSpark,
			wantLin:  DrafterLineageDSpark,
		},
		{
			name:     "top-level markov_rank routes to dspark",
			ref:      "org/dspark-head",
			cfg:      `{"architectures":["DFlashDraftModel"],"markov_rank":128}`,
			wantMode: DrafterLoopDSpark,
			wantLin:  DrafterLineageDSpark,
		},
		{
			name:     "nested dflash_config markov_rank routes to dspark",
			ref:      "org/dspark-nested",
			cfg:      `{"dflash_config":{"markov_rank":64}}`,
			wantMode: DrafterLoopDSpark,
			wantLin:  DrafterLineageDSpark,
		},
		{
			name:     "specforge projector_type routes to dspark",
			ref:      "org/specforge-dspark",
			cfg:      `{"architectures":["DFlashDraftModel"],"dflash_config":{"projector_type":"mlp"}}`,
			wantMode: DrafterLoopDSpark,
			wantLin:  DrafterLineageDSpark,
		},
		{
			name:     "dflash architecture routes to dflash",
			ref:      "z-lab/Qwen3.8-DFlash",
			cfg:      `{"architectures":["DFlashDraftModel"],"is_causal":false}`,
			wantMode: DrafterLoopDFlash,
			wantLin:  DrafterLineageDFlash,
		},
		{
			name:     "dflash2 architecture routes to dflash",
			ref:      "z-lab/Qwen3.8-DFlash2",
			cfg:      `{"architectures":["DFlash2DraftModel"],"is_causal":false}`,
			wantMode: DrafterLoopDFlash,
			wantLin:  DrafterLineageDFlash2,
		},
		{
			name:     "dspine bridge config routes to dflash",
			ref:      "tencent/Qwen3.8-27B-DSpine-b16",
			cfg:      `{"architectures":["DFlashDraftModel"],"dflash_config":{"selected_prefix_code_bridge":{"code_size":64}}}`,
			wantMode: DrafterLoopDFlash,
			wantLin:  DrafterLineageDSpine,
		},
		{
			name:     "unreadable json falls back to dspark",
			ref:      "org/broken",
			cfg:      `{not valid json`,
			wantMode: DrafterLoopDSpark,
			wantLin:  DrafterLineageDSpark,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			gotMode, gotLin := ClassifyDrafterConfig(tc.ref, []byte(tc.cfg))
			if gotMode != tc.wantMode || gotLin != tc.wantLin {
				t.Fatalf("ClassifyDrafterConfig = (%q, %q), want (%q, %q)", gotMode, gotLin, tc.wantMode, tc.wantLin)
			}
		})
	}
}

func TestResolveDrafterModeAutoAndLocal(t *testing.T) {
	// Fetch error falls back to dspark without failing.
	mode, lin := ResolveDrafterMode("auto", "org/missing", func(string) ([]byte, error) {
		return nil, errors.New("network unavailable")
	})
	if mode != DrafterLoopDSpark || lin != DrafterLineageDSpark {
		t.Fatalf("fetch error fallback = (%q, %q), want (%q, %q)", mode, lin, DrafterLoopDSpark, DrafterLineageDSpark)
	}

	// Explicit mode overrides auto routing.
	mode, _ = ResolveDrafterMode("dflash", "gguf:foo.gguf", nil)
	if mode != DrafterLoopDFlash {
		t.Fatalf("explicit mode = %q, want %q", mode, DrafterLoopDFlash)
	}

	// Local directory config.json resolution.
	dir := t.TempDir()
	cfgPath := filepath.Join(dir, "config.json")
	if err := os.WriteFile(cfgPath, []byte(`{"architectures":["DFlash2DraftModel"]}`), 0o600); err != nil {
		t.Fatalf("WriteFile: %v", err)
	}
	mode, lin = ResolveDrafterMode("auto", dir, ReadLocalDrafterConfig)
	if mode != DrafterLoopDFlash || lin != DrafterLineageDFlash2 {
		t.Fatalf("local dir resolve = (%q, %q), want (%q, %q)", mode, lin, DrafterLoopDFlash, DrafterLineageDFlash2)
	}
}
