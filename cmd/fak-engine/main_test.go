package main

import (
	"bytes"
	"encoding/json"
	"path/filepath"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/enginecli"
	"github.com/anthony-chaudhary/fak/internal/enginegallery"
	"github.com/anthony-chaudhary/fak/internal/engineinit"
)

func TestFakEngineCLI(t *testing.T) {
	t.Run("init", func(t *testing.T) {
		var out, errOut bytes.Buffer
		modDir := filepath.Join(t.TempDir(), "custom-engine")
		if code := enginecli.Run(&out, &errOut, []string{"init", "--dir", modDir, "--module", "example.test/fak-engine", "--preset", "edge-embedded-robotics", "--json"}); code != 0 {
			t.Fatalf("init code=%d err=%s", code, errOut.String())
		}
		var res engineinit.Result
		if err := json.Unmarshal(out.Bytes(), &res); err != nil {
			t.Fatalf("unmarshal init result: %v", err)
		}
		if res.Preset != "edge-embedded-robotics" || res.SpecDigest == "" || len(res.Created) != 8 { //boundarylint:ignore CHANGE_DETECTOR_TEST edge-embedded-robotics preset scaffolds 8 fixed files
			t.Fatalf("unexpected init result: %+v", res)
		}
	})

	t.Run("gallery list", func(t *testing.T) {
		var out, errOut bytes.Buffer
		if code := enginecli.Run(&out, &errOut, []string{"gallery", "list", "--json"}); code != 0 {
			t.Fatalf("gallery list code=%d err=%s", code, errOut.String())
		}
		var presets []enginegallery.Preset
		if err := json.Unmarshal(out.Bytes(), &presets); err != nil || len(presets) != len(enginegallery.Builtins()) {
			t.Fatalf("presets=%d err=%v", len(presets), err)
		}
	})

	t.Run("gallery selfcheck", func(t *testing.T) {
		var out, errOut bytes.Buffer
		if code := enginecli.Run(&out, &errOut, []string{"gallery", "selfcheck"}); code != 0 || !strings.Contains(out.String(), "presets=6") {
			t.Fatalf("gallery selfcheck code=%d out=%s err=%s", code, out.String(), errOut.String())
		}
	})
}
