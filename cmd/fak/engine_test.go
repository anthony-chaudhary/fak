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
	"github.com/anthony-chaudhary/fak/pkg/enginekit"
	"github.com/anthony-chaudhary/fak/pkg/enginekit/rsi"
)

func TestEngineCLIGallery(t *testing.T) {
	var out, errOut bytes.Buffer
	if code := enginecli.Run(&out, &errOut, []string{"gallery", "list", "--json"}); code != 0 {
		t.Fatalf("gallery list code=%d err=%s", code, errOut.String())
	}
	var presets []enginegallery.Preset
	if err := json.Unmarshal(out.Bytes(), &presets); err != nil || len(presets) != 6 {
		t.Fatalf("presets=%d err=%v", len(presets), err)
	}

	out.Reset()
	errOut.Reset()
	if code := enginecli.Run(&out, &errOut, []string{"gallery", "show", "--id", "consumer-16gb-128k", "--json"}); code != 0 {
		t.Fatalf("gallery show code=%d err=%s", code, errOut.String())
	}
	var shown enginegallery.Preset
	if err := json.Unmarshal(out.Bytes(), &shown); err != nil || shown.ID != "consumer-16gb-128k" {
		t.Fatalf("shown=%+v err=%v", shown, err)
	}

	out.Reset()
	errOut.Reset()
	packDir := filepath.Join(t.TempDir(), "pack")
	if code := enginecli.Run(&out, &errOut, []string{"gallery", "init", "--id", "airgapped-cyber-enclave", "--dir", packDir, "--json"}); code != 0 {
		t.Fatalf("gallery init code=%d err=%s", code, errOut.String())
	}
	var initRes enginegallery.InitResult
	if err := json.Unmarshal(out.Bytes(), &initRes); err != nil || len(initRes.Created) != 2 {
		t.Fatalf("initRes=%+v err=%v", initRes, err)
	}

	out.Reset()
	errOut.Reset()
	if code := enginecli.Run(&out, &errOut, []string{"gallery", "selfcheck"}); code != 0 || !strings.Contains(out.String(), "presets=6") {
		t.Fatalf("gallery selfcheck code=%d out=%s err=%s", code, out.String(), errOut.String())
	}
}

func TestEngineCLIInitAndSelfcheck(t *testing.T) {
	var out, errOut bytes.Buffer
	modDir := filepath.Join(t.TempDir(), "custom-engine")
	if code := enginecli.Run(&out, &errOut, []string{"init", "--dir", modDir, "--module", "example.test/cli-engine", "--preset", "edge-embedded-robotics", "--json"}); code != 0 {
		t.Fatalf("engine init code=%d err=%s", code, errOut.String())
	}
	var res engineinit.Result
	if err := json.Unmarshal(out.Bytes(), &res); err != nil {
		t.Fatalf("unmarshal init result: %v", err)
	}
	if res.Preset != "edge-embedded-robotics" || res.SpecDigest == "" || len(res.Created) != 7 {
		t.Fatalf("unexpected init result: %+v", res)
	}

	out.Reset()
	errOut.Reset()
	if code := enginecli.Run(&out, &errOut, []string{"selfcheck", "--json"}); code != 0 {
		t.Fatalf("engine selfcheck code=%d err=%s", code, errOut.String())
	}
	var report engineinit.SelfcheckReport
	if err := json.Unmarshal(out.Bytes(), &report); err != nil {
		t.Fatalf("unmarshal selfcheck report: %v", err)
	}
	if !report.Passed || !report.HooksPreserved || report.FloorEnforcedCode != enginekit.CodePolicyViolation {
		t.Fatalf("unexpected selfcheck report: %+v", report)
	}
}

func TestEngineCLIRSIDemo(t *testing.T) {
	var out, errOut bytes.Buffer
	if code := enginecli.Run(&out, &errOut, []string{"rsi", "--demo", "--json"}); code != 0 {
		t.Fatalf("engine rsi --demo code=%d err=%s", code, errOut.String())
	}
	var report rsi.LoopReport
	if err := json.Unmarshal(out.Bytes(), &report); err != nil {
		t.Fatalf("unmarshal rsi report: %v", err)
	}
	if !report.Passed || report.RevertedRounds < 1 || report.KeptRounds < 1 || report.ImprovementPct <= 0 {
		t.Fatalf("unexpected rsi report: %+v", report)
	}
}
