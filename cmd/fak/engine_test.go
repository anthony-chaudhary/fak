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
	"github.com/anthony-chaudhary/fak/pkg/enginekit/climb"
)

func TestEngineCLIGallery(t *testing.T) {
	var out, errOut bytes.Buffer
	if code := enginecli.Run(&out, &errOut, []string{"gallery", "list", "--json"}); code != 0 {
		t.Fatalf("gallery list code=%d err=%s", code, errOut.String())
	}
	var presets []enginegallery.Preset
	if err := json.Unmarshal(out.Bytes(), &presets); err != nil || len(presets) != len(enginegallery.Builtins()) {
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
	if res.Preset != "edge-embedded-robotics" || res.SpecDigest == "" || len(res.Created) != 8 { //boundarylint:ignore CHANGE_DETECTOR_TEST edge-embedded-robotics preset scaffolds 8 fixed files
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

func TestEngineCLIClimb(t *testing.T) {
	var out, errOut bytes.Buffer
	if code := enginecli.Run(&out, &errOut, []string{"climb", "--dry-run", "--json"}); code != 0 {
		t.Fatalf("engine climb --dry-run code=%d err=%s", code, errOut.String())
	}
	var dry struct {
		DryRun bool         `json:"dry_run"`
		Config climb.Config `json:"config"`
	}
	if err := json.Unmarshal(out.Bytes(), &dry); err != nil {
		t.Fatalf("unmarshal climb dry-run: %v", err)
	}
	if !dry.DryRun || dry.Config.Objective.Metric != climb.MetricDecodeTokPerSec {
		t.Fatalf("unexpected climb dry-run: %+v", dry)
	}

	out.Reset()
	errOut.Reset()
	if code := enginecli.Run(&out, &errOut, []string{"climb", "--warmup", "0", "--runs", "1", "--json"}); code != 0 {
		t.Fatalf("engine climb code=%d err=%s", code, errOut.String())
	}
	var receipt climb.ClimbReceipt
	if err := json.Unmarshal(out.Bytes(), &receipt); err != nil {
		t.Fatalf("unmarshal climb receipt: %v", err)
	}
	if receipt.Objective.Metric != climb.MetricDecodeTokPerSec {
		t.Fatalf("unexpected climb receipt: %+v", receipt)
	}
}
