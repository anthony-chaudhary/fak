package model

import (
	"strings"
	"testing"
)

func attachableTower(t *testing.T, m *Model) *VisionTower {
	t.Helper()
	return buildVisionTower(t, visionFixture{
		hidden: m.Cfg.HiddenSize, heads: 2, layers: 1, patch: 2, merge: 2,
		temporal: 1, ffn: 16, decoderHidden: m.Cfg.HiddenSize, twoLayerProj: false,
	})
}

func TestMultimodalAttachVisionTowerMakesTheImagePathReachable(t *testing.T) {
	m := multimodalTestModel()
	if m.Vision != nil {
		t.Fatalf("a text-only model must start with no vision tower")
	}
	if _, err := m.NewVisionEncoder(); err == nil {
		t.Fatalf("NewVisionEncoder on a text-only model: want an error, got nil")
	}

	tower := attachableTower(t, m)
	if err := m.AttachVisionTower(tower); err != nil {
		t.Fatalf("AttachVisionTower: %v", err)
	}
	if m.Vision != tower {
		t.Fatalf("attach must share the tower, not copy it")
	}

	if _, err := m.NewVisionEncoder(); err != nil {
		t.Fatalf("NewVisionEncoder after attach: %v", err)
	}
	enc, err := newVisionEncoder(m.Vision, m.Cfg.HiddenSize)
	if err != nil {
		t.Fatalf("newVisionEncoder after attach: %v", err)
	}
	const imgW, imgH = 16, 12
	want := enc.NumImageTokens(imgW, imgH)
	if want <= 0 {
		t.Fatalf("fixture yields %d image tokens; the test needs a non-empty image", want)
	}

	const pad = 7
	img := MultimodalImage{MediaType: "image/png", Bytes: synthPNG(t, imgW, imgH), Width: imgW, Height: imgH}
	req, _, err := m.EncodeImagePrompt([]int{1, 2, pad, 3}, pad, []MultimodalImage{img}, MultimodalPolicy{Mode: MultimodalModeQuarantine})
	if err != nil {
		t.Fatalf("EncodeImagePrompt after attach: %v", err)
	}
	var got int
	for _, p := range req.Parts {
		if p.Image != nil {
			got += len(p.Image.Vectors)
		}
	}
	if got != want {
		t.Fatalf("spliced %d image row(s), want NumImageTokens=%d", got, want)
	}
}

func TestMultimodalAttachVisionTowerRefusesMismatchedProjector(t *testing.T) {
	m := multimodalTestModel()
	bad := buildVisionTower(t, visionFixture{
		hidden: m.Cfg.HiddenSize, heads: 2, layers: 1, patch: 2, merge: 2,
		temporal: 1, ffn: 16, decoderHidden: m.Cfg.HiddenSize + 1, twoLayerProj: false,
	})
	err := m.AttachVisionTower(bad)
	if err == nil {
		t.Fatalf("AttachVisionTower with a mismatched projector: want an error, got nil")
	}
	if !strings.Contains(err.Error(), "would not splice") {
		t.Fatalf("attach error must carry the encoder's diagnosis, got: %v", err)
	}
	if m.Vision != nil {
		t.Fatalf("a refused attach must leave Model.Vision nil, got a tower")
	}
	if _, encErr := newVisionEncoder(bad, m.Cfg.HiddenSize); encErr == nil {
		t.Fatalf("newVisionEncoder accepted a tower attach refused — the two must not disagree")
	}
}

func TestMultimodalAttachVisionTowerIsOneShot(t *testing.T) {
	m := multimodalTestModel()
	first := attachableTower(t, m)
	if err := m.AttachVisionTower(first); err != nil {
		t.Fatalf("first AttachVisionTower: %v", err)
	}
	err := m.AttachVisionTower(attachableTower(t, m))
	if err == nil {
		t.Fatalf("second AttachVisionTower: want an error, got nil")
	}
	if !strings.Contains(err.Error(), "already carries") {
		t.Fatalf("second attach must name the conflict, got: %v", err)
	}
	if m.Vision != first {
		t.Fatalf("a refused second attach must leave the FIRST tower in place")
	}
}

func TestMultimodalAttachVisionTowerRejectsNil(t *testing.T) {
	m := multimodalTestModel()
	if err := m.AttachVisionTower(nil); err == nil {
		t.Fatalf("AttachVisionTower(nil): want an error, got nil")
	}
	if m.Vision != nil {
		t.Fatalf("a refused attach must leave Model.Vision nil")
	}
}
