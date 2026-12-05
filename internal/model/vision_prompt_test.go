package model

import (
	"errors"
	"strings"
	"testing"
)

func visionPromptModel(t *testing.T) *Model {
	t.Helper()
	m := multimodalTestModel()
	m.Vision = buildVisionTower(t, visionFixture{
		hidden: m.Cfg.HiddenSize, heads: 2, layers: 1, patch: 2, merge: 2,
		temporal: 1, ffn: 16, decoderHidden: m.Cfg.HiddenSize, twoLayerProj: false,
	})
	return m
}

func TestMultimodalForwardImagePromptSplicesTowerRowsAtPlaceholder(t *testing.T) {
	m := visionPromptModel(t)
	const pad = 7
	const imgW, imgH = 16, 12

	enc, err := newVisionEncoder(m.Vision, m.Cfg.HiddenSize)
	if err != nil {
		t.Fatalf("newVisionEncoder: %v", err)
	}
	wantTokens := enc.NumImageTokens(imgW, imgH)
	if wantTokens <= 0 {
		t.Fatalf("fixture yields %d image tokens for %dx%d; the test needs a non-empty image", wantTokens, imgW, imgH)
	}

	img := MultimodalImage{MediaType: "image/png", Bytes: synthPNG(t, imgW, imgH), Width: imgW, Height: imgH}
	ids := []int{1, 2, pad, 3} // template form: exactly one placeholder for the one image
	policy := MultimodalPolicy{Mode: MultimodalModeQuarantine}

	req, _, err := m.EncodeImagePrompt(ids, pad, []MultimodalImage{img}, policy)
	if err != nil {
		t.Fatalf("EncodeImagePrompt: %v", err)
	}
	if len(req.Parts) != 3 {
		t.Fatalf("parts = %d, want 3 (text | image | text)", len(req.Parts))
	}
	if req.Parts[1].Image == nil {
		t.Fatalf("part 1 = %+v, want the image part at the placeholder position", req.Parts[1])
	}
	if got := len(req.Parts[1].Image.Vectors); got != wantTokens {
		t.Fatalf("spliced image rows = %d, want NumImageTokens(%d,%d) = %d", got, imgW, imgH, wantTokens)
	}

	act, verdict, err := m.ForwardImagePrompt(ids, pad, []MultimodalImage{img}, policy)
	if err != nil {
		t.Fatalf("ForwardImagePrompt: %v", err)
	}
	if want := len(ids) - 1 + wantTokens; act.Seq != want {
		t.Fatalf("forward seq = %d, want %d", act.Seq, want)
	}
	if verdict.Decision != MultimodalAllow || verdict.Images != 1 || verdict.EmbeddingTokens != wantTokens {
		t.Fatalf("verdict = %+v, want allow with 1 image and %d embedding tokens", verdict, wantTokens)
	}
}

func TestMultimodalForwardImagePromptAdmitsBeforeAnyPixelWork(t *testing.T) {
	m := multimodalTestModel() // deliberately no Vision tower
	const pad = 7
	ids := []int{1, pad, 2}
	img := MultimodalImage{MediaType: "image/png", Bytes: synthPNG(t, 16, 12), Width: 16, Height: 12}

	_, verdict, err := m.ForwardImagePrompt(ids, pad, []MultimodalImage{img}, MultimodalPolicy{})
	if !errors.Is(err, ErrMultimodalQuarantined) {
		t.Fatalf("mode disabled: error = %v, want ErrMultimodalQuarantined (a tower error means pixels ran first)", err)
	}
	if verdict.Decision != MultimodalQuarantine || verdict.QuarantineID == "" {
		t.Fatalf("verdict = %+v, want a quarantine decision carrying the held-image id", verdict)
	}

	big := MultimodalPolicy{Mode: MultimodalModeQuarantine, MaxImageBytes: 4}
	_, verdict, err = m.ForwardImagePrompt(ids, pad, []MultimodalImage{img}, big)
	if !errors.Is(err, ErrMultimodalDenied) {
		t.Fatalf("byte budget: error = %v, want ErrMultimodalDenied before encode", err)
	}
	if verdict.Decision != MultimodalDeny || !strings.Contains(verdict.Reason, "bytes exceed") {
		t.Fatalf("verdict = %+v, want a byte-budget denial", verdict)
	}
}

func TestMultimodalForwardImagePromptTextOnlyNeedsNoTower(t *testing.T) {
	m := multimodalTestModel()
	ids := []int{1, 2, 3}

	for _, padID := range []int{7, -1} {
		got, verdict, err := m.ForwardImagePrompt(ids, padID, nil, MultimodalPolicy{})
		if err != nil {
			t.Fatalf("padID %d: ForwardImagePrompt: %v", padID, err)
		}
		if verdict.Images != 0 || verdict.EmbeddingTokens != 0 {
			t.Fatalf("padID %d: verdict = %+v, want no image accounting", padID, verdict)
		}
		assertActivationsBitsEqual(t, got, m.Forward(ids))
	}
}

func TestMultimodalForwardImagePromptRefusesPlaceholderCountMismatch(t *testing.T) {
	m := visionPromptModel(t)
	const pad = 7
	policy := MultimodalPolicy{Mode: MultimodalModeQuarantine}
	img := MultimodalImage{MediaType: "image/png", Bytes: synthPNG(t, 16, 12), Width: 16, Height: 12}

	if _, _, err := m.EncodeImagePrompt([]int{pad, 1, pad}, pad, []MultimodalImage{img}, policy); !errors.Is(err, ErrVisionSplice) {
		t.Fatalf("two placeholders / one image: error = %v, want ErrVisionSplice", err)
	}
	if _, _, err := m.EncodeImagePrompt([]int{1, 2}, pad, []MultimodalImage{img}, policy); !errors.Is(err, ErrVisionSplice) {
		t.Fatalf("no placeholder: error = %v, want ErrVisionSplice", err)
	}
	if _, _, err := m.EncodeImagePrompt([]int{1, 2}, -1, []MultimodalImage{img}, policy); !errors.Is(err, ErrVisionSplice) {
		t.Fatalf("no placeholder in vocab: error = %v, want ErrVisionSplice", err)
	}
}

func TestMultimodalDeepInferTemplateAssociation(t *testing.T) {
	m := visionPromptModel(t)
	const pad = 7
	img := MultimodalImage{MediaType: "image/png", Bytes: synthPNG(t, 16, 12), Width: 16, Height: 12}
	ids := []int{1, pad, 2, pad, 3}
	original := append([]int(nil), ids...)
	policy := MultimodalPolicy{
		Mode:                MultimodalModeQuarantine,
		TemplateAssociation: VisionTemplateAssociationDeepInfer,
	}

	req, _, err := m.EncodeImagePrompt(ids, pad, []MultimodalImage{img}, policy)
	if err != nil {
		t.Fatalf("EncodeImagePrompt: %v", err)
	}
	if len(req.Parts) != 3 || req.Parts[1].Image == nil {
		t.Fatalf("parts = %+v, want text | image | text", req.Parts)
	}
	if got := req.Parts[2].TokenIDs; len(got) != 3 || got[0] != 2 || got[1] != pad || got[2] != 3 {
		t.Fatalf("surplus-placeholder text = %v, want [2 %d 3]", got, pad)
	}
	if ids[0] != original[0] || ids[1] != original[1] || ids[2] != original[2] || ids[3] != original[3] || ids[4] != original[4] {
		t.Fatalf("input ids mutated: got %v want %v", ids, original)
	}
	req.Parts[0].TokenIDs[0] = 6
	if ids[0] != original[0] {
		t.Fatalf("text span aliases input: ids[0]=%d want %d", ids[0], original[0])
	}

	act, verdict, err := m.ForwardImagePrompt(ids, pad, []MultimodalImage{img}, policy)
	if err != nil {
		t.Fatalf("ForwardImagePrompt: %v", err)
	}
	wantSeq := len(ids) - 1 + verdict.EmbeddingTokens
	if act.Seq != wantSeq || verdict.Images != 1 {
		t.Fatalf("forward = seq %d verdict %+v, want seq %d with one image", act.Seq, verdict, wantSeq)
	}

	textOnly, _, err := m.EncodeImagePrompt(ids, pad, nil, policy)
	if err != nil {
		t.Fatalf("size-only/no-image EncodeImagePrompt: %v", err)
	}
	if len(textOnly.Parts) != 1 || len(textOnly.Parts[0].TokenIDs) != len(ids) {
		t.Fatalf("size-only/no-image parts = %+v, want one fresh text copy", textOnly.Parts)
	}
	textOnly.Parts[0].TokenIDs[0] = 6
	if ids[0] != original[0] {
		t.Fatalf("size-only/no-image text aliases input: ids[0]=%d want %d", ids[0], original[0])
	}

	if _, _, err := m.EncodeImagePrompt([]int{pad}, pad, []MultimodalImage{img, img}, policy); !errors.Is(err, ErrVisionSplice) {
		t.Fatalf("two images / one placeholder: error = %v, want ErrVisionSplice", err)
	}
}

func TestV41VisionPromptRefusesBeforeTower(t *testing.T) {
	m := multimodalTestModel() // deliberately no vision tower
	m.Cfg.ModelType = "deepseek_v41"
	m.Cfg.ImageTokenID = 7
	img := MultimodalImage{MediaType: "image/png", Bytes: synthPNG(t, 16, 12), Width: 16, Height: 12}
	policy := MultimodalPolicy{
		Mode:                MultimodalModeQuarantine,
		TemplateAssociation: VisionTemplateAssociationDeepInfer,
	}

	_, verdict, err := m.ForwardImagePrompt([]int{1, 7, 2}, 7, []MultimodalImage{img}, policy)
	if !errors.Is(err, ErrV41VisionUnsupported) {
		t.Fatalf("error = %v, want ErrV41VisionUnsupported before any tower access", err)
	}
	if verdict.Decision != MultimodalDeny || !strings.Contains(verdict.Reason, ErrV41VisionUnsupported.Error()) {
		t.Fatalf("verdict = %+v, want typed V4.1 vision denial", verdict)
	}
}
