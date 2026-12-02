package visionpin

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"image"
	"image/color"
	"image/png"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

const frozenSyntheticPin = "c7f2b4feb76751d5b57588304e6e3057db3340d612b4c2bbef3d98a053fa3bcb"
const frozenFP32CPUPin = "0c6043ba9aaa318c6faaebc38a0c6e0a8dcdf5a424f7824609a4da9cd20423b7"

// fak-test:runtime fast est=100ms lane=default
func TestVerifyVisionPinBitExact(t *testing.T) {
	imageFile, err := os.Open("testdata/vision-pin-v1/image.png")
	if err != nil {
		t.Fatal(err)
	}
	image, err := png.Decode(imageFile)
	_ = imageFile.Close()
	if err != nil {
		t.Fatal(err)
	}
	if image.Bounds().Dx() != 2 || image.Bounds().Dy() != 2 {
		t.Fatalf("synthetic image bounds=%v want 2x2", image.Bounds())
	}
	wantPixels := []color.NRGBA{{R: 255, A: 255}, {G: 255, A: 255}, {B: 255, A: 255}, {R: 255, G: 255, B: 255, A: 255}}
	for i, want := range wantPixels {
		got := color.NRGBAModel.Convert(image.At(i%2, i/2)).(color.NRGBA)
		if got != want {
			t.Fatalf("synthetic pixel[%d]=%+v want=%+v", i, got, want)
		}
	}

	receipt, err := Verify("testdata/vision-pin-v1/manifest.json")
	if err != nil {
		t.Fatal(err)
	}
	if !receipt.Match || receipt.Reason != "matched" || receipt.Schema != ReceiptSchema ||
		receipt.PinSHA256 != frozenSyntheticPin || receipt.EvalSetID != "synthetic-checker-2x2-v1" {
		t.Fatalf("unexpected receipt: %+v", receipt)
	}
	if receipt.ScorerConfig != (ScorerConfig{
		Basis: ScorerBasisExpectedEmbeddings, Metric: ScorerMetricCosineSimilarity,
		EmbeddingDimensions: 4, AbsoluteTolerance: 0,
	}) {
		t.Fatalf("scorer config drifted: %+v", receipt.ScorerConfig)
	}
	raw, err := json.Marshal(receipt)
	if err != nil {
		t.Fatal(err)
	}
	for _, field := range []string{`"pin_sha256"`, `"eval_set_id"`, `"scorer_config"`, `"embedding_dimensions"`, `"absolute_tolerance"`} {
		if !bytes.Contains(raw, []byte(field)) {
			t.Fatalf("receipt missing snake_case field %s: %s", field, raw)
		}
	}
}

// fak-test:runtime fast est=100ms lane=default
func TestVerifyBundleSharesVerifiedReceiptAndOwnsVectors(t *testing.T) {
	const manifestPath = "testdata/vision-pin-v1/manifest.json"
	bundle, err := VerifyBundle(manifestPath)
	if err != nil {
		t.Fatalf("VerifyBundle: %v", err)
	}
	receipt, err := Verify(manifestPath)
	if err != nil {
		t.Fatalf("Verify: %v", err)
	}
	gotReceipt, _ := json.Marshal(bundle.Receipt)
	wantReceipt, _ := json.Marshal(receipt)
	if !bytes.Equal(gotReceipt, wantReceipt) {
		t.Fatalf("bundle receipt %s; want %s", gotReceipt, wantReceipt)
	}
	const imageID = "synthetic-checker-2x2"
	vector := bundle.Embeddings[imageID]
	if len(vector) != 4 || vector[0] != 1 || vector[1] != 0 || vector[2] != -1 || vector[3] != 0.5 {
		t.Fatalf("vector=%v; want [1 0 -1 0.5]", vector)
	}
	vector[0] = 99
	delete(bundle.Embeddings, imageID)

	again, err := VerifyBundle(manifestPath)
	if err != nil {
		t.Fatalf("second VerifyBundle: %v", err)
	}
	if got := again.Embeddings[imageID][0]; got != 1 {
		t.Fatalf("second bundle vector[0]=%v; want independently owned value 1", got)
	}
}

// fak-test:runtime fast est=100ms lane=default
func TestVerifyBundleExposesNothingOnFailure(t *testing.T) {
	bundle, err := VerifyBundle("testdata/vision-pin-v1/missing.json")
	if err == nil {
		t.Fatal("VerifyBundle succeeded for absent manifest")
	}
	if bundle.Receipt != (Receipt{}) || bundle.Embeddings != nil {
		t.Fatalf("failed bundle=%+v; want zero value", bundle)
	}
}

// fak-test:runtime fast est=100ms lane=default
func TestVerifyBundleFP32CPUReference(t *testing.T) {
	bundle, err := VerifyBundle("testdata/vision-pin-v1/fp32-cpu-manifest.json")
	if err != nil {
		t.Fatalf("VerifyBundle reference pin: %v", err)
	}
	if !bundle.Receipt.Match || bundle.Receipt.PinSHA256 != frozenFP32CPUPin {
		t.Fatalf("reference receipt=%+v", bundle.Receipt)
	}
	want := &ReferenceConfig{Precision: "fp32", Engine: "cpu", Provenance: "synthetic"}
	if got := bundle.Receipt.ScorerConfig.Reference; got == nil || *got != *want {
		t.Fatalf("reference=%+v; want %+v", got, want)
	}
}

// fak-test:runtime fast est=100ms lane=default
func TestVerifyBundleRejectsUnpinnedReferenceIdentity(t *testing.T) {
	tests := []ReferenceConfig{
		{Precision: "", Engine: "cpu", Provenance: "synthetic"},
		{Precision: "fp16", Engine: "cpu", Provenance: "synthetic"},
		{Precision: "fp32", Engine: "", Provenance: "synthetic"},
		{Precision: "fp32", Engine: "gpu", Provenance: "synthetic"},
		{Precision: "fp32", Engine: "cpu", Provenance: ""},
		{Precision: "fp32", Engine: "cpu", Provenance: "unknown"},
	}
	for _, reference := range tests {
		t.Run(reference.Precision+"/"+reference.Engine+"/"+reference.Provenance, func(t *testing.T) {
			dir, declared := copyVisionPinFixture(t)
			declared.ScorerConfig.Reference = &reference
			writeVisionManifest(t, dir, declared)
			bundle, err := VerifyBundle(filepath.Join(dir, "manifest.json"))
			if err == nil || bundle.Receipt != (Receipt{}) || bundle.Embeddings != nil || !strings.Contains(err.Error(), "unpinned_scorer_config") {
				t.Fatalf("bundle=%+v err=%v; want zero bundle and unpinned_scorer_config", bundle, err)
			}
		})
	}
}

// fak-test:runtime fast est=100ms lane=default
func TestVerifyVisionPinStrictRefusals(t *testing.T) {
	for _, tt := range []struct {
		name   string
		mutate func(t *testing.T, dir string, declared *manifest)
		reason string
	}{
		{"wrong schema", func(t *testing.T, _ string, m *manifest) { m.Schema = "fak.vision-pin.v2" }, "invalid_schema"},
		{"missing eval id", func(t *testing.T, _ string, m *manifest) { m.EvalSetID = "" }, "invalid_eval_set_id"},
		{"missing images", func(t *testing.T, _ string, m *manifest) { m.Images = nil }, "missing_images"},
		{"missing image digest", func(t *testing.T, _ string, m *manifest) { m.Images[0].SHA256 = "" }, "invalid_image_sha256"},
		{"uppercase image digest", func(t *testing.T, _ string, m *manifest) { m.Images[0].SHA256 = strings.ToUpper(m.Images[0].SHA256) }, "invalid_image_sha256"},
		{"duplicate image id", func(t *testing.T, _ string, m *manifest) { m.Images = append(m.Images, m.Images[0]) }, "duplicate_image_id"},
		{"duplicate image path", func(t *testing.T, _ string, m *manifest) {
			duplicate := m.Images[0]
			duplicate.ID = "synthetic-second"
			m.Images = append(m.Images, duplicate)
		}, "duplicate_fixture_path"},
		{"path escape", func(t *testing.T, _ string, m *manifest) { m.Images[0].Path = "../image.png" }, "path_escape"},
		{"unsupported image extension", func(t *testing.T, dir string, m *manifest) {
			raw, err := os.ReadFile(filepath.Join(dir, "image.png"))
			if err != nil {
				t.Fatal(err)
			}
			if err := os.WriteFile(filepath.Join(dir, "image.jpg"), raw, 0o644); err != nil {
				t.Fatal(err)
			}
			m.Images[0].Path = "image.jpg"
		}, "unsupported_image_format"},
		{"absolute path", func(t *testing.T, _ string, m *manifest) {
			m.Images[0].Path = filepath.Join(filepath.VolumeName(t.TempDir())+string(filepath.Separator), "escape.png")
		}, "path_escape"},
		{"missing image", func(t *testing.T, _ string, m *manifest) { m.Images[0].Path = "missing.png" }, "image_digest_mismatch"},
		{"image bytes drift", func(t *testing.T, dir string, _ *manifest) {
			if err := os.WriteFile(filepath.Join(dir, "image.png"), []byte("drift"), 0o644); err != nil {
				t.Fatal(err)
			}
		}, "image_digest_mismatch"},
		{"missing embeddings digest", func(t *testing.T, _ string, m *manifest) { m.ExpectedEmbeddings.SHA256 = "" }, "invalid_embeddings_sha256"},
		{"unsupported embeddings extension", func(t *testing.T, dir string, m *manifest) {
			raw, err := os.ReadFile(filepath.Join(dir, "embeddings.json"))
			if err != nil {
				t.Fatal(err)
			}
			if err := os.WriteFile(filepath.Join(dir, "embeddings.bin"), raw, 0o644); err != nil {
				t.Fatal(err)
			}
			m.ExpectedEmbeddings.Path = "embeddings.bin"
		}, "unsupported_embeddings_format"},
		{"embeddings drift", func(t *testing.T, dir string, _ *manifest) {
			if err := os.WriteFile(filepath.Join(dir, "embeddings.json"), []byte("{}"), 0o644); err != nil {
				t.Fatal(err)
			}
		}, "embeddings_digest_mismatch"},
		{"unknown scorer basis", func(t *testing.T, _ string, m *manifest) { m.ScorerConfig.Basis = "implicit" }, "unpinned_scorer_config"},
		{"unknown scorer metric", func(t *testing.T, _ string, m *manifest) { m.ScorerConfig.Metric = "unknown" }, "unpinned_scorer_config"},
		{"zero dimensions", func(t *testing.T, _ string, m *manifest) { m.ScorerConfig.EmbeddingDimensions = 0 }, "unpinned_scorer_config"},
		{"negative tolerance", func(t *testing.T, _ string, m *manifest) { m.ScorerConfig.AbsoluteTolerance = -1 }, "unpinned_scorer_config"},
		{"invalid self digest", func(t *testing.T, _ string, m *manifest) { m.PinSHA256 = "unpinned" }, "invalid_pin_sha256"},
		{"pin drift", func(t *testing.T, _ string, m *manifest) { m.PinSHA256 = strings.Repeat("0", 64) }, "pin_mismatch"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			dir, declared := copyVisionPinFixture(t)
			tt.mutate(t, dir, &declared)
			writeVisionManifest(t, dir, declared)
			receipt, err := Verify(filepath.Join(dir, "manifest.json"))
			if err == nil || receipt.Match || receipt.Reason != tt.reason {
				t.Fatalf("receipt=%+v err=%v; want refusal %q", receipt, err, tt.reason)
			}
			if tt.reason == "pin_mismatch" && receipt.PinSHA256 != frozenSyntheticPin {
				t.Fatalf("self digest entered derivation: got %q want %q", receipt.PinSHA256, frozenSyntheticPin)
			}
		})
	}
}

// fak-test:runtime fast est=100ms lane=default
func TestVerifyVisionPinEmbeddingsSemanticsUnderPinnedSHA(t *testing.T) {
	for _, tt := range []struct {
		name   string
		raw    string
		reason string
	}{
		{"malformed", `{`, "invalid_embeddings_content"},
		{"wrong schema", `{"schema":"v2","image_ids":["synthetic-checker-2x2"],"vectors":[[1,0,-1,0.5]],"provenance":"synthetic"}`, "invalid_embeddings_schema"},
		{"incomplete coverage", `{"schema":"fak.vision-expected-embeddings.v1","image_ids":[],"vectors":[],"provenance":"synthetic"}`, "embeddings_coverage_mismatch"},
		{"extra coverage", `{"schema":"fak.vision-expected-embeddings.v1","image_ids":["synthetic-checker-2x2","extra"],"vectors":[[1,0,-1,0.5],[0,0,0,0]],"provenance":"synthetic"}`, "embeddings_coverage_mismatch"},
		{"duplicate coverage", `{"schema":"fak.vision-expected-embeddings.v1","image_ids":["synthetic-checker-2x2","synthetic-checker-2x2"],"vectors":[[1,0,-1,0.5],[1,0,-1,0.5]],"provenance":"synthetic"}`, "embeddings_coverage_mismatch"},
		{"vector count", `{"schema":"fak.vision-expected-embeddings.v1","image_ids":["synthetic-checker-2x2"],"vectors":[],"provenance":"synthetic"}`, "embeddings_coverage_mismatch"},
		{"vector dimension", `{"schema":"fak.vision-expected-embeddings.v1","image_ids":["synthetic-checker-2x2"],"vectors":[[1,0]],"provenance":"synthetic"}`, "embeddings_dimension_mismatch"},
		{"nonfinite vector", `{"schema":"fak.vision-expected-embeddings.v1","image_ids":["synthetic-checker-2x2"],"vectors":[[1e999,0,-1,0.5]],"provenance":"synthetic"}`, "nonfinite_embedding_value"},
		{"missing provenance", `{"schema":"fak.vision-expected-embeddings.v1","image_ids":["synthetic-checker-2x2"],"vectors":[[1,0,-1,0.5]],"provenance":""}`, "invalid_embeddings_provenance"},
		{"unknown field", `{"schema":"fak.vision-expected-embeddings.v1","image_ids":["synthetic-checker-2x2"],"vectors":[[1,0,-1,0.5]],"provenance":"synthetic","unknown":true}`, "invalid_embeddings_content"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			dir, declared := copyVisionPinFixture(t)
			writePinnedEmbeddings(t, dir, &declared, []byte(tt.raw))
			receipt, err := Verify(filepath.Join(dir, "manifest.json"))
			if err == nil || receipt.Match || receipt.Reason != tt.reason {
				t.Fatalf("receipt=%+v err=%v; want %q", receipt, err, tt.reason)
			}
		})
	}
}

// fak-test:runtime fast est=100ms lane=default
func TestVerifyVisionPinRejectsHashCorrectInvalidPNG(t *testing.T) {
	for _, tt := range []struct {
		name string
		raw  func(t *testing.T) []byte
	}{
		{"malformed", func(t *testing.T) []byte { return []byte("not a PNG") }},
		{"oversized dimensions", func(t *testing.T) []byte {
			var raw bytes.Buffer
			if err := png.Encode(&raw, image.NewNRGBA(image.Rect(0, 0, maxImageSide+1, 1))); err != nil {
				t.Fatal(err)
			}
			return raw.Bytes()
		}},
	} {
		t.Run(tt.name, func(t *testing.T) {
			dir, declared := copyVisionPinFixture(t)
			raw := tt.raw(t)
			if err := os.WriteFile(filepath.Join(dir, "image.png"), raw, 0o644); err != nil {
				t.Fatal(err)
			}
			declared.Images[0].SHA256 = digestHex(raw)
			declared.PinSHA256 = mustDerivePin(t, declared)
			writeVisionManifest(t, dir, declared)
			receipt, err := Verify(filepath.Join(dir, "manifest.json"))
			if err == nil || receipt.Match || receipt.Reason != "invalid_image_content" {
				t.Fatalf("receipt=%+v err=%v", receipt, err)
			}
		})
	}
}

// fak-test:runtime fast est=100ms lane=default
func TestVerifyVisionPinImageReorderHasStableDigest(t *testing.T) {
	dir, declared := copyVisionPinFixture(t)
	imageBytes, err := os.ReadFile(filepath.Join(dir, "image.png"))
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "image-second.png"), imageBytes, 0o644); err != nil {
		t.Fatal(err)
	}
	declared.Images = append(declared.Images, imagePin{ID: "synthetic-second", Path: "image-second.png", SHA256: digestHex(imageBytes)})
	embeddings := []byte(`{"schema":"fak.vision-expected-embeddings.v1","image_ids":["synthetic-second","synthetic-checker-2x2"],"vectors":[[0,1,0,-0.5],[1,0,-1,0.5]],"provenance":"deterministic synthetic fixture only; no source snapshot or model parity claim"}`)
	writePinnedEmbeddings(t, dir, &declared, embeddings)
	first, err := Verify(filepath.Join(dir, "manifest.json"))
	if err != nil {
		t.Fatal(err)
	}
	declared.Images[0], declared.Images[1] = declared.Images[1], declared.Images[0]
	writeVisionManifest(t, dir, declared)
	second, err := Verify(filepath.Join(dir, "manifest.json"))
	if err != nil {
		t.Fatal(err)
	}
	if !first.Match || !second.Match || first.PinSHA256 != second.PinSHA256 || first.PinSHA256 != declared.PinSHA256 {
		t.Fatalf("reorder changed canonical pin: first=%+v second=%+v", first, second)
	}
}

// fak-test:runtime fast est=100ms lane=default
func TestVerifyVisionPinRejectsUnknownAndTrailingJSON(t *testing.T) {
	for _, tt := range []struct {
		name   string
		mutate func([]byte) []byte
	}{
		{"unknown", func(raw []byte) []byte {
			return bytes.Replace(raw, []byte(`"schema":`), []byte(`"unknown":true,"schema":`), 1)
		}},
		{"trailing", func(raw []byte) []byte { return append(raw, []byte("\n{}")...) }},
		{"nonfinite", func(raw []byte) []byte {
			return bytes.Replace(raw, []byte(`"absolute_tolerance": 0`), []byte(`"absolute_tolerance": 1e999`), 1)
		}},
	} {
		t.Run(tt.name, func(t *testing.T) {
			dir, _ := copyVisionPinFixture(t)
			path := filepath.Join(dir, "manifest.json")
			raw, err := os.ReadFile(path)
			if err != nil {
				t.Fatal(err)
			}
			if err := os.WriteFile(path, tt.mutate(raw), 0o644); err != nil {
				t.Fatal(err)
			}
			receipt, err := Verify(path)
			if err == nil || receipt.Match || receipt.Reason != "manifest_invalid" {
				t.Fatalf("receipt=%+v err=%v; want manifest_invalid", receipt, err)
			}
		})
	}
}

// fak-test:runtime fast est=100ms lane=default
func TestVerifyVisionPinAbsentManifest(t *testing.T) {
	receipt, err := Verify(filepath.Join(t.TempDir(), "absent.json"))
	if err == nil || receipt.Match || receipt.Reason != "manifest_read_failed" {
		t.Fatalf("receipt=%+v err=%v", receipt, err)
	}
}

func copyVisionPinFixture(t *testing.T) (string, manifest) {
	t.Helper()
	dir := t.TempDir()
	for _, name := range []string{"manifest.json", "image.png", "embeddings.json"} {
		raw, err := os.ReadFile(filepath.Join("testdata", "vision-pin-v1", name))
		if err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(dir, name), raw, 0o644); err != nil {
			t.Fatal(err)
		}
	}
	raw, err := os.ReadFile(filepath.Join(dir, "manifest.json"))
	if err != nil {
		t.Fatal(err)
	}
	var declared manifest
	if err := decodeStrict(raw, &declared); err != nil {
		t.Fatal(err)
	}
	return dir, declared
}

func writeVisionManifest(t *testing.T, dir string, declared manifest) {
	t.Helper()
	raw, err := json.MarshalIndent(declared, "", "  ")
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "manifest.json"), append(raw, '\n'), 0o644); err != nil {
		t.Fatal(err)
	}
}

func writePinnedEmbeddings(t *testing.T, dir string, declared *manifest, raw []byte) {
	t.Helper()
	if err := os.WriteFile(filepath.Join(dir, "embeddings.json"), raw, 0o644); err != nil {
		t.Fatal(err)
	}
	declared.ExpectedEmbeddings.SHA256 = digestHex(raw)
	declared.PinSHA256 = mustDerivePin(t, *declared)
	writeVisionManifest(t, dir, *declared)
}

func mustDerivePin(t *testing.T, declared manifest) string {
	t.Helper()
	pin, err := derivePin(declared)
	if err != nil {
		t.Fatal(err)
	}
	return pin
}

func digestHex(raw []byte) string {
	digest := sha256.Sum256(raw)
	return hex.EncodeToString(digest[:])
}
