package visionpin

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"image/png"
	"io"
	"io/fs"
	"math"
	"os"
	"path"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
)

const (
	ManifestSchema = "fak.vision-pin.v1"
	ReceiptSchema  = "fak.vision-pin-receipt.v1"

	ScorerBasisExpectedEmbeddings = "expected_embeddings"
	ScorerMetricCosineSimilarity  = "cosine_similarity"
	ExpectedEmbeddingsSchema      = "fak.vision-expected-embeddings.v1"

	maxFixtureBytes = 16 << 20
	maxImageSide    = 8192
	maxImagePixels  = 16 << 20
)

type ScorerConfig struct {
	Basis               string           `json:"basis"`
	Metric              string           `json:"metric"`
	EmbeddingDimensions uint64           `json:"embedding_dimensions"`
	AbsoluteTolerance   float64          `json:"absolute_tolerance"`
	Reference           *ReferenceConfig `json:"reference,omitempty"`
}

// ReferenceConfig optionally pins the execution identity that produced the
// expected vectors. The v1 reference profile is deliberately narrow.
type ReferenceConfig struct {
	Precision  string `json:"precision"`
	Engine     string `json:"engine"`
	Provenance string `json:"provenance"`
}

type Receipt struct {
	Schema       string       `json:"schema"`
	PinSHA256    string       `json:"pin_sha256"`
	EvalSetID    string       `json:"eval_set_id"`
	Reason       string       `json:"reason"`
	Match        bool         `json:"match"`
	ScorerConfig ScorerConfig `json:"scorer_config"`
}

// VerifiedBundle is the validated receipt together with independently owned
// expected vectors decoded from the exact bytes covered by the receipt.
type VerifiedBundle struct {
	Receipt    Receipt              `json:"receipt"`
	Embeddings map[string][]float64 `json:"embeddings"`
}

type imagePin struct {
	ID     string `json:"id"`
	Path   string `json:"path"`
	SHA256 string `json:"sha256"`
}

type filePin struct {
	Path   string `json:"path"`
	SHA256 string `json:"sha256"`
}

type manifest struct {
	Schema             string       `json:"schema"`
	EvalSetID          string       `json:"eval_set_id"`
	Images             []imagePin   `json:"images"`
	ExpectedEmbeddings filePin      `json:"expected_embeddings"`
	ScorerConfig       ScorerConfig `json:"scorer_config"`
	PinSHA256          string       `json:"pin_sha256"`
}

type pinMaterial struct {
	Schema             string       `json:"schema"`
	EvalSetID          string       `json:"eval_set_id"`
	Images             []imagePin   `json:"images"`
	ExpectedEmbeddings filePin      `json:"expected_embeddings"`
	ScorerConfig       ScorerConfig `json:"scorer_config"`
}

type embeddingsWire struct {
	Schema     string          `json:"schema"`
	ImageIDs   []string        `json:"image_ids"`
	Vectors    [][]json.Number `json:"vectors"`
	Provenance string          `json:"provenance"`
}

// Verify reads a strict v1 manifest, verifies every declared byte digest inside
// the manifest directory, and compares the self-excluding pin derivation.
func Verify(manifestPath string) (Receipt, error) {
	return verify(manifestPath, nil)
}

// VerifyBundle verifies the pin and returns the expected vectors decoded from
// the same bounded read whose digest was checked. Failed verification exposes
// neither a receipt nor vectors.
func VerifyBundle(manifestPath string) (VerifiedBundle, error) {
	var embeddings map[string][]float64
	receipt, err := verify(manifestPath, func(verified map[string][]float64) {
		embeddings = verified
	})
	if err != nil || !receipt.Match {
		return VerifiedBundle{}, err
	}
	return VerifiedBundle{Receipt: receipt, Embeddings: embeddings}, nil
}

func verify(manifestPath string, acceptEmbeddings func(map[string][]float64)) (Receipt, error) {
	receipt := Receipt{Schema: ReceiptSchema}
	raw, err := os.ReadFile(manifestPath)
	if err != nil {
		return fail(receipt, "manifest_read_failed", err)
	}
	var declared manifest
	if err := decodeStrict(raw, &declared); err != nil {
		return fail(receipt, "manifest_invalid", err)
	}
	receipt.EvalSetID = declared.EvalSetID
	receipt.ScorerConfig = declared.ScorerConfig
	if declared.Schema != ManifestSchema {
		return fail(receipt, "invalid_schema", fmt.Errorf("schema %q; want %q", declared.Schema, ManifestSchema))
	}
	if !canonicalID(declared.EvalSetID) {
		return fail(receipt, "invalid_eval_set_id", errors.New("eval_set_id must be a nonempty canonical identifier"))
	}
	if len(declared.Images) == 0 {
		return fail(receipt, "missing_images", errors.New("at least one image pin is required"))
	}
	if err := validateScorer(declared.ScorerConfig); err != nil {
		return fail(receipt, "unpinned_scorer_config", err)
	}
	if !canonicalSHA256(declared.PinSHA256) {
		return fail(receipt, "invalid_pin_sha256", errors.New("pin_sha256 must be 64 lowercase hexadecimal characters"))
	}

	root, err := os.OpenRoot(filepath.Dir(manifestPath))
	if err != nil {
		return fail(receipt, "fixture_root_failed", err)
	}
	defer root.Close()
	seenIDs := make(map[string]struct{}, len(declared.Images))
	seenPaths := make(map[string]struct{}, len(declared.Images)+1)
	for i, image := range declared.Images {
		if !canonicalID(image.ID) {
			return fail(receipt, "invalid_image_id", fmt.Errorf("images[%d].id must be a nonempty canonical identifier", i))
		}
		if _, duplicate := seenIDs[image.ID]; duplicate {
			return fail(receipt, "duplicate_image_id", fmt.Errorf("images[%d].id %q is duplicated", i, image.ID))
		}
		seenIDs[image.ID] = struct{}{}
		if err := validateRelativePath(image.Path); err != nil {
			return fail(receipt, "path_escape", fmt.Errorf("images[%d].path: %w", i, err))
		}
		if path.Ext(image.Path) != ".png" {
			return fail(receipt, "unsupported_image_format", fmt.Errorf("images[%d].path must use canonical .png extension", i))
		}
		if _, duplicate := seenPaths[image.Path]; duplicate {
			return fail(receipt, "duplicate_fixture_path", fmt.Errorf("images[%d].path %q is duplicated", i, image.Path))
		}
		seenPaths[image.Path] = struct{}{}
		if !canonicalSHA256(image.SHA256) {
			return fail(receipt, "invalid_image_sha256", fmt.Errorf("images[%d].sha256 must be 64 lowercase hexadecimal characters", i))
		}
		imageBytes, err := readVerifiedRootFile(root, image.Path, image.SHA256)
		if err != nil {
			return fail(receipt, "image_digest_mismatch", fmt.Errorf("images[%d]: %w", i, err))
		}
		if err := validatePNG(imageBytes); err != nil {
			return fail(receipt, "invalid_image_content", fmt.Errorf("images[%d]: %w", i, err))
		}
	}
	if err := validateRelativePath(declared.ExpectedEmbeddings.Path); err != nil {
		return fail(receipt, "path_escape", fmt.Errorf("expected_embeddings.path: %w", err))
	}
	if path.Ext(declared.ExpectedEmbeddings.Path) != ".json" {
		return fail(receipt, "unsupported_embeddings_format", errors.New("expected_embeddings.path must use canonical .json extension"))
	}
	if _, duplicate := seenPaths[declared.ExpectedEmbeddings.Path]; duplicate {
		return fail(receipt, "duplicate_fixture_path", errors.New("expected_embeddings.path duplicates an image path"))
	}
	if !canonicalSHA256(declared.ExpectedEmbeddings.SHA256) {
		return fail(receipt, "invalid_embeddings_sha256", errors.New("expected_embeddings.sha256 must be 64 lowercase hexadecimal characters"))
	}
	embeddingBytes, err := readVerifiedRootFile(root, declared.ExpectedEmbeddings.Path, declared.ExpectedEmbeddings.SHA256)
	if err != nil {
		return fail(receipt, "embeddings_digest_mismatch", err)
	}
	embeddings, reason, err := validateEmbeddings(embeddingBytes, declared.Images, declared.ScorerConfig)
	if err != nil {
		return fail(receipt, reason, err)
	}

	derived, err := derivePin(declared)
	if err != nil {
		return fail(receipt, "pin_derivation_failed", err)
	}
	receipt.PinSHA256 = derived
	if derived != declared.PinSHA256 {
		return fail(receipt, "pin_mismatch", fmt.Errorf("derived pin %s does not match declared pin", derived))
	}
	receipt.Match = true
	receipt.Reason = "matched"
	if acceptEmbeddings != nil {
		acceptEmbeddings(embeddings)
	}
	return receipt, nil
}

func fail(receipt Receipt, reason string, err error) (Receipt, error) {
	receipt.Match = false
	receipt.Reason = reason
	return receipt, fmt.Errorf("visionpin: %s: %w", reason, err)
}

func decodeStrict(raw []byte, dst any) error {
	decoder := json.NewDecoder(bytes.NewReader(raw))
	decoder.DisallowUnknownFields()
	if err := decoder.Decode(dst); err != nil {
		return err
	}
	var extra any
	if err := decoder.Decode(&extra); !errors.Is(err, io.EOF) {
		if err == nil {
			return errors.New("multiple JSON values")
		}
		return err
	}
	return nil
}

func validateScorer(config ScorerConfig) error {
	if config.Basis != ScorerBasisExpectedEmbeddings {
		return fmt.Errorf("basis must be %q", ScorerBasisExpectedEmbeddings)
	}
	if config.Metric != ScorerMetricCosineSimilarity {
		return fmt.Errorf("metric must be %q", ScorerMetricCosineSimilarity)
	}
	if config.EmbeddingDimensions == 0 {
		return errors.New("embedding_dimensions must be positive")
	}
	if math.IsNaN(config.AbsoluteTolerance) || math.IsInf(config.AbsoluteTolerance, 0) || config.AbsoluteTolerance < 0 || config.AbsoluteTolerance > 1 {
		return errors.New("absolute_tolerance must be finite and between zero and one")
	}
	if config.Reference != nil {
		if config.Reference.Precision != "fp32" {
			return errors.New("reference.precision must be exactly fp32")
		}
		if config.Reference.Engine != "cpu" {
			return errors.New("reference.engine must be exactly cpu")
		}
		if config.Reference.Provenance != "synthetic" && config.Reference.Provenance != "captured" {
			return errors.New("reference.provenance must be exactly synthetic or captured")
		}
	}
	return nil
}

func derivePin(declared manifest) (string, error) {
	images := append([]imagePin(nil), declared.Images...)
	sort.Slice(images, func(i, j int) bool { return images[i].ID < images[j].ID })
	material := pinMaterial{
		Schema: declared.Schema, EvalSetID: declared.EvalSetID, Images: images,
		ExpectedEmbeddings: declared.ExpectedEmbeddings, ScorerConfig: declared.ScorerConfig,
	}
	raw, err := json.Marshal(material)
	if err != nil {
		return "", err
	}
	digest := sha256.Sum256(raw)
	return hex.EncodeToString(digest[:]), nil
}

func readVerifiedRootFile(root *os.Root, path, want string) ([]byte, error) {
	file, err := root.Open(path)
	if err != nil {
		return nil, err
	}
	defer file.Close()
	info, err := file.Stat()
	if err != nil {
		return nil, err
	}
	if !info.Mode().IsRegular() {
		return nil, errors.New("fixture is not a regular file")
	}
	if info.Size() < 0 || info.Size() > maxFixtureBytes {
		return nil, fmt.Errorf("fixture size %d exceeds %d-byte limit", info.Size(), maxFixtureBytes)
	}
	raw, err := io.ReadAll(io.LimitReader(file, maxFixtureBytes+1))
	if err != nil {
		return nil, err
	}
	if len(raw) > maxFixtureBytes {
		return nil, fmt.Errorf("fixture exceeds %d-byte limit", maxFixtureBytes)
	}
	digest := sha256.Sum256(raw)
	got := hex.EncodeToString(digest[:])
	if got != want {
		return nil, fmt.Errorf("sha256 %s; want %s", got, want)
	}
	return raw, nil
}

func validatePNG(raw []byte) error {
	config, err := png.DecodeConfig(bytes.NewReader(raw))
	if err != nil {
		return err
	}
	if config.Width <= 0 || config.Height <= 0 || config.Width > maxImageSide || config.Height > maxImageSide || uint64(config.Width)*uint64(config.Height) > maxImagePixels {
		return fmt.Errorf("PNG dimensions %dx%d exceed bounded vision fixture limits", config.Width, config.Height)
	}
	return nil
}

func validateEmbeddings(raw []byte, images []imagePin, scorer ScorerConfig) (map[string][]float64, string, error) {
	var embedded embeddingsWire
	if err := decodeEmbeddingsStrict(raw, &embedded); err != nil {
		return nil, "invalid_embeddings_content", err
	}
	if embedded.Schema != ExpectedEmbeddingsSchema {
		return nil, "invalid_embeddings_schema", fmt.Errorf("schema %q; want %q", embedded.Schema, ExpectedEmbeddingsSchema)
	}
	if strings.TrimSpace(embedded.Provenance) == "" {
		return nil, "invalid_embeddings_provenance", errors.New("provenance is required")
	}
	if len(embedded.ImageIDs) != len(images) || len(embedded.Vectors) != len(images) {
		return nil, "embeddings_coverage_mismatch", errors.New("image_ids and vectors must cover every manifest image exactly once")
	}
	wantIDs := make(map[string]struct{}, len(images))
	for _, image := range images {
		wantIDs[image.ID] = struct{}{}
	}
	seen := make(map[string]struct{}, len(embedded.ImageIDs))
	for i, id := range embedded.ImageIDs {
		if _, wanted := wantIDs[id]; !wanted {
			return nil, "embeddings_coverage_mismatch", fmt.Errorf("image_ids[%d] %q is not a manifest image", i, id)
		}
		if _, duplicate := seen[id]; duplicate {
			return nil, "embeddings_coverage_mismatch", fmt.Errorf("image_ids[%d] %q is duplicated", i, id)
		}
		seen[id] = struct{}{}
	}
	verified := make(map[string][]float64, len(embedded.Vectors))
	for i, vector := range embedded.Vectors {
		if uint64(len(vector)) != scorer.EmbeddingDimensions {
			return nil, "embeddings_dimension_mismatch", fmt.Errorf("vectors[%d] has %d values; want %d", i, len(vector), scorer.EmbeddingDimensions)
		}
		values := make([]float64, len(vector))
		for j, number := range vector {
			value, err := strconv.ParseFloat(number.String(), 64)
			if err != nil || math.IsNaN(value) || math.IsInf(value, 0) {
				return nil, "nonfinite_embedding_value", fmt.Errorf("vectors[%d][%d] is not a finite float", i, j)
			}
			values[j] = value
		}
		verified[embedded.ImageIDs[i]] = values
	}
	return verified, "", nil
}

func decodeEmbeddingsStrict(raw []byte, dst any) error {
	decoder := json.NewDecoder(bytes.NewReader(raw))
	decoder.DisallowUnknownFields()
	decoder.UseNumber()
	if err := decoder.Decode(dst); err != nil {
		return err
	}
	var extra any
	if err := decoder.Decode(&extra); !errors.Is(err, io.EOF) {
		if err == nil {
			return errors.New("multiple JSON values")
		}
		return err
	}
	return nil
}

func validateRelativePath(path string) error {
	if path == "" || path == "." || strings.Contains(path, `\`) || filepath.IsAbs(path) || filepath.VolumeName(path) != "" || !fs.ValidPath(path) {
		return errors.New("must be a canonical relative slash path within the manifest directory")
	}
	return nil
}

func canonicalID(value string) bool {
	if value == "" || strings.TrimSpace(value) != value {
		return false
	}
	for _, r := range value {
		if (r >= 'a' && r <= 'z') || (r >= '0' && r <= '9') || r == '-' || r == '_' || r == '.' {
			continue
		}
		return false
	}
	return true
}

func canonicalSHA256(value string) bool {
	if len(value) != sha256.Size*2 || strings.ToLower(value) != value {
		return false
	}
	_, err := hex.DecodeString(value)
	return err == nil
}
