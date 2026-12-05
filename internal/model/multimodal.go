package model

import (
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"errors"
	"fmt"
	"math"
	"strconv"
	"strings"
)

type MultimodalMode string

const (
	MultimodalModeDisabled   MultimodalMode = ""
	MultimodalModeQuarantine MultimodalMode = "quarantine"
)

type VisionTemplateAssociation string

const (
	VisionTemplateAssociationStrict    VisionTemplateAssociation = ""
	VisionTemplateAssociationDeepInfer VisionTemplateAssociation = "deepinfer"
)

// MultimodalDecision is the governance verdict for a multimodal request.
type MultimodalDecision string

const (
	MultimodalAllow      MultimodalDecision = "allow"
	MultimodalQuarantine MultimodalDecision = "quarantine"
	MultimodalDeny       MultimodalDecision = "deny"
)

const (
	defaultMultimodalMaxImages          = 4
	defaultMultimodalMaxImageBytes      = int64(10 << 20)
	defaultMultimodalMaxImagePixels     = int64(4096 * 4096)
	defaultMultimodalMaxEmbeddingTokens = 1024
)

var defaultAllowedImageContentTypes = []string{
	"image/png",
	"image/jpeg",
	"image/webp",
	"image/gif",
	"image/bmp",
}

var (
	ErrMultimodalQuarantined = errors.New("model: multimodal input quarantined")
	ErrMultimodalDenied      = errors.New("model: multimodal input denied")
)

type MultimodalPolicy struct {
	Mode                MultimodalMode
	TemplateAssociation VisionTemplateAssociation
	MaxImages           int
	MaxImageBytes       int64
	MaxImagePixels      int64
	MaxEmbeddingTokens  int
	AllowedContentTypes []string
}

type MultimodalImage struct {
	MediaType string
	Bytes     []byte
	Width     int
	Height    int
}

type VisionEmbedding struct {
	Image   MultimodalImage
	Vectors [][]float32
}

type VisionEncoder interface {
	EncodeImage(MultimodalImage) (VisionEmbedding, error)
}

type MultimodalPart struct {
	TokenIDs []int
	Image    *VisionEmbedding
}

// MultimodalRequest is an ordered text+image prompt plus its admission policy.
type MultimodalRequest struct {
	Parts  []MultimodalPart
	Policy MultimodalPolicy
}

type MultimodalVerdict struct {
	Decision        MultimodalDecision
	Mode            MultimodalMode
	Reason          string
	QuarantineID    string
	Images          int
	ImageBytes      int64
	EmbeddingTokens int
}

func (m *Model) ForwardMultimodal(req MultimodalRequest) (*Activations, MultimodalVerdict, error) {
	if m.Cfg.IsDeepSeekV41() {
		verdict := MultimodalVerdict{Decision: MultimodalDeny, Mode: req.Policy.withDefaults().Mode}
		err := v41StageErr(v41StageEmbedding, -1,
			fmt.Errorf("%w: multimodal forward is not implemented for DeepSeek V4.1", ErrV41ForwardStage))
		verdict.Reason = err.Error()
		return nil, verdict, err
	}
	rows, verdict, err := m.prepareMultimodalRows(req)
	if err != nil {
		return nil, verdict, err
	}
	return m.forwardHiddenRows(rows), verdict, nil
}

func (m *Model) prepareMultimodalRows(req MultimodalRequest) ([][]float32, MultimodalVerdict, error) {
	policy := req.Policy.withDefaults()
	verdict := MultimodalVerdict{Decision: MultimodalAllow, Mode: policy.Mode}
	if err := policy.valid(); err != nil {
		verdict.Decision = MultimodalDeny
		verdict.Reason = err.Error()
		return nil, verdict, fmt.Errorf("%w: %s", ErrMultimodalDenied, verdict.Reason)
	}
	if len(req.Parts) == 0 {
		verdict.Decision = MultimodalDeny
		verdict.Reason = "empty prompt"
		return nil, verdict, fmt.Errorf("%w: %s", ErrMultimodalDenied, verdict.Reason)
	}

	H := m.Cfg.HiddenSize
	if H <= 0 {
		verdict.Decision = MultimodalDeny
		verdict.Reason = "hidden size is unset"
		return nil, verdict, fmt.Errorf("%w: %s", ErrMultimodalDenied, verdict.Reason)
	}
	embed := m.embedRows()
	// Validate every part in the historical order before allocating output rows.
	for i, part := range req.Parts {
		hasText := len(part.TokenIDs) > 0
		hasImage := part.Image != nil
		if hasText == hasImage {
			verdict.Decision = MultimodalDeny
			verdict.Reason = fmt.Sprintf("part %d must contain exactly one of token ids or image embedding", i)
			return nil, verdict, fmt.Errorf("%w: %s", ErrMultimodalDenied, verdict.Reason)
		}
		if hasText {
			for _, id := range part.TokenIDs {
				if id < 0 || id >= m.Cfg.VocabSize {
					verdict.Decision = MultimodalDeny
					verdict.Reason = fmt.Sprintf("token id %d outside vocab size %d", id, m.Cfg.VocabSize)
					return nil, verdict, fmt.Errorf("%w: %s", ErrMultimodalDenied, verdict.Reason)
				}
			}
			continue
		}
		if err := admitVisionEmbedding(part.Image, policy, &verdict, H); err != nil {
			return nil, verdict, err
		}
	}
	if verdict.Images > 0 && policy.Mode != MultimodalModeQuarantine {
		verdict.Decision = MultimodalQuarantine
		verdict.Reason = "multimodal input requires explicit quarantine opt-in"
		verdict.QuarantineID = multimodalQuarantineID(req.Parts)
		return nil, verdict, fmt.Errorf("%w: %s", ErrMultimodalQuarantined, verdict.Reason)
	}
	maxRows := int(^uint(0)>>1) / 4 / H
	// The outer slice also allocates three machine words per row header.
	if headerLimit := int(^uint(0)>>1) / (3 * (strconv.IntSize / 8)); headerLimit < maxRows {
		maxRows = headerLimit
	}
	totalRows := 0
	for _, part := range req.Parts {
		n := len(part.TokenIDs)
		if part.Image != nil {
			n = len(part.Image.Vectors)
		}
		if n > maxRows-totalRows {
			err := denyMultimodal(&verdict, "multimodal row storage exceeds addressable size")
			return nil, verdict, err
		}
		totalRows += n
	}
	rows := make([][]float32, totalRows)
	storage := make([]float32, totalRows*H)
	for i := range rows {
		// A full slice prevents appending to one row from overwriting its neighbor.
		rows[i] = storage[i*H : (i+1)*H : (i+1)*H]
	}
	at := 0
	for _, part := range req.Parts {
		if part.Image != nil {
			for _, vec := range part.Image.Vectors {
				copy(rows[at], vec)
				at++
			}
			continue
		}
		for _, id := range part.TokenIDs {
			copy(rows[at], embed[id*H:(id+1)*H])
			scaleEmbedInPlace(rows[at], m.Cfg)
			at++
		}
	}
	return rows, verdict, nil
}

func (p MultimodalPolicy) withDefaults() MultimodalPolicy {
	if p.MaxImages == 0 {
		p.MaxImages = defaultMultimodalMaxImages
	}
	if p.MaxImageBytes == 0 {
		p.MaxImageBytes = defaultMultimodalMaxImageBytes
	}
	if p.MaxImagePixels == 0 {
		p.MaxImagePixels = defaultMultimodalMaxImagePixels
	}
	if p.MaxEmbeddingTokens == 0 {
		p.MaxEmbeddingTokens = defaultMultimodalMaxEmbeddingTokens
	}
	if len(p.AllowedContentTypes) == 0 {
		p.AllowedContentTypes = append([]string(nil), defaultAllowedImageContentTypes...)
	} else {
		norm := make([]string, 0, len(p.AllowedContentTypes))
		for _, ct := range p.AllowedContentTypes {
			norm = append(norm, normalizeMediaType(ct))
		}
		p.AllowedContentTypes = norm
	}
	return p
}

func (p MultimodalPolicy) valid() error {
	switch p.Mode {
	case MultimodalModeDisabled, MultimodalModeQuarantine:
	default:
		return fmt.Errorf("unknown multimodal mode %q", p.Mode)
	}
	switch p.TemplateAssociation {
	case VisionTemplateAssociationStrict, VisionTemplateAssociationDeepInfer:
	default:
		return fmt.Errorf("unknown vision template association %q", p.TemplateAssociation)
	}
	if p.MaxImages <= 0 {
		return fmt.Errorf("max images must be positive")
	}
	if p.MaxImageBytes <= 0 {
		return fmt.Errorf("max image bytes must be positive")
	}
	if p.MaxImagePixels <= 0 {
		return fmt.Errorf("max image pixels must be positive")
	}
	if p.MaxEmbeddingTokens <= 0 {
		return fmt.Errorf("max embedding tokens must be positive")
	}
	for _, ct := range p.AllowedContentTypes {
		if ct == "*" || ct == "image/*" {
			continue
		}
		if !strings.HasPrefix(ct, "image/") || len(ct) <= len("image/") {
			return fmt.Errorf("allowed content type %q must be an image/* media type", ct)
		}
	}
	return nil
}

func admitVisionEmbedding(img *VisionEmbedding, policy MultimodalPolicy, verdict *MultimodalVerdict, hidden int) error {
	if err := admitImageMetadata(img.Image, policy, verdict); err != nil {
		return err
	}
	if len(img.Vectors) == 0 {
		return denyMultimodal(verdict, "image embedding is empty")
	}
	verdict.EmbeddingTokens += len(img.Vectors)
	if verdict.EmbeddingTokens > policy.MaxEmbeddingTokens {
		return denyMultimodal(verdict, "image embedding token count exceeds limit")
	}
	for i, vec := range img.Vectors {
		if len(vec) != hidden {
			return denyMultimodal(verdict, fmt.Sprintf("image embedding vector %d has width %d, want %d", i, len(vec), hidden))
		}
	}
	return nil
}

func admitImageMetadata(meta MultimodalImage, policy MultimodalPolicy, verdict *MultimodalVerdict) error {
	verdict.Images++
	if verdict.Images > policy.MaxImages {
		return denyMultimodal(verdict, "too many images")
	}
	media := normalizeMediaType(meta.MediaType)
	if !strings.HasPrefix(media, "image/") {
		return denyMultimodal(verdict, "media type must be image/*")
	}
	if !contentTypeAllowed(media, policy.AllowedContentTypes) {
		return denyMultimodal(verdict, fmt.Sprintf("content type %q not on the allow-list", media))
	}
	if meta.Width <= 0 || meta.Height <= 0 {
		return denyMultimodal(verdict, "image dimensions must be positive")
	}
	w, h := int64(meta.Width), int64(meta.Height)
	if w > policy.MaxImagePixels/h || w*h > policy.MaxImagePixels {
		return denyMultimodal(verdict, "image pixel count exceeds limit")
	}
	nbytes := int64(len(meta.Bytes))
	verdict.ImageBytes += nbytes
	if nbytes > policy.MaxImageBytes || verdict.ImageBytes > policy.MaxImageBytes {
		return denyMultimodal(verdict, "image bytes exceed limit")
	}
	return nil
}

func normalizeMediaType(s string) string {
	s = strings.ToLower(strings.TrimSpace(s))
	if i := strings.IndexByte(s, ';'); i >= 0 {
		s = strings.TrimSpace(s[:i])
	}
	return s
}

func contentTypeAllowed(media string, allow []string) bool {
	for _, a := range allow {
		if a == "*" || a == "image/*" || a == media {
			return true
		}
	}
	return false
}

func denyMultimodal(verdict *MultimodalVerdict, reason string) error {
	verdict.Decision = MultimodalDeny
	verdict.Reason = reason
	return fmt.Errorf("%w: %s", ErrMultimodalDenied, reason)
}

func multimodalQuarantineID(parts []MultimodalPart) string {
	h := sha256.New()
	var word [4]byte
	for _, part := range parts {
		if part.Image == nil {
			continue
		}
		img := part.Image.Image
		fmt.Fprintf(h, "%s\x00%d\x00%d\x00%d\x00%d\x00", strings.ToLower(strings.TrimSpace(img.MediaType)), img.Width, img.Height, len(img.Bytes), len(part.Image.Vectors))
		h.Write(img.Bytes)
		for _, vec := range part.Image.Vectors {
			fmt.Fprintf(h, "%d\x00", len(vec))
			for _, v := range vec {
				binary.LittleEndian.PutUint32(word[:], math.Float32bits(v))
				h.Write(word[:])
			}
		}
	}
	return "vision-sha256:" + hex.EncodeToString(h.Sum(nil))
}
