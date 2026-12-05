package model

import "fmt"

func (m *Model) EncodeImagePrompt(ids []int, padID int, images []MultimodalImage, policy MultimodalPolicy) (MultimodalRequest, MultimodalVerdict, error) {
	verdict, err := admitImagesBeforeEncode(images, policy)
	if err != nil {
		return MultimodalRequest{}, verdict, err
	}
	if len(images) == 0 {
		if policy.TemplateAssociation == VisionTemplateAssociationDeepInfer {
			req, err := associateDeepInferImagePads(ids, padID, nil, policy)
			return req, verdict, err
		}
		req, err := SpliceImagePads(ids, padID, nil, policy)
		return req, verdict, err
	}
	if err := m.Cfg.RefuseDeepSeekV41Vision(); err != nil {
		verdict.Decision = MultimodalDeny
		verdict.Reason = err.Error()
		return MultimodalRequest{}, verdict, err
	}

	enc, err := m.NewVisionEncoder()
	if err != nil {
		return MultimodalRequest{}, verdict, err
	}
	embeds := make([]*VisionEmbedding, len(images))
	counts := make([]int, len(images))
	for i, img := range images {
		emb, err := enc.EncodeImage(img)
		if err != nil {
			return MultimodalRequest{}, verdict, fmt.Errorf("model: image %d: %w", i, err)
		}
		row := emb
		embeds[i] = &row
		counts[i] = len(row.Vectors)
	}

	if policy.TemplateAssociation == VisionTemplateAssociationDeepInfer {
		req, err := associateDeepInferImagePads(ids, padID, embeds, policy)
		if err != nil {
			return MultimodalRequest{}, verdict, err
		}
		return req, verdict, nil
	}

	expanded, err := ExpandImagePads(ids, padID, counts)
	if err != nil {
		return MultimodalRequest{}, verdict, err
	}
	req, err := SpliceImagePads(expanded, padID, embeds, policy)
	if err != nil {
		return MultimodalRequest{}, verdict, err
	}
	return req, verdict, nil
}

func associateDeepInferImagePads(ids []int, padID int, images []*VisionEmbedding, policy MultimodalPolicy) (MultimodalRequest, error) {
	req := MultimodalRequest{Policy: policy}
	if padID < 0 {
		if len(images) > 0 {
			return MultimodalRequest{}, fmt.Errorf("%w: %d image(s) supplied but this vocab has no image placeholder", ErrVisionSplice, len(images))
		}
		if len(ids) > 0 {
			req.Parts = []MultimodalPart{{TokenIDs: append([]int(nil), ids...)}}
		}
		return req, nil
	}

	parts := make([]MultimodalPart, 0, 2*len(images)+1)
	textStart, slot := 0, 0
	for i, id := range ids {
		if id != padID || slot >= len(images) {
			continue
		}
		if i > textStart {
			parts = append(parts, MultimodalPart{TokenIDs: append([]int(nil), ids[textStart:i]...)})
		}
		if images[slot] == nil {
			return MultimodalRequest{}, fmt.Errorf("%w: image %d is nil", ErrVisionSplice, slot)
		}
		parts = append(parts, MultimodalPart{Image: images[slot]})
		slot++
		textStart = i + 1
	}
	if slot != len(images) {
		return MultimodalRequest{}, fmt.Errorf("%w: %d image(s) supplied but the prompt carries %d associated image placeholder(s)", ErrVisionSplice, len(images), slot)
	}
	if textStart < len(ids) {
		parts = append(parts, MultimodalPart{TokenIDs: append([]int(nil), ids[textStart:]...)})
	}
	req.Parts = parts
	return req, nil
}

func (m *Model) ForwardImagePrompt(ids []int, padID int, images []MultimodalImage, policy MultimodalPolicy) (*Activations, MultimodalVerdict, error) {
	req, verdict, err := m.EncodeImagePrompt(ids, padID, images, policy)
	if err != nil {
		return nil, verdict, err
	}
	return m.ForwardMultimodal(req)
}

func admitImagesBeforeEncode(images []MultimodalImage, policy MultimodalPolicy) (MultimodalVerdict, error) {
	p := policy.withDefaults()
	verdict := MultimodalVerdict{Decision: MultimodalAllow, Mode: p.Mode}
	if err := p.valid(); err != nil {
		verdict.Decision = MultimodalDeny
		verdict.Reason = err.Error()
		return verdict, fmt.Errorf("%w: %s", ErrMultimodalDenied, verdict.Reason)
	}
	for _, img := range images {
		if err := admitImageMetadata(img, p, &verdict); err != nil {
			return verdict, err
		}
	}
	if verdict.Images > 0 && p.Mode != MultimodalModeQuarantine {
		verdict.Decision = MultimodalQuarantine
		verdict.Reason = "multimodal input requires explicit quarantine opt-in"
		verdict.QuarantineID = unencodedQuarantineID(images)
		return verdict, fmt.Errorf("%w: %s", ErrMultimodalQuarantined, verdict.Reason)
	}
	return verdict, nil
}

func unencodedQuarantineID(images []MultimodalImage) string {
	parts := make([]MultimodalPart, len(images))
	for i, img := range images {
		parts[i] = MultimodalPart{Image: &VisionEmbedding{Image: img}}
	}
	return multimodalQuarantineID(parts)
}
