package model

import (
	"errors"
	"fmt"
)

var ErrVisionSplice = errors.New("model: vision splice")

func ExpandImagePads(ids []int, padID int, counts []int) ([]int, error) {
	if padID < 0 {
		if len(counts) > 0 {
			return nil, fmt.Errorf("%w: %d image(s) supplied but this vocab has no image placeholder", ErrVisionSplice, len(counts))
		}
		return append([]int(nil), ids...), nil
	}
	pads := 0
	for _, id := range ids {
		if id == padID {
			pads++
		}
	}
	if pads != len(counts) {
		return nil, fmt.Errorf("%w: prompt carries %d image placeholder(s) but %d image(s) were encoded", ErrVisionSplice, pads, len(counts))
	}
	if pads == 0 {
		return append([]int(nil), ids...), nil
	}
	total := len(ids) - pads
	for i, c := range counts {
		if c <= 0 {
			return nil, fmt.Errorf("%w: image %d expands to %d row(s); the encoder yields none for these dimensions", ErrVisionSplice, i, c)
		}
		total += c
	}
	out := make([]int, 0, total)
	slot := 0
	for _, id := range ids {
		if id != padID {
			out = append(out, id)
			continue
		}
		for j := 0; j < counts[slot]; j++ {
			out = append(out, padID)
		}
		slot++
	}
	return out, nil
}

func SpliceImagePads(ids []int, padID int, images []*VisionEmbedding, policy MultimodalPolicy) (MultimodalRequest, error) {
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

	var parts []MultimodalPart
	textStart, i, slot := 0, 0, 0
	for i < len(ids) {
		if ids[i] != padID {
			i++
			continue
		}
		if i > textStart {
			parts = append(parts, MultimodalPart{TokenIDs: append([]int(nil), ids[textStart:i]...)})
		}
		run := 0
		for i < len(ids) && ids[i] == padID {
			run++
			i++
		}
		if slot >= len(images) {
			return MultimodalRequest{}, fmt.Errorf("%w: prompt carries more image placeholder runs than the %d image(s) supplied", ErrVisionSplice, len(images))
		}
		img := images[slot]
		if img == nil {
			return MultimodalRequest{}, fmt.Errorf("%w: image %d is nil", ErrVisionSplice, slot)
		}
		if got := len(img.Vectors); got != run {
			return MultimodalRequest{}, fmt.Errorf("%w: image %d occupies %d placeholder(s) but the encoder yielded %d image token(s)", ErrVisionSplice, slot, run, got)
		}
		parts = append(parts, MultimodalPart{Image: img})
		slot++
		textStart = i
	}
	if len(ids) > textStart {
		parts = append(parts, MultimodalPart{TokenIDs: append([]int(nil), ids[textStart:]...)})
	}
	if slot != len(images) {
		return MultimodalRequest{}, fmt.Errorf("%w: %d image(s) supplied but the prompt carries %d image placeholder run(s)", ErrVisionSplice, len(images), slot)
	}
	req.Parts = parts
	return req, nil
}
