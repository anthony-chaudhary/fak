package model

import (
	"bytes"
	"fmt"
	"image"
	"math"
)

var (
	visionPixelMean = [visionChannels]float32{0.48145466, 0.4578275, 0.40821073}
	visionPixelStd  = [visionChannels]float32{0.26862954, 0.26130258, 0.27577711}
)

const defaultVisionMaxEdge = 1288

func (e *visionEncoder) EncodeImage(img MultimodalImage) (VisionEmbedding, error) {
	if len(img.Bytes) == 0 {
		return VisionEmbedding{}, fmt.Errorf("model: vision encoder: image has no bytes to decode (media %q)", img.MediaType)
	}
	src, _, err := image.Decode(bytes.NewReader(img.Bytes))
	if err != nil {
		return VisionEmbedding{}, fmt.Errorf("model: vision encoder: decode %q: %w (caller must register the codec, e.g. import _ \"image/png\")", img.MediaType, err)
	}
	px, rows, cols, err := e.preprocess(src)
	if err != nil {
		return VisionEmbedding{}, err
	}
	vecs, err := e.forwardPixels(px, rows, cols)
	if err != nil {
		return VisionEmbedding{}, err
	}
	return VisionEmbedding{Image: img, Vectors: vecs}, nil
}

func (e *visionEncoder) preprocess(src image.Image) (px []float32, gridRows, gridCols int, err error) {
	b := src.Bounds()
	w0, h0 := b.Dx(), b.Dy()
	if w0 <= 0 || h0 <= 0 {
		return nil, 0, 0, fmt.Errorf("model: vision encoder: decoded image has empty bounds %dx%d", w0, h0)
	}
	unit := e.patch * e.merge
	maxEdge := e.tower.Cfg.ImageSize
	if maxEdge < unit {
		maxEdge = defaultVisionMaxEdge
	}
	maxEdge -= maxEdge % unit // floor to a whole number of grid units
	if maxEdge < unit {
		maxEdge = unit
	}

	scale := 1.0
	if w0 > maxEdge || h0 > maxEdge {
		if w0 >= h0 {
			scale = float64(maxEdge) / float64(w0)
		} else {
			scale = float64(maxEdge) / float64(h0)
		}
	}
	newW := roundToUnit(int(math.Round(float64(w0)*scale)), unit)
	newH := roundToUnit(int(math.Round(float64(h0)*scale)), unit)

	px = make([]float32, visionChannels*newH*newW)
	plane := newH * newW
	for y := 0; y < newH; y++ {
		sy := b.Min.Y + y*h0/newH
		for x := 0; x < newW; x++ {
			sx := b.Min.X + x*w0/newW
			r16, g16, b16, _ := src.At(sx, sy).RGBA() // 16-bit, alpha-premultiplied
			ch := [visionChannels]uint32{r16, g16, b16}
			for c := 0; c < visionChannels; c++ {
				v := float32(ch[c]>>8) / 255.0
				px[c*plane+y*newW+x] = (v - visionPixelMean[c]) / visionPixelStd[c]
			}
		}
	}
	return px, newH / e.patch, newW / e.patch, nil
}

// roundToUnit rounds v to the nearest positive multiple of unit (minimum one unit).
func roundToUnit(v, unit int) int {
	if unit <= 0 {
		return v
	}
	r := ((v + unit/2) / unit) * unit
	if r < unit {
		r = unit
	}
	return r
}
