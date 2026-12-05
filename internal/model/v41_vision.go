package model

import (
	"errors"
	"fmt"
)

var ErrV41VisionUnsupported = errors.New("model: DeepSeek V4.1 Flash vision path is not implemented")

type DeepSeekV41VisionConfig struct {
	ModelType      string
	HiddenSize     int
	NumLayers      int
	NumHeads       int
	PatchSize      int
	MaxImageTokens int
}

func (c Config) HasDeepSeekV41Vision() bool {
	if c.DeepSeekV41 != nil && c.DeepSeekV41.Vision != nil {
		return true
	}
	return c.ImageTokenID != 0
}

func (c Config) RefuseDeepSeekV41Vision() error {
	if !c.IsDeepSeekV41() || !c.HasDeepSeekV41Vision() {
		return nil
	}
	detail := "vision_config"
	if c.DeepSeekV41 != nil && c.DeepSeekV41.Vision != nil {
		v := c.DeepSeekV41.Vision
		detail = fmt.Sprintf("%s(depth=%d hidden=%d max_tokens=%d)", v.ModelType, v.NumLayers, v.HiddenSize, v.MaxImageTokens)
	}
	return fmt.Errorf("%w: %s@%s declares %s; only text-only execution is admitted", ErrV41VisionUnsupported, DeepSeekV41FlashModelID, DeepSeekV41FlashRevision, detail)
}
