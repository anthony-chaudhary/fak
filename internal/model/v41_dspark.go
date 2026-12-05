package model

import (
	"errors"
	"fmt"
)

var ErrV41DSparkUnsupported = errors.New("model: DeepSeek V4.1 Flash DSpark decoder is not implemented")

type DeepSeekV41DSparkConfig struct {
	NextNPredictLayers int
	BlockSize          int
	NoiseTokenID       int
	TargetLayerIDs     []int
	MarkovRank         int
	NumRoutedExperts   int
	NumExpertsPerTok   int
	GGUF               *V41DSparkGGUFHeader
}

func (c Config) HasDeepSeekV41DSpark() bool {
	return c.DeepSeekV41 != nil && c.DeepSeekV41.DSpark != nil
}

func (c Config) RefuseDeepSeekV41DSpark() error {
	if !c.IsDeepSeekV41() || !c.HasDeepSeekV41DSpark() {
		return nil
	}
	d := c.DeepSeekV41.DSpark
	if d.GGUF != nil {
		if _, err := ValidateV41DSparkGGUFHeader(*d.GGUF); err != nil {
			return err
		}
	}
	return fmt.Errorf("%w: %s@%s declares DSpark(block=%d targets=%v markov=%d); speculation stays disabled until the text baseline is qualified", ErrV41DSparkUnsupported, DeepSeekV41FlashModelID, DeepSeekV41FlashRevision, d.BlockSize, d.TargetLayerIDs, d.MarkovRank)
}

func (s *Session) setDSparkVarlen(v *V41DSparkVarlenPolicy) {
	if s == nil {
		return
	}
	s.dsparkVarlen = v
}

func (s *Session) dsparkVarlenScheduler() *V41DSparkVarlenPolicy {
	if s == nil {
		return nil
	}
	return s.dsparkVarlen
}

func (s *Session) scheduleDSparkVarlen(reqs []V41DSparkVarlenRequest) ([]int, error) {
	if s == nil || s.dsparkVarlen == nil {
		return nil, ErrV41DSparkVarlenNoProfile
	}
	return s.dsparkVarlen.Schedule(reqs)
}
