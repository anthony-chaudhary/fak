package model

import (
	"errors"
	"fmt"
)

const V4FlashWindowSize = 128

func V4FlashRatioScheduleClosedSet() []int {
	seen := make(map[int]bool, 3)
	for _, r := range deepSeekV4FlashCompressRatios {
		seen[r] = true
	}
	out := make([]int, 0, len(seen))
	for _, r := range []int{0, 4, 128} {
		if seen[r] {
			out = append(out, r)
		}
	}
	return out
}

func V4FlashScheduleAdmitsRatio(ratio int) bool {
	for _, r := range deepSeekV4FlashCompressRatios {
		if r == ratio {
			return true
		}
	}
	return false
}

// v4FlashScheduleAdmitsRatio is the in-package alias.
func v4FlashScheduleAdmitsRatio(ratio int) bool { return V4FlashScheduleAdmitsRatio(ratio) }

var (
	ErrV4FlashAttentionUnimplemented = errors.New("model: DeepSeek V4 Flash compressed attention is not implemented")

	ErrV4FlashAttentionRatioInvalid = errors.New("model: DeepSeek V4 Flash compression ratio is invalid")
)

type V4FlashAttentionRegime int

const (
	V4FlashAttentionWindowOnly V4FlashAttentionRegime = iota + 1
	V4FlashAttentionCompressed
)

func v4FlashAttentionRegime(ratio int) (V4FlashAttentionRegime, bool) {
	if !v4FlashScheduleAdmitsRatio(ratio) {
		return 0, false
	}
	if ratio == 0 {
		return V4FlashAttentionWindowOnly, true
	}
	return V4FlashAttentionCompressed, true
}

func v4FlashCompressedLayerRatios(cfg Config) (compressed []int, invalidLayer int) {
	if !cfg.IsDeepSeekV4() || len(cfg.CompressRatios) == 0 {
		return nil, 0
	}
	for l, ratio := range cfg.CompressRatios {
		regime, ok := v4FlashAttentionRegime(ratio)
		switch {
		case !ok:
			if invalidLayer == 0 {
				invalidLayer = l + 1
			}
		case regime == V4FlashAttentionCompressed:
			compressed = append(compressed, l+1)
		}
	}
	return compressed, invalidLayer
}

func (s *Session) refuseUnimplementedV4FlashAttention() error {
	if s == nil || s.M == nil {
		return nil
	}
	cfg := s.M.Cfg
	compressed, invalid := v4FlashCompressedLayerRatios(cfg)
	if invalid != 0 {
		return fmt.Errorf("%w: layer %d has ratio outside %v", ErrV4FlashAttentionRatioInvalid, invalid, V4FlashRatioScheduleClosedSet())
	}
	if len(compressed) > 0 {
		return fmt.Errorf("%w: %d of %d layers carry ratio 4/128 (first layer %d)", ErrV4FlashAttentionUnimplemented, len(compressed), len(cfg.CompressRatios), compressed[0])
	}
	return nil
}
