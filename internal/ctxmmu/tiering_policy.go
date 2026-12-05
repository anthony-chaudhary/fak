package ctxmmu

import (
	"errors"
	"fmt"
	"math"
)

var (
	ErrHiCacheUnknownWritePolicy = errors.New("ctxmmu: unknown hicache write policy")

	ErrHiCacheInvalidHostMode = errors.New("ctxmmu: invalid hicache host memory mode")

	ErrHiCacheInvalidRatio = errors.New("ctxmmu: hicache ratio must be positive when set")

	ErrHiCachePoolUnsized = errors.New("ctxmmu: hicache host pool has neither a fixed size nor a ratio")
)

// HiCacheWritePolicy names how updated KV blocks reach the host tier.
type HiCacheWritePolicy string

const (
	HiCacheWriteThrough          HiCacheWritePolicy = "write_through"
	HiCacheWriteBack             HiCacheWritePolicy = "write_back"
	HiCacheWriteThroughSelective HiCacheWritePolicy = "write_through_selective"
)

// IsValid reports whether p is one of the recognized write policies.
func (p HiCacheWritePolicy) IsValid() bool {
	switch p {
	case HiCacheWriteThrough, HiCacheWriteBack, HiCacheWriteThroughSelective:
		return true
	default:
		return false
	}
}

func ParseHiCacheWritePolicy(s string) (HiCacheWritePolicy, error) {
	p := HiCacheWritePolicy(s)
	if !p.IsValid() {
		return "", fmt.Errorf("%w: %q", ErrHiCacheUnknownWritePolicy, s)
	}
	return p, nil
}

// HiCacheHostMode names the role of the host memory pool.
type HiCacheHostMode string

const (
	HiCacheHostModeCache      HiCacheHostMode = "cache"
	HiCacheHostModeBufferOnly HiCacheHostMode = "buffer_only"
)

func (m HiCacheHostMode) IsValid() bool {
	switch m {
	case HiCacheHostModeCache, HiCacheHostModeBufferOnly:
		return true
	default:
		return false
	}
}

const (
	// DefaultHiCacheRatio sizes the host pool at twice the device pool in cache mode.
	DefaultHiCacheRatio           = 2.0
	DefaultBufferOnlyHiCacheRatio = 1.2
)

type HiCacheTierOptions struct {
	// Mode selects the host pool role. The zero value resolves to HiCacheHostModeCache.
	Mode        HiCacheHostMode
	Ratio       float64
	FixedBytes  int64
	WritePolicy HiCacheWritePolicy
}

type ResolvedHiCacheTier struct {
	// Mode is always a valid host mode.
	Mode  HiCacheHostMode
	Ratio float64
	// FixedBytes is > 0 exactly when the caller supplied a fixed size.
	FixedBytes int64
	// SizedByFixed reports whether FixedBytes, not Ratio, drives HostPool sizing.
	SizedByFixed bool
	// WritePolicy is always one of the three recognized policies.
	WritePolicy HiCacheWritePolicy
}

func ResolveHiCacheTier(o HiCacheTierOptions) (ResolvedHiCacheTier, error) {
	mode := o.Mode
	if mode == "" {
		mode = HiCacheHostModeCache
	}
	if !mode.IsValid() {
		return ResolvedHiCacheTier{}, fmt.Errorf("%w: %q", ErrHiCacheInvalidHostMode, mode)
	}

	ratio := o.Ratio
	if ratio == 0 {
		if mode == HiCacheHostModeBufferOnly {
			ratio = DefaultBufferOnlyHiCacheRatio
		} else {
			ratio = DefaultHiCacheRatio
		}
	}
	if math.IsNaN(ratio) || math.IsInf(ratio, 0) || ratio < 0 {
		return ResolvedHiCacheTier{}, fmt.Errorf("%w: %v", ErrHiCacheInvalidRatio, ratio)
	}

	writePolicy := o.WritePolicy
	if writePolicy == "" {
		writePolicy = HiCacheWriteThrough
	}
	if !writePolicy.IsValid() {
		return ResolvedHiCacheTier{}, fmt.Errorf("%w: %q", ErrHiCacheUnknownWritePolicy, writePolicy)
	}
	if mode == HiCacheHostModeBufferOnly && writePolicy == HiCacheWriteBack {
		writePolicy = HiCacheWriteThrough
	}

	sizedByFixed := o.FixedBytes > 0
	return ResolvedHiCacheTier{
		Mode:         mode,
		Ratio:        ratio,
		FixedBytes:   o.FixedBytes,
		SizedByFixed: sizedByFixed,
		WritePolicy:  writePolicy,
	}, nil
}

func (t ResolvedHiCacheTier) HostPoolBytes(deviceBytes int64) (int64, error) {
	if t.SizedByFixed {
		return t.FixedBytes, nil
	}
	if !(t.Ratio > 0) {
		return 0, ErrHiCachePoolUnsized
	}
	if deviceBytes < 0 {
		deviceBytes = 0
	}
	return int64(math.Round(float64(deviceBytes) * t.Ratio)), nil
}

func (t ResolvedHiCacheTier) HostPoolTokens(deviceTokens int, bytesPerTok int) (int, error) {
	if bytesPerTok <= 0 {
		bytesPerTok = 1
	}
	if t.SizedByFixed {
		return int(t.FixedBytes / int64(bytesPerTok)), nil
	}
	if !(t.Ratio > 0) {
		return 0, ErrHiCachePoolUnsized
	}
	if deviceTokens < 0 {
		deviceTokens = 0
	}
	return int(math.Round(float64(deviceTokens) * t.Ratio)), nil
}
