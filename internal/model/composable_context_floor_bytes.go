package model

const (
	// DefaultComposableContextFloorTokens is the minimum token count required for composable context reuse.
	DefaultComposableContextFloorTokens = 2048
	// DefaultComposableContextMaxBytes is the default 4 GiB byte cap for composable context storage.
	DefaultComposableContextMaxBytes = int64(4) << 30
)

// ComposableContextPolicy configures token floor and byte budget bounds for composable context reuse.
type ComposableContextPolicy struct {
	Enabled     bool
	FloorTokens int
	MaxBytes    int64
}

// ComposableContextDecision reports whether a context segment is admitted under the budget policy.
type ComposableContextDecision struct {
	Admitted             bool
	Reason               string
	EffectiveFloorTokens int
	MaxBytes             int64
}

// DefaultComposableContextPolicy returns the default disabled composable context policy with standard floor and byte limits.
func DefaultComposableContextPolicy() ComposableContextPolicy {
	return ComposableContextPolicy{
		Enabled:     false,
		FloorTokens: DefaultComposableContextFloorTokens,
		MaxBytes:    DefaultComposableContextMaxBytes,
	}
}

// Normalize fills non-positive floor or byte limits with their default values.
func (p ComposableContextPolicy) Normalize() ComposableContextPolicy {
	if p.FloorTokens <= 0 {
		p.FloorTokens = DefaultComposableContextFloorTokens
	}
	if p.MaxBytes <= 0 {
		p.MaxBytes = DefaultComposableContextMaxBytes
	}
	return p
}

// Evaluate checks whether a segment with segmentTokens and projectedBytes satisfies the composable context policy.
func (p ComposableContextPolicy) Evaluate(segmentTokens int, projectedBytes int64) ComposableContextDecision {
	norm := p.Normalize()
	if !norm.Enabled {
		return ComposableContextDecision{
			Admitted:             false,
			Reason:               "composable_context_disabled",
			EffectiveFloorTokens: norm.FloorTokens,
			MaxBytes:             norm.MaxBytes,
		}
	}
	if segmentTokens < norm.FloorTokens {
		return ComposableContextDecision{
			Admitted:             false,
			Reason:               "below_token_floor",
			EffectiveFloorTokens: norm.FloorTokens,
			MaxBytes:             norm.MaxBytes,
		}
	}
	if projectedBytes <= 0 {
		return ComposableContextDecision{
			Admitted:             false,
			Reason:               "invalid_byte_budget",
			EffectiveFloorTokens: norm.FloorTokens,
			MaxBytes:             norm.MaxBytes,
		}
	}
	if projectedBytes > norm.MaxBytes {
		return ComposableContextDecision{
			Admitted:             false,
			Reason:               "exceeds_byte_budget",
			EffectiveFloorTokens: norm.FloorTokens,
			MaxBytes:             norm.MaxBytes,
		}
	}
	return ComposableContextDecision{
		Admitted:             true,
		Reason:               "admitted",
		EffectiveFloorTokens: norm.FloorTokens,
		MaxBytes:             norm.MaxBytes,
	}
}
