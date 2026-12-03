package model

const (
	// DefaultMinAnswerRoomTokens is the minimum token reserve kept for the final answer.
	DefaultMinAnswerRoomTokens = 1024
	// DefaultAnswerRoomRatio is the minimum fraction of max_tokens reserved for the final answer.
	DefaultAnswerRoomRatio = 0.15
)

// ThinkingAnswerRoomConfig configures how much answer room is reserved inside max_tokens.
type ThinkingAnswerRoomConfig struct {
	MinReserve int
	Ratio      float64
}

// DefaultThinkingAnswerRoomConfig returns the default answer room reserve policy:
// max(1024, 15% of max_tokens).
func DefaultThinkingAnswerRoomConfig() ThinkingAnswerRoomConfig {
	return ThinkingAnswerRoomConfig{
		MinReserve: DefaultMinAnswerRoomTokens,
		Ratio:      DefaultAnswerRoomRatio,
	}
}

// AnswerRoomAllocation holds the reserved answer budget and remaining thinking budget.
type AnswerRoomAllocation struct {
	MaxTokens      int
	ReservedAnswer int
	ThinkingBudget int
}

// Allocate computes the reserved answer tokens and remaining thinking tokens for maxTokens.
func (c ThinkingAnswerRoomConfig) Allocate(maxTokens int) AnswerRoomAllocation {
	if maxTokens <= 0 {
		return AnswerRoomAllocation{MaxTokens: maxTokens}
	}
	minReserve := c.MinReserve
	if minReserve <= 0 {
		minReserve = DefaultMinAnswerRoomTokens
	}
	ratio := c.Ratio
	if ratio <= 0 {
		ratio = DefaultAnswerRoomRatio
	}

	pctReserve := int(float64(maxTokens) * ratio)
	reserve := minReserve
	if pctReserve > reserve {
		reserve = pctReserve
	}
	if reserve > maxTokens {
		reserve = maxTokens
	}
	return AnswerRoomAllocation{
		MaxTokens:      maxTokens,
		ReservedAnswer: reserve,
		ThinkingBudget: maxTokens - reserve,
	}
}
