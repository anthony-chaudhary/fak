package model

// TokenBudgetInput specifies candidate token-budget fields and clamp bounds.
type TokenBudgetInput struct {
	MaxCompletionTokens *int
	MaxTokens           *int
	DefaultTokens       int
	MinAllowed          int
	MaxAllowed          int
}

// TokenBudgetResolution reports the selected budget source, pre-clamp value,
// post-clamp value, and whether clamping occurred.
type TokenBudgetResolution struct {
	Source  string
	From    int
	To      int
	Clamped bool
}

// ResolveTokenBudget resolves the effective token budget with precedence
// max_completion_tokens > max_tokens > default, and clamps it to [MinAllowed, MaxAllowed]
// when positive bounds are provided.
func ResolveTokenBudget(in TokenBudgetInput) TokenBudgetResolution {
	source := "default"
	from := in.DefaultTokens

	switch {
	case in.MaxCompletionTokens != nil:
		source = "max_completion_tokens"
		from = *in.MaxCompletionTokens
	case in.MaxTokens != nil:
		source = "max_tokens"
		from = *in.MaxTokens
	}

	to := from
	if in.MinAllowed > 0 && to < in.MinAllowed {
		to = in.MinAllowed
	}
	if in.MaxAllowed > 0 && to > in.MaxAllowed {
		to = in.MaxAllowed
	}

	return TokenBudgetResolution{
		Source:  source,
		From:    from,
		To:      to,
		Clamped: to != from,
	}
}
