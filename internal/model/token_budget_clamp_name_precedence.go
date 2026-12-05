package model

// TokenBudgetInput specifies candidate token-budget fields and clamp bounds.
type TokenBudgetInput struct {
	MaxCompletionTokens *int
	MaxTokens           *int
	DefaultTokens       int
	MinAllowed          int
	MaxAllowed          int
}

type TokenBudgetResolution struct {
	Source  string
	From    int
	To      int
	Clamped bool
}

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
