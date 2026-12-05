package gateway

import "github.com/anthony-chaudhary/fak/internal/agent"

type responsesUsage struct {
	InputTokens         int                           `json:"input_tokens"`
	OutputTokens        int                           `json:"output_tokens"`
	TotalTokens         int                           `json:"total_tokens"`
	InputTokensDetails  *responsesInputTokensDetails  `json:"input_tokens_details,omitempty"`
	OutputTokensDetails *responsesOutputTokensDetails `json:"output_tokens_details,omitempty"`
}

type responsesInputTokensDetails struct {
	CachedTokens int `json:"cached_tokens"`
}

type responsesOutputTokensDetails struct {
	ReasoningTokens int `json:"reasoning_tokens"`
}

func responsesUsageFrom(u agent.Usage) responsesUsage {
	ru := responsesUsage{
		InputTokens:  u.PromptTokens,
		OutputTokens: u.CompletionTokens,
		TotalTokens:  u.TotalTokens,
	}
	if d := u.PromptTokensDetails; d != nil {
		ru.InputTokensDetails = &responsesInputTokensDetails{CachedTokens: d.CachedTokens}
	} else if d := u.InputTokensDetails; d != nil {
		ru.InputTokensDetails = &responsesInputTokensDetails{CachedTokens: d.CachedTokens}
	}
	if u.CompletionTokensDetails != nil && u.CompletionTokensDetails.ReasoningTokens > 0 {
		ru.OutputTokensDetails = &responsesOutputTokensDetails{
			ReasoningTokens: u.CompletionTokensDetails.ReasoningTokens,
		}
	}
	return ru
}
