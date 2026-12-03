package model

import "testing"

func intPtr(v int) *int { return &v }

func TestResolveTokenBudgetPrecedenceAndClamp(t *testing.T) {
	cases := []struct {
		name string
		in   TokenBudgetInput
		want TokenBudgetResolution
	}{
		{
			name: "max_completion_tokens wins over max_tokens and default",
			in: TokenBudgetInput{
				MaxCompletionTokens: intPtr(500),
				MaxTokens:           intPtr(800),
				DefaultTokens:       1024,
				MinAllowed:          1,
				MaxAllowed:          4096,
			},
			want: TokenBudgetResolution{Source: "max_completion_tokens", From: 500, To: 500, Clamped: false},
		},
		{
			name: "max_tokens wins over default",
			in: TokenBudgetInput{
				MaxTokens:     intPtr(5000),
				DefaultTokens: 1024,
				MinAllowed:    1,
				MaxAllowed:    4096,
			},
			want: TokenBudgetResolution{Source: "max_tokens", From: 5000, To: 4096, Clamped: true},
		},
		{
			name: "default used when both unset and clamped up",
			in: TokenBudgetInput{
				DefaultTokens: 16,
				MinAllowed:    64,
				MaxAllowed:    4096,
			},
			want: TokenBudgetResolution{Source: "default", From: 16, To: 64, Clamped: true},
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			got := ResolveTokenBudget(tc.in)
			if got != tc.want {
				t.Errorf("ResolveTokenBudget() = %+v, want %+v", got, tc.want)
			}
		})
	}
}
