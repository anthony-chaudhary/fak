package upstream

import (
	"context"
	"fmt"
	"net/http"
	"sort"
	"strings"
	"time"

	"github.com/anthony-chaudhary/fak/pkg/enginekit"
)

// CompareSchema is the schema identifier for side-by-side parity reports.
const CompareSchema = "fak.engine.compare/v1alpha1"

// CompareEndpoint identifies one inference endpoint in a parity comparison.
type CompareEndpoint struct {
	Label     string `json:"label"`
	Kind      Kind   `json:"kind"`
	BaseURL   string `json:"base_url"`
	Model     string `json:"model"`
	APIKey    string `json:"api_key,omitempty"`
	APIKeyEnv string `json:"api_key_env,omitempty"`
}

// ComparePrompt defines one deterministic prompt evaluated on both endpoints.
type ComparePrompt struct {
	ID        string `json:"id"`
	Prompt    string `json:"prompt"`
	MaxTokens int    `json:"max_tokens,omitempty"`
}

// CompareConfig configures a side-by-side parity comparison run.
type CompareConfig struct {
	Reference  CompareEndpoint
	Candidate  CompareEndpoint
	Prompts    []ComparePrompt
	Timeout    time.Duration
	HTTPClient *http.Client
}

// PromptComparison records the per-prompt outputs, digests, and latency metrics.
type PromptComparison struct {
	ID                string  `json:"id"`
	Prompt            string  `json:"prompt"`
	ReferenceText     string  `json:"reference_text"`
	CandidateText     string  `json:"candidate_text"`
	ReferenceDigest   string  `json:"reference_digest,omitempty"`
	CandidateDigest   string  `json:"candidate_digest,omitempty"`
	ExactMatch        bool    `json:"exact_match"`
	NormalizedMatch   bool    `json:"normalized_match"`
	CommonPrefixRatio float64 `json:"common_prefix_ratio"`
	ReferenceTTFTMs   float64 `json:"reference_ttft_ms"`
	CandidateTTFTMs   float64 `json:"candidate_ttft_ms"`
	ReferenceTokS     float64 `json:"reference_tok_s"`
	CandidateTokS     float64 `json:"candidate_tok_s"`
	ReferenceError    string  `json:"reference_error,omitempty"`
	CandidateError    string  `json:"candidate_error,omitempty"`
}

// CompareReport summarizes side-by-side parity between a Reference and Candidate endpoint.
type CompareReport struct {
	Schema                string             `json:"schema"`
	Reference             CompareEndpoint    `json:"reference"`
	Candidate             CompareEndpoint    `json:"candidate"`
	TotalPrompts          int                `json:"total_prompts"`
	ExactMatches          int                `json:"exact_matches"`
	NormalizedMatches     int                `json:"normalized_matches"`
	MeanPrefixRatio       float64            `json:"mean_prefix_ratio"`
	ReferenceMedianTTFTMs float64            `json:"reference_median_ttft_ms"`
	CandidateMedianTTFTMs float64            `json:"candidate_median_ttft_ms"`
	Verdict               string             `json:"verdict"`
	ProvenanceNote        string             `json:"provenance_note"`
	Results               []PromptComparison `json:"results"`
}

var defaultComparePrompts = []ComparePrompt{
	{ID: "deterministic-arith", Prompt: "Compute 17 * 23 and reply with only the integer.", MaxTokens: 32},
	{ID: "deterministic-list", Prompt: "List the first four prime numbers separated by commas.", MaxTokens: 32},
	{ID: "deterministic-echo", Prompt: "Repeat the exact phrase: alpha beta gamma.", MaxTokens: 32},
}

// Compare runs greedy prompts on Reference and Candidate and returns a parity report with redacted API keys.
func Compare(ctx context.Context, cfg CompareConfig) (CompareReport, error) {
	greedy := 0.0
	refClient, err := New(Config{
		Kind:        cfg.Reference.Kind,
		BaseURL:     cfg.Reference.BaseURL,
		Model:       cfg.Reference.Model,
		APIKey:      cfg.Reference.APIKey,
		APIKeyEnv:   cfg.Reference.APIKeyEnv,
		Timeout:     cfg.Timeout,
		HTTPClient:  cfg.HTTPClient,
		Temperature: &greedy,
	})
	if err != nil {
		return CompareReport{}, fmt.Errorf("compare: reference client: %w", err)
	}
	candClient, err := New(Config{
		Kind:        cfg.Candidate.Kind,
		BaseURL:     cfg.Candidate.BaseURL,
		Model:       cfg.Candidate.Model,
		APIKey:      cfg.Candidate.APIKey,
		APIKeyEnv:   cfg.Candidate.APIKeyEnv,
		Timeout:     cfg.Timeout,
		HTTPClient:  cfg.HTTPClient,
		Temperature: &greedy,
	})
	if err != nil {
		return CompareReport{}, fmt.Errorf("compare: candidate client: %w", err)
	}

	prompts := cfg.Prompts
	if len(prompts) == 0 {
		prompts = defaultComparePrompts
	}

	refHooks := refClient.Hooks()
	candHooks := candClient.Hooks()
	refSpec := enginekit.EngineSpec{Model: enginekit.ModelTarget{ID: refClient.Model()}}
	candSpec := enginekit.EngineSpec{Model: enginekit.ModelTarget{ID: candClient.Model()}}

	results := make([]PromptComparison, 0, len(prompts))
	refTTFTs := make([]float64, 0, len(prompts))
	candTTFTs := make([]float64, 0, len(prompts))
	exactMatches := 0
	normMatches := 0
	prefixSum := 0.0
	anyError := false

	for i, p := range prompts {
		id := p.ID
		if id == "" {
			id = fmt.Sprintf("prompt-%d", i+1)
		}
		turn := enginekit.TurnRequest{
			SessionID: "compare",
			TenantID:  "compare",
			Prompt:    p.Prompt,
			MaxTokens: p.MaxTokens,
		}

		comp := PromptComparison{
			ID:     id,
			Prompt: p.Prompt,
		}

		refRes, refErr := refHooks.DecodeStep(ctx, refSpec, turn, enginekit.ScheduleDecision{Admitted: true, BatchSize: 1}, enginekit.ControlState{})
		if refErr != nil {
			comp.ReferenceError = refErr.Error()
			anyError = true
		} else {
			comp.ReferenceText = refRes.Text
			comp.ReferenceDigest = sha256Hex(refRes.Text)
			comp.ReferenceTTFTMs = refRes.TTFTMs
			if refRes.TauMsPerTok > 0 && refRes.Tokens > 0 {
				comp.ReferenceTokS = 1000.0 / refRes.TauMsPerTok
			}
			refTTFTs = append(refTTFTs, refRes.TTFTMs)
		}

		candRes, candErr := candHooks.DecodeStep(ctx, candSpec, turn, enginekit.ScheduleDecision{Admitted: true, BatchSize: 1}, enginekit.ControlState{})
		if candErr != nil {
			comp.CandidateError = candErr.Error()
			anyError = true
		} else {
			comp.CandidateText = candRes.Text
			comp.CandidateDigest = sha256Hex(candRes.Text)
			comp.CandidateTTFTMs = candRes.TTFTMs
			if candRes.TauMsPerTok > 0 && candRes.Tokens > 0 {
				comp.CandidateTokS = 1000.0 / candRes.TauMsPerTok
			}
			candTTFTs = append(candTTFTs, candRes.TTFTMs)
		}

		if refErr == nil && candErr == nil {
			comp.ExactMatch = comp.ReferenceText == comp.CandidateText
			comp.NormalizedMatch = normalizeWhitespace(comp.ReferenceText) == normalizeWhitespace(comp.CandidateText)
			comp.CommonPrefixRatio = commonPrefixRatio(comp.ReferenceText, comp.CandidateText)
			if comp.ExactMatch {
				exactMatches++
			}
			if comp.NormalizedMatch {
				normMatches++
			}
			prefixSum += comp.CommonPrefixRatio
		}

		results = append(results, comp)
	}

	meanPrefix := 0.0
	if len(results) > 0 {
		meanPrefix = prefixSum / float64(len(results))
	}

	verdict := "DIVERGED"
	switch {
	case anyError:
		verdict = "ERROR"
	case normMatches == len(results) && len(results) > 0:
		verdict = "MATCH"
	case normMatches > 0 || meanPrefix >= 0.5:
		verdict = "PARTIAL"
	}

	return CompareReport{
		Schema:                CompareSchema,
		Reference:             redactEndpoint(cfg.Reference, refClient),
		Candidate:             redactEndpoint(cfg.Candidate, candClient),
		TotalPrompts:          len(results),
		ExactMatches:          exactMatches,
		NormalizedMatches:     normMatches,
		MeanPrefixRatio:       meanPrefix,
		ReferenceMedianTTFTMs: median(refTTFTs),
		CandidateMedianTTFTMs: median(candTTFTs),
		Verdict:               verdict,
		ProvenanceNote:        "External reference parity comparison; never a fak-native-only throughput claim.",
		Results:               results,
	}, nil
}

func redactEndpoint(ep CompareEndpoint, c *Client) CompareEndpoint {
	out := ep
	out.Kind = c.Profile().Kind
	out.BaseURL = c.BaseURL()
	out.Model = c.Model()
	if out.APIKey != "" || out.APIKeyEnv != "" {
		out.APIKey = "[REDACTED]"
	}
	return out
}

func normalizeWhitespace(s string) string {
	return strings.Join(strings.Fields(s), " ")
}

func commonPrefixRatio(a, b string) float64 {
	ra := []rune(a)
	rb := []rune(b)
	maxLen := len(ra)
	if len(rb) > maxLen {
		maxLen = len(rb)
	}
	if maxLen == 0 {
		return 1.0
	}
	limit := len(ra)
	if len(rb) < limit {
		limit = len(rb)
	}
	prefix := 0
	for i := 0; i < limit; i++ {
		if ra[i] != rb[i] {
			break
		}
		prefix++
	}
	return float64(prefix) / float64(maxLen)
}

func median(vals []float64) float64 {
	if len(vals) == 0 {
		return 0
	}
	cp := append([]float64(nil), vals...)
	sort.Float64s(cp)
	mid := len(cp) / 2
	if len(cp)%2 == 1 {
		return cp[mid]
	}
	return (cp[mid-1] + cp[mid]) / 2.0
}
