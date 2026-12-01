package h2hbench

// CodingPromptTokens is the coding-shape cold prompt size: a repository-context
// window in the 32k class that agentic coding sessions run at. Cold prefill at
// this size is where admission and prefill cost dominate TTFT.
const CodingPromptTokens = 32768

// CodingPreset is the coding-shape workload: long repository-context prompts
// with a short code-edit answer and no decode-only scenario. Callers merge it
// into their Config; every cold size it names is at least CodingPromptTokens.
func CodingPreset() Config {
	return Config{
		ColdSizes:    []int{CodingPromptTokens},
		Reps:         3,
		AnswerTokens: 256,
	}
}

// gradeConcCell assigns one closed-vocabulary grade to a concurrency cell.
// Precedence: errored (any failed request) > contended (another client shared
// the upstream) > single (fewer than two requests, so no sweep point) > clean.
func gradeConcCell(c ConcCell) string {
	switch {
	case c.Errors > 0:
		return "errored"
	case c.Contended > 0:
		return "contended"
	case c.Requests < 2:
		return "single"
	default:
		return "clean"
	}
}
