package gateway

import "strings"

type GoingIdleKVDescriptor struct {
	Schema               string   `json:"schema"`
	Trace                string   `json:"trace,omitempty"`
	PrefixDigest         string   `json:"prefix_digest"`
	ResidentPrefixTokens int      `json:"resident_prefix_tokens"`
	TTLTier              CacheTTL `json:"ttl_tier"`
}

const scaleToZeroWarmResumeSchema = "fak.gateway.scaletozero_warm_resume/v1"

func GoingIdlePersist(trace, prefixDigest string, residentPrefixTokens int, ttl CacheTTL) GoingIdleKVDescriptor {
	if ttl != CacheTTL1h {
		ttl = CacheTTL5m
	}
	return GoingIdleKVDescriptor{
		Schema:               scaleToZeroWarmResumeSchema,
		Trace:                strings.TrimSpace(trace),
		PrefixDigest:         strings.TrimSpace(prefixDigest),
		ResidentPrefixTokens: maxNonNeg(residentPrefixTokens),
		TTLTier:              ttl,
	}
}

type ScaleToZeroResumeArm struct {
	Arm                 string  `json:"arm"`
	PromptTokens        int     `json:"prompt_tokens"`
	CacheReadTokens     int     `json:"cache_read_tokens"`
	CacheCreationTokens int     `json:"cache_creation_tokens"`
	CacheReadFraction   float64 `json:"cache_read_fraction"`
	Warm                bool    `json:"warm"`
}

func WakeWarmRestore(desc GoingIdleKVDescriptor, resumeTurnPromptTokens, resumeCacheReadTokens int) ScaleToZeroResumeArm {
	prompt := maxNonNeg(resumeTurnPromptTokens)
	served := 0
	if desc.PrefixDigest != "" {
		if resumeCacheReadTokens >= 0 {
			// OBSERVED: the provider-relayed cache_read on the live wake turn.
			served = resumeCacheReadTokens
		} else {
			// MODELED: the restore serves the whole resident prefix (capped at the prompt).
			served = desc.ResidentPrefixTokens
		}
	}
	if served > prompt {
		served = prompt
	}
	return ScaleToZeroResumeArm{
		Arm:                 "fak_warm_restore",
		PromptTokens:        prompt,
		CacheReadTokens:     served,
		CacheCreationTokens: prompt - served,
		CacheReadFraction:   cacheReadFraction(served, prompt),
		Warm:                cacheReadFraction(served, prompt) >= WarmResumeFloor,
	}
}

func coldHibernateBaseline(resumeTurnPromptTokens int) ScaleToZeroResumeArm {
	prompt := maxNonNeg(resumeTurnPromptTokens)
	return ScaleToZeroResumeArm{
		Arm:                 "hermes_cold_hibernate",
		PromptTokens:        prompt,
		CacheReadTokens:     0,
		CacheCreationTokens: prompt,
		CacheReadFraction:   0,
		Warm:                false,
	}
}

type ScaleToZeroScenario struct {
	Session                string   `json:"session"`
	ResidentPrefixTokens   int      `json:"resident_prefix_tokens"`
	ResumeTurnPromptTokens int      `json:"resume_turn_prompt_tokens"`
	TTLTier                CacheTTL `json:"ttl_tier"`
}

type ScaleToZeroWarmResumeResult struct {
	Harness               string                `json:"harness"`
	Scenario              ScaleToZeroScenario   `json:"scenario"`
	Descriptor            GoingIdleKVDescriptor `json:"descriptor"`
	HermesColdHibernate   ScaleToZeroResumeArm  `json:"hermes_cold_hibernate"`
	FakWarmRestore        ScaleToZeroResumeArm  `json:"fak_warm_restore"`
	CacheReadFractionLift float64               `json:"cache_read_fraction_lift"`
	WarmResumeFloor       float64               `json:"warm_resume_floor"`
}

func MeasureScaleToZeroWarmResume(sc ScaleToZeroScenario) ScaleToZeroWarmResumeResult {
	desc := GoingIdlePersist(sc.Session, "prefix:"+sc.Session, sc.ResidentPrefixTokens, sc.TTLTier)
	cold := coldHibernateBaseline(sc.ResumeTurnPromptTokens)
	warm := WakeWarmRestore(desc, sc.ResumeTurnPromptTokens, -1)
	return ScaleToZeroWarmResumeResult{
		Harness:               "TestScaleToZeroWarmResume",
		Scenario:              sc,
		Descriptor:            desc,
		HermesColdHibernate:   cold,
		FakWarmRestore:        warm,
		CacheReadFractionLift: warm.CacheReadFraction - cold.CacheReadFraction,
		WarmResumeFloor:       WarmResumeFloor,
	}
}

var DefaultScaleToZeroScenario = ScaleToZeroScenario{
	Session:                "sess-track-d-2853",
	ResidentPrefixTokens:   8000,
	ResumeTurnPromptTokens: 8192,
	TTLTier:                CacheTTL5m,
}
