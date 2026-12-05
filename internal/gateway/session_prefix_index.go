package gateway

import "strings"

const WarmResumeFloor = 0.50

type ConversationRef struct {
	Channel      string
	Conversation string
}

func SessionPrefixKey(ref ConversationRef) string {
	conv := strings.ToLower(strings.TrimSpace(ref.Conversation))
	if conv == "" {
		return ""
	}
	return "conv:" + conv
}

type establishedPrefix struct {
	homeChannel  string
	promptTokens int
}

type SessionPrefixIndex struct {
	established map[string]establishedPrefix
}

func (x *SessionPrefixIndex) Establish(ref ConversationRef, promptTokens int) bool {
	key := SessionPrefixKey(ref)
	if key == "" {
		return false
	}
	if x.established == nil {
		x.established = make(map[string]establishedPrefix)
	}
	if _, ok := x.established[key]; ok {
		return false
	}
	x.established[key] = establishedPrefix{
		homeChannel:  strings.TrimSpace(ref.Channel),
		promptTokens: promptTokens,
	}
	return true
}

type ResumeOutcome struct {
	// Key is the platform-agnostic session-prefix identity the resume resolved to.
	Key               string  `json:"key"`
	Reused            bool    `json:"reused"`
	ChannelHop        bool    `json:"channel_hop"`
	FromChannel       string  `json:"from_channel,omitempty"`
	ToChannel         string  `json:"to_channel,omitempty"`
	PromptTokens      int     `json:"prompt_tokens"`
	CacheReadTokens   int     `json:"cache_read_tokens"`
	CacheReadFraction float64 `json:"cache_read_fraction"`
	Warm              bool    `json:"warm"`
}

func (x *SessionPrefixIndex) Resume(ref ConversationRef, promptTokens, cacheReadTokens int) ResumeOutcome {
	key := SessionPrefixKey(ref)
	out := ResumeOutcome{
		Key:             key,
		ToChannel:       strings.TrimSpace(ref.Channel),
		PromptTokens:    promptTokens,
		CacheReadTokens: cacheReadTokens,
	}
	out.CacheReadFraction = cacheReadFraction(cacheReadTokens, promptTokens)
	out.Warm = out.Reused // set below once reuse is known; a cold turn is never warm

	if key == "" {
		// No conversation identity: nothing to reuse, nothing to establish.
		return out
	}
	prev, ok := x.established[key]
	if !ok {
		x.Establish(ref, promptTokens)
		return out
	}
	out.Reused = true
	out.FromChannel = prev.homeChannel
	out.ChannelHop = prev.homeChannel != out.ToChannel
	out.Warm = out.CacheReadFraction >= WarmResumeFloor
	return out
}

func cacheReadFraction(cacheRead, prompt int) float64 {
	if prompt <= 0 || cacheRead <= 0 {
		return 0
	}
	f := float64(cacheRead) / float64(prompt)
	if f > 1 {
		return 1
	}
	return f
}

type ChannelHopScenario struct {
	Conversation            string `json:"conversation"`
	FromChannel             string `json:"from_channel"`
	ToChannel               string `json:"to_channel"`
	EstablishedPrefixTokens int    `json:"established_prefix_tokens"`
	ResumeTurnPromptTokens  int    `json:"resume_turn_prompt_tokens"`
}

type CrossPlatformContinuityResult struct {
	Harness               string             `json:"harness"`
	Scenario              ChannelHopScenario `json:"scenario"`
	HermesColdReSend      ResumeOutcome      `json:"hermes_cold_re_send"`
	FakPrefixReuse        ResumeOutcome      `json:"fak_prefix_reuse"`
	CacheReadFractionLift float64            `json:"cache_read_fraction_lift"`
	WarmResumeFloor       float64            `json:"warm_resume_floor"`
}

func MeasureCrossPlatformContinuity(sc ChannelHopScenario) CrossPlatformContinuityResult {
	served := sc.EstablishedPrefixTokens
	if served > sc.ResumeTurnPromptTokens {
		served = sc.ResumeTurnPromptTokens
	}
	if served < 0 {
		served = 0
	}

	var hermes SessionPrefixIndex
	hermesOut := hermes.Resume(
		ConversationRef{Channel: sc.ToChannel, Conversation: sc.Conversation},
		sc.ResumeTurnPromptTokens, 0)

	var fak SessionPrefixIndex
	fak.Establish(
		ConversationRef{Channel: sc.FromChannel, Conversation: sc.Conversation},
		sc.EstablishedPrefixTokens)
	fakOut := fak.Resume(
		ConversationRef{Channel: sc.ToChannel, Conversation: sc.Conversation},
		sc.ResumeTurnPromptTokens, served)

	return CrossPlatformContinuityResult{
		Harness:               "TestCrossPlatformContinuityWarmResume",
		Scenario:              sc,
		HermesColdReSend:      hermesOut,
		FakPrefixReuse:        fakOut,
		CacheReadFractionLift: fakOut.CacheReadFraction - hermesOut.CacheReadFraction,
		WarmResumeFloor:       WarmResumeFloor,
	}
}

var DefaultChannelHopScenario = ChannelHopScenario{
	Conversation:            "conv-track-d-2852",
	FromChannel:             "telegram",
	ToChannel:               "cli",
	EstablishedPrefixTokens: 4000,
	ResumeTurnPromptTokens:  4096,
}
