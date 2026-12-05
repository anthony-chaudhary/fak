package gateway

import "github.com/anthony-chaudhary/fak/internal/agent"

func chatWireSampleOpts(req ChatRequest, sessionTurn servedSessionTurn, loopDepth *LoopDepthReceipt) []agent.SampleOpt {
	return []agent.SampleOpt{
		agent.WithModel(req.Model),
		agent.WithMaxTokens(sessionTurn.maxTokensFor(req.MaxTokens)),
		agent.WithClientTemperature(req.Temperature),
		agent.WithTopP(req.TopP),
		agent.WithSeed(req.Seed),
		agent.WithStop(normalizeStop(req.Stop)),
		agent.WithResponseFormat(req.ResponseFormat),
		agent.WithToolChoice(req.ToolChoice),
		agent.WithLogitBias(req.LogitBias),
		agent.WithGuidedDecode(req.GuidedDecodeFields()),
		agent.WithFrequencyPenalty(req.FrequencyPenalty),
		agent.WithPresencePenalty(req.PresencePenalty),
		agent.WithChatWireTopK(req.TopK),
		agent.WithMinP(req.MinP),
		agent.WithChatTemplateKwargs(req.ChatTemplateKwargs),
		agent.WithSpeculativeNMax(req.SpeculativeNMax),
		agent.WithReasoningEffort(req.ReasoningEffort),
		agent.WithMultimodalMode(req.DeclaredMultimodalMode()),
		loopDepthSampleOpt(loopDepth),
	}
}
