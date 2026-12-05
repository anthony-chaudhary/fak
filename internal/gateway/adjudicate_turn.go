package gateway

import (
	"context"

	"github.com/anthony-chaudhary/fak/internal/agent"
)

func (s *Server) AdjudicateAssistantTurn(ctx context.Context, asst *agent.Message, tools []agent.ToolDef, upstreamFinish, reqTrace string) (string, []ToolAdjudication) {
	ctx = withClientToolSchemas(ctx, tools)
	kept, adjs, dropped, servedText, servedHits, bodyRefused := s.adjudicateProposedTurn(ctx, *asst, reqTrace)
	return s.applyAdjudicatedTurn(asst, adjs, kept, dropped, servedHits, servedText, bodyRefused, upstreamFinish), adjs
}

type StreamedToolAdjudication struct {
	Calls         []agent.ToolCall
	Adjudications []ToolAdjudication
	Finish        string
	servedText    string
	dropped       int
}

func (s *Server) AdjudicateStreamedToolCalls(ctx context.Context, calls []agent.ToolCall, tools []agent.ToolDef, upstreamFinish, reqTrace string) StreamedToolAdjudication {
	ctx = withClientToolSchemas(ctx, tools)
	kept, adjs, dropped, servedText, servedHits := s.adjudicateProposedServed(ctx, calls, reqTrace)
	if servedHits > 0 {
		s.metrics.recordServedInline(servedHits)
	}
	finish := upstreamFinish
	switch {
	case len(kept) > 0:
		finish = "tool_calls"
	case finish == "" || finish == "tool_calls":
		finish = "stop"
	}
	return StreamedToolAdjudication{Calls: kept, Adjudications: adjs, Finish: finish, servedText: servedText, dropped: dropped}
}

func (a StreamedToolAdjudication) Trailer(proseEmpty bool) []string {
	var out []string
	if a.servedText != "" {
		out = append(out, "\n"+a.servedText)
	}
	if anyLivelock(a.Adjudications) {
		if note := adjudicationNote(a.Adjudications); note != "" {
			return append(out, note)
		}
	}
	if len(a.Calls) == 0 && a.dropped > 0 {
		if proseEmpty {
			return append(out, denySummary(a.Adjudications))
		}
		return append(out, adjudicationNote(a.Adjudications))
	}
	return out
}
