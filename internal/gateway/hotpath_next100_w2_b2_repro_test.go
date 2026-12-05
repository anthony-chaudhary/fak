package gateway

import (
	"context"
	"net/http/httptest"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/agent"
)

func TestHotPathNext100Bug15_TrailingBlockSkipScoring(t *testing.T) {
	s := NewPrefixResidencyScorer()
	s.ApplyStored("w1", "", []string{"b0", "b1", "b2"})
	s.ApplyStored("w2", "", []string{"b3"})

	scores := s.Score([]string{"b0", "b1", "b2", "b3"}, []string{"w1", "w2"})
	byWorker := prsByWorker(t, scores)
	if byWorker["w1"].MatchedBlocks != 3 {
		t.Fatalf("w1 MatchedBlocks = %d, want 3", byWorker["w1"].MatchedBlocks)
	}
	if byWorker["w2"].MatchedBlocks != 0 || byWorker["w2"].Score != 0 {
		t.Fatalf("w2 = %+v, want MatchedBlocks=0 Score=0", byWorker["w2"])
	}
}

func TestHotPathNext100Bug16_StreamResponsesLiveNilContinuation(t *testing.T) {
	planner := &responsesBoundGatePlanner{
		scriptedLiveResponsesPlanner: &scriptedLiveResponsesPlanner{
			supports:   true,
			gateAllows: true,
			fragments:  []string{"hello"},
			comp: &agent.Completion{
				Message:      agent.Message{Role: agent.RoleAssistant, Content: "hello"},
				FinishReason: "stop",
			},
		},
		provider: agent.ProviderOpenAIResponses,
	}
	srv := newTestServer(t)
	srv.planner = planner
	w := httptest.NewRecorder()
	persisted := false
	handled := srv.streamResponsesLive(
		context.Background(),
		w,
		"public-model",
		"nil-cont-test",
		servedSessionTurn{},
		nil,
		responsesLiveTurn{
			messages: []agent.Message{{Role: agent.RoleUser, Content: "hi"}},
		},
		nil,
		func(responsesResponse, agent.Message) {
			persisted = true
		},
	)
	if !handled {
		t.Fatal("handled = false, want true")
	}
	if !persisted {
		t.Fatal("persisted = false, want true")
	}
}
