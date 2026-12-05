package main

import (
	"context"
	"errors"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/agent"
)

type reproNonStreamingPlanner struct{}

func (reproNonStreamingPlanner) Complete(context.Context, []agent.Message, []agent.ToolDef, ...agent.SampleOpt) (*agent.Completion, error) {
	return &agent.Completion{Message: agent.Message{Content: "non-streaming"}}, nil
}

func (reproNonStreamingPlanner) Model() string { return "non-streaming" }

type reproStreamingPlanner struct {
	supported bool
}

func (p reproStreamingPlanner) Complete(context.Context, []agent.Message, []agent.ToolDef, ...agent.SampleOpt) (*agent.Completion, error) {
	return &agent.Completion{Message: agent.Message{Content: "buffered"}}, nil
}

func (reproStreamingPlanner) Model() string { return "streaming" }

func (p reproStreamingPlanner) StreamingSupported() bool { return p.supported }

func (p reproStreamingPlanner) CompleteStream(_ context.Context, sink agent.StreamSink, _ []agent.Message, _ []agent.ToolDef, _ ...agent.SampleOpt) (*agent.Completion, error) {
	if sink != nil {
		if err := sink("tok"); err != nil {
			return nil, err
		}
	}
	return &agent.Completion{Message: agent.Message{Content: "tok"}}, nil
}

func TestHotpathNext20SwappableInkling2PlannerStreaming(t *testing.T) {
	t.Run("implements_streaming_planner_and_delegates", func(t *testing.T) {
		s := &swappableInkling2Planner{}
		sp, ok := agent.Planner(s).(agent.StreamingPlanner)
		if !ok {
			t.Fatalf("swappableInkling2Planner does not implement agent.StreamingPlanner")
		}
		if sp.StreamingSupported() {
			t.Fatalf("expected StreamingSupported() == false when inner is nil")
		}
		if _, err := sp.CompleteStream(context.Background(), nil, nil, nil); err == nil {
			t.Fatalf("expected error from CompleteStream when inner is nil")
		}

		s.Set(reproNonStreamingPlanner{})
		if sp.StreamingSupported() {
			t.Fatalf("expected StreamingSupported() == false for non-streaming inner")
		}
		if _, err := sp.CompleteStream(context.Background(), nil, nil, nil); !errors.Is(err, agent.ErrStreamingUnsupported) {
			t.Fatalf("expected ErrStreamingUnsupported, got %v", err)
		}

		s.Set(reproStreamingPlanner{supported: true})
		if !sp.StreamingSupported() {
			t.Fatalf("expected StreamingSupported() == true when inner supports streaming")
		}
		var got string
		comp, err := sp.CompleteStream(context.Background(), func(tok string) error {
			got += tok
			return nil
		}, nil, nil)
		if err != nil {
			t.Fatalf("CompleteStream error: %v", err)
		}
		if got != "tok" || comp == nil || comp.Message.Content != "tok" {
			t.Fatalf("unexpected stream result: got=%q comp=%+v", got, comp)
		}
	})
}
