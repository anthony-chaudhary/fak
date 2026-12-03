package model

import (
	"errors"
	"strings"
	"testing"
)

func TestProbeStartupChatTemplates(t *testing.T) {
	// Both thinking=off and thinking=on succeed.
	res, err := ProbeStartupChatTemplates(func(in ChatTemplateRenderInput) (string, error) {
		if in.Thinking {
			return "<think>\n</think>\nuser: " + in.Messages[0].Content, nil
		}
		return "user: " + in.Messages[0].Content, nil
	}, nil)
	if err != nil || !res.Ready {
		t.Fatalf("expected ready=true, err=nil; got ready=%v err=%v", res.Ready, err)
	}

	// Thinking=off fails -> refuse start.
	res, err = ProbeStartupChatTemplates(func(in ChatTemplateRenderInput) (string, error) {
		if !in.Thinking {
			return "", errors.New("syntax error")
		}
		return "ok", nil
	}, nil)
	if err == nil || res.Ready || !strings.Contains(err.Error(), "thinking=off") {
		t.Fatalf("expected refusal naming thinking=off, got res=%+v err=%v", res, err)
	}

	// Thinking=on renders empty -> refuse start.
	res, err = ProbeStartupChatTemplates(func(in ChatTemplateRenderInput) (string, error) {
		if in.Thinking {
			return "   ", nil
		}
		return "ok", nil
	}, nil)
	if err == nil || res.Ready || !strings.Contains(err.Error(), "thinking=on") {
		t.Fatalf("expected refusal naming thinking=on, got res=%+v err=%v", res, err)
	}

	// Nil renderer -> refuse start.
	if _, err := ProbeStartupChatTemplates(nil, nil); err == nil {
		t.Fatalf("expected error for nil renderer")
	}
}
