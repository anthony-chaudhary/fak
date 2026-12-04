package modelengine

import (
	"context"
	"errors"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/abi"
	"github.com/anthony-chaudhary/fak/internal/model"
)

func TestSwaReplayEnvFallback(t *testing.T) {
	t.Setenv("FAK_MODELENGINE_SWA_REPLAY", "1")
	s := NewNativeScheduler(model.NewSynthetic(SyntheticConfig()))
	defer s.Close()
	_, err := s.Admit(context.Background(), &abi.ToolCall{
		Tool: "test",
		Meta: map[string]string{"prompt_logprobs": "1"},
	})
	if !errors.Is(err, ErrSwaReplayPromptLogprobs) {
		t.Fatalf("Admit = %v, want ErrSwaReplayPromptLogprobs", err)
	}
}
