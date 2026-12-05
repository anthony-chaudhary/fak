package engine

import (
	"context"
	"fmt"
	"strings"

	"github.com/anthony-chaudhary/fak/pkg/enginekit"
)

func NewHooks() enginekit.Hooks {
	return enginekit.Hooks{
		DecodeStep:   decodeStep,
		DecodeStream: decodeStream,
		CountTokens:  countTokens,
	}
}

func countTokens(text string) int {
	fields := strings.Fields(text)
	if len(fields) == 0 && len(text) > 0 {
		return 1
	}
	return len(fields)
}

func decodeStep(_ context.Context, spec enginekit.EngineSpec, req enginekit.TurnRequest, _ enginekit.ScheduleDecision, _ enginekit.ControlState) (enginekit.DecodeResult, error) {
	tokens := req.MaxTokens
	if tokens <= 0 {
		tokens = 1
	}
	return enginekit.DecodeResult{
		Tokens:       tokens,
		PromptTokens: countTokens(req.Prompt),
		Text:         fmt.Sprintf("[tpu:%s:%s] %s", spec.Hardware.Device, spec.Model.ID, req.Prompt),
		TauMsPerTok:  11.0,
		TTFTMs:       28.0,
		KVPressure:   0.22,
	}, nil
}

func decodeStream(ctx context.Context, spec enginekit.EngineSpec, req enginekit.TurnRequest, sched enginekit.ScheduleDecision, state enginekit.ControlState, emit func(enginekit.StreamChunk) error) (enginekit.DecodeResult, error) {
	res, err := decodeStep(ctx, spec, req, sched, state)
	if err != nil {
		return enginekit.DecodeResult{}, err
	}
	if emit != nil {
		if err := emit(enginekit.StreamChunk{
			Text:         res.Text,
			Done:         true,
			FinishReason: "stop",
		}); err != nil {
			return enginekit.DecodeResult{}, err
		}
	}
	return res, nil
}
