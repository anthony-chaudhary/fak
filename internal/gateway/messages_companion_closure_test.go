package gateway

import (
	"testing"

	"github.com/anthony-chaudhary/fak/internal/agent"
)

func TestCompanionDefinitionsCommitted(t *testing.T) {
	for name, ref := range map[string]any{
		"(*Server).readAnthropicMessagesRequest":  (*Server).readAnthropicMessagesRequest,
		"(*Server).prepareServedAnthropicRequest": (*Server).prepareServedAnthropicRequest,
		"repetitionLoopSteer":                     repetitionLoopSteer,
		"agent.ElideStaleReadsWithOutcome":        agent.ElideStaleReadsWithOutcome,
	} {
		if ref == nil {
			t.Fatalf("companion definition %s missing", name)
		}
	}

	if got := fakExtFrom(nil, nil); got != nil {
		t.Fatalf("fakExtFrom(nil, nil) = %+v, want nil (fak key omitted on a turn with no tool activity)", got)
	}
	if anyRepaired(nil) {
		t.Fatal("anyRepaired(nil) = true, want false with no adjudications")
	}
	if anyLivelock(nil) {
		t.Fatal("anyLivelock(nil) = true, want false with no adjudications")
	}
}
