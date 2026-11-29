package radixkv

import (
	"errors"
	"testing"
)

func TestSlotstreamWave3AntiRegressionGate(t *testing.T) {
	if err := ValidateCommandPacing(CommandPacingPolicy{CommitEveryNOps: 4}); err != nil {
		t.Fatalf("valid pacing rejected: %v", err)
	}
	if err := ValidateCommandPacing(CommandPacingPolicy{HostSpinWait: true}); !errors.Is(err, ErrAntiRegressHostSpinWait) {
		t.Fatalf("expected ErrAntiRegressHostSpinWait, got %v", err)
	}
	if err := ValidateCommandPacing(CommandPacingPolicy{CommitEveryNOps: 10}); !errors.Is(err, ErrAntiRegressTenOpCommitBatch) {
		t.Fatalf("expected ErrAntiRegressTenOpCommitBatch, got %v", err)
	}
	if err := ValidateCommandPacing(CommandPacingPolicy{KeepAliveDutyGapUsec: 200}); !errors.Is(err, ErrAntiRegressDutyCycledKeepAlive) {
		t.Fatalf("expected ErrAntiRegressDutyCycledKeepAlive, got %v", err)
	}
}
