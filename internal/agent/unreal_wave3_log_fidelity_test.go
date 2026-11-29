package agent

import (
	"errors"
	"testing"
)

func TestUnrealWave3LogEqualsExecution(t *testing.T) {
	logBytes := []byte("{\"message_id\":\"m1\",\"seq\":1,\"body\":\"a\"}\n{\"message_id\":\"m2\",\"seq\":2,\"body\":\"b\"}\n")
	entries, err := VerifyUnrealLogEqualsExecution(logBytes, logBytes, 0)
	if err != nil || len(entries) != 2 {
		t.Fatalf("expected 2 valid entries, got %d err=%v", len(entries), err)
	}

	if _, err := VerifyUnrealLogEqualsExecution(logBytes, []byte("different"), 0); !errors.Is(err, ErrLogStreamMismatch) {
		t.Fatalf("expected ErrLogStreamMismatch, got %v", err)
	}

	if _, err := VerifyUnrealLogEqualsExecution(logBytes, logBytes, len(logBytes)+1); !errors.Is(err, ErrLogShrunkOnResume) {
		t.Fatalf("expected ErrLogShrunkOnResume, got %v", err)
	}

	dupBytes := []byte("{\"message_id\":\"m1\",\"seq\":1,\"body\":\"a\"}\n{\"message_id\":\"m1\",\"seq\":2,\"body\":\"b\"}\n")
	if _, err := VerifyUnrealLogEqualsExecution(dupBytes, dupBytes, 0); !errors.Is(err, ErrDuplicateMessageID) {
		t.Fatalf("expected ErrDuplicateMessageID, got %v", err)
	}
}
