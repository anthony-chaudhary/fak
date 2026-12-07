package agent

import (
	"errors"
	"fmt"
	"io"
	"testing"
)

// terminalTestError stands in for a refusal decided before the request is sent.
type terminalTestError struct{}

func (terminalTestError) Error() string       { return "terminal test refusal" }
func (terminalTestError) TerminalRetry() bool { return true }

// TestClassifyDoErrorTerminalRefusalIsNotRetried pins that a terminal refusal comes back
// unchanged from classifyDoError (so the caller returns it at once) and is not recorded as a
// transport glitch that would be retried on backoff.
func TestClassifyDoErrorTerminalRefusalIsNotRetried(t *testing.T) {
	refusal := fmt.Errorf("wrapped: %w", terminalTestError{})
	var rs retryState
	got := classifyDoError(refusal, &rs)
	if got == nil {
		t.Fatal("classifyDoError(terminal refusal) = nil; want the refusal returned so it is not retried")
	}
	if !errors.Is(got, refusal) && got != refusal {
		t.Fatalf("classifyDoError(terminal refusal) = %v; want the refusal unchanged", got)
	}
	var terminal TerminalRetryError
	if !errors.As(got, &terminal) {
		t.Fatalf("classifyDoError(terminal refusal) = %T; want the typed refusal preserved", got)
	}
}

// TestClassifyDoErrorTransientStillRetries keeps the retry path for an ordinary glitch.
func TestClassifyDoErrorTransientStillRetries(t *testing.T) {
	var rs retryState
	if got := classifyDoError(io.ErrUnexpectedEOF, &rs); got != nil && terminalRetryError(got) {
		t.Fatalf("transient glitch classified as terminal: %v", got)
	}
	if terminalRetryError(io.ErrUnexpectedEOF) {
		t.Fatal("plain transport error must not be terminal")
	}
}
