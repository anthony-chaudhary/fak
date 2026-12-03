package model

import (
	"strings"
	"testing"
)

func TestValidateThinkingBudgetEnv(t *testing.T) {
	t.Run("disabled allows empty message", func(t *testing.T) {
		msg, err := ValidateThinkingBudgetEnv(false, func(string) string { return "" })
		if err != nil {
			t.Fatalf("unexpected error when disabled: %v", err)
		}
		if msg != "" {
			t.Fatalf("expected empty msg, got %q", msg)
		}
	})

	t.Run("enabled rejects empty or whitespace message", func(t *testing.T) {
		for _, empty := range []string{"", "   ", "\n\t"} {
			if _, err := ValidateThinkingBudgetEnv(true, func(string) string { return empty }); err == nil {
				t.Fatalf("expected error for %q", empty)
			}
		}
	})

	t.Run("enabled rejects control chars and invalid UTF-8", func(t *testing.T) {
		for _, invalid := range []string{"hello\x00world", "bad\x07bell", string([]byte{0xff, 0xfe})} {
			if _, err := ValidateThinkingBudgetEnv(true, func(string) string { return invalid }); err == nil {
				t.Fatalf("expected error for invalid message %q", invalid)
			}
		}
	})

	t.Run("enabled rejects oversized message", func(t *testing.T) {
		oversized := strings.Repeat("a", defaultMaxThinkingBudgetMessageBytes+1)
		if _, err := ValidateThinkingBudgetEnv(true, func(string) string { return oversized }); err == nil {
			t.Fatalf("expected error for oversized message")
		}
	})

	t.Run("enabled accepts valid message", func(t *testing.T) {
		want := "Thinking budget reached; please summarize your final answer."
		got, err := ValidateThinkingBudgetEnv(true, func(k string) string {
			if k == EnvHalogenThinkingBudgetMessage {
				return want
			}
			return ""
		})
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}
		if got != want {
			t.Fatalf("got %q, want %q", got, want)
		}
	})
}
