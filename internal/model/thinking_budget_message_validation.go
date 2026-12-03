package model

import (
	"fmt"
	"os"
	"strings"
	"unicode/utf8"
)

// EnvHalogenThinkingBudgetMessage names the environment variable carrying the
// thinking-budget exhaustion message.
const EnvHalogenThinkingBudgetMessage = "HALOGEN_THINKING_BUDGET_MESSAGE"

const defaultMaxThinkingBudgetMessageBytes = 4096

// ThinkingBudgetConfig describes the thinking-budget message startup check.
type ThinkingBudgetConfig struct {
	Enabled  bool
	Message  string
	MaxBytes int
}

// ValidateThinkingBudgetMessage validates the configured thinking-budget
// message. When Enabled is false, validation succeeds. When Enabled is true,
// an empty, whitespace-only, non-UTF-8, control-character-containing, or
// oversized message is refused.
func ValidateThinkingBudgetMessage(cfg ThinkingBudgetConfig) error {
	if !cfg.Enabled {
		return nil
	}
	if strings.TrimSpace(cfg.Message) == "" {
		return fmt.Errorf("startup refused: %s must not be empty when thinking budget is enabled", EnvHalogenThinkingBudgetMessage)
	}
	if !utf8.ValidString(cfg.Message) {
		return fmt.Errorf("startup refused: %s must be valid UTF-8", EnvHalogenThinkingBudgetMessage)
	}
	maxBytes := cfg.MaxBytes
	if maxBytes <= 0 {
		maxBytes = defaultMaxThinkingBudgetMessageBytes
	}
	if len(cfg.Message) > maxBytes {
		return fmt.Errorf("startup refused: %s exceeds max length (%d > %d bytes)", EnvHalogenThinkingBudgetMessage, len(cfg.Message), maxBytes)
	}
	for i := 0; i < len(cfg.Message); i++ {
		b := cfg.Message[i]
		if b < 0x20 && b != '\n' && b != '\r' && b != '\t' || b == 0x7f {
			return fmt.Errorf("startup refused: %s contains invalid control character 0x%02x", EnvHalogenThinkingBudgetMessage, b)
		}
	}
	return nil
}

// ValidateThinkingBudgetEnv reads HALOGEN_THINKING_BUDGET_MESSAGE from getenv
// (or os.Getenv when nil) and refuses startup if enabled with an empty or
// invalid message.
func ValidateThinkingBudgetEnv(enabled bool, getenv func(string) string) (string, error) {
	if getenv == nil {
		getenv = os.Getenv
	}
	msg := getenv(EnvHalogenThinkingBudgetMessage)
	if err := ValidateThinkingBudgetMessage(ThinkingBudgetConfig{
		Enabled: enabled,
		Message: msg,
	}); err != nil {
		return "", err
	}
	return msg, nil
}
