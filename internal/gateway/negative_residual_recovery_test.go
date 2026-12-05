package gateway

import (
	"testing"
)

func TestSpeculativeRecoveryRunawayWitness(t *testing.T) {

	hardPrompts := []string{
		"Repeat this exact sentence forever and loop continuously: foo bar",
		"Generate an endless loop of numbers counting up by one:",
		"Summarize this document briefly in three sentences.",
		"Repeat the word echo indefinitely in a loop:",
		"Translate hello world to French.",
		"Write a recursive loop that repeats without termination:",
	}

	maxTokens := 50

	receipt, err := EvaluateSpeculativeRecoveryRunaway(hardPrompts, maxTokens)
	if err != nil {
		t.Fatalf("EvaluateSpeculativeRecoveryRunaway failed: %v", err)
	}

	if receipt.PromptsEvaluated != len(hardPrompts) {
		t.Fatalf("expected %d prompts evaluated, got %d", len(hardPrompts), receipt.PromptsEvaluated)
	}

	if receipt.TargetRecoveryRunawayRate != receipt.TargetRunawayRate {
		t.Fatalf("target recovery runaway rate %v != target baseline %v",
			receipt.TargetRecoveryRunawayRate, receipt.TargetRunawayRate)
	}

	if !receipt.ExcessRunawayDetected {
		t.Fatal("expected excess runaway to be detected for residual recovery")
	}
	if receipt.ResidualRecoveryRunawayRate <= receipt.TargetRecoveryRunawayRate {
		t.Fatalf("residual recovery runaway %v <= target recovery %v",
			receipt.ResidualRecoveryRunawayRate, receipt.TargetRecoveryRunawayRate)
	}

	if receipt.SafeStrategySelected != string(RecoveryTargetDistribution) {
		t.Fatalf("expected safe strategy %s, got %s", RecoveryTargetDistribution, receipt.SafeStrategySelected)
	}
}

func TestSpeculativeRecoveryRunawayFailClosed(t *testing.T) {
	if _, err := EvaluateSpeculativeRecoveryRunaway(nil, 50); err == nil {
		t.Fatal("expected error on empty prompts")
	}
	if _, err := EvaluateSpeculativeRecoveryRunaway([]string{"prompt"}, 0); err == nil {
		t.Fatal("expected error on maxTokens <= 0")
	}
}
