package gateway

import (
	"context"
	"fmt"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/agent"
	"github.com/anthony-chaudhary/fak/internal/model"
)

func TestGatewayPlannerWiresMultiStrategyDrafterAndEmitsStrategyReceipt(t *testing.T) {
	t.Setenv("FAK_SPECULATIVE", "")
	t.Setenv("SPECULATIVE", "")

	cfg := gatewayNGramEligibleConfig()
	cfg.SpeculativeMode = "adaptive"

	var logs []string
	logf := func(format string, args ...any) {
		logs = append(logs, fmt.Sprintf(format, args...))
	}

	planner := newInKernelChatPlanner(cfg, "qwen38-vulkan", logf).(*agent.InKernelPlanner)
	engine := planner.SpeculativeEngine()
	if engine == nil || engine.PrimaryGenerator() == nil {
		t.Fatal("adaptive mode did not install a speculative engine and primary generator")
	}

	drafter, ok := engine.PrimaryGenerator().(*model.MultiStrategyDrafter)
	if !ok {
		t.Fatalf("primary generator type = %T, want *model.MultiStrategyDrafter", engine.PrimaryGenerator())
	}
	if drafter.Name() != "multi_strategy" {
		t.Fatalf("generator name = %q, want multi_strategy", drafter.Name())
	}

	joinedLogs := strings.Join(logs, "\n")
	if !strings.Contains(joinedLogs, "proposer=multi_strategy") || !strings.Contains(joinedLogs, "strategy=") {
		t.Fatalf("expected strategy receipt log, got: %q", joinedLogs)
	}

	scope := model.SuffixScope{TenantID: "gw-tenant", SessionID: "gw-session"}
	ctx := model.WithSuffixScope(context.Background(), scope)

	coldProp, err := drafter.Propose(ctx, []int{11, 12, 13, 14}, 6)
	if err != nil {
		t.Fatalf("cold Propose error: %v", err)
	}
	if coldProp.Metadata["strategy"] != string(model.SpecStrategyNone) {
		t.Fatalf("cold receipt strategy = %v, want none", coldProp.Metadata["strategy"])
	}

	drafter.Ingest(scope, []int{11, 12, 13, 14, 31, 32, 33, 34, 35})
	warmProp, err := drafter.Propose(ctx, []int{11, 12, 13, 14}, 6)
	if err != nil {
		t.Fatalf("warm Propose error: %v", err)
	}
	if warmProp.Metadata["strategy"] != string(model.SpecStrategySuffix) {
		t.Fatalf("warm receipt strategy = %v, want suffix (meta=%v)", warmProp.Metadata["strategy"], warmProp.Metadata)
	}
	if len(warmProp.Tokens) == 0 || warmProp.Tokens[0] != 31 {
		t.Fatalf("warm suffix tokens = %v, want leading 31", warmProp.Tokens)
	}

	tel := drafter.Telemetry()
	if tel.ActiveStrategy != model.SpecStrategySuffix {
		t.Fatalf("telemetry active strategy = %q, want suffix", tel.ActiveStrategy)
	}
	if tel.RoundsByStrategy[model.SpecStrategySuffix] != 1 || tel.RoundsByStrategy[model.SpecStrategyNone] != 1 {
		t.Fatalf("unexpected telemetry rounds: %+v", tel.RoundsByStrategy)
	}
	if tel.SuffixBytesUsed <= 0 {
		t.Fatalf("expected SuffixBytesUsed > 0, got %d", tel.SuffixBytesUsed)
	}
}
