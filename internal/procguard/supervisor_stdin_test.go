package procguard

import (
	"context"
	"os/exec"
	"strings"
	"testing"
)

// fak-test:runtime fast est=100ms lane=default
func TestConfigureCommandLeavesNilStdinWithoutHandleLeak(t *testing.T) {
	sup := NewProcessSupervisor()
	t.Cleanup(func() { _ = sup.Close() })

	for i := 0; i < 64; i++ {
		cmd := exec.CommandContext(context.Background(), "echo", "ok")
		sup.ConfigureCommand(cmd, "sess-nil-stdin")
		if cmd.Stdin != nil {
			t.Fatalf("iteration %d: expected cmd.Stdin == nil, got %T", i, cmd.Stdin)
		}
		if cmd.Cancel == nil {
			t.Fatalf("iteration %d: expected cmd.Cancel to be wired for CommandContext", i)
		}
	}

	custom := strings.NewReader("payload")
	cmd := exec.Command("echo", "ok")
	cmd.Stdin = custom
	sup.ConfigureCommand(cmd, "sess-custom-stdin")
	if cmd.Stdin != custom {
		t.Fatalf("expected caller-supplied cmd.Stdin to be preserved")
	}
}
