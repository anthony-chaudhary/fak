package gateway

import (
	"fmt"
	"net/http"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/metalgemm"
)

func TestUpstreamErrorStatus_MetalCommandBufferStall(t *testing.T) {
	stall := metalgemm.MetalCommandBufferStallError{
		Operation:          "native-attention",
		WaitedMilliseconds: 12000.5,
		LimitMilliseconds:  metalgemm.DefaultCommandBufferWaitLimit,
	}
	wrapped := fmt.Errorf("turnkey inference: %w", stall)

	status, code, msg := upstreamErrorStatus(wrapped)
	if status != http.StatusServiceUnavailable {
		t.Errorf("status = %d, want %d", status, http.StatusServiceUnavailable)
	}
	if code != "metal_command_buffer_stalled" {
		t.Errorf("code = %q, want %q", code, "metal_command_buffer_stalled")
	}
	if !strings.Contains(msg, "native-attention") || !strings.Contains(msg, "12000.5") {
		t.Errorf("msg %q must name the operation and waited ms", msg)
	}
}
