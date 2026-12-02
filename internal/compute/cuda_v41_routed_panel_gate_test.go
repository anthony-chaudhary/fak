//go:build cuda && cgo && fak_cuda_v41_routed_mmid

package compute

import (
	"os"
	"testing"
)

// Gate checks that need no device. Every probe must refuse before any device call:
// the env gate first, then the capture/state check inside cudaV41MMIDState.
func TestV41RoutedPanelSupportsRefusesWithoutEnvOrDevice(t *testing.T) {
	gate, up := v41PanelF32(8, 16), v41PanelF32(8, 16)
	probe := func(c *cudaBackend) bool {
		return c.SupportsV41RoutedSwiGLUPanelChunk(gate, up, 0, 2) ||
			c.SupportsV41RoutedSwiGLUPanelRow(gate, up, 0) ||
			c.SupportsV41RoutedDownPanelChunk(gate, 0, 2) ||
			c.SupportsV41RoutedDownPanelRow(gate, 0)
	}
	t.Setenv("FAK_CUDA_V41_GROUPED_UNION", "")
	os.Unsetenv("FAK_CUDA_V41_GROUPED_UNION")
	if probe(&cudaBackend{}) {
		t.Fatal("unset env admitted a panel op")
	}
	for _, val := range []string{"", "off", "1", "true", "ON"} {
		t.Setenv("FAK_CUDA_V41_GROUPED_UNION", val)
		if probe(&cudaBackend{}) {
			t.Fatalf("env %q admitted a panel op; only \"on\" may", val)
		}
	}
	var nilBackend *cudaBackend
	t.Setenv("FAK_CUDA_V41_GROUPED_UNION", "on")
	if nilBackend.SupportsV41RoutedSwiGLUPanelRow(gate, up, 0) {
		t.Fatal("nil backend admitted a panel op")
	}
	// Env on, but capturing: the state check refuses before any launch.
	if probe(&cudaBackend{capturing: true}) {
		t.Fatal("capturing backend admitted a panel op with the env on and no device")
	}
}
