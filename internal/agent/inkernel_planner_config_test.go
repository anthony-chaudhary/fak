package agent

import (
	"errors"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/model"
)

func TestRadixCPUBytesMalformedReturnsValidationErrorInsteadOfPanic(t *testing.T) {
	t.Setenv("FAK_INKERNEL_RADIX", "on")
	cfg := model.Config{
		VocabSize:             64,
		HiddenSize:            16,
		NumLayers:             1,
		NumHeads:              2,
		NumKVHeads:            2,
		MaxPositionEmbeddings: 128,
		BlockTopology:         model.PreNorm,
	}
	m := model.NewSynthetic(cfg)

	for _, bad := range []string{"not-a-number", "-128", "12MB"} {
		t.Run("env="+bad, func(t *testing.T) {
			t.Setenv("FAK_INKERNEL_RADIX_CPU_BYTES", bad)
			p := NewInKernelPlannerWithConfig(m, nil, "bad-cpu-bytes", false, nil, false, InKernelPlannerConfig{})
			if p == nil {
				t.Fatal("expected non-nil planner")
			}
			defer p.Close()
			if err := p.RadixConfigError(); !errors.Is(err, ErrInKernelRadixCPUBytes) {
				t.Fatalf("RadixConfigError = %v, want ErrInKernelRadixCPUBytes", err)
			}
			if got := p.RuntimeConfig().CPUCacheBytes; got != 0 {
				t.Fatalf("fallback CPUCacheBytes = %d, want 0", got)
			}
		})
	}

	t.Setenv("FAK_INKERNEL_RADIX_CPU_BYTES", "4096")
	okPlanner := NewInKernelPlannerWithConfig(m, nil, "ok-cpu-bytes", false, nil, false, InKernelPlannerConfig{})
	defer okPlanner.Close()
	if err := okPlanner.RadixConfigError(); err != nil {
		t.Fatalf("unexpected RadixConfigError on valid env: %v", err)
	}
	if got := okPlanner.RuntimeConfig().CPUCacheBytes; got != 4096 {
		t.Fatalf("CPUCacheBytes = %d, want 4096", got)
	}
}
