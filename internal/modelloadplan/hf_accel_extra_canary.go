// SPDX-License-Identifier: Apache-2.0

package modelloadplan

import (
	"errors"
	"fmt"
)

// ErrCanaryPreflight marks a failed pre-launch canary check before spawning workers.
var ErrCanaryPreflight = errors.New("modelloadplan: canary preflight failed")

// ErrSilentlyWrongConfig marks a parallelism/layer combination that would produce silent wrongness.
var ErrSilentlyWrongConfig = errors.New("modelloadplan: configuration would produce silent wrongness")

// CanaryPreflightSpec describes the cheap environment and capability checks to run before N workers launch.
type CanaryPreflightSpec struct {
	WorkerCount   int
	BannedModules []string
	LoadedModules []string
	Probe         func() error
}

// RunCanaryPreflight verifies banned modules are absent and executes a single cheap canary probe
// before launching WorkerCount real workers.
func RunCanaryPreflight(spec CanaryPreflightSpec) error {
	if spec.WorkerCount <= 0 {
		return fmt.Errorf("%w: worker count %d must be > 0", ErrCanaryPreflight, spec.WorkerCount)
	}
	banned := make(map[string]struct{}, len(spec.BannedModules))
	for _, m := range spec.BannedModules {
		if m != "" {
			banned[m] = struct{}{}
		}
	}
	for _, m := range spec.LoadedModules {
		if _, bad := banned[m]; bad {
			return fmt.Errorf("%w: banned module %q already loaded before launch", ErrCanaryPreflight, m)
		}
	}
	if spec.Probe == nil {
		return fmt.Errorf("%w: canary probe is required", ErrCanaryPreflight)
	}
	if err := spec.Probe(); err != nil {
		return fmt.Errorf("%w: probe error: %v", ErrCanaryPreflight, err)
	}
	return nil
}

// ParallelismGuardConfig captures model/parallelism flags that must fail loudly if incompatible.
type ParallelismGuardConfig struct {
	SequenceParallel bool
	HasRecurrent     bool
	ContextParallel  bool
	DropsCausalMask  bool
}

// ValidateParallelismConfig refuses configurations that would silently corrupt activations or masks.
func ValidateParallelismConfig(cfg ParallelismGuardConfig) error {
	if cfg.SequenceParallel && cfg.HasRecurrent {
		return fmt.Errorf("%w: recurrent layers cannot run under sequence parallelism", ErrSilentlyWrongConfig)
	}
	if cfg.ContextParallel && cfg.DropsCausalMask {
		return fmt.Errorf("%w: context parallelism cannot drop causal attention masks", ErrSilentlyWrongConfig)
	}
	return nil
}
