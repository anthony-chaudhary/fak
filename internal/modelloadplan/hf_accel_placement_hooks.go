// SPDX-License-Identifier: Apache-2.0

package modelloadplan

import (
	"errors"
	"fmt"
)

// PlacementHook wraps pre-forward and post-forward residency transitions for a module unit.
type PlacementHook interface {
	Name() string
	PreForward(unit string) error
	PostForward(unit string) error
}

// SequentialPlacementHook composes multiple PlacementHooks in forward order on PreForward
// and reverse order on PostForward without entangling individual policies.
type SequentialPlacementHook struct {
	hooks []PlacementHook
}

// NewSequentialPlacementHook builds a composable hook chain, skipping nil entries.
func NewSequentialPlacementHook(hooks ...PlacementHook) *SequentialPlacementHook {
	out := make([]PlacementHook, 0, len(hooks))
	for _, h := range hooks {
		if h != nil {
			out = append(out, h)
		}
	}
	return &SequentialPlacementHook{hooks: out}
}

// Name returns the composite hook identifier.
func (s *SequentialPlacementHook) Name() string { return "sequential" }

// PreForward invokes each hook in registration order.
func (s *SequentialPlacementHook) PreForward(unit string) error {
	for _, h := range s.hooks {
		if err := h.PreForward(unit); err != nil {
			return err
		}
	}
	return nil
}

// PostForward invokes each hook in reverse order so nested onload/offload pairs unwind cleanly.
func (s *SequentialPlacementHook) PostForward(unit string) error {
	for i := len(s.hooks) - 1; i >= 0; i-- {
		if err := s.hooks[i].PostForward(unit); err != nil {
			return err
		}
	}
	return nil
}

// OnloadOffloadBookkeeper tracks original device residency before per-forward onload so
// session teardown restores every unit to its original tier.
type OnloadOffloadBookkeeper struct {
	execTier    string
	original    map[string]string
	current     map[string]string
	transitions []string
}

// NewOnloadOffloadBookkeeper creates a bookkeeper that onloads units onto execTier
// for execution and restores them on PostForward and Teardown.
func NewOnloadOffloadBookkeeper(execTier string, initial map[string]string) (*OnloadOffloadBookkeeper, error) {
	if execTier == "" {
		return nil, errors.New("modelloadplan: exec tier is required")
	}
	orig := make(map[string]string, len(initial))
	curr := make(map[string]string, len(initial))
	for k, v := range initial {
		orig[k] = v
		curr[k] = v
	}
	return &OnloadOffloadBookkeeper{
		execTier: execTier,
		original: orig,
		current:  curr,
	}, nil
}

// Name identifies the onload/offload placement hook.
func (b *OnloadOffloadBookkeeper) Name() string { return "onload_offload" }

// PreForward moves unit to execTier if it is not already resident there.
func (b *OnloadOffloadBookkeeper) PreForward(unit string) error {
	tier, ok := b.current[unit]
	if !ok {
		return fmt.Errorf("modelloadplan: unknown unit %q", unit)
	}
	if tier != b.execTier {
		b.current[unit] = b.execTier
		b.transitions = append(b.transitions, unit+":"+tier+"->"+b.execTier)
	}
	return nil
}

// PostForward offloads unit back to its recorded original tier.
func (b *OnloadOffloadBookkeeper) PostForward(unit string) error {
	orig, ok := b.original[unit]
	if !ok {
		return fmt.Errorf("modelloadplan: unknown unit %q", unit)
	}
	if curr := b.current[unit]; curr != orig {
		b.current[unit] = orig
		b.transitions = append(b.transitions, unit+":"+curr+"->"+orig)
	}
	return nil
}

// Teardown restores all units to their original tiers and returns the count restored.
func (b *OnloadOffloadBookkeeper) Teardown() int {
	restored := 0
	for unit, orig := range b.original {
		if curr := b.current[unit]; curr != orig {
			b.current[unit] = orig
			b.transitions = append(b.transitions, unit+":"+curr+"->"+orig)
			restored++
		}
	}
	return restored
}

// CurrentTier returns the tracked residency tier for unit.
func (b *OnloadOffloadBookkeeper) CurrentTier(unit string) (string, bool) {
	v, ok := b.current[unit]
	return v, ok
}

// Transitions returns a copy of the recorded tier transition log.
func (b *OnloadOffloadBookkeeper) Transitions() []string {
	out := make([]string, len(b.transitions))
	copy(out, b.transitions)
	return out
}
