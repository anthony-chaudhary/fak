package enginekit

import (
	"context"
	"fmt"
	"os"
	"sort"
	"strings"
	"sync"
)

const (
	ConfigKernelSlot  = "kernel_slot"
	ConfigKernelEntry = "kernel_entry"
)

// KernelSlotParity is the device-level probe verdict for a staged kernel.
type KernelSlotParity struct {
	Probes     int      `json:"probes"`
	Matched    int      `json:"matched"`
	Passed     bool     `json:"passed"`
	Mode       string   `json:"mode,omitempty"`
	Mismatches []string `json:"mismatches,omitempty"`
}

// StagedKernel is a loaded, parity-checked kernel image that is not yet serving.
type StagedKernel interface {
	Parity() KernelSlotParity
	Digest() string
	Activate() (generation uint64, err error)
	Discard() error
}

// KernelSlotStager loads a compiled kernel image into a live in-process slot.
type KernelSlotStager interface {
	StageKernel(ctx context.Context, image []byte, entry string) (StagedKernel, error)
	DefaultEntry() string
	Disarm() error
}

var (
	kernelSlotsMu sync.RWMutex
	kernelSlots   = map[string]KernelSlotStager{}
)

func RegisterKernelSlot(name string, st KernelSlotStager) {
	kernelSlotsMu.Lock()
	defer kernelSlotsMu.Unlock()
	if st == nil {
		delete(kernelSlots, name)
		return
	}
	kernelSlots[name] = st
}

func LookupKernelSlot(name string) (KernelSlotStager, bool) {
	kernelSlotsMu.RLock()
	defer kernelSlotsMu.RUnlock()
	st, ok := kernelSlots[name]
	return st, ok
}

func KernelSlots() []string {
	kernelSlotsMu.RLock()
	defer kernelSlotsMu.RUnlock()
	out := make([]string, 0, len(kernelSlots))
	for k := range kernelSlots {
		out = append(out, k)
	}
	sort.Strings(out)
	return out
}

func stageKernelSlot(ctx context.Context, comp Component, ptxPath, digest string) (LoadedComponent, error) {
	name := strings.TrimSpace(comp.Config[ConfigKernelSlot])
	st, ok := LookupKernelSlot(name)
	if !ok {
		return LoadedComponent{}, &Error{Code: CodeUnsupported, Op: "kernel.slot", Err: fmt.Errorf("kernel slot %q is not registered (registered: %v)", name, KernelSlots())}
	}
	entry := strings.TrimSpace(comp.Config[ConfigKernelEntry])
	if entry == "" {
		entry = st.DefaultEntry()
		comp.Config[ConfigKernelEntry] = entry
	}
	image, err := os.ReadFile(ptxPath)
	if err != nil {
		return LoadedComponent{}, &Error{Code: CodeInvalid, Op: "kernel.slot", Err: err}
	}
	staged, err := st.StageKernel(ctx, image, entry)
	if err != nil {
		return LoadedComponent{}, &Error{Code: CodeInvalid, Op: "kernel.slot", Err: err}
	}
	p := staged.Parity()
	report := &ParityReport{Checked: true, Passed: p.Passed, CandidateDigest: staged.Digest(), KernelProbes: p.Probes, KernelMatched: p.Matched}
	if !p.Passed {
		report.MaxDiff = 1.0
		report.Reason = fmt.Sprintf("kernel slot %s parity %d/%d probes matched (%s)", name, p.Matched, p.Probes, p.Mode)
		if len(p.Mismatches) > 0 {
			report.Reason += ": " + p.Mismatches[0]
		}
	}
	report.PopulateAssessments()
	return LoadedComponent{
		Component:      comp,
		ArtifactDigest: digest,
		KernelParity:   report,
		SlotName:       name,
		Commit: func() error {
			_, err := staged.Activate()
			return err
		},
		Rollback: st.Disarm,
		Close:    staged.Discard,
	}, nil
}
