package model

import (
	"fmt"
	"sort"
	"strings"
)

var allKQuantKinds = []kQuantKind{
	kindQ5K, kindQ6K, kindIQ3XXS, kindIQ4XS, kindIQ2XXS, kindIQ2XS,
	kindIQ1S, kindIQ2S, kindIQ1M, kindQ8_0, kindQ4_0, kindQ2K, kindQ3K, kindIQ3S, kindIQ4NL,
}

var metalResidentKQuantKinds = map[kQuantKind]bool{
	kindQ6K: true,
	kindQ2K: true,
}

var hostBoundedKQuantKinds = map[kQuantKind]bool{
	kindQ5K:  true,
	kindQ6K:  true,
	kindQ2K:  true,
	kindQ8_0: true,
	kindQ4_0: true,
}

type QuantKindStat struct {
	Name    string
	Kind    kQuantKind
	Tensors int
	Bytes   int64
}

// QuantDispatchRow records where one retained kind dispatches on the named backend.
type QuantDispatchRow struct {
	Name     string
	Dispatch string
	Tensors  int
	Bytes    int64
}

type QuantDispatchReceipt struct {
	Backend     string
	Bounded     bool
	Rows        []QuantDispatchRow
	Unsupported []QuantKindStat
}

const (
	quantDispatchDevice      = "device"
	quantDispatchCPU         = "cpu"
	quantDispatchUnsupported = "unsupported"
)

func sortQuantKindStats(stats []QuantKindStat) {
	sort.Slice(stats, func(i, j int) bool {
		if stats[i].Bytes != stats[j].Bytes {
			return stats[i].Bytes > stats[j].Bytes
		}
		return stats[i].Name < stats[j].Name
	})
}

func (m *Model) QuantKindCensus() []QuantKindStat {
	if m == nil || len(m.kqw) == 0 {
		return nil
	}
	byKind := map[kQuantKind]*QuantKindStat{}
	for _, qt := range m.kqw {
		if qt == nil {
			continue
		}
		stat := byKind[qt.kind]
		if stat == nil {
			stat = &QuantKindStat{Name: qt.kind.String(), Kind: qt.kind}
			byKind[qt.kind] = stat
		}
		stat.Tensors++
		stat.Bytes += int64(len(qt.raw))
	}
	stats := make([]QuantKindStat, 0, len(byKind))
	for _, stat := range byKind {
		stats = append(stats, *stat)
	}
	sortQuantKindStats(stats)
	return stats
}

func isDeclaredKQuantKind(kind kQuantKind) bool {
	for _, k := range allKQuantKinds {
		if k == kind {
			return true
		}
	}
	return false
}

func QuantKindHasResidentKernel(backend string, kind kQuantKind) bool {
	switch strings.ToLower(strings.TrimSpace(backend)) {
	case "metal":
		return metalResidentKQuantKinds[kind] || hostBoundedKQuantKinds[kind]
	case "cpu":
		return isDeclaredKQuantKind(kind)
	default:
		return false
	}
}

func quantDispatchClass(backend string, kind kQuantKind) string {
	if !isDeclaredKQuantKind(kind) {
		return quantDispatchUnsupported
	}
	switch strings.ToLower(strings.TrimSpace(backend)) {
	case "metal":
		if metalResidentKQuantKinds[kind] {
			return quantDispatchDevice
		}
		if hostBoundedKQuantKinds[kind] {
			return quantDispatchCPU
		}
		return quantDispatchUnsupported
	case "cpu":
		return quantDispatchCPU
	default:
		return quantDispatchUnsupported
	}
}

func (m *Model) QuantCapabilityReceipt(backend string) *QuantDispatchReceipt {
	stats := m.QuantKindCensus()
	receipt := &QuantDispatchReceipt{
		Backend: backend,
		Bounded: true,
		Rows:    make([]QuantDispatchRow, 0, len(stats)),
	}
	for _, stat := range stats {
		class := quantDispatchClass(backend, stat.Kind)
		receipt.Rows = append(receipt.Rows, QuantDispatchRow{
			Name:     stat.Name,
			Dispatch: class,
			Tensors:  stat.Tensors,
			Bytes:    stat.Bytes,
		})
		if class == quantDispatchUnsupported {
			receipt.Bounded = false
			receipt.Unsupported = append(receipt.Unsupported, stat)
		}
	}
	return receipt
}

type LoadQuantCapabilityRefusal struct {
	Backend     string
	Unsupported []QuantKindStat
	Receipt     *QuantDispatchReceipt
}

func (e *LoadQuantCapabilityRefusal) Error() string {
	parts := make([]string, len(e.Unsupported))
	for i, s := range e.Unsupported {
		parts[i] = fmt.Sprintf("%s=%d tensors", s.Name, s.Tensors)
	}
	return fmt.Sprintf("model: refusing load: %d quant kind(s) have no active backend kernel or bounded host route on %s (%s); first turn would hang in CPU dequant (issue #12983)",
		len(e.Unsupported), e.Backend, strings.Join(parts, ", "))
}

func (m *Model) RefuseUnsupportedQuants(backend string) *LoadQuantCapabilityRefusal {
	receipt := m.QuantCapabilityReceipt(backend)
	if receipt.Bounded {
		return nil
	}
	return &LoadQuantCapabilityRefusal{Backend: backend, Unsupported: receipt.Unsupported, Receipt: receipt}
}
