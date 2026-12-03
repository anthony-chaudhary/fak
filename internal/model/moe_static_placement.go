package model

import (
	"bufio"
	"errors"
	"fmt"
	"io"
	"os"
	"sort"
	"strconv"
	"strings"
)

// moe_static_placement.go: model-agnostic static hybrid placement planner for MoE models.
// Mode is gated by FAK_MOE_STATIC_PLACEMENT=1 (or legacy FAK_V41_STATIC_PLACEMENT=1);
// default-off keeps the greedy/demand path unchanged.
//
// The planner is pure: it takes measured per-layer routed bytes plus the VRAM budget and
// returns which whole MoE layers live on device and which stay host-resident. Non-routed
// tensors (attention, norms, shared experts, token embedding, output head) are always
// device-resident and are charged to the budget first. Fail-closed: if the non-routed set
// plus the KV/workspace reserve does not fit, planning refuses instead of spilling.

const (
	// MoEStaticPlacementEnvVar gates the static placement mode for any MoE model.
	MoEStaticPlacementEnvVar = "FAK_MOE_STATIC_PLACEMENT"
	// MoEStaticPlacementLegacyEnvVar is the legacy DS4.1 alias for MoEStaticPlacementEnvVar.
	MoEStaticPlacementLegacyEnvVar = "FAK_V41_STATIC_PLACEMENT"
)

// ErrMoEStaticPlacement marks every refusal from the static placement planner.
var ErrMoEStaticPlacement = errors.New("model: moe static placement refused")

// moeEnvString returns the trimmed value of primary if set and non-empty, otherwise legacy.
func moeEnvString(primary, legacy string) string {
	if v, ok := os.LookupEnv(primary); ok {
		if trimmed := strings.TrimSpace(v); trimmed != "" {
			return trimmed
		}
	}
	if legacy == "" {
		return ""
	}
	return strings.TrimSpace(os.Getenv(legacy))
}

// moeEnvIsOne reports whether primary (or legacy fallback when primary is unset/empty) is "1".
func moeEnvIsOne(primary, legacy string) bool {
	return moeEnvString(primary, legacy) == "1"
}

// MoEStaticPlacementEnabled reports whether FAK_MOE_STATIC_PLACEMENT=1 (or legacy
// FAK_V41_STATIC_PLACEMENT=1) is set.
func MoEStaticPlacementEnabled() bool {
	return moeEnvIsOne(MoEStaticPlacementEnvVar, MoEStaticPlacementLegacyEnvVar)
}

// MoEStaticLayerBytes is the measured routed-expert byte total of one MoE layer.
type MoEStaticLayerBytes struct {
	Layer int
	Bytes int64
}

// MoEStaticPlacementInput is everything the planner needs, all in bytes.
type MoEStaticPlacementInput struct {
	Layers         []MoEStaticLayerBytes
	NonRoutedBytes int64
	FreeVRAMBytes  int64
	// ReserveBytes is the KV-cache and workspace reserve kept free of routed weights.
	ReserveBytes int64
}

// MoEStaticPlacementOutcome is the planner output. Layer slices are ascending.
type MoEStaticPlacementOutcome struct {
	DeviceLayers      []int
	HostLayers        []int
	DeviceRoutedBytes int64
	HostRoutedBytes   int64
	NonRoutedBytes    int64
	DeviceBudgetBytes int64
}

// PlanMoEStaticPlacement assigns whole routed layers to device in ascending layer
// order while they fit the remaining budget (free - non-routed - reserve). A layer
// that does not fit is host-resident and the scan continues, so smaller later
// layers can still use leftover VRAM. The result is deterministic for a given input.
func PlanMoEStaticPlacement(in MoEStaticPlacementInput) (MoEStaticPlacementOutcome, error) {
	if in.NonRoutedBytes < 0 || in.FreeVRAMBytes < 0 || in.ReserveBytes < 0 {
		return MoEStaticPlacementOutcome{}, fmt.Errorf("%w: negative byte input", ErrMoEStaticPlacement)
	}
	budget := in.FreeVRAMBytes - in.NonRoutedBytes - in.ReserveBytes
	if budget < 0 {
		return MoEStaticPlacementOutcome{}, fmt.Errorf("%w: non-routed %d + reserve %d exceed free VRAM %d",
			ErrMoEStaticPlacement, in.NonRoutedBytes, in.ReserveBytes, in.FreeVRAMBytes)
	}
	layers := append([]MoEStaticLayerBytes(nil), in.Layers...)
	sort.Slice(layers, func(i, j int) bool { return layers[i].Layer < layers[j].Layer })
	plan := MoEStaticPlacementOutcome{NonRoutedBytes: in.NonRoutedBytes, DeviceBudgetBytes: budget}
	seen := make(map[int]bool, len(layers))
	remaining := budget
	for _, l := range layers {
		if l.Bytes < 0 {
			return MoEStaticPlacementOutcome{}, fmt.Errorf("%w: layer %d has negative bytes", ErrMoEStaticPlacement, l.Layer)
		}
		if seen[l.Layer] {
			return MoEStaticPlacementOutcome{}, fmt.Errorf("%w: duplicate layer %d", ErrMoEStaticPlacement, l.Layer)
		}
		seen[l.Layer] = true
		if l.Bytes <= remaining {
			plan.DeviceLayers = append(plan.DeviceLayers, l.Layer)
			plan.DeviceRoutedBytes += l.Bytes
			remaining -= l.Bytes
			continue
		}
		plan.HostLayers = append(plan.HostLayers, l.Layer)
		plan.HostRoutedBytes += l.Bytes
	}
	return plan, nil
}

// MoEHotExpert is one (layer, expert) routing-frequency record.
type MoEHotExpert struct {
	Layer  int
	Expert int
	Count  int64
}

// ParseMoEHotExperts reads a routing-frequency file with one "layer<TAB>expert<TAB>count"
// record per line (whitespace also accepted). Blank lines and '#' comments are skipped,
// and a single non-numeric header line is tolerated. Negative values are refused.
func ParseMoEHotExperts(r io.Reader) ([]MoEHotExpert, error) {
	var out []MoEHotExpert
	sc := bufio.NewScanner(r)
	lineNo := 0
	for sc.Scan() {
		lineNo++
		line := strings.TrimSpace(sc.Text())
		if line == "" || strings.HasPrefix(line, "#") {
			continue
		}
		fields := strings.Fields(line)
		if len(fields) != 3 {
			return nil, fmt.Errorf("%w: line %d: want 3 fields, got %d", ErrMoEStaticPlacement, lineNo, len(fields))
		}
		layer, errL := strconv.Atoi(fields[0])
		expert, errE := strconv.Atoi(fields[1])
		count, errC := strconv.ParseInt(fields[2], 10, 64)
		if errL != nil || errE != nil || errC != nil {
			if lineNo == 1 {
				continue // header row
			}
			return nil, fmt.Errorf("%w: line %d: non-numeric record", ErrMoEStaticPlacement, lineNo)
		}
		if layer < 0 || expert < 0 || count < 0 {
			return nil, fmt.Errorf("%w: line %d: negative field", ErrMoEStaticPlacement, lineNo)
		}
		out = append(out, MoEHotExpert{Layer: layer, Expert: expert, Count: count})
	}
	if err := sc.Err(); err != nil {
		return nil, err
	}
	return out, nil
}

// PlanMoEHotExperts pins the hottest (layer, expert) records that live on host layers
// into leftover VRAM. perExpertBytes maps a layer to the bytes of one expert in it;
// records whose layer is device-resident or missing from the map are skipped. Ordering
// is by Count descending, then layer and expert ascending, so the result is deterministic.
func PlanMoEHotExperts(hot []MoEHotExpert, hostLayers []int, perExpertBytes map[int]int64, leftoverBytes int64) []MoEHotExpert {
	if leftoverBytes <= 0 || len(hot) == 0 {
		return nil
	}
	host := make(map[int]bool, len(hostLayers))
	for _, l := range hostLayers {
		host[l] = true
	}
	cands := make([]MoEHotExpert, 0, len(hot))
	seen := make(map[[2]int]bool, len(hot))
	for _, h := range hot {
		key := [2]int{h.Layer, h.Expert}
		if !host[h.Layer] || seen[key] {
			continue
		}
		if b, ok := perExpertBytes[h.Layer]; !ok || b <= 0 {
			continue
		}
		seen[key] = true
		cands = append(cands, h)
	}
	sort.Slice(cands, func(i, j int) bool {
		if cands[i].Count != cands[j].Count {
			return cands[i].Count > cands[j].Count
		}
		if cands[i].Layer != cands[j].Layer {
			return cands[i].Layer < cands[j].Layer
		}
		return cands[i].Expert < cands[j].Expert
	})
	var pinned []MoEHotExpert
	remaining := leftoverBytes
	for _, c := range cands {
		b := perExpertBytes[c.Layer]
		if b > remaining {
			continue
		}
		pinned = append(pinned, c)
		remaining -= b
	}
	return pinned
}
