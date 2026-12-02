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

// v41_static_placement.go: static hybrid placement planner for DS4.1 (ticket
// ds41-static-hybrid-placement-20261201, lane L2). Mode is gated by
// FAK_V41_STATIC_PLACEMENT=1; default-off keeps the greedy path unchanged.
//
// The planner is pure: it takes measured per-layer routed bytes plus the VRAM
// budget and returns which whole MoE layers live on device and which stay
// host-resident. Non-routed tensors (attention, norms, indexer, shared experts,
// token embedding, output head; ~6.2 GB measured) are always device-resident and
// are charged to the budget first. Fail-closed: if the non-routed set plus the
// KV/workspace reserve does not fit, planning refuses instead of spilling.

// V41StaticPlacementEnvVar gates the static placement mode.
const V41StaticPlacementEnvVar = "FAK_V41_STATIC_PLACEMENT"

// ErrV41StaticPlacement marks every refusal from the static placement planner.
var ErrV41StaticPlacement = errors.New("model: v41 static placement refused")

// V41StaticPlacementEnabled reports whether FAK_V41_STATIC_PLACEMENT=1 is set.
func V41StaticPlacementEnabled() bool {
	return strings.TrimSpace(os.Getenv(V41StaticPlacementEnvVar)) == "1"
}

// V41StaticLayerBytes is the measured routed-expert byte total of one MoE layer.
type V41StaticLayerBytes struct {
	Layer int
	Bytes int64
}

// V41StaticPlacementInput is everything the planner needs, all in bytes.
type V41StaticPlacementInput struct {
	Layers         []V41StaticLayerBytes
	NonRoutedBytes int64
	FreeVRAMBytes  int64
	// ReserveBytes is the KV-cache and workspace reserve kept free of routed weights.
	ReserveBytes int64
}

// V41StaticPlacementOutcome is the planner output. Layer slices are ascending.
type V41StaticPlacementOutcome struct {
	DeviceLayers      []int
	HostLayers        []int
	DeviceRoutedBytes int64
	HostRoutedBytes   int64
	NonRoutedBytes    int64
	DeviceBudgetBytes int64
}

// PlanV41StaticPlacement assigns whole routed layers to device in ascending layer
// order while they fit the remaining budget (free - non-routed - reserve). A layer
// that does not fit is host-resident and the scan continues, so smaller later
// layers can still use leftover VRAM. The result is deterministic for a given input.
func PlanV41StaticPlacement(in V41StaticPlacementInput) (V41StaticPlacementOutcome, error) {
	if in.NonRoutedBytes < 0 || in.FreeVRAMBytes < 0 || in.ReserveBytes < 0 {
		return V41StaticPlacementOutcome{}, fmt.Errorf("%w: negative byte input", ErrV41StaticPlacement)
	}
	budget := in.FreeVRAMBytes - in.NonRoutedBytes - in.ReserveBytes
	if budget < 0 {
		return V41StaticPlacementOutcome{}, fmt.Errorf("%w: non-routed %d + reserve %d exceed free VRAM %d",
			ErrV41StaticPlacement, in.NonRoutedBytes, in.ReserveBytes, in.FreeVRAMBytes)
	}
	layers := append([]V41StaticLayerBytes(nil), in.Layers...)
	sort.Slice(layers, func(i, j int) bool { return layers[i].Layer < layers[j].Layer })
	plan := V41StaticPlacementOutcome{NonRoutedBytes: in.NonRoutedBytes, DeviceBudgetBytes: budget}
	seen := make(map[int]bool, len(layers))
	remaining := budget
	for _, l := range layers {
		if l.Bytes < 0 {
			return V41StaticPlacementOutcome{}, fmt.Errorf("%w: layer %d has negative bytes", ErrV41StaticPlacement, l.Layer)
		}
		if seen[l.Layer] {
			return V41StaticPlacementOutcome{}, fmt.Errorf("%w: duplicate layer %d", ErrV41StaticPlacement, l.Layer)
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

// V41HotExpert is one (layer, expert) routing-frequency record.
type V41HotExpert struct {
	Layer  int
	Expert int
	Count  int64
}

// ParseV41HotExperts reads a routing-frequency file with one "layer<TAB>expert<TAB>count"
// record per line (whitespace also accepted). Blank lines and '#' comments are skipped,
// and a single non-numeric header line is tolerated. Negative values are refused.
func ParseV41HotExperts(r io.Reader) ([]V41HotExpert, error) {
	var out []V41HotExpert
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
			return nil, fmt.Errorf("%w: line %d: want 3 fields, got %d", ErrV41StaticPlacement, lineNo, len(fields))
		}
		layer, errL := strconv.Atoi(fields[0])
		expert, errE := strconv.Atoi(fields[1])
		count, errC := strconv.ParseInt(fields[2], 10, 64)
		if errL != nil || errE != nil || errC != nil {
			if lineNo == 1 {
				continue // header row
			}
			return nil, fmt.Errorf("%w: line %d: non-numeric record", ErrV41StaticPlacement, lineNo)
		}
		if layer < 0 || expert < 0 || count < 0 {
			return nil, fmt.Errorf("%w: line %d: negative field", ErrV41StaticPlacement, lineNo)
		}
		out = append(out, V41HotExpert{Layer: layer, Expert: expert, Count: count})
	}
	if err := sc.Err(); err != nil {
		return nil, err
	}
	return out, nil
}

// PlanV41HotExperts pins the hottest (layer, expert) records that live on host layers
// into leftover VRAM. perExpertBytes maps a layer to the bytes of one expert in it;
// records whose layer is device-resident or missing from the map are skipped. Ordering
// is by Count descending, then layer and expert ascending, so the result is deterministic.
func PlanV41HotExperts(hot []V41HotExpert, hostLayers []int, perExpertBytes map[int]int64, leftoverBytes int64) []V41HotExpert {
	if leftoverBytes <= 0 || len(hot) == 0 {
		return nil
	}
	host := make(map[int]bool, len(hostLayers))
	for _, l := range hostLayers {
		host[l] = true
	}
	cands := make([]V41HotExpert, 0, len(hot))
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
	var pinned []V41HotExpert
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
