package compute

import (
	"errors"
	"fmt"
	"math"
)

const (
	maxCUDAGraphHazardBudget     = 1 << 16
	DefaultCUDAGraphHazardBudget = maxCUDAGraphHazardBudget
)

type CUDAGraphAccessMode uint8

const (
	CUDAGraphAccessNone CUDAGraphAccessMode = iota
	CUDAGraphAccessRead
	CUDAGraphAccessWrite
	CUDAGraphAccessReadWrite
)

func (m CUDAGraphAccessMode) String() string {
	switch m {
	case CUDAGraphAccessNone:
		return "none"
	case CUDAGraphAccessRead:
		return "read"
	case CUDAGraphAccessWrite:
		return "write"
	case CUDAGraphAccessReadWrite:
		return "read_write"
	default:
		return fmt.Sprintf("unknown(%d)", uint8(m))
	}
}

type CUDAGraphEdgeKind string

const (
	CUDAGraphEdgeCompletion  CUDAGraphEdgeKind = "completion"
	CUDAGraphEdgeStreamOrder CUDAGraphEdgeKind = "stream_order"
	CUDAGraphEdgePDL         CUDAGraphEdgeKind = "pdl"
)

type CUDAGraphHazardKind string

const (
	CUDAGraphHazardRAW        CUDAGraphHazardKind = "RAW"
	CUDAGraphHazardWAR        CUDAGraphHazardKind = "WAR"
	CUDAGraphHazardWAW        CUDAGraphHazardKind = "WAW"
	CUDAGraphHazardPDL        CUDAGraphHazardKind = "PDL"
	CUDAGraphHazardArenaReuse CUDAGraphHazardKind = "ArenaReuse"
)

type CUDAGraphBufferAccess struct {
	BufferID  uint64
	BaseAddr  uint64
	Offset    int64
	Length    int64
	Mode      CUDAGraphAccessMode
	ArenaID   uint64
	ArenaSlot int
	TensorID  string
	PDLSafe   bool
}

type CUDAGraphNode struct {
	NodeID           string
	Op               string
	Stream           string
	Stage            string
	Accesses         []CUDAGraphBufferAccess
	UndeclaredAccess bool
	DynamicAccess    bool
}

type CUDAGraphEdge struct {
	From string
	To   string
	Kind CUDAGraphEdgeKind
}

type CUDAGraphSpec struct {
	Nodes []CUDAGraphNode
	Edges []CUDAGraphEdge
}

type CUDAGraphHazard struct {
	Kind      CUDAGraphHazardKind
	FromNode  string
	ToNode    string
	BufferID  uint64
	BaseAddr  uint64
	ArenaID   uint64
	ArenaSlot int
	FromRange [2]int64
	ToRange   [2]int64
	Detail    string
}

type CUDAGraphHazardReport struct {
	Safe            bool
	Hazards         []CUDAGraphHazard
	CheckedPairs    int
	BudgetExhausted bool
	Err             error
}

var (
	ErrCUDAGraphEmptyNodeID      = errors.New("compute: empty CUDA graph node ID")
	ErrCUDAGraphDuplicateNode    = errors.New("compute: duplicate CUDA graph node ID")
	ErrCUDAGraphUnknownEdgeNode  = errors.New("compute: CUDA graph edge references unknown node")
	ErrCUDAGraphInvalidEdgeKind  = errors.New("compute: invalid CUDA graph edge kind")
	ErrCUDAGraphCycle            = errors.New("compute: CUDA graph contains a cycle")
	ErrCUDAGraphInvalidRange     = errors.New("compute: invalid or overflowing CUDA graph buffer range")
	ErrCUDAGraphInvalidAccess    = errors.New("compute: invalid CUDA graph buffer access")
	ErrCUDAGraphUndeclaredAccess = errors.New("compute: CUDA graph node has undeclared or dynamic buffer access")
	ErrCUDAGraphBudgetExceeded   = errors.New("compute: CUDA graph hazard verification budget exceeded")
)

func VerifyCUDAGraphHazards(spec CUDAGraphSpec) (CUDAGraphHazardReport, error) {
	return VerifyCUDAGraphHazardsWithBudget(spec, maxCUDAGraphHazardBudget)
}

func VerifyCUDAGraphHazardsWithBudget(spec CUDAGraphSpec, budget int) (CUDAGraphHazardReport, error) {
	if budget <= 0 {
		return CUDAGraphHazardReport{
			Safe:            false,
			BudgetExhausted: true,
			Err:             ErrCUDAGraphBudgetExceeded,
		}, ErrCUDAGraphBudgetExceeded
	}

	n := len(spec.Nodes)
	nodeIndex := make(map[string]int, n)
	for i, node := range spec.Nodes {
		if node.NodeID == "" {
			err := fmt.Errorf("%w: node index %d", ErrCUDAGraphEmptyNodeID, i)
			return CUDAGraphHazardReport{Err: err}, err
		}
		if _, dup := nodeIndex[node.NodeID]; dup {
			err := fmt.Errorf("%w: %q", ErrCUDAGraphDuplicateNode, node.NodeID)
			return CUDAGraphHazardReport{Err: err}, err
		}
		if node.UndeclaredAccess || node.DynamicAccess {
			err := fmt.Errorf("%w: node %q", ErrCUDAGraphUndeclaredAccess, node.NodeID)
			return CUDAGraphHazardReport{Err: err}, err
		}
		for j, acc := range node.Accesses {
			if err := validateCUDAGraphBufferAccess(acc); err != nil {
				wrapped := fmt.Errorf("%w: node %q access %d", err, node.NodeID, j)
				return CUDAGraphHazardReport{Err: wrapped}, wrapped
			}
		}
		nodeIndex[node.NodeID] = i
	}

	type indexedEdge struct {
		to   int
		kind CUDAGraphEdgeKind
	}
	adj := make([][]indexedEdge, n)
	inDegree := make([]int, n)
	for i, edge := range spec.Edges {
		fromIdx, okFrom := nodeIndex[edge.From]
		if !okFrom {
			err := fmt.Errorf("%w: edge %d from %q", ErrCUDAGraphUnknownEdgeNode, i, edge.From)
			return CUDAGraphHazardReport{Err: err}, err
		}
		toIdx, okTo := nodeIndex[edge.To]
		if !okTo {
			err := fmt.Errorf("%w: edge %d to %q", ErrCUDAGraphUnknownEdgeNode, i, edge.To)
			return CUDAGraphHazardReport{Err: err}, err
		}
		if !isValidCUDAGraphEdgeKind(edge.Kind) {
			err := fmt.Errorf("%w: edge %d kind %q", ErrCUDAGraphInvalidEdgeKind, i, edge.Kind)
			return CUDAGraphHazardReport{Err: err}, err
		}
		if fromIdx == toIdx {
			err := fmt.Errorf("%w: self-loop on %q", ErrCUDAGraphCycle, edge.From)
			return CUDAGraphHazardReport{Err: err}, err
		}
		adj[fromIdx] = append(adj[fromIdx], indexedEdge{to: toIdx, kind: edge.Kind})
		inDegree[toIdx]++
	}

	if n == 0 {
		return CUDAGraphHazardReport{Safe: true}, nil
	}

	topo := make([]int, 0, n)
	ready := make([]int, 0, n)
	for i := 0; i < n; i++ {
		if inDegree[i] == 0 {
			ready = append(ready, i)
		}
	}
	for len(ready) > 0 {
		minPos := 0
		for k := 1; k < len(ready); k++ {
			if ready[k] < ready[minPos] {
				minPos = k
			}
		}
		u := ready[minPos]
		ready[minPos] = ready[len(ready)-1]
		ready = ready[:len(ready)-1]
		topo = append(topo, u)
		for _, e := range adj[u] {
			inDegree[e.to]--
			if inDegree[e.to] == 0 {
				ready = append(ready, e.to)
			}
		}
	}
	if len(topo) != n {
		return CUDAGraphHazardReport{Err: ErrCUDAGraphCycle}, ErrCUDAGraphCycle
	}

	remaining := budget
	words := (n + 63) / 64
	anyReach := make([][]uint64, n)
	fullReach := make([][]uint64, n)
	for i := 0; i < n; i++ {
		anyReach[i] = make([]uint64, words)
		fullReach[i] = make([]uint64, words)
	}
	for k := n - 1; k >= 0; k-- {
		u := topo[k]
		for _, e := range adj[u] {
			v := e.to
			anyReach[u][v/64] |= uint64(1) << uint(v%64)
			isFull := e.kind == CUDAGraphEdgeCompletion || e.kind == CUDAGraphEdgeStreamOrder
			if isFull {
				fullReach[u][v/64] |= uint64(1) << uint(v%64)
			}
			for w := 0; w < words; w++ {
				if remaining <= 0 {
					return CUDAGraphHazardReport{
						Safe:            false,
						BudgetExhausted: true,
						Err:             ErrCUDAGraphBudgetExceeded,
					}, ErrCUDAGraphBudgetExceeded
				}
				remaining--
				anyReach[u][w] |= anyReach[v][w]
				if isFull {
					fullReach[u][w] |= fullReach[v][w]
				}
			}
		}
	}

	var hazards []CUDAGraphHazard
	checkedPairs := 0
	for i := 0; i < n; i++ {
		u := topo[i]
		uNode := spec.Nodes[u]
		if len(uNode.Accesses) == 0 {
			continue
		}
		for j := i + 1; j < n; j++ {
			v := topo[j]
			if bitSetContains(fullReach[u], v) {
				continue
			}
			vNode := spec.Nodes[v]
			if len(vNode.Accesses) == 0 {
				continue
			}
			if remaining <= 0 {
				return CUDAGraphHazardReport{
					Safe:            false,
					CheckedPairs:    checkedPairs,
					BudgetExhausted: true,
					Err:             ErrCUDAGraphBudgetExceeded,
				}, ErrCUDAGraphBudgetExceeded
			}
			remaining--
			checkedPairs++
			pdlOrdered := bitSetContains(anyReach[u], v)
			for _, ua := range uNode.Accesses {
				if ua.Mode == CUDAGraphAccessNone {
					continue
				}
				for _, va := range vNode.Accesses {
					if va.Mode == CUDAGraphAccessNone {
						continue
					}
					if remaining <= 0 {
						return CUDAGraphHazardReport{
							Safe:            false,
							CheckedPairs:    checkedPairs,
							BudgetExhausted: true,
							Err:             ErrCUDAGraphBudgetExceeded,
						}, ErrCUDAGraphBudgetExceeded
					}
					remaining--
					if h, ok := detectCUDAGraphAccessHazard(uNode.NodeID, vNode.NodeID, ua, va, pdlOrdered); ok {
						hazards = append(hazards, h)
					}
				}
			}
		}
	}

	return CUDAGraphHazardReport{
		Safe:         len(hazards) == 0,
		Hazards:      hazards,
		CheckedPairs: checkedPairs,
	}, nil
}

func isValidCUDAGraphEdgeKind(kind CUDAGraphEdgeKind) bool {
	switch kind {
	case CUDAGraphEdgeCompletion, CUDAGraphEdgeStreamOrder, CUDAGraphEdgePDL:
		return true
	default:
		return false
	}
}

func validateCUDAGraphBufferAccess(acc CUDAGraphBufferAccess) error {
	if acc.Mode > CUDAGraphAccessReadWrite {
		return ErrCUDAGraphInvalidAccess
	}
	if acc.BufferID == 0 && acc.BaseAddr == 0 && acc.ArenaID == 0 {
		return ErrCUDAGraphInvalidAccess
	}
	if acc.Offset < 0 || acc.Length <= 0 || acc.Offset > math.MaxInt64-acc.Length {
		return ErrCUDAGraphInvalidRange
	}
	if acc.BaseAddr != 0 {
		endOff := uint64(acc.Offset) + uint64(acc.Length)
		if acc.BaseAddr > math.MaxUint64-endOff {
			return ErrCUDAGraphInvalidRange
		}
	}
	return nil
}

func bitSetContains(bits []uint64, idx int) bool {
	return (bits[idx/64] & (uint64(1) << uint(idx%64))) != 0
}

func rangesOverlapInt64(aOff, aLen, bOff, bLen int64) bool {
	aEnd := aOff + aLen
	bEnd := bOff + bLen
	return aOff < bEnd && bOff < aEnd
}

func rangesOverlapUint64(aStart, aLen, bStart, bLen uint64) bool {
	aEnd := aStart + aLen
	bEnd := bStart + bLen
	return aStart < bEnd && bStart < aEnd
}

func isDistinctArenaAlias(a, b CUDAGraphBufferAccess) bool {
	if a.TensorID != "" && b.TensorID != "" && a.TensorID != b.TensorID {
		return true
	}
	if a.BufferID != 0 && b.BufferID != 0 && a.BufferID != b.BufferID {
		return true
	}
	if a.ArenaSlot != 0 && b.ArenaSlot != 0 && a.ArenaSlot != b.ArenaSlot {
		return true
	}
	return false
}

func classifyAccessHazardKind(prev, next CUDAGraphAccessMode) (CUDAGraphHazardKind, bool) {
	prevWrite := prev == CUDAGraphAccessWrite || prev == CUDAGraphAccessReadWrite
	nextWrite := next == CUDAGraphAccessWrite || next == CUDAGraphAccessReadWrite
	switch {
	case prevWrite && nextWrite:
		return CUDAGraphHazardWAW, true
	case prevWrite && next == CUDAGraphAccessRead:
		return CUDAGraphHazardRAW, true
	case prev == CUDAGraphAccessRead && nextWrite:
		return CUDAGraphHazardWAR, true
	default:
		return "", false
	}
}

func detectCUDAGraphAccessHazard(fromNode, toNode string, ua, va CUDAGraphBufferAccess, pdlOrdered bool) (CUDAGraphHazard, bool) {
	if ua.ArenaID != 0 && va.ArenaID != 0 && ua.ArenaID == va.ArenaID {
		if rangesOverlapInt64(ua.Offset, ua.Length, va.Offset, va.Length) {
			if isDistinctArenaAlias(ua, va) {
				detail := "overlapping arena buffer reuse without transitive completion edge"
				if pdlOrdered {
					detail = "overlapping arena buffer reuse ordered only by PDL edge"
				}
				return CUDAGraphHazard{
					Kind:      CUDAGraphHazardArenaReuse,
					FromNode:  fromNode,
					ToNode:    toNode,
					BufferID:  ua.BufferID,
					BaseAddr:  ua.BaseAddr,
					ArenaID:   ua.ArenaID,
					ArenaSlot: ua.ArenaSlot,
					FromRange: [2]int64{ua.Offset, ua.Offset + ua.Length},
					ToRange:   [2]int64{va.Offset, va.Offset + va.Length},
					Detail:    detail,
				}, true
			}
			baseKind, conflict := classifyAccessHazardKind(ua.Mode, va.Mode)
			if !conflict {
				return CUDAGraphHazard{}, false
			}
			if pdlOrdered {
				if baseKind == CUDAGraphHazardRAW && ua.PDLSafe && va.PDLSafe {
					return CUDAGraphHazard{}, false
				}
				return CUDAGraphHazard{
					Kind:      CUDAGraphHazardPDL,
					FromNode:  fromNode,
					ToNode:    toNode,
					BufferID:  ua.BufferID,
					BaseAddr:  ua.BaseAddr,
					ArenaID:   ua.ArenaID,
					ArenaSlot: ua.ArenaSlot,
					FromRange: [2]int64{ua.Offset, ua.Offset + ua.Length},
					ToRange:   [2]int64{va.Offset, va.Offset + va.Length},
					Detail:    fmt.Sprintf("PDL-only edge does not prove full completion for overlapping %s on arena %d", baseKind, ua.ArenaID),
				}, true
			}
			return CUDAGraphHazard{
				Kind:      baseKind,
				FromNode:  fromNode,
				ToNode:    toNode,
				BufferID:  ua.BufferID,
				BaseAddr:  ua.BaseAddr,
				ArenaID:   ua.ArenaID,
				ArenaSlot: ua.ArenaSlot,
				FromRange: [2]int64{ua.Offset, ua.Offset + ua.Length},
				ToRange:   [2]int64{va.Offset, va.Offset + va.Length},
				Detail:    fmt.Sprintf("unordered overlapping %s on arena %d", baseKind, ua.ArenaID),
			}, true
		}
		return CUDAGraphHazard{}, false
	}

	sameBuffer := false
	if ua.BufferID != 0 && va.BufferID != 0 && ua.BufferID == va.BufferID {
		sameBuffer = rangesOverlapInt64(ua.Offset, ua.Length, va.Offset, va.Length)
	} else if ua.BaseAddr != 0 && va.BaseAddr != 0 {
		sameBuffer = rangesOverlapUint64(
			ua.BaseAddr+uint64(ua.Offset), uint64(ua.Length),
			va.BaseAddr+uint64(va.Offset), uint64(va.Length),
		)
	}
	if !sameBuffer {
		return CUDAGraphHazard{}, false
	}

	baseKind, conflict := classifyAccessHazardKind(ua.Mode, va.Mode)
	if !conflict {
		return CUDAGraphHazard{}, false
	}
	if pdlOrdered {
		if baseKind == CUDAGraphHazardRAW && ua.PDLSafe && va.PDLSafe {
			return CUDAGraphHazard{}, false
		}
		return CUDAGraphHazard{
			Kind:      CUDAGraphHazardPDL,
			FromNode:  fromNode,
			ToNode:    toNode,
			BufferID:  ua.BufferID,
			BaseAddr:  ua.BaseAddr,
			FromRange: [2]int64{ua.Offset, ua.Offset + ua.Length},
			ToRange:   [2]int64{va.Offset, va.Offset + va.Length},
			Detail:    fmt.Sprintf("PDL-only edge does not prove full completion for overlapping %s", baseKind),
		}, true
	}
	return CUDAGraphHazard{
		Kind:      baseKind,
		FromNode:  fromNode,
		ToNode:    toNode,
		BufferID:  ua.BufferID,
		BaseAddr:  ua.BaseAddr,
		FromRange: [2]int64{ua.Offset, ua.Offset + ua.Length},
		ToRange:   [2]int64{va.Offset, va.Offset + va.Length},
		Detail:    fmt.Sprintf("unordered overlapping %s", baseKind),
	}, true
}
