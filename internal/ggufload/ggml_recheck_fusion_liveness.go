package ggufload

// FusedGroup describes a fused sequence of graph nodes producing OutputNode.
type FusedGroup struct {
	ExternalInputs []int
	InternalNodes  []int
	OutputNode     int
}

// ComputeFusionLiveness returns the last node index each external input tensor
// must stay alive through (at least OutputNode) and the set of internal tensor
// IDs treated as outputs rather than sources for concurrency reordering.
func ComputeFusionLiveness(groups []FusedGroup) (keepAliveUntil map[int]int, internalAsOutput map[int]bool) {
	keepAliveUntil = make(map[int]int)
	internalAsOutput = make(map[int]bool)
	for _, g := range groups {
		for _, in := range g.ExternalInputs {
			if cur, ok := keepAliveUntil[in]; !ok || g.OutputNode > cur {
				keepAliveUntil[in] = g.OutputNode
			}
		}
		for _, node := range g.InternalNodes {
			internalAsOutput[node] = true
		}
	}
	return keepAliveUntil, internalAsOutput
}
