package ggufload

// EncodeSplitPlan describes how graph nodes are split between the main thread
// and worker command buffers, and how many buffers are pre-enqueued.
type EncodeSplitPlan struct {
	MainNodes         int
	WorkerNodes       int
	PreEnqueuedCount  int
	SequentialCommits int
}

// PlanGraphEncodeSplit computes the main-thread node share max(64, 10%*nNodes)
// clamped to nNodes, and caps pre-enqueued buffers to 2 when hasAbortCallback
// is true so the host can poll abort between remaining buffers.
func PlanGraphEncodeSplit(nNodes, nCommandBuffers int, hasAbortCallback bool) EncodeSplitPlan {
	if nNodes <= 0 {
		return EncodeSplitPlan{}
	}
	mainNodes := nNodes / 10
	if mainNodes < 64 {
		mainNodes = 64
	}
	if mainNodes > nNodes {
		mainNodes = nNodes
	}
	workerNodes := nNodes - mainNodes

	if nCommandBuffers < 1 {
		nCommandBuffers = 1
	}
	preEnqueued := nCommandBuffers
	seqCommits := 0
	if hasAbortCallback && preEnqueued > 2 {
		seqCommits = preEnqueued - 2
		preEnqueued = 2
	}
	return EncodeSplitPlan{
		MainNodes:         mainNodes,
		WorkerNodes:       workerNodes,
		PreEnqueuedCount:  preEnqueued,
		SequentialCommits: seqCommits,
	}
}
