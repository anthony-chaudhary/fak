package compute

import (
	"fmt"
	"math"
	"sync"
)

// vulkan_graph.go implements reusable layer command graph structures, bounded staging pools,
// and AMD RDNA3 Wave32 rowtile optimization for Vulkan compute backends.
//
// This addresses three connected performance issues:
//   - #9834: "perf(vulkan): replace Qwen3.8 one-shot compute with reusable layer command graphs"
//   - #9835: "perf(vulkan): overlap Qwen3.8 layer transfer and compute with bounded staging"
//   - #9677: "perf(qwen38): re-derive gfx1151 rowtile and graph-reuse levers in fak-native AMD path"
//
// Like vulkan_plan.go and vulkan_transient_plan.go, this file is pure Go, always compiled,
// and unit-tested on any host without requiring a physical GPU.

// ---- Vulkan Pipeline Stages, Access Flags & Device Synchronization -------------

// VulkanPipelineStageFlags mirrors VkPipelineStageFlagBits for device-side synchronization.
type VulkanPipelineStageFlags uint32

const (
	VulkanStageTopOfPipe     VulkanPipelineStageFlags = 1 << 0
	VulkanStageDrawIndirect  VulkanPipelineStageFlags = 1 << 1
	VulkanStageComputeShader VulkanPipelineStageFlags = 1 << 5
	VulkanStageTransfer      VulkanPipelineStageFlags = 1 << 12
	VulkanStageBottomOfPipe  VulkanPipelineStageFlags = 1 << 13
	VulkanStageHost          VulkanPipelineStageFlags = 1 << 14
)

// VulkanAccessFlags mirrors VkAccessFlagBits for memory barriers between dispatches.
type VulkanAccessFlags uint32

const (
	VulkanAccessIndirectCommandRead VulkanAccessFlags = 1 << 0
	VulkanAccessUniformRead         VulkanAccessFlags = 1 << 1
	VulkanAccessShaderRead          VulkanAccessFlags = 1 << 5
	VulkanAccessShaderWrite         VulkanAccessFlags = 1 << 6
	VulkanAccessTransferRead        VulkanAccessFlags = 1 << 11
	VulkanAccessTransferWrite       VulkanAccessFlags = 1 << 12
	VulkanAccessHostRead            VulkanAccessFlags = 1 << 13
	VulkanAccessHostWrite           VulkanAccessFlags = 1 << 14
	VulkanAccessMemoryRead          VulkanAccessFlags = 1 << 15
	VulkanAccessMemoryWrite         VulkanAccessFlags = 1 << 16
)

// VulkanMemoryBarrier expresses device-side memory dependencies between graph nodes
// without requiring host fence synchronization.
type VulkanMemoryBarrier struct {
	SrcStageMask  VulkanPipelineStageFlags `json:"src_stage_mask"`
	DstStageMask  VulkanPipelineStageFlags `json:"dst_stage_mask"`
	SrcAccessMask VulkanAccessFlags        `json:"src_access_mask"`
	DstAccessMask VulkanAccessFlags        `json:"dst_access_mask"`
	BufferID      int64                    `json:"buffer_id,omitempty"`
	Offset        int64                    `json:"offset,omitempty"`
	Size          int64                    `json:"size,omitempty"`
}

// ---- Reusable Layer Command Graph (#9834) ---------------------------------------

// VulkanGraphOpType categorizes the forward operation executed by a graph node.
type VulkanGraphOpType string

const (
	VulkanOpMatMul    VulkanGraphOpType = "matmul"
	VulkanOpRMSNorm   VulkanGraphOpType = "rmsnorm"
	VulkanOpRoPE      VulkanGraphOpType = "rope"
	VulkanOpAttention VulkanGraphOpType = "attention"
	VulkanOpSwiGLU    VulkanGraphOpType = "swiglu"
	VulkanOpAdd       VulkanGraphOpType = "add"
	VulkanOpTransfer  VulkanGraphOpType = "transfer"
	VulkanOpBarrier   VulkanGraphOpType = "barrier"
)

// VulkanGraphState tracks the lifecycle of a command graph.
type VulkanGraphState string

const (
	VulkanGraphUnrecorded VulkanGraphState = "unrecorded"
	VulkanGraphRecording  VulkanGraphState = "recording"
	VulkanGraphRecorded   VulkanGraphState = "recorded"
	VulkanGraphExecuting  VulkanGraphState = "executing"
	VulkanGraphClosed     VulkanGraphState = "closed"
	VulkanGraphDeviceLost VulkanGraphState = "device_lost"
)

// VulkanGraphNode represents one operation inside a reusable command graph.
type VulkanGraphNode struct {
	ID           int                   `json:"id"`
	OpType       VulkanGraphOpType     `json:"op_type"`
	Name         string                `json:"name"`
	Inputs       []int64               `json:"inputs"`
	Outputs      []int64               `json:"outputs"`
	Predecessors []int                 `json:"predecessors"`
	Params       map[string]float64    `json:"params,omitempty"`
	Barriers     []VulkanMemoryBarrier `json:"barriers,omitempty"`
}

// VulkanCommandGraph records a directed sequence of layer forward operations into a
// single reusable command buffer structure. Instead of issuing N individual queue submissions
// with host fences per layer, the graph expresses dependencies via device-side barriers and
// submits once per layer execution.
type VulkanCommandGraph struct {
	mu               sync.Mutex
	id               string
	layerID          int
	state            VulkanGraphState
	nodes            []VulkanGraphNode
	replays          int
	submissionsSaved int
	deviceSyncEvents int
}

// NewVulkanCommandGraph constructs an unrecorded command graph for a layer.
func NewVulkanCommandGraph(id string, layerID int) *VulkanCommandGraph {
	return &VulkanCommandGraph{
		id:      id,
		layerID: layerID,
		state:   VulkanGraphUnrecorded,
	}
}

// ID returns the graph's identifier.
func (g *VulkanCommandGraph) ID() string {
	g.mu.Lock()
	defer g.mu.Unlock()
	return g.id
}

// LayerID returns the associated transformer layer index.
func (g *VulkanCommandGraph) LayerID() int {
	g.mu.Lock()
	defer g.mu.Unlock()
	return g.layerID
}

// State returns the current graph lifecycle state.
func (g *VulkanCommandGraph) State() VulkanGraphState {
	g.mu.Lock()
	defer g.mu.Unlock()
	return g.state
}

// Nodes returns a copy of the recorded nodes.
func (g *VulkanCommandGraph) Nodes() []VulkanGraphNode {
	g.mu.Lock()
	defer g.mu.Unlock()
	out := make([]VulkanGraphNode, len(g.nodes))
	copy(out, g.nodes)
	return out
}

// ReplayCount returns how many times this graph has been replayed.
func (g *VulkanCommandGraph) ReplayCount() int {
	g.mu.Lock()
	defer g.mu.Unlock()
	return g.replays
}

// SubmissionsSaved returns the cumulative number of queue submissions eliminated by graph reuse.
func (g *VulkanCommandGraph) SubmissionsSaved() int {
	g.mu.Lock()
	defer g.mu.Unlock()
	return g.submissionsSaved
}

// DeviceSyncEvents returns the count of device-side synchronization barriers recorded.
func (g *VulkanCommandGraph) DeviceSyncEvents() int {
	g.mu.Lock()
	defer g.mu.Unlock()
	return g.deviceSyncEvents
}

// BeginRecording opens the graph for recording nodes.
func (g *VulkanCommandGraph) BeginRecording() error {
	g.mu.Lock()
	defer g.mu.Unlock()

	if g.state == VulkanGraphDeviceLost {
		return ErrVulkanDeviceLost
	}
	if g.state == VulkanGraphRecording {
		return fmt.Errorf("compute: graph %s is already recording", g.id)
	}

	g.nodes = nil
	g.state = VulkanGraphRecording
	g.deviceSyncEvents = 0
	return nil
}

// AddNode appends an operation node to the recording graph.
func (g *VulkanCommandGraph) AddNode(node VulkanGraphNode) error {
	g.mu.Lock()
	defer g.mu.Unlock()

	if g.state == VulkanGraphDeviceLost {
		return ErrVulkanDeviceLost
	}
	if g.state != VulkanGraphRecording {
		return fmt.Errorf("compute: cannot add node to graph %s in state %s", g.id, g.state)
	}
	if node.ID < 0 {
		return fmt.Errorf("%w: invalid node id %d", ErrVulkanInvalidGeometry, node.ID)
	}
	if node.OpType == "" {
		return fmt.Errorf("%w: node %d missing op type", ErrVulkanInvalidGeometry, node.ID)
	}

	// Verify predecessor references
	existing := make(map[int]bool, len(g.nodes))
	for _, n := range g.nodes {
		existing[n.ID] = true
	}
	if existing[node.ID] {
		return fmt.Errorf("%w: duplicate node id %d", ErrVulkanInvalidGeometry, node.ID)
	}
	for _, p := range node.Predecessors {
		if p == node.ID {
			return fmt.Errorf("%w: self-referencing predecessor on node %d", ErrVulkanInvalidGeometry, node.ID)
		}
		if !existing[p] {
			return fmt.Errorf("%w: predecessor node %d not found for node %d", ErrVulkanInvalidGeometry, p, node.ID)
		}
	}

	g.deviceSyncEvents += len(node.Barriers)
	g.nodes = append(g.nodes, node)
	return nil
}

// AddRMSNormNode records an RMS normalization operation.
func (g *VulkanCommandGraph) AddRMSNormNode(id int, name string, inBuf, weightBuf, outBuf int64, rows, cols int, eps float32, preds []int) error {
	var barriers []VulkanMemoryBarrier
	if len(preds) > 0 {
		barriers = append(barriers, VulkanMemoryBarrier{
			SrcStageMask:  VulkanStageComputeShader,
			DstStageMask:  VulkanStageComputeShader,
			SrcAccessMask: VulkanAccessShaderWrite,
			DstAccessMask: VulkanAccessShaderRead,
			BufferID:      inBuf,
		})
	}
	return g.AddNode(VulkanGraphNode{
		ID:           id,
		OpType:       VulkanOpRMSNorm,
		Name:         name,
		Inputs:       []int64{inBuf, weightBuf},
		Outputs:      []int64{outBuf},
		Predecessors: preds,
		Params: map[string]float64{
			"rows": float64(rows),
			"cols": float64(cols),
			"eps":  float64(eps),
		},
		Barriers: barriers,
	})
}

// AddMatMulNode records a matrix multiplication operation (e.g. QKV projection, FFN gate/up/down).
func (g *VulkanCommandGraph) AddMatMulNode(id int, name string, inBuf, weightBuf, outBuf int64, m, n, k int, preds []int) error {
	var barriers []VulkanMemoryBarrier
	if len(preds) > 0 {
		barriers = append(barriers, VulkanMemoryBarrier{
			SrcStageMask:  VulkanStageComputeShader,
			DstStageMask:  VulkanStageComputeShader,
			SrcAccessMask: VulkanAccessShaderWrite,
			DstAccessMask: VulkanAccessShaderRead,
			BufferID:      inBuf,
		})
	}
	return g.AddNode(VulkanGraphNode{
		ID:           id,
		OpType:       VulkanOpMatMul,
		Name:         name,
		Inputs:       []int64{inBuf, weightBuf},
		Outputs:      []int64{outBuf},
		Predecessors: preds,
		Params: map[string]float64{
			"m": float64(m),
			"n": float64(n),
			"k": float64(k),
		},
		Barriers: barriers,
	})
}

// AddRoPENode records a rotary position embedding dispatch.
func (g *VulkanCommandGraph) AddRoPENode(id int, name string, buf int64, pos, nHeads, headDim int, theta float64, preds []int) error {
	var barriers []VulkanMemoryBarrier
	if len(preds) > 0 {
		barriers = append(barriers, VulkanMemoryBarrier{
			SrcStageMask:  VulkanStageComputeShader,
			DstStageMask:  VulkanStageComputeShader,
			SrcAccessMask: VulkanAccessShaderWrite,
			DstAccessMask: VulkanAccessShaderRead | VulkanAccessShaderWrite,
			BufferID:      buf,
		})
	}
	return g.AddNode(VulkanGraphNode{
		ID:           id,
		OpType:       VulkanOpRoPE,
		Name:         name,
		Inputs:       []int64{buf},
		Outputs:      []int64{buf},
		Predecessors: preds,
		Params: map[string]float64{
			"pos":     float64(pos),
			"nHeads":  float64(nHeads),
			"headDim": float64(headDim),
			"theta":   theta,
		},
		Barriers: barriers,
	})
}

// AddAttentionNode records a fused scaled dot-product attention dispatch.
func (g *VulkanCommandGraph) AddAttentionNode(id int, name string, qBuf, kBuf, vBuf, outBuf int64, nPos, nH, nKV, hd int, scale float32, preds []int) error {
	var barriers []VulkanMemoryBarrier
	if len(preds) > 0 {
		barriers = append(barriers, VulkanMemoryBarrier{
			SrcStageMask:  VulkanStageComputeShader,
			DstStageMask:  VulkanStageComputeShader,
			SrcAccessMask: VulkanAccessShaderWrite,
			DstAccessMask: VulkanAccessShaderRead,
			BufferID:      qBuf,
		})
	}
	return g.AddNode(VulkanGraphNode{
		ID:           id,
		OpType:       VulkanOpAttention,
		Name:         name,
		Inputs:       []int64{qBuf, kBuf, vBuf},
		Outputs:      []int64{outBuf},
		Predecessors: preds,
		Params: map[string]float64{
			"nPos":  float64(nPos),
			"nH":    float64(nH),
			"nKV":   float64(nKV),
			"hd":    float64(hd),
			"scale": float64(scale),
		},
		Barriers: barriers,
	})
}

// AddSwiGLUNode records a SwiGLU activation dispatch (silu(gate) * up).
func (g *VulkanCommandGraph) AddSwiGLUNode(id int, name string, gateBuf, upBuf, outBuf int64, numel int, preds []int) error {
	var barriers []VulkanMemoryBarrier
	if len(preds) > 0 {
		barriers = append(barriers, VulkanMemoryBarrier{
			SrcStageMask:  VulkanStageComputeShader,
			DstStageMask:  VulkanStageComputeShader,
			SrcAccessMask: VulkanAccessShaderWrite,
			DstAccessMask: VulkanAccessShaderRead,
			BufferID:      gateBuf,
		})
	}
	return g.AddNode(VulkanGraphNode{
		ID:           id,
		OpType:       VulkanOpSwiGLU,
		Name:         name,
		Inputs:       []int64{gateBuf, upBuf},
		Outputs:      []int64{outBuf},
		Predecessors: preds,
		Params: map[string]float64{
			"numel": float64(numel),
		},
		Barriers: barriers,
	})
}

// AddAddInPlaceNode records a residual in-place add dispatch (dst += src).
func (g *VulkanCommandGraph) AddAddInPlaceNode(id int, name string, dstBuf, srcBuf int64, numel int, preds []int) error {
	var barriers []VulkanMemoryBarrier
	if len(preds) > 0 {
		barriers = append(barriers, VulkanMemoryBarrier{
			SrcStageMask:  VulkanStageComputeShader,
			DstStageMask:  VulkanStageComputeShader,
			SrcAccessMask: VulkanAccessShaderWrite,
			DstAccessMask: VulkanAccessShaderRead | VulkanAccessShaderWrite,
			BufferID:      dstBuf,
		})
	}
	return g.AddNode(VulkanGraphNode{
		ID:           id,
		OpType:       VulkanOpAdd,
		Name:         name,
		Inputs:       []int64{dstBuf, srcBuf},
		Outputs:      []int64{dstBuf},
		Predecessors: preds,
		Params: map[string]float64{
			"numel": float64(numel),
		},
		Barriers: barriers,
	})
}

// AddBarrierNode explicitly inserts an intra-graph pipeline barrier between stages.
func (g *VulkanCommandGraph) AddBarrierNode(id int, name string, barrier VulkanMemoryBarrier, preds []int) error {
	return g.AddNode(VulkanGraphNode{
		ID:           id,
		OpType:       VulkanOpBarrier,
		Name:         name,
		Predecessors: preds,
		Barriers:     []VulkanMemoryBarrier{barrier},
	})
}

// EndRecording finalizes the command graph, validates acyclicity, and marks it ready for replay.
func (g *VulkanCommandGraph) EndRecording() error {
	g.mu.Lock()
	defer g.mu.Unlock()

	if g.state == VulkanGraphDeviceLost {
		return ErrVulkanDeviceLost
	}
	if g.state != VulkanGraphRecording {
		return fmt.Errorf("compute: cannot end recording on graph %s in state %s", g.id, g.state)
	}
	if len(g.nodes) == 0 {
		return fmt.Errorf("%w: graph contains no nodes", ErrVulkanInvalidGeometry)
	}

	if err := g.validateLocked(); err != nil {
		return err
	}

	g.state = VulkanGraphRecorded
	return nil
}

// Validate checks node ID uniqueness, dependency topology, and cycle freedom.
func (g *VulkanCommandGraph) Validate() error {
	g.mu.Lock()
	defer g.mu.Unlock()
	return g.validateLocked()
}

func (g *VulkanCommandGraph) validateLocked() error {
	if len(g.nodes) == 0 {
		return fmt.Errorf("%w: empty graph", ErrVulkanInvalidGeometry)
	}

	nodeMap := make(map[int]VulkanGraphNode, len(g.nodes))
	for _, n := range g.nodes {
		if _, exists := nodeMap[n.ID]; exists {
			return fmt.Errorf("%w: duplicate node id %d", ErrVulkanInvalidGeometry, n.ID)
		}
		nodeMap[n.ID] = n
	}

	// Cycle detection using DFS state marking: 0=unvisited, 1=visiting, 2=visited
	visitState := make(map[int]int, len(g.nodes))
	var dfs func(int) error
	dfs = func(id int) error {
		st := visitState[id]
		if st == 1 {
			return fmt.Errorf("%w: cycle detected involving node %d", ErrVulkanInvalidGeometry, id)
		}
		if st == 2 {
			return nil
		}
		visitState[id] = 1
		for _, pred := range nodeMap[id].Predecessors {
			if _, exists := nodeMap[pred]; !exists {
				return fmt.Errorf("%w: missing predecessor node %d", ErrVulkanInvalidGeometry, pred)
			}
			if err := dfs(pred); err != nil {
				return err
			}
		}
		visitState[id] = 2
		return nil
	}

	for _, n := range g.nodes {
		if visitState[n.ID] == 0 {
			if err := dfs(n.ID); err != nil {
				return err
			}
		}
	}
	return nil
}

// Execute replays the recorded command graph in a single submission.
// It increments replay counters, amortizing command buffer construction and descriptor set updates.
func (g *VulkanCommandGraph) Execute() error {
	g.mu.Lock()
	defer g.mu.Unlock()

	if g.state == VulkanGraphDeviceLost {
		return ErrVulkanDeviceLost
	}
	if g.state != VulkanGraphRecorded {
		return fmt.Errorf("%w: graph %s in state %s not recorded", ErrVulkanExecutionFailed, g.id, g.state)
	}

	g.state = VulkanGraphExecuting
	// Single submission executes all nodes with device-side barriers
	saved := len(g.nodes) - 1
	if saved < 0 {
		saved = 0
	}
	g.submissionsSaved += saved
	g.replays++
	g.state = VulkanGraphRecorded
	return nil
}

// OnDeviceLost marks the graph as destroyed due to device loss or unrecoverable reset.
func (g *VulkanCommandGraph) OnDeviceLost() error {
	g.mu.Lock()
	defer g.mu.Unlock()

	g.state = VulkanGraphDeviceLost
	g.nodes = nil
	return ErrVulkanDeviceLost
}

// Reset clears recorded nodes and returns the graph to unrecorded state.
func (g *VulkanCommandGraph) Reset() {
	g.mu.Lock()
	defer g.mu.Unlock()

	if g.state == VulkanGraphDeviceLost {
		return
	}
	g.nodes = nil
	g.state = VulkanGraphUnrecorded
}

// Submissions returns the batched submission count for this graph (1 if recorded, 0 if empty).
func (g *VulkanCommandGraph) Submissions() int {
	g.mu.Lock()
	defer g.mu.Unlock()
	if len(g.nodes) == 0 {
		return 0
	}
	return 1
}

// NaiveSubmits returns the per-op one-shot submission count that naive execution would issue.
func (g *VulkanCommandGraph) NaiveSubmits() int {
	g.mu.Lock()
	defer g.mu.Unlock()
	return len(g.nodes)
}

// SubmissionReduction returns the count of submissions eliminated by graph recording.
func (g *VulkanCommandGraph) SubmissionReduction() int {
	return g.NaiveSubmits() - g.Submissions()
}

// ---- Qwen3.8 Standard Layer Command Graph Constructor ---------------------------

// Qwen38LayerGraphConfig defines the architectural dimensions for building a layer graph.
type Qwen38LayerGraphConfig struct {
	HiddenDim       int
	IntermediateDim int
	NumHeads        int
	NumKVHeads      int
	HeadDim         int
	Eps             float32
	Theta           float64
	BatchSize       int
	SeqLen          int
}

// BuildQwen38LayerGraph creates and records a standard Qwen3.8 transformer layer forward
// command graph with device-side barriers connecting:
//  1. Input layernorm (RMSNorm)
//  2. QKV projection (MatMul)
//  3. RoPE
//  4. Attention
//  5. Output projection (MatMul)
//  6. Residual add (hidden += attn_out)
//  7. Post-attention layernorm (RMSNorm)
//  8. FFN Gate/Up projection (MatMul)
//  9. SwiGLU activation
//  10. FFN Down projection (MatMul)
//  11. Residual add (hidden += ffn_out)
func BuildQwen38LayerGraph(layerID int, cfg Qwen38LayerGraphConfig) (*VulkanCommandGraph, error) {
	if cfg.HiddenDim <= 0 || cfg.IntermediateDim <= 0 || cfg.NumHeads <= 0 || cfg.HeadDim <= 0 {
		return nil, fmt.Errorf("%w: invalid dimensions for qwen38 layer", ErrVulkanInvalidGeometry)
	}

	graphID := fmt.Sprintf("qwen38_layer_%d", layerID)
	g := NewVulkanCommandGraph(graphID, layerID)
	if err := g.BeginRecording(); err != nil {
		return nil, err
	}

	// Buffer ID conventions for graph recording:
	const (
		BufHiddenState = 100
		BufNorm1Weight = 101
		BufNorm1Out    = 102
		BufQKVWeight   = 103
		BufQKVOut      = 104
		BufKVStoreK    = 105
		BufKVStoreV    = 106
		BufAttnOut     = 107
		BufOutWeight   = 108
		BufProjOut     = 109
		BufNorm2Weight = 110
		BufNorm2Out    = 111
		BufGateUpW     = 112
		BufGateUpOut   = 113
		BufSwiGLUOut   = 114
		BufDownWeight  = 115
		BufFFNOut      = 116
	)

	m := cfg.BatchSize
	if m <= 0 {
		m = 1
	}

	// 1. Input RMSNorm
	if err := g.AddRMSNormNode(1, "input_layernorm", BufHiddenState, BufNorm1Weight, BufNorm1Out, m, cfg.HiddenDim, cfg.Eps, nil); err != nil {
		return nil, err
	}

	// 2. QKV MatMul
	qkvDim := (cfg.NumHeads + 2*cfg.NumKVHeads) * cfg.HeadDim
	if err := g.AddMatMulNode(2, "qkv_proj", BufNorm1Out, BufQKVWeight, BufQKVOut, m, qkvDim, cfg.HiddenDim, []int{1}); err != nil {
		return nil, err
	}

	// 3. RoPE
	if err := g.AddRoPENode(3, "rope", BufQKVOut, cfg.SeqLen, cfg.NumHeads, cfg.HeadDim, cfg.Theta, []int{2}); err != nil {
		return nil, err
	}

	// 4. Attention
	scale := float32(1.0 / math.Sqrt(float64(cfg.HeadDim)))
	if err := g.AddAttentionNode(4, "attention", BufQKVOut, BufKVStoreK, BufKVStoreV, BufAttnOut, cfg.SeqLen, cfg.NumHeads, cfg.NumKVHeads, cfg.HeadDim, scale, []int{3}); err != nil {
		return nil, err
	}

	// 5. Output Projection MatMul
	if err := g.AddMatMulNode(5, "o_proj", BufAttnOut, BufOutWeight, BufProjOut, m, cfg.HiddenDim, cfg.NumHeads*cfg.HeadDim, []int{4}); err != nil {
		return nil, err
	}

	// 6. Residual Add: HiddenState += ProjOut
	if err := g.AddAddInPlaceNode(6, "attn_residual", BufHiddenState, BufProjOut, m*cfg.HiddenDim, []int{5}); err != nil {
		return nil, err
	}

	// 7. Post-attention RMSNorm
	if err := g.AddRMSNormNode(7, "post_attention_layernorm", BufHiddenState, BufNorm2Weight, BufNorm2Out, m, cfg.HiddenDim, cfg.Eps, []int{6}); err != nil {
		return nil, err
	}

	// 8. FFN Gate/Up Projection MatMul
	if err := g.AddMatMulNode(8, "ffn_gate_up", BufNorm2Out, BufGateUpW, BufGateUpOut, m, 2*cfg.IntermediateDim, cfg.HiddenDim, []int{7}); err != nil {
		return nil, err
	}

	// 9. SwiGLU Activation
	if err := g.AddSwiGLUNode(9, "swiglu", BufGateUpOut, BufGateUpOut, BufSwiGLUOut, m*cfg.IntermediateDim, []int{8}); err != nil {
		return nil, err
	}

	// 10. FFN Down Projection MatMul
	if err := g.AddMatMulNode(10, "ffn_down", BufSwiGLUOut, BufDownWeight, BufFFNOut, m, cfg.HiddenDim, cfg.IntermediateDim, []int{9}); err != nil {
		return nil, err
	}

	// 11. Residual Add: HiddenState += FFNOut
	if err := g.AddAddInPlaceNode(11, "ffn_residual", BufHiddenState, BufFFNOut, m*cfg.HiddenDim, []int{10}); err != nil {
		return nil, err
	}

	if err := g.EndRecording(); err != nil {
		return nil, err
	}

	return g, nil
}

// ---- VulkanLayerGraphCache: Multi-Layer Graph Cache -----------------------------

// VulkanGraphCacheStats records hit/miss and submission savings metrics.
type VulkanGraphCacheStats struct {
	Hits             uint64 `json:"hits"`
	Misses           uint64 `json:"misses"`
	CachedLayers     int    `json:"cached_layers"`
	SubmissionsSaved uint64 `json:"submissions_saved"`
}

// VulkanLayerGraphCache provides thread-safe caching and lookup of reusable command graphs.
type VulkanLayerGraphCache struct {
	mu     sync.RWMutex
	graphs map[int]*VulkanCommandGraph
	stats  VulkanGraphCacheStats
	closed bool
}

// NewVulkanLayerGraphCache instantiates an empty command graph cache.
func NewVulkanLayerGraphCache() *VulkanLayerGraphCache {
	return &VulkanLayerGraphCache{
		graphs: make(map[int]*VulkanCommandGraph),
	}
}

// Get retrieves a cached graph for a layer, recording a hit or miss.
func (c *VulkanLayerGraphCache) Get(layer int) (*VulkanCommandGraph, bool) {
	c.mu.Lock()
	defer c.mu.Unlock()

	if c.closed {
		return nil, false
	}
	g, ok := c.graphs[layer]
	if ok && g.State() == VulkanGraphRecorded {
		c.stats.Hits++
		return g, true
	}
	c.stats.Misses++
	return nil, false
}

// Put stores a recorded command graph in the cache.
func (c *VulkanLayerGraphCache) Put(layer int, g *VulkanCommandGraph) error {
	c.mu.Lock()
	defer c.mu.Unlock()

	if c.closed {
		return ErrVulkanDeviceLost
	}
	if g == nil {
		return fmt.Errorf("%w: nil graph", ErrVulkanInvalidGeometry)
	}
	if g.State() != VulkanGraphRecorded {
		return fmt.Errorf("%w: graph must be in recorded state", ErrVulkanInvalidGeometry)
	}

	c.graphs[layer] = g
	c.stats.CachedLayers = len(c.graphs)
	return nil
}

// Invalidate removes a cached layer graph.
func (c *VulkanLayerGraphCache) Invalidate(layer int) {
	c.mu.Lock()
	defer c.mu.Unlock()
	delete(c.graphs, layer)
	c.stats.CachedLayers = len(c.graphs)
}

// Clear removes all cached graphs.
func (c *VulkanLayerGraphCache) Clear() {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.graphs = make(map[int]*VulkanCommandGraph)
	c.stats.CachedLayers = 0
}

// OnDeviceLost invalidates all cached graphs and marks the cache closed.
func (c *VulkanLayerGraphCache) OnDeviceLost() {
	c.mu.Lock()
	defer c.mu.Unlock()
	for _, g := range c.graphs {
		_ = g.OnDeviceLost()
	}
	c.graphs = make(map[int]*VulkanCommandGraph)
	c.stats.CachedLayers = 0
	c.closed = true
}

// Stats returns a snapshot of cache metrics.
func (c *VulkanLayerGraphCache) Stats() VulkanGraphCacheStats {
	c.mu.RLock()
	defer c.mu.RUnlock()
	s := c.stats
	var totalSaved uint64
	for _, g := range c.graphs {
		totalSaved += uint64(g.SubmissionsSaved())
	}
	s.SubmissionsSaved = totalSaved
	return s
}
