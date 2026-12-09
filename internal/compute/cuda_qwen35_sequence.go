//go:build cuda && cgo

package compute

/*
#include "cuda_backend.h"
*/
import "C"

import (
	"errors"
	"fmt"
	"math"
	"os"
	"sync/atomic"
	"time"
	"unsafe"
)

// Only completed Qwen35SequencePrefill critical sections contribute. These
// process-wide counters share cudaMu; they do not observe other CUDA entries.
// The existing immutable timestamp-profiler gate is the only enablement.
type cudaQwen35SequenceLockCounters struct {
	completed, waitNS, holdNS uint64
	invalid                   bool
}

func (p *cudaQwen35SequenceLockCounters) observe(wait, hold time.Duration) {
	if p.invalid {
		return
	}
	if wait < 0 || hold < 0 || p.completed == ^uint64(0) ||
		uint64(wait) > ^uint64(0)-p.waitNS || uint64(hold) > ^uint64(0)-p.holdNS {
		p.invalid = true
		return
	}
	p.completed++
	p.waitNS += uint64(wait)
	p.holdNS += uint64(hold)
}

var cudaQwen35SequenceLocks cudaQwen35SequenceLockCounters

// CUDAQwen35SequenceLockProfileSnapshot reports cumulative process sequence
// entries, not a request delta or all CUDA lock activity. This reader is not
// itself a measured sequence entry. Off/invalid means unknown, not zero.
func (*cudaBackend) CUDAQwen35SequenceLockProfileSnapshot() (completed, waitNS, holdNS uint64, available bool) {
	if !cudaKernelProfileOn {
		return 0, 0, 0, false
	}
	cudaMu.Lock()
	defer cudaMu.Unlock()
	if cudaQwen35SequenceLocks.invalid {
		return 0, 0, 0, false
	}
	return cudaQwen35SequenceLocks.completed, cudaQwen35SequenceLocks.waitNS, cudaQwen35SequenceLocks.holdNS, true
}

func (*cudaBackend) Qwen35SequencePrefillPath() string { return Qwen35SequencePrefillPath }

func (*cudaBackend) Qwen35SequenceHeadlessPrefixPath() string {
	return Qwen35SequenceHeadlessPrefixPath
}

// Raw hidden rows are an explicit MTP prerequisite, not prefix-replay or target
// transaction admission. The existing request-resource lifetime still applies.
func (c *cudaBackend) Qwen35SequenceRawHiddenPath() string {
	if c != nil && c == cudaDev && os.Getenv("FAK_CUDA_QWEN35_MTP") == "1" {
		return Qwen35SequenceRawHiddenPath
	}
	return ""
}

// Qwen35SequenceSplitBandPath admits raw-hidden capture for a split placement's device layer
// prefix (SplitBand requests) on the default device, independent of the MTP opt-in.
func (c *cudaBackend) Qwen35SequenceSplitBandPath() string {
	if c != nil && c == cudaDev {
		return Qwen35SequenceSplitBandPath
	}
	return ""
}

// Qwen35SequenceAllLogitsPath advertises the all-row final projection: with
// NeedAllLogits the result carries a device-resident [tokens, vocab] panel.
func (*cudaBackend) Qwen35SequenceAllLogitsPath() string { return Qwen35SequenceAllLogitsPath }

func (*cudaBackend) Qwen35SequenceEmbeddingRowsPath() string {
	return Qwen35SequenceEmbeddingRowsPath
}

func qwen35SequenceFailure(stage string, layer int, reason string) error {
	return &Qwen35SequenceError{Stage: stage, Layer: layer, Reason: reason}
}

func validateQwen35SequenceGeometry(req Qwen35SequencePrefillRequest) error {
	if req.Path != Qwen35SequencePrefillPath {
		return qwen35SequenceFailure("request", -1, "capability path mismatch")
	}
	if len(req.TokenIDs) == 0 || req.StartPos < 0 {
		return qwen35SequenceFailure("request", -1, "token panel must be non-empty and start position non-negative")
	}
	// Every hybrid group runs GDN kernels with tokens in CUDA grid.y.
	// Refuse impossible grids before reserving KV or allocating panel scratch.
	if len(req.TokenIDs) > 65535 {
		return qwen35SequenceFailure("geometry", -1, "GDN token panel must fit CUDA grid.y (1..65535)")
	}
	if req.Hidden <= 0 || req.Intermediate <= 0 || req.NumHeads <= 0 || req.NumKVHeads <= 0 || req.HeadDim <= 0 || req.RotaryDim <= 0 {
		return qwen35SequenceFailure("geometry", -1, "hidden, FFN, attention head counts, and dimensions must be positive")
	}
	if req.NumHeads%req.NumKVHeads != 0 || req.RotaryDim > req.HeadDim || req.RotaryDim%2 != 0 {
		return qwen35SequenceFailure("geometry", -1, "attention requires grouped heads and an even partial rotary dimension")
	}
	// Use the launcher's bounded panel contract during request preflight. This
	// runs before tensor validation, KV reservation, allocation, or transfer, so
	// a dimension the CUDA source cannot execute never reaches an effect.
	if err := validateQwen35CausalAttentionPanelGeometry(len(req.TokenIDs), req.StartPos, req.NumHeads, req.NumKVHeads, req.HeadDim); err != nil {
		return err
	}
	if req.NumKeyHeads <= 0 || req.NumValueHeads <= 0 || req.KeyHeadDim <= 0 || req.ValueHeadDim <= 0 || req.ConvKernel < 1 || req.NumValueHeads%req.NumKeyHeads != 0 {
		return qwen35SequenceFailure("geometry", -1, "GDN heads/dimensions must be positive, value heads divisible by key heads, and convolution non-empty")
	}
	if req.KeyHeadDim > 1024 || req.ValueHeadDim > 1024 {
		return qwen35SequenceFailure("geometry", -1, "GDN state dimensions must fit one CUDA block")
	}
	if req.KeyHeadDim > qwen35GDNPanelMaxKeyHeadDim {
		return qwen35SequenceFailure("geometry", -1, qwen35GDNPanelKeyHeadReason)
	}
	if !(req.RMSNormEpsilon > 0) || math.IsNaN(float64(req.RMSNormEpsilon)) || math.IsInf(float64(req.RMSNormEpsilon), 0) {
		return qwen35SequenceFailure("geometry", -1, "RMS epsilon must be finite and positive")
	}
	tokens := int64(len(req.TokenIDs))
	for _, scalar := range []int{req.Hidden, req.Intermediate, req.NumHeads, req.NumKVHeads, req.HeadDim, req.RotaryDim, req.NumKeyHeads, req.NumValueHeads, req.KeyHeadDim, req.ValueHeadDim, req.ConvKernel, len(req.TokenIDs)} {
		if int64(scalar) > qwen35GDNMaxCInt {
			return qwen35SequenceFailure("geometry", -1, "a scalar dimension overflows the CUDA int ABI")
		}
	}
	for _, product := range [][]int64{
		{tokens, int64(req.Hidden)},
		{tokens, int64(req.Intermediate)},
		{tokens, int64(req.NumHeads), int64(req.HeadDim)},
		{tokens, int64(req.NumKVHeads), int64(req.HeadDim)},
	} {
		if _, ok := qwen35GDNCheckedMul(qwen35GDNMaxCInt, product...); !ok {
			return qwen35SequenceFailure("geometry", -1, "a panel element count overflows the CUDA int ABI")
		}
	}
	if len(req.Layers) == 0 || len(req.Layers)%4 != 0 || len(req.States) != len(req.Layers) || len(req.RoPEThetaForLayer) != len(req.Layers) {
		return qwen35SequenceFailure("geometry", -1, "layers must be complete four-layer hybrid groups with one state and RoPE theta per main layer")
	}
	for layer := range req.Layers {
		wantLinear := (layer+1)%4 != 0
		if req.Layers[layer].Linear != wantLinear {
			return qwen35SequenceFailure("geometry", layer, "dense Qwen3.5 requires three GDN layers followed by one full-attention layer")
		}
		theta := req.RoPEThetaForLayer[layer]
		if !(theta > 0) || math.IsNaN(theta) || math.IsInf(theta, 0) {
			return qwen35SequenceFailure("geometry", layer, "RoPE theta must be finite and positive")
		}
	}
	if len(req.Layers) == Qwen35DenseMainLayers {
		if req.Hidden != Qwen35DenseHidden || req.Intermediate != Qwen35DenseIntermediate ||
			req.NumHeads != Qwen35DenseQueryHeads || req.NumKVHeads != Qwen35DenseKVHeads ||
			req.HeadDim != Qwen35DenseHeadDim || req.RotaryDim != Qwen35DenseHeadDim/4 ||
			req.NumKeyHeads != Qwen35DenseGDNGroups || req.NumValueHeads != Qwen35DenseGDNRank ||
			req.KeyHeadDim != Qwen35DenseGDNState || req.ValueHeadDim != Qwen35DenseGDNState ||
			req.NumValueHeads*req.ValueHeadDim != Qwen35DenseGDNInner || req.ConvKernel != Qwen35DenseGDNConv {
			return qwen35SequenceFailure("production-geometry", -1, "64-layer dense checkpoint does not match Qwen3.8 27B text geometry; the trailing MTP metadata layer must not be executed")
		}
	}
	return nil
}

func qwen35SequenceSameShape(t Tensor, want ...int) bool {
	return qwen35GDNSameShape(t.Shape, want)
}

func qwen35SequenceMatrixBytes(t Tensor) (int, bool) {
	if t.Dtype == IQ2_XXS || t.Dtype == IQ2_XS {
		return qwen35SequenceIQ2MatrixBytes(t)
	}
	n := t.Numel()
	if n < 0 {
		return 0, false
	}
	switch t.Dtype {
	case F32, F16, Q8_0:
		return qwen35GDNShapeBytes(t.Shape, t.Dtype.Bytes())
	case Q4_K:
		if n%256 != 0 {
			return 0, false
		}
		return n / 256 * 144, true
	case Q5_K:
		if n%256 != 0 {
			return 0, false
		}
		return n / 256 * 176, true
	case Q6_K:
		if n%256 != 0 {
			return 0, false
		}
		return n / 256 * 210, true
	case Q2_K:
		if n%256 != 0 {
			return 0, false
		}
		return n / 256 * 84, true
	case Q3_K:
		if n%256 != 0 {
			return 0, false
		}
		return n / 256 * q3kSuperBlock, true
	case IQ4_XS:
		if n%256 != 0 {
			return 0, false
		}
		return n / 256 * iq4xsSuperBlock, true
	case IQ4_NL:
		if len(t.Shape) != 2 || t.Shape[0] <= 0 || t.Shape[1] <= 0 || t.Shape[1]%rawIQSuper != 0 ||
			int64(t.Shape[0]) > qwen35GDNMaxCInt-7 || int64(t.Shape[1]) > qwen35GDNMaxCInt {
			return 0, false
		}
		bytes, ok := qwen35GDNCheckedMul(int64(^uint(0)>>1), int64(t.Shape[0]), int64(t.Shape[1]/rawIQSuper), int64(iq4nlSuperBlock))
		return int(bytes), ok
	case Q2_0:
		if n%4 != 0 {
			return 0, false
		}
		return n / 4, true
	default:
		return 0, false
	}
}

func (c *cudaBackend) validateQwen35SequenceTensor(name string, t Tensor, matrix bool, shape ...int) error {
	if !qwen35SequenceSameShape(t, shape...) {
		return qwen35SequenceFailure("tensor-preflight", -1, fmt.Sprintf("%s shape %v, want %v", name, t.Shape, shape))
	}
	if t.Backend() != c || t.Layout != RowMajor {
		return qwen35SequenceFailure("tensor-preflight", -1, name+" must be row-major and owned by the executing CUDA backend")
	}
	buf, ok := t.buf.(*cudaBuf)
	if !ok || buf == nil || buf.ptr == nil || buf.device != 0 || buf.managed {
		return qwen35SequenceFailure("tensor-preflight", -1, name+" must have a live default-device allocation; managed memory is refused")
	}
	if err := buf.invalidStateError(name); err != nil {
		return &Qwen35SequenceError{Stage: "tensor-preflight", Layer: -1, Cause: err}
	}
	if !matrix {
		if t.Dtype != F32 || buf.n < t.Numel()*F32.Bytes() {
			return qwen35SequenceFailure("tensor-preflight", -1, name+" must be capacity-valid resident f32")
		}
		return nil
	}
	bytes, valid := qwen35SequenceMatrixBytes(t)
	if !valid || buf.n < bytes {
		return qwen35SequenceFailure("tensor-preflight", -1, name+" has unsupported dtype/packing or insufficient resident capacity")
	}
	if t.Dtype == Q8_0 && (t.Quant == nil || t.Quant.Block != q8DeviceBlock || buf.scales == nil) {
		return qwen35SequenceFailure("tensor-preflight", -1, name+" Q8_0 matrix is missing block-32 resident scales")
	}
	if t.Dtype == Q2_0 && (t.Quant == nil || t.Quant.Block <= 0 || buf.scales == nil) {
		return qwen35SequenceFailure("tensor-preflight", -1, name+" Q2_0 matrix is missing resident scales")
	}
	return nil
}

func (c *cudaBackend) validateQwen35SequenceRequestLocked(req Qwen35SequencePrefillRequest) (*cudaKV, error) {
	// Independent decode batching retains its original contiguous-only contract.
	return c.validateQwen35SequenceStoreRequestLocked(req, nil)
}

func (c *cudaBackend) validateQwen35SequenceStoreRequestLocked(req Qwen35SequencePrefillRequest, paged *cudaQwen35PagedSequence) (*cudaKV, error) {
	if req.CaptureRawHidden && (c.Qwen35SequenceRawHiddenPath() != Qwen35SequenceRawHiddenPath &&
		!(req.SplitBand && c.Qwen35SequenceSplitBandPath() == Qwen35SequenceSplitBandPath) ||
		c.capturing || c.graphOnce != nil || req.CapturePrefixReplay || len(req.FeatureLayers) != 0) {
		return nil, qwen35SequenceFailure("raw-hidden-preflight", -1,
			"raw-hidden capture requires explicit CUDA MTP admission without graph, prefix replay or feature capture")
	}
	if err := validateQwen35SequenceGeometry(req); err != nil {
		return nil, err
	}
	if int64(req.StartPos) > qwen35GDNMaxCInt-int64(len(req.TokenIDs)) {
		return nil, qwen35SequenceFailure("geometry", -1, "position range overflows the CUDA int ABI")
	}
	vocab, embeddingShape, err := qwen35SequenceEmbeddingContract(req)
	if err != nil {
		return nil, err
	}
	if err := c.validateQwen35SequenceTensor("token_embedding", req.TokenEmbedding, false, embeddingShape...); err != nil {
		return nil, err
	}
	for _, id := range req.TokenIDs {
		if id < 0 || id >= vocab {
			return nil, qwen35SequenceFailure("embedding-gather", -1, fmt.Sprintf("token id %d is outside vocabulary [0,%d)", id, vocab))
		}
	}
	if err := c.validateQwen35SequenceTensor("output_norm", req.OutputNorm, false, req.Hidden); err != nil {
		return nil, err
	}
	// Prefix-only calls never submit the vocabulary projection. Preserve the
	// original validation for a supplied head and require it for either logits
	// mode, but do not force an unused matrix to be uploaded or kept resident.
	if req.Output.Buf() != nil || req.NeedLogits || req.NeedAllLogits {
		outputTokens := 1
		if req.NeedAllLogits {
			outputTokens = len(req.TokenIDs)
		}
		if err := validateQwen35SequenceIQ2(req.Output, outputTokens, qwen35SequenceIQ2Qualification); err != nil {
			return nil, err
		}
		if err := c.validateQwen35SequenceTensor("output", req.Output, true, vocab, req.Hidden); err != nil {
			return nil, err
		}
	}
	var kv *cudaKV
	if paged != nil {
		if err := paged.validateHostLocked(req); err != nil {
			return nil, err
		}
	} else {
		var ok bool
		kv, ok = req.KV.(*cudaKV)
		if !ok || kv == nil || kv.be != c || kv.Len() != req.StartPos {
			return nil, qwen35SequenceFailure("kv-preflight", -1, "KV must belong to this CUDA backend and match start_pos")
		}
		if kv.cfg.NumKVHeads != req.NumKVHeads || kv.cfg.HeadDim != req.HeadDim || len(kv.K) < len(req.Layers)/4 || len(kv.Kraw) < len(req.Layers)/4 || len(kv.V) < len(req.Layers)/4 {
			return nil, qwen35SequenceFailure("kv-preflight", -1, "KV geometry or compact layer capacity does not match the request")
		}
		for pos, absolute := range kv.pos {
			if absolute != pos {
				return nil, qwen35SequenceFailure("kv-preflight", -1, "Qwen recurrent sequence path requires an unevicted contiguous position prefix")
			}
		}
	}
	compactAttention := 0
	statePointers := make(map[unsafe.Pointer]int)
	for index, layer := range req.Layers {
		if err := c.validateQwen35SequenceLayerLocked(req, layer, index, paged, kv, &compactAttention, statePointers); err != nil {
			return nil, err
		}
	}
	return kv, nil
}

func (c *cudaBackend) validateQwen35SequenceLayerLocked(
	req Qwen35SequencePrefillRequest,
	layer Qwen35SequenceLayer,
	index int,
	paged *cudaQwen35PagedSequence,
	kv *cudaKV,
	compactAttention *int,
	statePointers map[unsafe.Pointer]int,
) error {
	keyDim := req.NumKeyHeads * req.KeyHeadDim
	valueDim := req.NumValueHeads * req.ValueHeadDim
	convDim := 2*keyDim + valueDim
	check := func(name string, tensor Tensor, matrix bool, shape ...int) error {
		if matrix {
			if err := validateQwen35SequenceIQ2(tensor, len(req.TokenIDs), qwen35SequenceIQ2Qualification); err != nil {
				return &Qwen35SequenceError{Stage: "tensor-preflight", Layer: index, Reason: name, Cause: err}
			}
		}
		if err := c.validateQwen35SequenceTensor(name, tensor, matrix, shape...); err != nil {
			return &Qwen35SequenceError{Stage: "tensor-preflight", Layer: index, Cause: err}
		}
		return nil
	}
	if err := check("input_norm", layer.InputNorm, false, req.Hidden); err != nil {
		return err
	}
	if err := check("post_norm", layer.PostNorm, false, req.Hidden); err != nil {
		return err
	}
	if err := check("mlp_gate", layer.Gate, true, req.Intermediate, req.Hidden); err != nil {
		return err
	}
	if err := check("mlp_up", layer.Up, true, req.Intermediate, req.Hidden); err != nil {
		return err
	}
	if err := check("mlp_down", layer.Down, true, req.Hidden, req.Intermediate); err != nil {
		return err
	}
	if layer.Linear {
		if err := check("gdn_in_qkv", layer.GDNInQKV, true, convDim, req.Hidden); err != nil {
			return err
		}
		if err := check("gdn_in_z", layer.GDNInZ, true, valueDim, req.Hidden); err != nil {
			return err
		}
		if err := check("gdn_in_b", layer.GDNInB, true, req.NumValueHeads, req.Hidden); err != nil {
			return err
		}
		if err := check("gdn_in_a", layer.GDNInA, true, req.NumValueHeads, req.Hidden); err != nil {
			return err
		}
		for name, tensor := range map[string]Tensor{"gdn_in_qkv": layer.GDNInQKV, "gdn_in_z": layer.GDNInZ, "gdn_in_b": layer.GDNInB, "gdn_in_a": layer.GDNInA, "gdn_out": layer.GDNOut} {
			if tensor.Dtype != F32 && tensor.Dtype != Q8_0 && !qwen35GDNPackedInput(tensor) {
				return qwen35SequenceFailure("tensor-preflight", index, name+" has an unsupported GDN projection dtype")
			}
			if err := c.validateQwen35GDNPackedInput(name, tensor, len(req.TokenIDs)); err != nil {
				return &Qwen35SequenceError{Stage: "tensor-preflight", Layer: index, Cause: err}
			}
		}
		convShapeOK := qwen35SequenceSameShape(layer.GDNConv, convDim*req.ConvKernel) || qwen35SequenceSameShape(layer.GDNConv, convDim, req.ConvKernel) || qwen35SequenceSameShape(layer.GDNConv, convDim, 1, req.ConvKernel)
		if !convShapeOK {
			return qwen35SequenceFailure("tensor-preflight", index, fmt.Sprintf("gdn_conv shape %v is not a depthwise [%d x %d] kernel", layer.GDNConv.Shape, convDim, req.ConvKernel))
		}
		if err := check("gdn_conv", layer.GDNConv, false, layer.GDNConv.Shape...); err != nil {
			return err
		}
		if err := check("gdn_A_log", layer.GDNALog, false, req.NumValueHeads); err != nil {
			return err
		}
		if err := check("gdn_dt_bias", layer.GDNDTBias, false, req.NumValueHeads); err != nil {
			return err
		}
		if err := check("gdn_norm", layer.GDNNorm, false, req.ValueHeadDim); err != nil {
			return err
		}
		if err := check("gdn_out", layer.GDNOut, true, req.Hidden, valueDim); err != nil {
			return err
		}
		if layer.GDNOutTiled {
			return qwen35SequenceFailure("tensor-preflight", index, "gdn_out in tiled input-column order needs a value-head tiling pass the CUDA sequence primitive does not run")
		}
		state := req.States[index]
		if err := check("gdn_conv_state", state.Conv, false, req.ConvKernel-1, convDim); err != nil {
			return err
		}
		if err := check("gdn_recurrent_state", state.Recurrent, false, req.NumValueHeads, req.KeyHeadDim, req.ValueHeadDim); err != nil {
			return err
		}
		if state.Conv.buf.(*cudaBuf).class != MemoryKVCache || state.Recurrent.buf.(*cudaBuf).class != MemoryKVCache || state.Conv.buf.(*cudaBuf).ptr == state.Recurrent.buf.(*cudaBuf).ptr {
			return qwen35SequenceFailure("state-preflight", index, "GDN state must use distinct durable KV-cache allocations")
		}
		for _, stateBuf := range []*cudaBuf{state.Conv.buf.(*cudaBuf), state.Recurrent.buf.(*cudaBuf)} {
			if prior, aliased := statePointers[stateBuf.ptr]; aliased {
				return qwen35SequenceFailure("state-preflight", index, fmt.Sprintf("GDN state aliases layer %d persistent state", prior))
			}
			statePointers[stateBuf.ptr] = index
		}
		for name, operand := range map[string]Tensor{
			"input_norm": layer.InputNorm, "post_norm": layer.PostNorm,
			"gdn_in_qkv": layer.GDNInQKV, "gdn_in_z": layer.GDNInZ,
			"gdn_in_b": layer.GDNInB, "gdn_in_a": layer.GDNInA,
			"gdn_conv": layer.GDNConv, "gdn_A_log": layer.GDNALog,
			"gdn_dt_bias": layer.GDNDTBias, "gdn_norm": layer.GDNNorm,
			"gdn_out": layer.GDNOut, "mlp_gate": layer.Gate,
			"mlp_up": layer.Up, "mlp_down": layer.Down,
		} {
			operandPointer := operand.buf.(*cudaBuf).ptr
			if operandPointer == state.Conv.buf.(*cudaBuf).ptr || operandPointer == state.Recurrent.buf.(*cudaBuf).ptr {
				return qwen35SequenceFailure("state-preflight", index, name+" aliases mutable GDN state")
			}
		}
	} else {
		qWidth := req.NumHeads * req.HeadDim
		kvWidth := req.NumKVHeads * req.HeadDim
		if err := check("attention_qg", layer.Q, true, 2*qWidth, req.Hidden); err != nil {
			return err
		}
		if err := check("attention_k", layer.K, true, kvWidth, req.Hidden); err != nil {
			return err
		}
		if err := check("attention_v", layer.V, true, kvWidth, req.Hidden); err != nil {
			return err
		}
		if err := check("attention_o", layer.O, true, req.Hidden, qWidth); err != nil {
			return err
		}
		if layer.QNorm.Buf() != nil {
			if err := check("attention_q_norm", layer.QNorm, false, req.HeadDim); err != nil {
				return err
			}
		}
		if layer.KNorm.Buf() != nil {
			if err := check("attention_k_norm", layer.KNorm, false, req.HeadDim); err != nil {
				return err
			}
		}
		if (layer.QNorm.Buf() == nil) != (layer.KNorm.Buf() == nil) {
			return qwen35SequenceFailure("tensor-preflight", index, "Q/K normalization weights must be both present or both absent")
		}
		if paged == nil {
			width := kv.stride()
			for _, cache := range []dslice{kv.Kraw[*compactAttention], kv.K[*compactAttention], kv.V[*compactAttention]} {
				if cache.len != req.StartPos*width {
					return qwen35SequenceFailure("kv-preflight", index, "compact attention cache length does not match start_pos")
				}
			}
		}
		*compactAttention++
	}
	return nil
}

func (c *cudaBackend) qwen35SequenceReleaseSinceLocked(start int, keep ...*cudaBuf) {
	if start < 0 || start > len(c.transient) {
		return
	}
	protected := func(candidate *cudaBuf) bool {
		for _, b := range keep {
			if b == candidate {
				return true
			}
		}
		return false
	}
	var release []*cudaBuf
	for _, b := range c.transient[start:] {
		if !protected(b) {
			release = append(release, b)
		}
	}
	c.releaseTransientBuffers(release)
}

func (c *cudaBackend) qwen35SequencePoisonStates(req Qwen35SequencePrefillRequest) {
	for index, layer := range req.Layers {
		if !layer.Linear {
			continue
		}
		if b, ok := req.States[index].Conv.buf.(*cudaBuf); ok {
			atomic.StoreUint32(&b.invalid, 1)
		}
		if b, ok := req.States[index].Recurrent.buf.(*cudaBuf); ok {
			atomic.StoreUint32(&b.invalid, 1)
		}
	}
}

// cudaSequenceSplitStatusError keeps the exact CUDA status and allocation cause.
// Generic ObserveError does not recognize CUDAOpError: callers explicitly latch
// fence/retirement failures rather than silently permitting another submission.
func cudaSequenceSplitStatusError(status C.fcuda_sequence_split_status) error {
	stage := "contract"
	switch status.phase {
	case C.FCUDA_SEQUENCE_SPLIT_ALLOCATE:
		stage = "allocate"
	case C.FCUDA_SEQUENCE_SPLIT_ROLLBACK:
		stage = "rollback-retirement"
	case C.FCUDA_SEQUENCE_SPLIT_FENCE:
		stage = "fence"
	case C.FCUDA_SEQUENCE_SPLIT_FREE:
		stage = "retirement"
	case C.FCUDA_SEQUENCE_SPLIT_QUARANTINE:
		stage = "quarantine"
	case C.FCUDA_SEQUENCE_SPLIT_CAPTURE_QUERY:
		stage = "capture-query"
	}
	var cause error = &CUDAOpError{Op: "Qwen35SequencePrefill", Site: "split-scratch-" + stage,
		Msg: "private sequence split scratch " + stage + " failed", Code: int(status.code), Class: MemoryScratchpad}
	if status.allocation_code != 0 {
		allocation := &DeviceAllocError{Bytes: int(status.failed_bytes), Site: "qwen35-sequence split scratch", Class: MemoryScratchpad}
		allocationStatus := &CUDAOpError{Op: "Qwen35SequencePrefill", Site: "split-scratch-allocate",
			Msg: "private sequence split scratch allocation failed", Code: int(status.allocation_code), Class: MemoryScratchpad}
		cause = errors.Join(allocation, allocationStatus, cause)
	}
	return &Qwen35SequenceError{Stage: "split-scratch-" + stage, Layer: -1, Cause: cause}
}

func (c *cudaBackend) reserveCUDASequenceKVLocked(req Qwen35SequencePrefillRequest, kv *cudaKV, paged *cudaQwen35PagedSequence, tokens int) (uint64, error) {
	if paged != nil {
		before := uint64(C.fcuda_h2dxfer_bytes())
		if err := paged.prepareLocked(); err != nil {
			return 0, err
		}
		after := uint64(C.fcuda_h2dxfer_bytes())
		if after < before {
			return 0, qwen35SequenceFailure("paged-control-counter", -1, "H2D counter wrapped during preparation")
		}
		return after - before, nil
	}
	if err := c.qwen35SequenceReserveKVLocked(kv, len(req.Layers)/4, (req.StartPos+tokens)*kv.stride()); err != nil {
		return 0, err
	}
	return 0, nil
}

func (c *cudaBackend) gatherCUDASequenceEmbeddingsLocked(req Qwen35SequencePrefillRequest, tokens int) (Tensor, *cudaBuf, error) {
	if req.TokenEmbeddingRows {
		x, xBuf, err := c.qwen35SequenceAllocLocked([]int{tokens, req.Hidden}, "embedding-row-panel")
		if err == nil {
			C.fcuda_d2d(xBuf.ptr, req.TokenEmbedding.buf.(*cudaBuf).ptr, C.size_t(tokens*req.Hidden*F32.Bytes()))
		}
		return x, xBuf, err
	}
	return c.qwen35SequenceEmbeddingLocked(req.TokenEmbedding, req.TokenIDs, req.Hidden)
}

func (c *cudaBackend) runCUDASequenceAttentionLayer(
	req Qwen35SequencePrefillRequest,
	layer Qwen35SequenceLayer,
	index, compactAttention, tokens int,
	x, normed Tensor,
	normBuf *cudaBuf,
	kv *cudaKV,
	paged *cudaQwen35PagedSequence,
) (Tensor, *cudaBuf, bool, error) {
	qg, qgBuf, qErr := c.qwen35SequenceMatMulLocked(layer.Q, normed, tokens, "attention-qg")
	if qErr != nil {
		return Tensor{}, nil, false, &Qwen35SequenceError{Stage: "attention-qg", Layer: index, Cause: qErr}
	}
	kRaw, kRawBuf, kErr := c.qwen35SequenceMatMulLocked(layer.K, normed, tokens, "attention-k")
	if kErr != nil {
		return Tensor{}, nil, false, &Qwen35SequenceError{Stage: "attention-k", Layer: index, Cause: kErr}
	}
	value, valueBuf, vErr := c.qwen35SequenceMatMulLocked(layer.V, normed, tokens, "attention-v")
	if vErr != nil {
		return Tensor{}, nil, false, &Qwen35SequenceError{Stage: "attention-v", Layer: index, Cause: vErr}
	}
	q, qBuf, gate, gateBuf, splitErr := c.qwen35SequenceSplitQGLocked(qg, tokens, req.NumHeads, req.HeadDim)
	if splitErr != nil {
		return Tensor{}, nil, false, &Qwen35SequenceError{Stage: "attention-split", Layer: index, Cause: splitErr}
	}
	c.releaseTransientBuffers([]*cudaBuf{qgBuf})
	var qRoPE Tensor
	var qRoPEBuf *cudaBuf
	fused := false
	var postErr error
	if paged == nil {
		qRoPE, qRoPEBuf, fused, postErr = c.qwen35SequenceAttentionPostprocessLocked(q, kRaw, value, layer.QNorm, layer.KNorm, kv, compactAttention, tokens, req.StartPos, req.RotaryDim, req.RMSNormEpsilon, req.RoPEThetaForLayer[index])
	}
	if postErr != nil {
		c.qwen35SequencePoisonStates(req)
		return Tensor{}, nil, false, postErr
	}
	var kRoPEBuf *cudaBuf
	if !fused {
		if layer.QNorm.Buf() != nil {
			qNormed, qNormBuf, qNormErr := c.qwen35SequenceRMSNormLocked(q, layer.QNorm, tokens*req.NumHeads, req.RMSNormEpsilon, "attention-q-norm")
			if qNormErr != nil {
				return Tensor{}, nil, false, &Qwen35SequenceError{Stage: "attention-q-norm", Layer: index, Cause: qNormErr}
			}
			kNormed, kNormBuf, kNormErr := c.qwen35SequenceRMSNormLocked(kRaw, layer.KNorm, tokens*req.NumKVHeads, req.RMSNormEpsilon, "attention-k-norm")
			if kNormErr != nil {
				return Tensor{}, nil, false, &Qwen35SequenceError{Stage: "attention-k-norm", Layer: index, Cause: kNormErr}
			}
			c.releaseTransientBuffers([]*cudaBuf{qBuf, kRawBuf})
			q, qBuf, kRaw, kRawBuf = qNormed, qNormBuf, kNormed, kNormBuf
		}
		var kRoPE Tensor
		var ropeErr error
		qRoPE, qRoPEBuf, kRoPE, kRoPEBuf, ropeErr = c.qwen35SequenceRoPELocked(q, kRaw, tokens, req.StartPos, req.NumHeads, req.NumKVHeads, req.HeadDim, req.RotaryDim, req.RoPEThetaForLayer[index])
		if ropeErr != nil {
			return Tensor{}, nil, false, &Qwen35SequenceError{Stage: "attention-rope", Layer: index, Cause: ropeErr}
		}
		var appendErr error
		if paged != nil {
			appendErr = paged.appendLocked(compactAttention, kRaw, kRoPE, value)
		} else {
			appendErr = c.qwen35SequenceAppendKVLocked(kv, compactAttention, kRaw, kRoPE, value, req.StartPos, tokens)
		}
		if appendErr != nil {
			return Tensor{}, nil, false, appendErr
		}
	}
	c.releaseTransientBuffers([]*cudaBuf{qBuf})
	var attn Tensor
	var attnBuf *cudaBuf
	var attnErr error
	if paged != nil {
		attn, attnBuf, attnErr = paged.attentionLocked(qRoPE, compactAttention, req.NumHeads, float32(1/math.Sqrt(float64(req.HeadDim))))
	} else {
		attn, attnBuf, attnErr = c.qwen35SequenceAttentionLocked(qRoPE, kv, compactAttention, tokens, req.StartPos, req.NumHeads, float32(1/math.Sqrt(float64(req.HeadDim))))
	}
	if attnErr != nil {
		return Tensor{}, nil, false, &Qwen35SequenceError{Stage: "causal-attention", Layer: index, Cause: attnErr}
	}
	C.fcuda_sigmoid_mul_f32(c.cf(attn), c.cf(gate), C.int(tokens*req.NumHeads*req.HeadDim))
	projected, projectedBuf, projectErr := c.qwen35SequenceMatMulLocked(layer.O, attn, tokens, "attention-output")
	if projectErr != nil {
		return Tensor{}, nil, false, &Qwen35SequenceError{Stage: "attention-output", Layer: index, Cause: projectErr}
	}
	postNorm, postNormBuf, fusedResidual, residualErr := c.qwen35SequenceResidualNormLocked(x, projected, layer.PostNorm, tokens, req.RMSNormEpsilon)
	if residualErr != nil {
		c.qwen35SequencePoisonStates(req)
		return Tensor{}, nil, false, &Qwen35SequenceError{Stage: "residual-post-norm", Layer: index, Cause: residualErr}
	}
	if !fusedResidual {
		C.fcuda_add_f32(c.cf(x), c.cf(projected), C.int(tokens*req.Hidden))
	}
	c.releaseTransientBuffers([]*cudaBuf{normBuf, kRawBuf, valueBuf, qRoPEBuf, kRoPEBuf, gateBuf, attnBuf, projectedBuf})
	return postNorm, postNormBuf, fusedResidual, nil
}

func (c *cudaBackend) runCUDASequenceFFNLayer(req Qwen35SequencePrefillRequest, layer Qwen35SequenceLayer, index, tokens int, x, postNorm Tensor, postNormBuf *cudaBuf, fusedResidual bool) error {
	if !fusedResidual {
		var postErr error
		postNorm, postNormBuf, postErr = c.qwen35SequenceRMSNormLocked(x, layer.PostNorm, tokens, req.RMSNormEpsilon, "post-attention-norm")
		if postErr != nil {
			return &Qwen35SequenceError{Stage: "post-attention-norm", Layer: index, Cause: postErr}
		}
	}
	gate, gateBuf, gateErr := c.qwen35SequenceMatMulLocked(layer.Gate, postNorm, tokens, "ffn-gate")
	if gateErr != nil {
		return &Qwen35SequenceError{Stage: "ffn-gate", Layer: index, Cause: gateErr}
	}
	up, upBuf, upErr := c.qwen35SequenceMatMulLocked(layer.Up, postNorm, tokens, "ffn-up")
	if upErr != nil {
		return &Qwen35SequenceError{Stage: "ffn-up", Layer: index, Cause: upErr}
	}
	C.fcuda_swiglu_f32(c.cf(gate), c.cf(up), c.cf(gate), C.int(tokens*req.Intermediate))
	delta, deltaBuf, downErr := c.qwen35SequenceMatMulLocked(layer.Down, gate, tokens, "ffn-down")
	if downErr != nil {
		return &Qwen35SequenceError{Stage: "ffn-down", Layer: index, Cause: downErr}
	}
	C.fcuda_add_f32(c.cf(x), c.cf(delta), C.int(tokens*req.Hidden))
	c.releaseTransientBuffers([]*cudaBuf{postNormBuf, gateBuf, upBuf, deltaBuf})
	return nil
}

func (c *cudaBackend) Qwen35SequencePrefill(req Qwen35SequencePrefillRequest) (result Qwen35SequencePrefillResult, err error) {
	if err := c.admitCUDASequencePrefill(req); err != nil {
		return result, err
	}
	waitStarted := c.startCUDASequenceProfileWait()
	cudaMu.Lock()
	defer cudaMu.Unlock()
	if !waitStarted.IsZero() {
		defer c.observeCUDASequenceLockWait(waitStarted)
	}
	if err := c.admitCUDASequencePrefill(req); err != nil {
		return result, err
	}
	var paged *cudaQwen35PagedSequence
	if k, ok := req.KV.(*cudaPagedKV); ok {
		paged = &cudaQwen35PagedSequence{c: c, k: k}
	}
	transientStart := len(c.transient)
	var rawHiddenRows Tensor
	var rawHiddenBuf *cudaBuf
	failed := true
	statesMayHaveAdvanced := false
	defer func() {
		if failed {
			if paged != nil {
				paged.abortLocked()
			}
			if rawHiddenBuf != nil {
				atomic.StoreUint32(&rawHiddenBuf.invalid, 1)
			}
			var launch *CUDAOpError
			if statesMayHaveAdvanced || (errors.As(err, &launch) && (launch.Op == cudaQwen35IQ2SequenceOp || launch.Op == cudaQ56KMMQOp)) {
				c.qwen35SequencePoisonStates(req)
			}
			c.qwen35SequenceReleaseSinceLocked(transientStart)
		}
	}()
	kv, err := c.validateQwen35SequenceStoreRequestLocked(req, paged)
	if err != nil {
		return result, err
	}
	tokens, splitToken, splitErr := c.admitAndBeginCUDASequenceSplitLocked(req)
	if splitErr != nil {
		return result, splitErr
	}
	finishSplit := func() error {
		if splitToken == 0 {
			return nil
		}
		token := splitToken
		splitToken = 0 // one retirement attempt, including panic/Goexit unwind
		var status C.fcuda_sequence_split_status
		if code := int(C.fcuda_sequence_split_end(token, &status)); code != 0 {
			if paged != nil || req.CaptureRawHidden || qwen35SequenceIQ2Qualification || cudaQ56KMMQQualification {
				cudaQwen35IQ2SequenceRetirementFailedLocked(code)
			}
			c.faultLatch.Observe(DeviceFaultExecution, "qwen35-sequence-split-end", int(status.code))
			return cudaSequenceSplitStatusError(status)
		}
		atomic.AddUint64(&c.fenceGen, 1)
		return nil
	}
	defer func() {
		if cleanupErr := finishSplit(); cleanupErr != nil {
			for i := transientStart; i < len(c.transient); i++ {
				atomic.StoreUint32(&c.transient[i].invalid, 1)
			}
			c.qwen35SequencePoisonStates(req)
			result = Qwen35SequencePrefillResult{}
			failed = true
			err = errors.Join(err, cleanupErr)
		}
	}()
	// BEGIN sequence KV reservation.
	x, xBuf, pagedControlH2D, h2dStart, d2hStart, h2dAfterGather, d2hAfterGather, err := c.prepareCUDASequenceExecutionLocked(req, kv, paged, tokens)
	if err != nil {
		return result, err
	}
	compactAttention := 0
	for index, layer := range req.Layers {
		normed, normBuf, normErr := c.qwen35SequenceRMSNormLocked(x, layer.InputNorm, tokens, req.RMSNormEpsilon, "input-norm")
		if normErr != nil {
			return result, &Qwen35SequenceError{Stage: "input-norm", Layer: index, Cause: normErr}
		}
		if layer.Linear {
			statesMayHaveAdvanced = true
			branch, branchBuf, branchErr := c.qwen35SequenceGDNLocked(normed, layer, req.States[index], req, tokens, index)
			if branchErr != nil {
				return result, branchErr
			}
			if err := c.finishCUDASequenceGDNAndFFNLocked(req, layer, index, tokens, x, branch, normBuf, branchBuf); err != nil {
				return result, err
			}
		} else if err := c.runCUDASequenceAttentionAndFFNLocked(req, layer, index, compactAttention, tokens, x, normed, normBuf, kv, paged); err != nil {
			return result, err
		} else {
			compactAttention++
		}
	}
	// BEGIN CUDA raw-hidden publication tail.
	if req.CaptureRawHidden {
		rawHiddenRows, rawHiddenBuf = x, xBuf
	}
	var finalPanel, last Tensor
	var finalPanelBuf, lastBuf *cudaBuf
	if !req.NeedAllLogits {
		var allocErr error
		last, lastBuf, allocErr = c.qwen35SequenceAllocLocked([]int{req.Hidden}, "last-hidden")
		if allocErr != nil {
			return result, allocErr
		}
		C.fcuda_rmsnorm_f32((*C.float)(offsetF(unsafe.Pointer(c.cf(x)), (tokens-1)*req.Hidden)), c.cf(req.OutputNorm), c.cf(last), C.int(1), C.int(req.Hidden), C.float(req.RMSNormEpsilon))
	} else {
		var finalErr, allocErr error
		finalPanel, finalPanelBuf, finalErr = c.qwen35SequenceRMSNormLocked(x, req.OutputNorm, tokens, req.RMSNormEpsilon, "output-norm")
		if finalErr != nil {
			return result, finalErr
		}
		last, lastBuf, allocErr = c.qwen35SequenceAllocLocked([]int{req.Hidden}, "last-hidden")
		if allocErr != nil {
			return result, allocErr
		}
		C.fcuda_d2d(lastBuf.ptr, offsetF(finalPanelBuf.ptr, (tokens-1)*req.Hidden), C.size_t(req.Hidden*F32.Bytes()))
	}
	var logitsRows Tensor
	var logitsRowsBuf *cudaBuf
	if req.NeedAllLogits {
		if splitErr := finishSplit(); splitErr != nil {
			for i := transientStart; i < len(c.transient); i++ {
				atomic.StoreUint32(&c.transient[i].invalid, 1)
			}
			c.qwen35SequencePoisonStates(req)
			result = Qwen35SequencePrefillResult{}
			return result, splitErr
		}
		logitsRows, logitsRowsBuf, err = c.qwen35SequenceMatMulLocked(req.Output, finalPanel, tokens, "output-all-head")
		if err != nil {
			return result, err
		}
		logitsRows.Shape = []int{tokens, req.Output.Shape[0]}
	}
	if rawHiddenBuf == nil {
		c.releaseTransientBuffers([]*cudaBuf{xBuf, finalPanelBuf})
	} else {
		c.releaseTransientBuffers([]*cudaBuf{finalPanelBuf})
	}
	var logits Tensor
	var logitsBuf *cudaBuf
	if req.NeedLogits {
		logits, logitsBuf, err = c.qwen35SequenceMatMulLocked(req.Output, last, 1, "output-head")
		if err != nil {
			return result, err
		}
		logits.Shape = []int{req.Output.Shape[0]}
	}
	var finalFenceErr error
	if splitToken != 0 {
		finalFenceErr = finishSplit()
	} else {
		finalFenceErr = c.qwen35SequenceSyncLocked()
	}
	if err := finalFenceErr; err != nil {
		atomic.StoreUint32(&lastBuf.invalid, 1)
		if logitsBuf != nil {
			atomic.StoreUint32(&logitsBuf.invalid, 1)
		}
		if logitsRowsBuf != nil {
			atomic.StoreUint32(&logitsRowsBuf.invalid, 1)
		}
		c.qwen35SequencePoisonStates(req)
		c.faultLatch.ObserveError(err, "qwen35-sequence-final-fence")
		return result, err
	}
	if paged != nil {
		paged.drained, paged.executing = true, false
	}
	h2dEnd, d2hEnd := uint64(C.fcuda_h2dxfer_bytes()), uint64(C.fcuda_hostxfer_bytes())
	transfers := Qwen35SequenceTransferCounters{H2DBytes: h2dEnd - h2dStart, D2HBytes: d2hEnd - d2hStart, ActivationH2DBytes: h2dEnd - h2dAfterGather, ActivationD2HBytes: d2hEnd - d2hAfterGather}
	if paged != nil {
		if pagedControlH2D > ^uint64(0)-transfers.H2DBytes {
			return result, qwen35SequenceFailure("paged-control-counter", -1, "total H2D overflow")
		}
		transfers.H2DBytes += pagedControlH2D
	}
	if transfers.ActivationH2DBytes != 0 || transfers.ActivationD2HBytes != 0 {
		c.qwen35SequencePoisonStates(req)
		return result, qwen35SequenceFailure("transfer-witness", -1, fmt.Sprintf("activation traffic H2D=%d D2H=%d", transfers.ActivationH2DBytes, transfers.ActivationD2HBytes))
	}
	c.qwen35SequenceReleaseSinceLocked(transientStart, lastBuf, logitsBuf, logitsRowsBuf, rawHiddenBuf)
	if paged != nil {
		if err := paged.completeLocked(); err != nil {
			return result, err
		}
	}
	result = Qwen35SequencePrefillResult{LastHidden: last, RawHiddenRows: rawHiddenRows, Logits: logits, LogitsRows: logitsRows, Tokens: tokens, Transfers: transfers}
	failed = false
	return result, nil
	// END CUDA raw-hidden publication tail.
}

func (c *cudaBackend) admitCUDASequencePrefill(req Qwen35SequencePrefillRequest) error {
	if admitErr := c.faultLatch.Admit("qwen35-sequence-prefill"); admitErr != nil {
		return &Qwen35SequenceError{Stage: "device-admission", Layer: -1, Cause: admitErr}
	}
	return nil
}

func (c *cudaBackend) startCUDASequenceProfileWait() time.Time {
	if cudaKernelProfileOn {
		return time.Now()
	}
	return time.Time{}
}

func (c *cudaBackend) admitAndBeginCUDASequenceSplitLocked(req Qwen35SequencePrefillRequest) (int, C.ulonglong, error) {
	tokens := len(req.TokenIDs)
	if err := c.validateCUDASequenceQ56KLocked(req, tokens); err != nil {
		return 0, 0, err
	}
	splitToken, err := c.beginCUDASequenceSplitLocked(req)
	return tokens, splitToken, err
}

func (c *cudaBackend) beginCUDASequenceSplitLocked(req Qwen35SequencePrefillRequest) (C.ulonglong, error) {
	arm, armErr := CUDAQ4KPrefillArmInUse()
	plan, planErr := planCUDASequenceSplitScratch(req, arm, armErr)
	if planErr != nil {
		return 0, planErr
	}
	var splitToken C.ulonglong
	if plan.weightHalfBytes != 0 {
		if c.promptPanel {
			return 0, qwen35SequenceFailure("split-scratch-scope", -1, "dense prompt panel scope is already open")
		}
		var status C.fcuda_sequence_split_status
		if C.fcuda_sequence_split_begin(C.size_t(plan.weightHalfBytes), C.size_t(plan.activationHalfBytes), &splitToken, &status) != 0 {
			if status.phase != C.FCUDA_SEQUENCE_SPLIT_CONTRACT &&
				(status.phase != C.FCUDA_SEQUENCE_SPLIT_ALLOCATE || status.allocation_was_oom == 0) {
				c.faultLatch.Observe(DeviceFaultExecution, "qwen35-sequence-split-begin", int(status.code))
			}
			return 0, cudaSequenceSplitStatusError(status)
		}
	}
	return splitToken, nil
}

func (c *cudaBackend) observeCUDASequenceLockWait(waitStarted time.Time) {
	acquired := time.Now()
	wait := acquired.Sub(waitStarted)
	cudaQwen35SequenceLocks.observe(wait, time.Since(acquired))
}

func (c *cudaBackend) prepareCUDASequenceExecutionLocked(req Qwen35SequencePrefillRequest, kv *cudaKV, paged *cudaQwen35PagedSequence, tokens int) (Tensor, *cudaBuf, uint64, uint64, uint64, uint64, uint64, error) {
	pagedControlH2D, err := c.reserveCUDASequenceKVLocked(req, kv, paged, tokens)
	if err != nil {
		return Tensor{}, nil, 0, 0, 0, 0, 0, err
	}
	h2dStart, d2hStart := uint64(C.fcuda_h2dxfer_bytes()), uint64(C.fcuda_hostxfer_bytes())
	if paged != nil {
		paged.executing = true
		paged.drained = false
	}
	x, xBuf, err := c.gatherCUDASequenceEmbeddingsLocked(req, tokens)
	if err != nil {
		return Tensor{}, nil, 0, 0, 0, 0, 0, &Qwen35SequenceError{Stage: "embedding-gather", Layer: -1, Cause: err}
	}
	h2dAfterGather, d2hAfterGather := uint64(C.fcuda_h2dxfer_bytes()), uint64(C.fcuda_hostxfer_bytes())
	return x, xBuf, pagedControlH2D, h2dStart, d2hStart, h2dAfterGather, d2hAfterGather, nil
}

func (c *cudaBackend) finishCUDASequenceGDNAndFFNLocked(req Qwen35SequencePrefillRequest, layer Qwen35SequenceLayer, index, tokens int, x, branch Tensor, normBuf, branchBuf *cudaBuf) error {
	postNorm, postNormBuf, fusedResidual, resErr := c.finishCUDASequenceGDNLayer(req, layer, index, tokens, x, branch, normBuf, branchBuf)
	if resErr != nil {
		return resErr
	}
	return c.runCUDASequenceFFNLayer(req, layer, index, tokens, x, postNorm, postNormBuf, fusedResidual)
}

func (c *cudaBackend) runCUDASequenceAttentionAndFFNLocked(req Qwen35SequencePrefillRequest, layer Qwen35SequenceLayer, index, compactAttention, tokens int, x, normed Tensor, normBuf *cudaBuf, kv *cudaKV, paged *cudaQwen35PagedSequence) error {
	postNorm, postNormBuf, fusedResidual, attnErr := c.runCUDASequenceAttentionLayer(req, layer, index, compactAttention, tokens, x, normed, normBuf, kv, paged)
	if attnErr != nil {
		return attnErr
	}
	return c.runCUDASequenceFFNLayer(req, layer, index, tokens, x, postNorm, postNormBuf, fusedResidual)
}

func (c *cudaBackend) validateCUDASequenceQ56KLocked(req Qwen35SequencePrefillRequest, tokens int) error {
	headRows := 0
	if req.NeedLogits {
		headRows = 1
	}
	if err := c.validateQ56KOperation(req, tokens, headRows); err != nil {
		return &Qwen35SequenceError{Stage: "q56-operation-admission", Layer: -1, Cause: err}
	}
	return nil
}

func (c *cudaBackend) finishCUDASequenceGDNLayer(
	req Qwen35SequencePrefillRequest,
	layer Qwen35SequenceLayer,
	index, tokens int,
	x, branch Tensor,
	normBuf, branchBuf *cudaBuf,
) (Tensor, *cudaBuf, bool, error) {
	postNorm, postNormBuf, fusedResidual, residualErr := c.qwen35SequenceResidualNormLocked(x, branch, layer.PostNorm, tokens, req.RMSNormEpsilon)
	if residualErr != nil {
		c.qwen35SequencePoisonStates(req)
		return Tensor{}, nil, false, &Qwen35SequenceError{Stage: "residual-post-norm", Layer: index, Cause: residualErr}
	}
	if !fusedResidual {
		C.fcuda_add_f32(c.cf(x), c.cf(branch), C.int(tokens*req.Hidden))
	}
	c.releaseTransientBuffers([]*cudaBuf{normBuf, branchBuf})
	return postNorm, postNormBuf, fusedResidual, nil
}

func (c *cudaBackend) runCUDASequenceOutputNormLocked(req Qwen35SequencePrefillRequest, x Tensor, tokens int) (Tensor, *cudaBuf, Tensor, *cudaBuf, error) {
	if !req.NeedAllLogits {
		last, lastBuf, allocErr := c.qwen35SequenceAllocLocked([]int{req.Hidden}, "last-hidden")
		if allocErr != nil {
			return Tensor{}, nil, Tensor{}, nil, allocErr
		}
		C.fcuda_rmsnorm_f32((*C.float)(offsetF(unsafe.Pointer(c.cf(x)), (tokens-1)*req.Hidden)), c.cf(req.OutputNorm), c.cf(last), C.int(1), C.int(req.Hidden), C.float(req.RMSNormEpsilon))
		return Tensor{}, nil, last, lastBuf, nil
	}
	finalPanel, finalPanelBuf, finalErr := c.qwen35SequenceRMSNormLocked(x, req.OutputNorm, tokens, req.RMSNormEpsilon, "output-norm")
	if finalErr != nil {
		return Tensor{}, nil, Tensor{}, nil, finalErr
	}
	last, lastBuf, allocErr := c.qwen35SequenceAllocLocked([]int{req.Hidden}, "last-hidden")
	if allocErr != nil {
		return Tensor{}, nil, Tensor{}, nil, allocErr
	}
	C.fcuda_d2d(lastBuf.ptr, offsetF(finalPanelBuf.ptr, (tokens-1)*req.Hidden), C.size_t(req.Hidden*F32.Bytes()))
	return finalPanel, finalPanelBuf, last, lastBuf, nil
}

func (c *cudaBackend) settleCUDASequencePrefillTransfersLocked(
	req Qwen35SequencePrefillRequest,
	paged *cudaQwen35PagedSequence,
	h2dStart, d2hStart, h2dAfterGather, d2hAfterGather, pagedControlH2D uint64,
	transientStart int,
	lastBuf, logitsBuf, logitsRowsBuf, rawHiddenBuf *cudaBuf,
) (Qwen35SequenceTransferCounters, error) {
	if paged != nil {
		paged.drained, paged.executing = true, false
	}
	h2dEnd, d2hEnd := uint64(C.fcuda_h2dxfer_bytes()), uint64(C.fcuda_hostxfer_bytes())
	transfers := Qwen35SequenceTransferCounters{H2DBytes: h2dEnd - h2dStart, D2HBytes: d2hEnd - d2hStart, ActivationH2DBytes: h2dEnd - h2dAfterGather, ActivationD2HBytes: d2hEnd - d2hAfterGather}
	if paged != nil {
		if pagedControlH2D > ^uint64(0)-transfers.H2DBytes {
			return transfers, qwen35SequenceFailure("paged-control-counter", -1, "total H2D overflow")
		}
		transfers.H2DBytes += pagedControlH2D
	}
	if transfers.ActivationH2DBytes != 0 || transfers.ActivationD2HBytes != 0 {
		c.qwen35SequencePoisonStates(req)
		return transfers, qwen35SequenceFailure("transfer-witness", -1, fmt.Sprintf("activation traffic H2D=%d D2H=%d", transfers.ActivationH2DBytes, transfers.ActivationD2HBytes))
	}
	if paged != nil {
		c.qwen35SequenceReleaseSinceLocked(transientStart, lastBuf, logitsBuf, logitsRowsBuf, rawHiddenBuf)
		if err := paged.completeLocked(); err != nil {
			return transfers, err
		}
	}
	return transfers, nil
}

// Admit only weights that will actually select the new P1..3 arm, before KV,
// state or scratch work. A batch passes its true lanes for the always-run head;
// ordinary prefill may request a separate P1 head after a large panel.
// Future intermediate activations are still checked before each projection.
func (c *cudaBackend) validateQ56KOperation(req Qwen35SequencePrefillRequest, panelRows, headRows int) error {
	check := func(w Tensor) error { return c.validateQ56KProjectionWeight(w, panelRows) }
	for _, layer := range req.Layers {
		for _, w := range []Tensor{layer.Gate, layer.Up, layer.Down} {
			if err := check(w); err != nil {
				return err
			}
		}
		weights := []Tensor{layer.Q, layer.K, layer.V, layer.O}
		if layer.Linear {
			// Packed GDN owns a separate native projection/fence contract. Do not
			// widen its legacy ABI into this ordinary projection qualification.
			for _, w := range []Tensor{layer.GDNInQKV, layer.GDNInZ, layer.GDNInB, layer.GDNInA, layer.GDNOut} {
				if err := c.validateQ56KMMVQWeight(w, panelRows); err != nil {
					return err
				}
			}
			continue
		}
		for _, w := range weights {
			if err := check(w); err != nil {
				return err
			}
		}
	}
	if req.NeedAllLogits {
		if err := check(req.Output); err != nil {
			return err
		}
	}
	if headRows > 0 {
		return c.validateQ56KProjectionWeight(req.Output, headRows)
	}
	return nil
}
