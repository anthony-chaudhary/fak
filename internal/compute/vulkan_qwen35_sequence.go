//go:build vulkan && (windows || linux) && cgo

package compute

/*
#include <stdlib.h>
#include "vulkan_backend.h"
*/
import "C"

import (
	"fmt"
	"math"
	"os"
	"unsafe"
)

var _ Qwen35SequenceRawHiddenBackend = (*vulkanBackend)(nil)
var _ Qwen35SequenceFeatureRowsBackend = (*vulkanBackend)(nil)
var _ Qwen35SequenceHeadlessPrefixBackend = (*vulkanBackend)(nil)

func (*vulkanBackend) Qwen35SequencePrefillPath() string { return Qwen35SequencePrefillPath }

func (*vulkanBackend) Qwen35SequenceEmbeddingRowsPath() string {
	return Qwen35SequenceEmbeddingRowsPath
}

func (*vulkanBackend) Qwen35SequenceAllLogitsPath() string { return Qwen35SequenceAllLogitsPath }

func (*vulkanBackend) Qwen35SequenceHeadlessPrefixPath() string {
	return Qwen35SequenceHeadlessPrefixPath
}

func (*vulkanBackend) Qwen35SequenceRawHiddenPath() string { return Qwen35SequenceRawHiddenPath }

func (*vulkanBackend) Qwen35SequenceFeatureRowsPath() string { return Qwen35SequenceFeatureRowsPath }

func qwen35VulkanSequenceError(stage string, layer int, reason string) error {
	return &Qwen35SequenceError{Stage: stage, Layer: layer, Reason: reason}
}

func qwen35VulkanSequenceQKEpsilon(req Qwen35SequencePrefillRequest) float32 {
	return req.RMSNormEpsilon
}

// Shader dimensions and flattened indices use signed 32-bit integers.
func qwen35VulkanSequenceSize(dims ...int) (int, bool) {
	n := int64(1)
	for _, d := range dims {
		if d < 0 || int64(d) > math.MaxInt32 || (d != 0 && n > math.MaxInt32/int64(d)) {
			return 0, false
		}
		n *= int64(d)
	}
	return int(n), true
}

func qwen35VulkanSequenceDispatchLimit(groups int64, maxGroups uint64) bool {
	return groups > 0 && maxGroups > 0 && uint64(groups) <= maxGroups
}

type qwen35VulkanOperand struct {
	name   string
	t      Tensor
	matrix bool
	shape  []int
	layer  int
}

func (v *vulkanBackend) validateQwen35VulkanSequence(req Qwen35SequencePrefillRequest) (*vulkanKV, error) {
	fail := func(stage, reason string) (*vulkanKV, error) {
		return nil, qwen35VulkanSequenceError(stage, -1, reason)
	}
	convDim, qWidth, kvWidth, maxGroups, err := v.validateQwen35VulkanSequenceGeometry(req)
	if err != nil {
		return nil, err
	}
	var operands []qwen35VulkanOperand
	add := func(layer int, name string, t Tensor, matrix bool, shape ...int) {
		operands = append(operands, qwen35VulkanOperand{name, t, matrix, shape, layer})
	}
	vocab, embeddingShape, err := qwen35SequenceEmbeddingContract(req)
	if err != nil {
		return nil, err
	}
	requireOutput := req.Output.Buf() != nil || req.NeedLogits || req.NeedAllLogits
	if int64(vocab) > math.MaxInt32 || (requireOutput && (int64(vocab)*4 > int64(^uint(0)>>1) || singleResourceCapExceeded(vocab*4, v.maxBufferBytes))) {
		return fail("geometry", "output vector exceeds shader/device allocation limits")
	}
	if req.NeedAllLogits {
		panel, ok := qwen35VulkanSequenceSize(len(req.TokenIDs), vocab)
		if !ok || int64(panel)*4 > int64(^uint(0)>>1) || singleResourceCapExceeded(panel*4, v.maxBufferBytes) {
			return fail("geometry", "output panel exceeds shader/device allocation limits")
		}
	}
	for _, id := range req.TokenIDs {
		if id < 0 || id >= vocab {
			return fail("embedding-gather", "token ID is outside embedding vocabulary")
		}
	}
	add(-1, "embedding", req.TokenEmbedding, false, embeddingShape...)
	add(-1, "output_norm", req.OutputNorm, false, req.Hidden)
	if requireOutput {
		add(-1, "output", req.Output, true, vocab, req.Hidden)
	}
	kv, ok := req.KV.(*vulkanKV)
	if !ok || kv == nil || kv.be != v || kv.Len() != req.StartPos || kv.cfg.NumKVHeads != req.NumKVHeads || kv.cfg.HeadDim != req.HeadDim || len(kv.K) < len(req.Layers)/4 || len(kv.Kraw) < len(req.Layers)/4 || len(kv.V) < len(req.Layers)/4 {
		return fail("kv-preflight", "KV ownership, prefix length, or compact attention geometry mismatch")
	}
	for i, pos := range kv.pos {
		if pos != i {
			return fail("kv-preflight", "sequence requires an unevicted contiguous prefix")
		}
	}
	states, cachePointers, err := collectQwen35VulkanSequenceOperands(req, kv, convDim, qWidth, kvWidth, &operands)
	if err != nil {
		return nil, err
	}
	if err := v.validateQwen35VulkanSequenceOperands(req, operands, states, cachePointers, maxGroups); err != nil {
		return nil, err
	}
	return kv, nil
}

func (v *vulkanBackend) validateQwen35VulkanSequenceGeometry(req Qwen35SequencePrefillRequest) (convDim, qWidth, kvWidth int, maxGroups uint64, err error) {
	fail := func(stage, reason string) error {
		return qwen35VulkanSequenceError(stage, -1, reason)
	}
	if req.Path != Qwen35SequencePrefillPath || len(req.TokenIDs) == 0 || len(req.TokenIDs) > math.MaxInt32 || req.StartPos < 0 || req.StartPos > math.MaxInt32-len(req.TokenIDs) {
		return 0, 0, 0, 0, fail("request", "invalid capability, empty token panel, or invalid position range")
	}
	if err := qwen35SequenceFeatureContract(req); err != nil {
		return 0, 0, 0, 0, err
	}
	for _, d := range []int{req.Hidden, req.Intermediate, req.NumHeads, req.NumKVHeads, req.HeadDim, req.RotaryDim, req.NumKeyHeads, req.NumValueHeads, req.KeyHeadDim, req.ValueHeadDim, req.ConvKernel} {
		if d <= 0 || int64(d) > math.MaxInt32 {
			return 0, 0, 0, 0, fail("geometry", "dimensions must be positive signed shader integers")
		}
	}
	if req.NumHeads%req.NumKVHeads != 0 || req.NumValueHeads%req.NumKeyHeads != 0 || req.HeadDim > 1024 || req.ValueHeadDim > 1024 || req.KeyHeadDim > 1024 || req.RotaryDim > req.HeadDim || req.RotaryDim%2 != 0 {
		return 0, 0, 0, 0, fail("geometry", "invalid grouped heads, rotary dimension, or bounded head width")
	}
	if !(req.RMSNormEpsilon > 0) || math.IsNaN(float64(req.RMSNormEpsilon)) || math.IsInf(float64(req.RMSNormEpsilon), 0) {
		return 0, 0, 0, 0, fail("geometry", "RMS epsilon must be finite and positive")
	}
	qkEpsilon := qwen35VulkanSequenceQKEpsilon(req)
	if !(qkEpsilon > 0) || math.IsNaN(float64(qkEpsilon)) || math.IsInf(float64(qkEpsilon), 0) {
		return 0, 0, 0, 0, fail("geometry", "Q/K RMS epsilon must be finite and positive")
	}
	if len(req.Layers) == 0 || len(req.Layers)%4 != 0 || len(req.States) != len(req.Layers) || len(req.RoPEThetaForLayer) != len(req.Layers) {
		return 0, 0, 0, 0, fail("geometry", "complete four-layer hybrid groups require matching states and RoPE parameters")
	}
	keyDim, keyOK := qwen35VulkanSequenceSize(req.NumKeyHeads, req.KeyHeadDim)
	valueDim, valueOK := qwen35VulkanSequenceSize(req.NumValueHeads, req.ValueHeadDim)
	if !keyOK || !valueOK || int64(keyDim)*2+int64(valueDim) > math.MaxInt32 {
		return 0, 0, 0, 0, fail("geometry", "GDN projection width overflows shader indexing")
	}
	convDim = 2*keyDim + valueDim
	qWidth, qOK := qwen35VulkanSequenceSize(req.NumHeads, req.HeadDim)
	kvWidth, kvOK := qwen35VulkanSequenceSize(req.NumKVHeads, req.HeadDim)
	if !qOK || !kvOK || qWidth > math.MaxInt32/2 {
		return 0, 0, 0, 0, fail("geometry", "attention projection width overflows shader indexing")
	}
	maxGroups = uint64(C.fvk_max_compute_work_group_count_x())
	if maxGroups == 0 {
		return 0, 0, 0, 0, fail("geometry", "Vulkan X workgroup limit is unavailable")
	}
	for _, groups := range []int64{
		int64(len(req.TokenIDs)) * int64(req.NumHeads),
		int64(req.NumValueHeads), (int64(convDim) + 63) / 64,
		(int64(len(req.TokenIDs))*(int64(qWidth)+int64(kvWidth)) + 255) / 256,
		(int64(len(req.TokenIDs))*int64(req.Hidden) + 255) / 256,
		(int64(len(req.TokenIDs))*int64(req.Intermediate) + 255) / 256,
	} {
		if !qwen35VulkanSequenceDispatchLimit(groups, maxGroups) {
			return 0, 0, 0, 0, fail("geometry", "sequence exceeds device Vulkan X workgroup limit")
		}
	}
	for _, dims := range [][]int{
		{len(req.TokenIDs), req.Hidden}, {len(req.TokenIDs), req.Intermediate},
		{len(req.TokenIDs), 2 * qWidth}, {len(req.TokenIDs), convDim},
		{len(req.TokenIDs), valueDim}, {len(req.TokenIDs), req.NumValueHeads},
		{req.StartPos + len(req.TokenIDs), kvWidth},
		{req.NumValueHeads, req.KeyHeadDim, req.ValueHeadDim},
		{req.ConvKernel, convDim},
	} {
		n, ok := qwen35VulkanSequenceSize(dims...)
		if !ok || int64(n)*4 > int64(^uint(0)>>1) || singleResourceCapExceeded(n*4, v.maxBufferBytes) {
			return 0, 0, 0, 0, fail("geometry", "panel or persistent buffer exceeds shader/device allocation limits")
		}
	}
	if len(req.Layers) == Qwen35DenseMainLayers && (req.Hidden != Qwen35DenseHidden || req.Intermediate != Qwen35DenseIntermediate || req.NumHeads != Qwen35DenseQueryHeads || req.NumKVHeads != Qwen35DenseKVHeads || req.HeadDim != Qwen35DenseHeadDim || req.RotaryDim != Qwen35DenseHeadDim/4 || req.NumKeyHeads != Qwen35DenseGDNGroups || req.NumValueHeads != Qwen35DenseGDNRank || req.KeyHeadDim != Qwen35DenseGDNState || req.ValueHeadDim != Qwen35DenseGDNState || req.ConvKernel != Qwen35DenseGDNConv) {
		return 0, 0, 0, 0, fail("production-geometry", "64-layer dense text stack does not match Qwen3.8 geometry")
	}
	return convDim, qWidth, kvWidth, maxGroups, nil
}

func collectQwen35VulkanSequenceOperands(req Qwen35SequencePrefillRequest, kv *vulkanKV, convDim, qWidth, kvWidth int, operands *[]qwen35VulkanOperand) (map[unsafe.Pointer]int, map[unsafe.Pointer]bool, error) {
	fail := func(stage, reason string) error {
		return qwen35VulkanSequenceError(stage, -1, reason)
	}
	add := func(layer int, name string, t Tensor, matrix bool, shape ...int) {
		*operands = append(*operands, qwen35VulkanOperand{name, t, matrix, shape, layer})
	}
	valueDim := req.NumValueHeads * req.ValueHeadDim
	states := make(map[unsafe.Pointer]int)
	cachePointers := make(map[unsafe.Pointer]bool)
	attention := 0
	for i, layer := range req.Layers {
		if layer.Linear != ((i+1)%4 != 0) {
			return nil, nil, fail("geometry", "hybrid cadence must be three GDN blocks followed by attention")
		}
		theta := req.RoPEThetaForLayer[i]
		if theta < math.SmallestNonzeroFloat32 || math.IsNaN(theta) || theta > math.MaxFloat32 {
			return nil, nil, fail("geometry", "RoPE theta must be finite and positive")
		}
		add(i, "input_norm", layer.InputNorm, false, req.Hidden)
		add(i, "post_norm", layer.PostNorm, false, req.Hidden)
		add(i, "gate", layer.Gate, true, req.Intermediate, req.Hidden)
		add(i, "up", layer.Up, true, req.Intermediate, req.Hidden)
		add(i, "down", layer.Down, true, req.Hidden, req.Intermediate)
		if layer.Linear {
			add(i, "gdn_qkv", layer.GDNInQKV, true, convDim, req.Hidden)
			add(i, "gdn_z", layer.GDNInZ, true, valueDim, req.Hidden)
			add(i, "gdn_b", layer.GDNInB, true, req.NumValueHeads, req.Hidden)
			add(i, "gdn_a", layer.GDNInA, true, req.NumValueHeads, req.Hidden)
			convShape := layer.GDNConv.Shape
			validConv := len(convShape) == 1 && convShape[0] == convDim*req.ConvKernel || len(convShape) == 2 && convShape[0] == convDim && convShape[1] == req.ConvKernel || len(convShape) == 3 && convShape[0] == convDim && convShape[1] == 1 && convShape[2] == req.ConvKernel
			if !validConv {
				return nil, nil, fail("tensor-preflight", "invalid depthwise convolution weight shape")
			}
			add(i, "gdn_conv", layer.GDNConv, false, convShape...)
			add(i, "gdn_a_log", layer.GDNALog, false, req.NumValueHeads)
			add(i, "gdn_dt_bias", layer.GDNDTBias, false, req.NumValueHeads)
			add(i, "gdn_norm", layer.GDNNorm, false, req.ValueHeadDim)
			add(i, "gdn_out", layer.GDNOut, true, req.Hidden, valueDim)
			add(i, "conv_state", req.States[i].Conv, false, req.ConvKernel-1, convDim)
			add(i, "recurrent_state", req.States[i].Recurrent, false, req.NumValueHeads, req.KeyHeadDim, req.ValueHeadDim)
			for _, t := range []Tensor{req.States[i].Conv, req.States[i].Recurrent} {
				b, ok := t.buf.(*vulkanBuf)
				if !ok || b == nil || b.ptr == nil || b.class != MemoryKVCache {
					return nil, nil, fail("state-preflight", "GDN state must use live durable KV allocations")
				}
				if _, alias := states[b.ptr]; alias {
					return nil, nil, fail("state-preflight", "GDN states must not alias")
				}
				states[b.ptr] = i
			}
		} else {
			add(i, "attention_qg", layer.Q, true, 2*qWidth, req.Hidden)
			add(i, "attention_k", layer.K, true, kvWidth, req.Hidden)
			add(i, "attention_v", layer.V, true, kvWidth, req.Hidden)
			add(i, "attention_o", layer.O, true, req.Hidden, qWidth)
			if (layer.QNorm.Buf() == nil) != (layer.KNorm.Buf() == nil) {
				return nil, nil, fail("tensor-preflight", "Q/K normalization must be both present or both absent")
			}
			if layer.QNorm.Buf() != nil {
				add(i, "q_norm", layer.QNorm, false, req.HeadDim)
				add(i, "k_norm", layer.KNorm, false, req.HeadDim)
			}
			for _, cache := range []vslice{kv.Kraw[attention], kv.K[attention], kv.V[attention]} {
				if cache.len != req.StartPos*kvWidth || cache.cap < cache.len || (cache.cap > 0 && cache.ptr == nil) {
					return nil, nil, fail("kv-preflight", "compact KV allocation or prefix length is invalid")
				}
				if cache.ptr != nil {
					if cachePointers[cache.ptr] {
						return nil, nil, fail("kv-preflight", "mutable KV buffers must not alias")
					}
					cachePointers[cache.ptr] = true
				}
			}
			attention++
		}
	}
	for ptr := range states {
		if cachePointers[ptr] {
			return nil, nil, fail("state-preflight", "GDN state aliases an attention cache")
		}
	}
	return states, cachePointers, nil
}

func (v *vulkanBackend) validateQwen35VulkanSequenceOperands(req Qwen35SequencePrefillRequest, operands []qwen35VulkanOperand, states map[unsafe.Pointer]int, cachePointers map[unsafe.Pointer]bool, maxGroups uint64) error {
	kquants := qwen35SequenceKQuantPipelines{q6k: C.fvk_have_q6k_matmul() != 0, q5k: C.fvk_have_q5k_matmul() != 0, q3k: C.fvk_have_q3k_matmul() != 0}
	for _, op := range operands {
		bad := func(reason string) error {
			return qwen35VulkanSequenceError("tensor-preflight", op.layer, op.name+": "+reason)
		}
		if len(op.t.Shape) != len(op.shape) {
			return bad("shape mismatch")
		}
		for i, d := range op.shape {
			if op.t.Shape[i] != d {
				return bad("shape mismatch")
			}
		}
		n, ok := qwen35VulkanSequenceSize(op.shape...)
		b, resident := op.t.buf.(*vulkanBuf)
		if !ok || op.t.Backend() != v || op.t.Layout != RowMajor || !resident || b == nil {
			return bad("requires capacity-valid resident row-major tensor owned by this backend")
		}
		bytes := int64(n) * 4
		if op.matrix {
			if !isRawIQ(op.t.Dtype) {
				if err := qwen35VulkanSequenceMatrixDtypeErr(op.t.Dtype, kquants); err != nil {
					return &Qwen35SequenceError{Stage: "tensor-preflight", Layer: op.layer, Reason: op.name + ": unsupported matrix dtype", Cause: fmt.Errorf("%s: %w", op.name, err)}
				}
			}
			rows := int64(len(req.TokenIDs))
			if op.name == "output" {
				rows = 1
				if req.NeedAllLogits {
					rows = int64(len(req.TokenIDs))
				}
			}
			groups := rows
			switch op.t.Dtype {
			case Q8_0:
				groups *= (int64(op.shape[0]) + 255) / 256
			case Q4_K, Q2_K, Q6_K, Q5_K, Q3_K:
				groups = (rows*int64(op.shape[0]) + 63) / 64
			}
			if isRawIQ(op.t.Dtype) {
				groups = (int64(op.shape[0]) + 1) / 2
			}
			if !qwen35VulkanSequenceDispatchLimit(groups, maxGroups) {
				return bad("projection exceeds device Vulkan X workgroup limit")
			}
			switch op.t.Dtype {
			case F32:
			case Q4_K, Q2_K, Q6_K, Q5_K, Q3_K:
				if op.shape[1]%256 != 0 {
					return bad("K-quant input width must be divisible by 256")
				}
				blockBytes, _ := qwen35SequenceKQuantBlockBytes(op.t.Dtype)
				bytes = int64(n/256) * blockBytes
			case Q8_0:
				if !v.haveQ8 || op.t.Quant == nil || op.t.Quant.Block != 32 || op.shape[1]%32 != 0 {
					return bad("requires supported block-32 Q8 storage")
				}
				bytes = int64(n)
				if len(b.q8Chunks) != 0 {
					rows := 0
					for _, chunk := range b.q8Chunks {
						need := int64(chunk.rows) * int64(op.shape[1])
						if chunk.rows <= 0 || chunk.rowStart != rows || chunk.ptr == nil || chunk.scalePtr == nil || int64(chunk.n) < need || int64(chunk.scaleN) < need/32*4 {
							return bad("invalid Q8 chunk capacity or row coverage")
						}
						if _, alias := states[chunk.ptr]; alias {
							return bad("weight aliases persistent state")
						}
						if _, alias := states[chunk.scalePtr]; alias {
							return bad("scales alias persistent state")
						}
						if cachePointers[chunk.ptr] || cachePointers[chunk.scalePtr] {
							return bad("Q8 weight or scales alias an attention cache")
						}
						rows += chunk.rows
					}
					if rows != op.shape[0] {
						return bad("Q8 chunks do not cover matrix")
					}
					continue
				}
				if b.scalePtr == nil || int64(b.scaleN) < int64(n/32)*4 {
					return bad("Q8 scales have insufficient resident capacity")
				}
			default:
				blockBytes, ok := RawIQBlockBytes(op.t.Dtype)
				if !ok || !v.iqNativeLocked(op.t.Dtype) {
					return &Qwen35SequenceError{Stage: "tensor-preflight", Layer: op.layer, Reason: op.name + ": unsupported matrix dtype", Cause: fmt.Errorf("%s: %w %s", op.name, ErrQwen35SequenceUnsupportedMatrixDtype, op.t.Dtype)}
				}
				if op.shape[1]%256 != 0 {
					return bad("i-quant input width must be divisible by 256")
				}
				bytes = int64(n/256) * int64(blockBytes)
			}
		} else if op.t.Dtype != F32 {
			return bad("non-matrix operand must be F32")
		}
		if b.ptr == nil || int64(b.n) < bytes {
			return bad("missing or undersized resident buffer")
		}
		if cachePointers[b.ptr] || cachePointers[b.scalePtr] {
			return bad("operand aliases mutable attention cache")
		}
		if op.name != "conv_state" && op.name != "recurrent_state" {
			if _, alias := states[b.ptr]; alias {
				return bad("operand aliases mutable GDN state")
			}
			if _, alias := states[b.scalePtr]; b.scalePtr != nil && alias {
				return bad("scales alias mutable GDN state")
			}
		}
	}
	return nil
}

func (v *vulkanBackend) qwen35VulkanSequenceMatMulLocked(w, x Tensor, tokens int) Tensor {
	out, in := w.Shape[0], w.Shape[1]
	y, _ := v.devTr([]int{tokens, out}, F32)
	switch w.Dtype {
	case F32:
		C.fvk_matmul_f32(v.vp(w), v.vp(x), v.vp(y), C.int(out), C.int(in), C.int(tokens))
	case Q8_0:
		v.q8MatMulLocked(w, x, y, out, in, tokens)
	case Q4_K:
		v.q4kMatMulLocked(w, x, y, out, in, tokens)
	case Q2_K:
		if !v.mmCM1MatMulLocked(w, x, y, out, in, tokens, "q2k_matmul") {
			v.q2kMatMulLocked(w, x, y, out, in, tokens)
		}
	case Q6_K:
		v.q6kMatMulLocked(w, x, y, tokens)
	case Q5_K:
		v.q5kMatMulLocked(w, x, y, tokens)
	case Q3_K:
		v.q3kMatMulLocked(w, x, y, tokens)
	default:
		if !isRawIQ(w.Dtype) {
			panic(fmt.Errorf("%w %s", ErrQwen35SequenceUnsupportedMatrixDtype, w.Dtype))
		}
		if !v.mmCM1MatMulLocked(w, x, y, out, in, tokens, "iq_matvec") {
			v.iqMatVecLocked(w, x, y, out, in, tokens)
		}
	}
	return y
}

// Reuse the existing F32 paired shader only for sequence panels. Its per-output
// reduction uses the same ordered 1024-element windows as matmul.comp. The
// sequence preflight has already admitted tensor ownership, byte sizes and the
// tokens-wide dispatch grid. Keep decode's specialized route and every quantized
// projection unchanged; in particular, this is not Q8 activation-quantizer reuse.
func (v *vulkanBackend) qwen35VulkanSequenceMatMulPairLocked(w0, w1, x Tensor, tokens int) (Tensor, Tensor) {
	if y0, y1, selected, err := v.tryQwen35Q8PairLocked(x, w0, w1, tokens); err != nil {
		panic(err) // outer sequence abort owns failure publication; never replay
	} else if selected {
		return y0, y1
	}
	out0, in := w0.Shape[0], w0.Shape[1]
	out1 := w1.Shape[0]
	if tokens <= 1 || w0.Dtype != F32 || w1.Dtype != F32 || w1.Shape[1] != in ||
		out0 <= 0 || out1 <= 0 || out1 > math.MaxInt32 || out0 > math.MaxInt32-out1 {
		return v.qwen35VulkanSequenceMatMulLocked(w0, x, tokens), v.qwen35VulkanSequenceMatMulLocked(w1, x, tokens)
	}
	y0, _ := v.devTr([]int{tokens, out0}, F32)
	y1, _ := v.devTr([]int{tokens, out1}, F32)
	C.fvk_matmul2_f32(v.vp(w0), v.vp(w1), v.vp(x), v.vp(y0), v.vp(y1),
		C.int(out0), C.int(out1), C.int(in), C.int(tokens))
	return y0, y1
}

func (v *vulkanBackend) qwen35VulkanSequenceReleaseLocked(start int, keep ...Tensor) {
	retained := v.transient[:start]
	for _, b := range v.transient[start:] {
		protect := false
		for _, t := range keep {
			if t.buf == b {
				protect = true
				break
			}
		}
		if protect {
			retained = append(retained, b)
			continue
		}
		if b != nil && b.ptr != nil {
			C.fvk_free(b.ptr)
			b.ptr = nil
		}
	}
	v.transient = retained
}

// qwen35SequenceKVGeometricCapacity computes the capacity for a sequence KV cache vslice under a guarded
// geometric growth policy. When currentCap is insufficient for need, it geometrically doubles currentCap
// (borrowed from growAppend: cap*2) with integer overflow and single-resource physical device ceiling guards.
func (v *vulkanBackend) qwen35SequenceKVGeometricCapacity(currentCap, need int) int {
	if currentCap >= need {
		return currentCap
	}
	if currentCap <= 0 {
		return need
	}
	// Check for explicit exact-reserve ablation override.
	if os.Getenv("FAK_QWEN35_SEQUENCE_KV_EXACT") == "1" {
		return need
	}
	// Geometric doubling (borrowed from growAppend: cap*2).
	ncap := need
	if currentCap <= (math.MaxInt-1)/2 {
		ncap = currentCap * 2
	} else {
		ncap = math.MaxInt
	}
	if ncap < need {
		ncap = need
	}
	// Guard against byte-count integer overflow (ncap * 4).
	const maxFloats = math.MaxInt / 4
	if ncap > maxFloats {
		if need <= maxFloats {
			ncap = maxFloats
		} else {
			ncap = need
		}
	}
	// Single-resource buffer ceiling guard from physical device.
	if v != nil && v.maxBufferBytes > 0 {
		maxBufFloats := int(v.maxBufferBytes / 4)
		if maxBufFloats > 0 && ncap > maxBufFloats {
			if need <= maxBufFloats {
				ncap = maxBufFloats
			} else {
				ncap = need
			}
		}
	}
	return ncap
}

// qwen35SequenceReserveGeometric reserves capacity for a single KV cache vslice using guarded geometric
// growth. It preserves cache.len (the number of valid populated floats), allocates the geometric capacity
// via dallocKVFor, copies existing data via C.fvk_d2d, frees the old buffer, and updates cache.ptr and cache.cap.
func (v *vulkanBackend) qwen35SequenceReserveGeometric(cache *vslice, need int, what string) {
	if cache.cap >= need {
		return
	}
	ncap := v.qwen35SequenceKVGeometricCapacity(cache.cap, need)
	v.makeVSliceWritableCapacity(cache, need, ncap, true, what)
}

// qwen35SequenceUploadKVFloatsForTest copies host float32s into a cache vslice at float offset offsetFloats.
func (v *vulkanBackend) qwen35SequenceUploadKVFloatsForTest(cache *vslice, offsetFloats int, data []float32) {
	if cache == nil || cache.ptr == nil || len(data) == 0 {
		return
	}
	src := v.Upload(NewF32(Default(), []int{len(data)}, data), F32)
	defer v.Free(src)
	v.makeVSliceWritable(cache, cache.cap, true, "Qwen sequence KV test upload")
	C.fvk_d2d_off(cache.ptr, C.size_t(offsetFloats*4), v.vp(src), C.size_t(len(data)*4))
	if end := offsetFloats + len(data); cache.backing != nil && end > cache.backing.highWater {
		cache.backing.highWater = end
	}
}

// qwen35SequenceReadKVFloatsForTest reads back countFloats float32s from a cache vslice at float offset 0.
func (v *vulkanBackend) qwen35SequenceReadKVFloatsForTest(cache *vslice, countFloats int) []float32 {
	if cache == nil || cache.ptr == nil || countFloats <= 0 {
		return nil
	}
	dst, _ := v.devTr([]int{countFloats}, F32)
	defer v.Free(dst)
	C.fvk_d2d(v.vp(dst), cache.ptr, C.size_t(countFloats*4))
	return v.Read(dst)
}

// qwen35SequenceCausalAttentionForTest dispatches fvk_qwen35_causal_attention_panel_f32 on device pointers.
func (v *vulkanBackend) qwen35SequenceCausalAttentionForTest(qrPtr, kPtr, vPtr, outPtr unsafe.Pointer, tokens, prefix, nH, nKV, hd int, scale float32) int {
	return int(C.fvk_qwen35_causal_attention_panel_f32(qrPtr, kPtr, vPtr, outPtr, C.int(tokens), C.int(prefix), C.int(nH), C.int(nKV), C.int(hd), C.float(scale)))
}

// qwen35SequenceFreeVsliceForTest releases device memory associated with a vslice.
func (v *vulkanBackend) qwen35SequenceFreeVsliceForTest(cache *vslice) {
	if cache != nil && cache.ptr != nil {
		cache.releaseBacking()
		cache.len = 0
	}
}

// Caller holds vulkanMu and has admitted the table and fresh output ownership.
// Go int and C intptr_t have the same native width on the supported platforms;
// the shim consumes these pointer-free IDs before returning, without an upload.
func (v *vulkanBackend) qwen35SequenceEmbeddingGatherLocked(dst, table Tensor, ids []int, hidden int) C.int {
	if len(ids) == 0 || len(ids) > math.MaxInt32 || hidden <= 0 || hidden > math.MaxInt/4 {
		return 2
	}
	return C.fvk_d2d_gather_rows(v.vp(dst), v.vp(table), (*C.intptr_t)(unsafe.Pointer(&ids[0])), C.int(len(ids)), C.size_t(hidden*4))
}

// Qwen35SequencePrefill runs the prompt layer-major. Dense projections and full
// attention process token panels; recurrent GDN dependencies remain inside the
// device kernel. Each layer fence bounds scratch lifetime independently of depth.
func releaseVulkanSequenceMutatedStates(req Qwen35SequencePrefillRequest) {
	C.fvk_batch_flush_status()
	for i, layer := range req.Layers {
		if !layer.Linear {
			continue
		}
		for _, t := range []Tensor{req.States[i].Conv, req.States[i].Recurrent} {
			if b, ok := t.buf.(*vulkanBuf); ok && b != nil && b.ptr != nil {
				C.fvk_free(b.ptr)
				b.ptr = nil
				b.n = 0
			}
		}
	}
}

func (v *vulkanBackend) runVulkanSequenceGDNLayer(req Qwen35SequencePrefillRequest, layer Qwen35SequenceLayer, layerIndex int, n Tensor, tokens, convDim, valueDim int, replayProjections *[]vulkanQwen35ReplayProjection, stage *string) (Tensor, error) {
	*stage = "gdn-projections"
	mixed, z, beta, alpha, fused, projectionErr := v.tryQwen35GDNQ8PanelLocked(
		n, layer.GDNInQKV, layer.GDNInZ, layer.GDNInB, layer.GDNInA, tokens,
	)
	if projectionErr != nil {
		return Tensor{}, qwen35VulkanSequenceError(*stage, layerIndex, projectionErr.Error())
	}
	if !fused {
		mixed, z = v.qwen35VulkanSequenceMatMulPairLocked(layer.GDNInQKV, layer.GDNInZ, n, tokens)
		beta, alpha = v.qwen35VulkanSequenceMatMulPairLocked(layer.GDNInB, layer.GDNInA, n, tokens)
	}
	if req.CapturePrefixReplay {
		*replayProjections = append(*replayProjections, vulkanQwen35ReplayProjection{layer: layerIndex, mixed: mixed, z: z, beta: beta, alpha: alpha})
	}
	core, _ := v.devTr([]int{tokens, valueDim}, F32)
	*stage = "gdn-sequence"
	s := req.States[layerIndex]
	if code := C.fvk_qwen35_gdn_preprojected_f32(v.vp(mixed), v.vp(z), v.vp(beta), v.vp(alpha), v.vp(layer.GDNConv), v.vp(layer.GDNALog), v.vp(layer.GDNDTBias), v.vp(layer.GDNNorm), v.vp(s.Conv), v.vp(s.Recurrent), v.vp(core), C.int(tokens), C.int(convDim), C.int(req.NumKeyHeads), C.int(req.NumValueHeads), C.int(req.KeyHeadDim), C.int(req.ValueHeadDim), C.int(req.ConvKernel), C.float(req.RMSNormEpsilon)); code != 0 {
		return Tensor{}, qwen35VulkanSequenceError(*stage, layerIndex, fmt.Sprintf("Vulkan operation failed with status %d", int(code)))
	}
	C.fvk_batch_begin()
	if layer.GDNOutTiled {
		*stage = "gdn-value-head-tile"
		var err error
		if core, err = v.qwen35TileValueHeadsLocked(core, tokens, req.NumKeyHeads, req.NumValueHeads, req.ValueHeadDim); err != nil {
			return Tensor{}, qwen35VulkanSequenceError(*stage, layerIndex, err.Error())
		}
	}
	return v.qwen35VulkanSequenceMatMulLocked(layer.GDNOut, core, tokens), nil
}

func (v *vulkanBackend) runVulkanSequenceAttentionLayer(req Qwen35SequencePrefillRequest, layer Qwen35SequenceLayer, layerIndex int, kv *vulkanKV, attention int, n Tensor, tokens, qWidth, kvWidth int, stage *string) (Tensor, error) {
	*stage = "attention-projections"
	qg := v.qwen35VulkanSequenceMatMulLocked(layer.Q, n, tokens)
	k := v.qwen35VulkanSequenceMatMulLocked(layer.K, n, tokens)
	values := v.qwen35VulkanSequenceMatMulLocked(layer.V, n, tokens)
	*stage = "attention-postprocess-qg"
	qr, gate, fusedQG, qgErr := v.tryQwen35AttentionQGLocked(
		qg, k, values, layer.QNorm, layer.KNorm, kv, attention, tokens, req.StartPos, req.NumHeads, req.NumKVHeads,
		req.HeadDim, req.RotaryDim, req.RoPEThetaForLayer[layerIndex], qwen35VulkanSequenceQKEpsilon(req),
	)
	if qgErr != nil {
		return Tensor{}, qwen35VulkanSequenceError(*stage, layerIndex, qgErr.Error())
	}
	if !fusedQG {
		q, _ := v.devTr([]int{tokens, qWidth}, F32)
		gate, _ = v.devTr([]int{tokens, qWidth}, F32)
		*stage = "attention-split"
		if code := C.fvk_qwen35_split_qg_panel_f32(v.vp(qg), v.vp(q), v.vp(gate), C.int(tokens), C.int(req.NumHeads), C.int(req.HeadDim)); code != 0 {
			return Tensor{}, qwen35VulkanSequenceError(*stage, layerIndex, fmt.Sprintf("Vulkan operation failed with status %d", int(code)))
		}
		*stage = "attention-postprocess"
		fusedPostprocess, postprocessErr := false, error(nil)
		qr, fusedPostprocess, postprocessErr = v.tryQwen35AttentionPostprocessLocked(
			q, k, values, layer.QNorm, layer.KNorm, kv, attention, tokens, req.StartPos, req.NumHeads, req.NumKVHeads,
			req.HeadDim, req.RotaryDim, req.RoPEThetaForLayer[layerIndex], qwen35VulkanSequenceQKEpsilon(req),
		)
		if postprocessErr != nil {
			return Tensor{}, qwen35VulkanSequenceError(*stage, layerIndex, postprocessErr.Error())
		}
		if !fusedPostprocess {
			*stage = "attention-qk-norm"
			if layer.QNorm.Buf() != nil {
				eps := qwen35VulkanSequenceQKEpsilon(req)
				qNorm, _ := v.devTr(append([]int(nil), q.Shape...), F32)
				C.fvk_rmsnorm_f32(v.vp(q), v.vp(layer.QNorm), v.vp(qNorm), C.int(tokens*req.NumHeads), C.int(layer.QNorm.Numel()), C.float(eps))
				q = qNorm
				kNorm, _ := v.devTr(append([]int(nil), k.Shape...), F32)
				C.fvk_rmsnorm_f32(v.vp(k), v.vp(layer.KNorm), v.vp(kNorm), C.int(tokens*req.NumKVHeads), C.int(layer.KNorm.Numel()), C.float(eps))
				k = kNorm
			}
			qr, _ = v.devTr([]int{tokens, qWidth}, F32)
			kr, _ := v.devTr([]int{tokens, kvWidth}, F32)
			*stage = "attention-rope"
			if code := C.fvk_qwen35_partial_rope_panel_f32(v.vp(q), v.vp(k), v.vp(qr), v.vp(kr), C.int(tokens), C.int(req.StartPos), C.int(req.NumHeads), C.int(req.NumKVHeads), C.int(req.HeadDim), C.int(req.RotaryDim), C.double(req.RoPEThetaForLayer[layerIndex])); code != 0 {
				return Tensor{}, qwen35VulkanSequenceError(*stage, layerIndex, fmt.Sprintf("Vulkan operation failed with status %d", int(code)))
			}
			*stage = "kv-append"
			v.growAppend(&kv.Kraw[attention], v.vp(k), tokens*kvWidth, "Qwen sequence raw keys")
			v.growAppend(&kv.K[attention], v.vp(kr), tokens*kvWidth, "Qwen sequence rotated keys")
			v.growAppend(&kv.V[attention], v.vp(values), tokens*kvWidth, "Qwen sequence values")
		}
	}
	context, _ := v.devTr([]int{tokens, qWidth}, F32)
	*stage = "causal-attention"
	if code := C.fvk_qwen35_causal_attention_panel_f32(v.vp(qr), kv.K[attention].ptr, kv.V[attention].ptr, v.vp(context), C.int(tokens), C.int(req.StartPos), C.int(req.NumHeads), C.int(req.NumKVHeads), C.int(req.HeadDim), C.float(1/math.Sqrt(float64(req.HeadDim)))); code != 0 {
		return Tensor{}, qwen35VulkanSequenceError(*stage, layerIndex, fmt.Sprintf("Vulkan operation failed with status %d", int(code)))
	}
	*stage = "attention-gate"
	if code := C.fvk_sigmoid_mul_f32(v.vp(context), v.vp(gate), C.int(tokens*qWidth)); code != 0 {
		return Tensor{}, qwen35VulkanSequenceError(*stage, layerIndex, fmt.Sprintf("Vulkan operation failed with status %d", int(code)))
	}
	return v.qwen35VulkanSequenceMatMulLocked(layer.O, context, tokens), nil
}

func (v *vulkanBackend) Qwen35SequencePrefill(req Qwen35SequencePrefillRequest) (result Qwen35SequencePrefillResult, err error) {
	vulkanMu.Lock()
	defer vulkanMu.Unlock()
	start := len(v.transient)
	stage, layerIndex := "request", -1
	executing, completed := false, false
	defer func() {
		if recovered := recover(); recovered != nil {
			cause, ok := recovered.(error)
			if !ok {
				cause = fmt.Errorf("%v", recovered)
			}
			err = &Qwen35SequenceError{Stage: stage, Layer: layerIndex, Cause: cause}
		}
		if !completed && err == nil {
			err = qwen35VulkanSequenceError(stage, layerIndex, "sequence execution interrupted")
		}
		if err != nil {
			if executing {
				releaseVulkanSequenceMutatedStates(req)
			}
			v.qwen35VulkanSequenceReleaseLocked(start)
			result = Qwen35SequencePrefillResult{}
		}
	}()
	kv, err := v.validateQwen35VulkanSequence(req)
	if err != nil {
		return result, err
	}
	if status := int(C.fvk_submission_status()); status != 0 {
		return result, qwen35VulkanSequenceError("device-admission", -1, fmt.Sprintf("Vulkan submission fault %d", status))
	}
	check := func(code C.int) error {
		if code != 0 {
			return qwen35VulkanSequenceError(stage, layerIndex, fmt.Sprintf("Vulkan operation failed with status %d", int(code)))
		}
		return nil
	}
	tokens := len(req.TokenIDs)
	qWidth, kvWidth := req.NumHeads*req.HeadDim, req.NumKVHeads*req.HeadDim
	valueDim := req.NumValueHeads * req.ValueHeadDim
	convDim := 2*req.NumKeyHeads*req.KeyHeadDim + valueDim
	norm := func(x, w Tensor, rows int) Tensor {
		y, _ := v.devTr(append([]int(nil), x.Shape...), F32)
		C.fvk_rmsnorm_f32(v.vp(x), v.vp(w), v.vp(y), C.int(rows), C.int(w.Numel()), C.float(req.RMSNormEpsilon))
		return y
	}
	mul := func(w, x Tensor) Tensor { return v.qwen35VulkanSequenceMatMulLocked(w, x, tokens) }
	executing = true
	stage = "kv-reserve"
	C.fvk_batch_begin()
	need := (req.StartPos + tokens) * kvWidth
	for i := 0; i < len(req.Layers)/4; i++ {
		for _, cache := range []*vslice{&kv.Kraw[i], &kv.K[i], &kv.V[i]} {
			v.qwen35SequenceReserveGeometric(cache, need, "Qwen sequence KV reservation")
		}
	}
	h2dStart, d2hStart := uint64(C.fvk_h2d_bytes()), uint64(C.fvk_d2h_bytes())
	stage = "embedding-gather"
	x, _ := v.devTr([]int{tokens, req.Hidden}, F32)
	if req.TokenEmbeddingRows {
		C.fvk_d2d(v.vp(x), v.vp(req.TokenEmbedding), C.size_t(tokens*req.Hidden*4))
	} else {
		if err = check(v.qwen35SequenceEmbeddingGatherLocked(x, req.TokenEmbedding, req.TokenIDs, req.Hidden)); err != nil {
			return result, err
		}
	}
	attention := 0
	var replayProjections []vulkanQwen35ReplayProjection
	var featureRows []Qwen35SequenceFeatureRows
	for i, layer := range req.Layers {
		layerIndex, stage = i, "input-norm"
		C.fvk_batch_begin()
		n := norm(x, layer.InputNorm, tokens)
		var branch Tensor
		if layer.Linear {
			branch, err = v.runVulkanSequenceGDNLayer(req, layer, i, n, tokens, convDim, valueDim, &replayProjections, &stage)
			if err != nil {
				return result, err
			}
		} else {
			branch, err = v.runVulkanSequenceAttentionLayer(req, layer, i, kv, attention, n, tokens, qWidth, kvWidth, &stage)
			if err != nil {
				return result, err
			}
			attention++
		}
		stageBeforeResidualNorm := stage
		stage = "residual-post-norm"
		post, fusedResidualNorm, residualNormErr := v.tryQwen35ResidualNormLocked(x, branch, layer.PostNorm, tokens, req.RMSNormEpsilon)
		if residualNormErr != nil {
			return result, qwen35VulkanSequenceError(stage, layerIndex, residualNormErr.Error())
		}
		if !fusedResidualNorm {
			stage = stageBeforeResidualNorm
			C.fvk_add_f32(v.vp(x), v.vp(branch), C.int(tokens*req.Hidden))
			stage = "ffn"
			post = norm(x, layer.PostNorm, tokens)
		}
		stage = "ffn"
		gate, up := v.qwen35VulkanSequenceMatMulPairLocked(layer.Gate, layer.Up, post, tokens)
		activated, _ := v.devTr([]int{tokens, req.Intermediate}, F32)
		C.fvk_swiglu_f32(v.vp(gate), v.vp(up), v.vp(activated), C.int(tokens*req.Intermediate))
		delta := mul(layer.Down, activated)
		C.fvk_add_f32(v.vp(x), v.vp(delta), C.int(tokens*req.Hidden))
		if len(featureRows) < len(req.FeatureLayers) && i == req.FeatureLayers[len(featureRows)] {
			// x is updated in place by later blocks; keep a distinct device copy.
			stage = "feature-copy"
			tap, _ := v.devTr([]int{tokens, req.Hidden}, F32)
			C.fvk_d2d(v.vp(tap), v.vp(x), C.size_t(tokens*req.Hidden*4))
			featureRows = append(featureRows, Qwen35SequenceFeatureRows{Layer: i, Rows: tap})
		}
		// Default: no per-layer submit/fence. The whole prefill is bracketed by the
		// fvk_batch_begin() at the top of this loop and the single final-fence below.
		// Mid-batch fvk_free parks scratch in g_batchFreed instead of recycling it, so
		// releasing each layer's intermediates while recording stays safe; the boundary
		// flush then submits the full chain once and recycles every parked buffer.
		// FAK_QWEN35_SEQUENCE_PER_LAYER_FENCE=1 restores the legacy round-trip for A/B.
		if qwen35VulkanSequencePerLayerFence() {
			stage = "layer-fence"
			if err = check(C.fvk_batch_flush_status()); err != nil {
				return result, err
			}
		}
		keep := append([]Tensor{x}, qwen35ReplayProjectionTensors(replayProjections)...)
		for _, feature := range featureRows {
			keep = append(keep, feature.Rows)
		}
		v.qwen35VulkanSequenceReleaseLocked(start, keep...)
	}
	layerIndex, stage = -1, "output-norm"
	C.fvk_batch_begin()
	lastRaw, _ := v.devTr([]int{req.Hidden}, F32)
	C.fvk_d2d_range(v.vp(lastRaw), 0, v.vp(x), C.size_t((tokens-1)*req.Hidden*4), C.size_t(req.Hidden*4))
	last := norm(lastRaw, req.OutputNorm, 1)
	var logits, logitsRows Tensor
	if req.NeedLogits {
		stage = "output-head"
		logits = v.qwen35VulkanSequenceMatMulLocked(req.Output, last, 1)
		logits.Shape = []int{req.Output.Shape[0]}
	}
	if req.NeedAllLogits {
		stage = "output-all-norm"
		all := norm(x, req.OutputNorm, tokens)
		stage = "output-all-head"
		logitsRows = v.qwen35VulkanSequenceMatMulLocked(req.Output, all, tokens)
		logitsRows.Shape = []int{tokens, req.Output.Shape[0]}
	}
	stage = "final-fence"
	if err = check(C.fvk_batch_flush_status()); err != nil {
		return result, err
	}
	h2d, d2h := uint64(C.fvk_h2d_bytes())-h2dStart, uint64(C.fvk_d2h_bytes())-d2hStart
	if h2d != 0 || d2h != 0 {
		return result, qwen35VulkanSequenceError("transfer-witness", -1, fmt.Sprintf("resident sequence copied H2D=%d D2H=%d bytes", h2d, d2h))
	}
	for pos := req.StartPos; pos < req.StartPos+tokens; pos++ {
		kv.pos = append(kv.pos, pos)
	}
	keep := []Tensor{last, logits, logitsRows}
	var rawHiddenRows Tensor
	if req.CaptureRawHidden {
		rawHiddenRows = x
		keep = append(keep, rawHiddenRows)
	}
	keep = append(keep, qwen35ReplayProjectionTensors(replayProjections)...)
	for _, feature := range featureRows {
		keep = append(keep, feature.Rows)
	}
	v.qwen35VulkanSequenceReleaseLocked(start, keep...)
	var prefixReplay Qwen35SequencePrefixReplay
	if req.CapturePrefixReplay {
		checkpoint := &vulkanQwen35PrefixReplay{
			backend: v, kv: kv, startPos: req.StartPos, tokens: tokens, kvWidth: kvWidth,
			convDim: convDim, valueDim: valueDim, numKeyHeads: req.NumKeyHeads, numValueHeads: req.NumValueHeads,
			keyHeadDim: req.KeyHeadDim, valueHeadDim: req.ValueHeadDim, convKernel: req.ConvKernel, rmsEpsilon: req.RMSNormEpsilon,
			layers: append([]Qwen35SequenceLayer(nil), req.Layers...), states: append([]Qwen35SequenceState(nil), req.States...),
			projections: replayProjections,
		}
		owned, detachErr := v.qwen35DetachReplayBuffersLocked(replayProjections)
		if detachErr != nil {
			return result, detachErr
		}
		checkpoint.owned = owned
		prefixReplay = checkpoint
	}
	result = Qwen35SequencePrefillResult{LastHidden: last, RawHiddenRows: rawHiddenRows, Logits: logits, LogitsRows: logitsRows, FeatureRows: featureRows, PrefixReplay: prefixReplay, Tokens: tokens, Transfers: Qwen35SequenceTransferCounters{H2DBytes: h2d, D2HBytes: d2h, ActivationH2DBytes: h2d, ActivationD2HBytes: d2h}}
	completed = true
	return result, nil
}
