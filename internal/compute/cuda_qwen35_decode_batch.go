//go:build cuda && cgo

package compute

/*
#include "cuda_backend.h"
*/
import "C"

import (
	"fmt"
	"math"
	"os"
	"sync/atomic"
	"time"
	"unsafe"
)

var _ Qwen35IndependentDecodeBatchBackend = (*cudaBackend)(nil)

// batchDiagEnabled gates the per-step stage-timing diagnostic line
// (fak_batch_step_diag) used by the q2kxl concurrency-collapse investigation.
// Off by default; FAK_BATCH_DIAG=1 turns it on. Pure observation: no behavior change.
var batchDiagEnabled = os.Getenv("FAK_BATCH_DIAG") == "1"

// qwen35DecodeBatchKVChunk is the growable-KV reservation quantum, in positions.
const qwen35DecodeBatchKVChunk = 256

// Qwen35IndependentDecodeBatchPath advertises the shared capability identity the model
// layer dispatches on; the CUDA implementation honours the same contract as Vulkan.
func (*cudaBackend) Qwen35IndependentDecodeBatchPath() string {
	return Qwen35IndependentDecodeBatchPath
}

// Qwen35IndependentDecodeSharedEmbeddingPanel reports that the batch decoder
// consumes a cohort-wide [lanes, hidden] embedding panel in place: each lane
// borrows row TokenEmbeddingRow, so the model uploads one panel instead of one
// row buffer per lane and the step skips the staging allocation and copies.
func (*cudaBackend) Qwen35IndependentDecodeSharedEmbeddingPanel() bool { return true }

// Qwen35ReserveSequenceKV pre-reserves a growable contiguous sequence KV store
// for extraPositions future positions, rounding the target up to the same
// 256-position chunk every per-step reservation uses, so a whole decode episode
// appends without a mid-episode reallocation/copy. A fixed graph store already
// holds its whole capacity; a paged or foreign store declines with a typed
// error the caller may treat as best-effort.
func (c *cudaBackend) Qwen35ReserveSequenceKV(store KVStore, extraPositions int) error {
	if extraPositions <= 0 {
		return nil
	}
	kv, ok := store.(*cudaKV)
	if !ok || kv == nil {
		return &Qwen35SequenceError{Stage: "kv-reserve", Layer: -1, Reason: "store is not a contiguous CUDA sequence KV"}
	}
	if kv.maxPos > 0 {
		return nil // fixed graph store: whole capacity already held
	}
	compactLayers := len(kv.K)
	if compactLayers == 0 {
		return nil
	}
	needed := int64(kv.Len()+extraPositions) * int64(kv.stride())
	if needed > qwen35GDNMaxCInt {
		return &Qwen35SequenceError{Stage: "kv-reserve", Layer: -1, Reason: "episode KV reservation exceeds the bounded CUDA prompt-attention geometry"}
	}
	cudaMu.Lock()
	defer cudaMu.Unlock()
	return c.qwen35SequenceReserveKVLocked(kv, compactLayers, int(needed))
}

// cudaQwen35LaneRowView is a non-owning row view of a transient panel. It is never
// registered as transient and never freed; the parent panel owns the allocation.
func (c *cudaBackend) cudaQwen35LaneRowView(parent *cudaBuf, row, width int) Tensor {
	view := &cudaBuf{ptr: offsetF(parent.ptr, row*width), n: width * F32.Bytes(), class: parent.class, be: parent.be, bornGen: parent.bornGen}
	return makeTensor(c, F32, RowMajor, []int{1, width}, nil, view)
}

// Qwen35IndependentDecodeBatch advances 2..8 independent one-token Qwen3.5/3.8 lanes in one
// device step. Every projection (GDN in/out, attention Q/K/V/O, SwiGLU, head) runs once over
// the [lanes, width] activation panel, so each weight byte streams once per step instead of
// once per lane. Conv/recurrent state, RoPE position, KV append, and attention stay per lane.
// Pure validation failures are declines the model can replay serially. Paged
// ownership preparation is already non-replayable, before the first state/KV write;
// subsequent failures poison every lane's state and report Mutated=true.
func (c *cudaBackend) validateCUDADecodeBatchLanes(req Qwen35IndependentDecodeBatchRequest, first Qwen35SequencePrefillRequest, pagedBatch bool, paged []*cudaQwen35PagedSequence) ([]*cudaKV, error) {
	lanes := len(req.Lanes)
	kvs := make([]*cudaKV, lanes)
	statePointers := make(map[unsafe.Pointer]int)
	for i, lane := range req.Lanes {
		if !sameQwen35DecodeLaneWeights(first, lane) {
			return nil, fmt.Errorf("lane %d does not share the resident weights of lane 0", i)
		}
		if lane.TokenEmbeddingRows != first.TokenEmbeddingRows || (!lane.TokenEmbeddingRows && lane.TokenEmbedding.Buf() != first.TokenEmbedding.Buf()) {
			return nil, fmt.Errorf("lane %d embedding source differs from lane 0", i)
		}
		owner, isPaged := lane.KV.(*cudaPagedKV)
		if isPaged != pagedBatch {
			return nil, fmt.Errorf("lane %d mixes contiguous and paged KV owners", i)
		}
		if pagedBatch {
			paged[i] = &cudaQwen35PagedSequence{c: c, k: owner}
		}
		kv, verr := c.validateQwen35SequenceStoreRequestLocked(lane, paged[i])
		if verr != nil {
			return nil, verr
		}
		for layer := range lane.Layers {
			if !lane.Layers[layer].Linear {
				continue
			}
			for _, state := range []Tensor{lane.States[layer].Conv, lane.States[layer].Recurrent} {
				ptr := state.buf.(*cudaBuf).ptr
				if ownerIdx, aliased := statePointers[ptr]; aliased && ownerIdx != i {
					return nil, fmt.Errorf("lane %d layer %d GDN state aliases lane %d", i, layer, ownerIdx)
				}
				statePointers[ptr] = i
			}
		}
		kvs[i] = kv
	}
	if err := c.validateQ56KOperation(first, lanes, lanes); err != nil {
		return nil, err
	}
	return kvs, nil
}

func (c *cudaBackend) reserveCUDADecodeBatchKV(req Qwen35IndependentDecodeBatchRequest, kvs []*cudaKV, compactLayers int, pagedBatch bool, paged []*cudaQwen35PagedSequence, mutated *bool) (uint64, error) {
	var pagedControlH2D uint64
	controlStart := uint64(C.fcuda_h2dxfer_bytes())
	for i, lane := range req.Lanes {
		if pagedBatch {
			*mutated = true
			if rerr := paged[i].prepareLocked(); rerr != nil {
				return 0, rerr
			}
			continue
		}
		positions := lane.StartPos + 1
		if kvs[i].maxPos == 0 {
			positions = (positions + qwen35DecodeBatchKVChunk - 1) / qwen35DecodeBatchKVChunk * qwen35DecodeBatchKVChunk
		}
		if rerr := c.qwen35SequenceReserveKVLocked(kvs[i], compactLayers, positions*kvs[i].stride()); rerr != nil {
			return 0, rerr
		}
	}
	if pagedBatch {
		controlEnd := uint64(C.fcuda_h2dxfer_bytes())
		if controlEnd < controlStart {
			return 0, fmt.Errorf("paged control H2D counter regressed")
		}
		pagedControlH2D = controlEnd - controlStart
		for _, operation := range paged {
			pool := operation.k.pool
			operation.planes = [3][]unsafe.Pointer{pool.Kraw, pool.K, pool.V}
			operation.capacity = pool.capBlocks
		}
	}
	return pagedControlH2D, nil
}

func (c *cudaBackend) gatherCUDADecodeBatchEmbeddings(req Qwen35IndependentDecodeBatchRequest, first Qwen35SequencePrefillRequest) (Tensor, *cudaBuf, error) {
	lanes, hidden := len(req.Lanes), first.Hidden
	if first.TokenEmbeddingRows {
		shared := len(first.TokenEmbedding.Shape) == 2 && first.TokenEmbedding.Shape[0] == lanes && first.TokenEmbedding.Shape[1] == hidden
		if shared {
			for i, lane := range req.Lanes {
				if lane.TokenEmbeddingRow != i || lane.TokenEmbedding.Buf() != first.TokenEmbedding.Buf() {
					shared = false
					break
				}
			}
		}
		if shared {
			return first.TokenEmbedding, nil, nil
		}
		x, xBuf, err := c.qwen35SequenceAllocLocked([]int{lanes, hidden}, "batch-embedding-rows")
		if err != nil {
			return Tensor{}, nil, err
		}
		for i, lane := range req.Lanes {
			src := offsetF(c.cudaBufForSubmit(lane.TokenEmbedding).ptr, lane.TokenEmbeddingRow*hidden)
			C.fcuda_d2d(offsetF(xBuf.ptr, i*hidden), src, C.size_t(hidden*F32.Bytes()))
		}
		return x, xBuf, nil
	}
	ids := make([]int, lanes)
	for i, lane := range req.Lanes {
		ids[i] = lane.TokenIDs[0]
	}
	return c.qwen35SequenceEmbeddingLocked(first.TokenEmbedding, ids, hidden)
}

func (c *cudaBackend) runCUDADecodeBatchAttentionLayer(
	req Qwen35IndependentDecodeBatchRequest,
	first Qwen35SequencePrefillRequest,
	layer Qwen35SequenceLayer,
	index, compact int,
	x, normed Tensor,
	normBuf *cudaBuf,
	kvs []*cudaKV,
	pagedBatch bool,
	paged []*cudaQwen35PagedSequence,
	mutated *bool,
	project func(Tensor, Tensor, string) (Tensor, *cudaBuf, error),
	qWidth, kvWidth int,
	scale float32,
) (Tensor, *cudaBuf, bool, error) {
	lanes, hidden, eps := len(req.Lanes), first.Hidden, first.RMSNormEpsilon
	qg, qgBuf, perr := project(layer.Q, normed, "batch-attention-qg")
	if perr != nil {
		return Tensor{}, nil, false, perr
	}
	kRaw, kRawBuf, perr := project(layer.K, normed, "batch-attention-k")
	if perr != nil {
		return Tensor{}, nil, false, perr
	}
	_, valueBuf, perr := project(layer.V, normed, "batch-attention-v")
	if perr != nil {
		return Tensor{}, nil, false, perr
	}
	q, qBuf, gate, gateBuf, serr := c.qwen35SequenceSplitQGLocked(qg, lanes, first.NumHeads, first.HeadDim)
	if serr != nil {
		return Tensor{}, nil, false, serr
	}
	c.releaseTransientBuffers([]*cudaBuf{qgBuf})
	if layer.QNorm.Buf() != nil {
		qNormed, qNormBuf, e := c.qwen35SequenceRMSNormLocked(q, layer.QNorm, lanes*first.NumHeads, eps, "batch-attention-q-norm")
		if e != nil {
			return Tensor{}, nil, false, e
		}
		kNormed, kNormBuf, e := c.qwen35SequenceRMSNormLocked(kRaw, layer.KNorm, lanes*first.NumKVHeads, eps, "batch-attention-k-norm")
		if e != nil {
			return Tensor{}, nil, false, e
		}
		c.releaseTransientBuffers([]*cudaBuf{qBuf, kRawBuf})
		q, qBuf, kRaw, kRawBuf = qNormed, qNormBuf, kNormed, kNormBuf
	}
	attn, attnBuf, aerr := c.qwen35SequenceAllocLocked([]int{lanes, qWidth}, "batch-attention")
	if aerr != nil {
		return Tensor{}, nil, false, aerr
	}
	*mutated = true
	for i, lane := range req.Lanes {
		qRow := c.cudaQwen35LaneRowView(qBuf, i, qWidth)
		kRow := c.cudaQwen35LaneRowView(kRawBuf, i, kvWidth)
		vRow := c.cudaQwen35LaneRowView(valueBuf, i, kvWidth)
		qRoPE, qRoPEBuf, kRoPE, kRoPEBuf, ropeErr := c.qwen35SequenceRoPELocked(qRow, kRow, 1, lane.StartPos, first.NumHeads, first.NumKVHeads, first.HeadDim, first.RotaryDim, first.RoPEThetaForLayer[index])
		if ropeErr != nil {
			return Tensor{}, nil, false, ropeErr
		}
		output := c.cudaQwen35LaneRowView(attnBuf, i, qWidth)
		if pagedBatch {
			if appendErr := paged[i].appendLocked(compact, kRow, kRoPE, vRow); appendErr != nil {
				return Tensor{}, nil, false, appendErr
			}
			if _, _, attnErr := paged[i].attentionIntoLocked(qRoPE, compact, first.NumHeads, scale, output); attnErr != nil {
				return Tensor{}, nil, false, attnErr
			}
		} else {
			if appendErr := c.qwen35SequenceAppendKVLocked(kvs[i], compact, kRow, kRoPE, vRow, lane.StartPos, 1); appendErr != nil {
				return Tensor{}, nil, false, appendErr
			}
			if attnErr := c.qwen35BatchAttentionIntoLocked(qRoPE, kvs[i], compact, lane.StartPos, first.NumHeads, scale, output); attnErr != nil {
				return Tensor{}, nil, false, attnErr
			}
		}
		c.releaseTransientBuffers([]*cudaBuf{qRoPEBuf, kRoPEBuf})
	}
	C.fcuda_sigmoid_mul_f32(c.cf(attn), c.cf(gate), C.int(lanes*qWidth))
	projected, projectedBuf, perr := project(layer.O, attn, "batch-attention-output")
	if perr != nil {
		return Tensor{}, nil, false, perr
	}
	postNorm, postNormBuf, fused, rerr := c.qwen35SequenceResidualNormLocked(x, projected, layer.PostNorm, lanes, eps)
	if rerr != nil {
		return Tensor{}, nil, false, rerr
	}
	if !fused {
		C.fcuda_add_f32(c.cf(x), c.cf(projected), C.int(lanes*hidden))
	}
	c.releaseTransientBuffers([]*cudaBuf{normBuf, qBuf, kRawBuf, valueBuf, gateBuf, attnBuf, projectedBuf})
	return postNorm, postNormBuf, fused, nil
}

func (c *cudaBackend) Qwen35IndependentDecodeBatch(req Qwen35IndependentDecodeBatchRequest) (result Qwen35IndependentDecodeBatchResult, err error) {
	if err := validateQwen35IndependentDecodeBatchContract(req); err != nil {
		return result, err
	}
	if admitErr := c.faultLatch.Admit("qwen35-independent-decode-batch"); admitErr != nil {
		return result, &Qwen35IndependentDecodeBatchError{Stage: "device-admission", Cause: admitErr}
	}
	lockStart := time.Now()
	cudaMu.Lock()
	defer cudaMu.Unlock()
	diagLockWait := time.Since(lockStart)
	if admitErr := c.faultLatch.Admit("qwen35-independent-decode-batch"); admitErr != nil {
		return result, &Qwen35IndependentDecodeBatchError{Stage: "device-admission", Cause: admitErr}
	}
	diagStart := time.Now()
	var diagPre, diagKV, diagEmb, diagGDN, diagAttn, diagFFN, diagHead, diagFence time.Duration
	lanes := len(req.Lanes)
	first := req.Lanes[0]
	_, pagedBatch := first.KV.(*cudaPagedKV)
	paged := make([]*cudaQwen35PagedSequence, lanes)
	stage, mutated, completed := "preflight", false, false
	transientStart := len(c.transient)
	fail := func(cause error) error {
		if mutated {
			for _, lane := range req.Lanes {
				c.qwen35SequencePoisonStates(lane)
			}
		}
		return &Qwen35IndependentDecodeBatchError{Stage: stage, Mutated: mutated, Cause: cause}
	}
	defer func() {
		if recovered := recover(); recovered != nil {
			cause, ok := recovered.(error)
			if !ok {
				cause = fmt.Errorf("%v", recovered)
			}
			err = fail(cause)
		}
		if !completed {
			// Preparation can replace shared owners before numerical state advances.
			// This defer also runs on Goexit, which recover does not observe.
			for _, operation := range paged {
				operation.abortLocked()
			}
			if mutated {
				for _, lane := range req.Lanes {
					c.qwen35SequencePoisonStates(lane)
				}
			}
			c.qwen35SequenceReleaseSinceLocked(transientStart)
		}
	}()

	kvs, verr := c.validateCUDADecodeBatchLanes(req, first, pagedBatch, paged)
	if verr != nil {
		return result, fail(verr)
	}
	diagPre = time.Since(diagStart)
	compactLayers := len(first.Layers) / 4
	stage = "kv-reserve"
	diagMark := time.Now()
	pagedControlH2D, rerr := c.reserveCUDADecodeBatchKV(req, kvs, compactLayers, pagedBatch, paged, &mutated)
	if rerr != nil {
		return result, fail(rerr)
	}
	diagKV = time.Since(diagMark)

	hidden, eps := first.Hidden, first.RMSNormEpsilon
	h2dStart, d2hStart := uint64(C.fcuda_h2dxfer_bytes()), uint64(C.fcuda_hostxfer_bytes())
	if pagedBatch {
		for _, operation := range paged {
			operation.executing, operation.drained = true, false
		}
	}
	stage = "embedding"
	diagMark = time.Now()
	x, xBuf, err := c.gatherCUDADecodeBatchEmbeddings(req, first)
	if err != nil {
		return result, fail(err)
	}
	diagEmb = time.Since(diagMark)
	h2dAfterGather, d2hAfterGather := uint64(C.fcuda_h2dxfer_bytes()), uint64(C.fcuda_hostxfer_bytes())

	panels, macs := 0, int64(0)
	project := func(w, in Tensor, site string) (Tensor, *cudaBuf, error) {
		panels++
		macs += int64(w.Numel()) * int64(lanes)
		return c.qwen35SequenceMatMulLocked(w, in, lanes, site)
	}
	qWidth, kvWidth := first.NumHeads*first.HeadDim, first.NumKVHeads*first.HeadDim
	scale := float32(1 / math.Sqrt(float64(first.HeadDim)))
	compact := 0
	var batchScratch qwen35DecodeBatchScratch[*cudaBuf]
	for index, layer := range first.Layers {
		stage = fmt.Sprintf("layer-%d", index)
		layerMark := time.Now()
		normed, normBuf, nerr := c.qwen35SequenceRMSNormLocked(x, layer.InputNorm, lanes, eps, "batch-input-norm")
		if nerr != nil {
			return result, fail(nerr)
		}
		var postNorm Tensor
		var postNormBuf *cudaBuf
		fused := false
		var rerr error
		if layer.Linear {
			mutated = true
			branch, branchBuf, gerr := c.qwen35BatchGDNLocked(normed, layer, req, index, &batchScratch)
			if gerr != nil {
				return result, fail(gerr)
			}
			for _, w := range []Tensor{layer.GDNInQKV, layer.GDNInZ, layer.GDNInB, layer.GDNInA, layer.GDNOut} {
				panels++
				macs += int64(w.Numel()) * int64(lanes)
			}
			postNorm, postNormBuf, fused, rerr = c.qwen35SequenceResidualNormLocked(x, branch, layer.PostNorm, lanes, eps)
			if rerr != nil {
				return result, fail(rerr)
			}
			if !fused {
				C.fcuda_add_f32(c.cf(x), c.cf(branch), C.int(lanes*hidden))
			}
			c.releaseTransientBuffers([]*cudaBuf{normBuf, branchBuf})
			diagGDN += time.Since(layerMark)
		} else {
			var aerr error
			postNorm, postNormBuf, fused, aerr = c.runCUDADecodeBatchAttentionLayer(
				req, first, layer, index, compact, x, normed, normBuf,
				kvs, pagedBatch, paged, &mutated, project, qWidth, kvWidth, scale,
			)
			if aerr != nil {
				return result, fail(aerr)
			}
			compact++
			diagAttn += time.Since(layerMark)
		}
		ffnMark := time.Now()
		if ferr := c.runCUDADecodeBatchLayerFFNLocked(layer, lanes, hidden, first.Intermediate, eps, x, postNorm, postNormBuf, fused, project); ferr != nil {
			return result, fail(ferr)
		}
		diagFFN += time.Since(ffnMark)
	}
	logits, transfers, diagHead, diagFence, ferr := c.finalizeCUDADecodeBatchLocked(
		req, first, pagedBatch, paged, x, xBuf, eps, lanes,
		transientStart, h2dStart, d2hStart, h2dAfterGather, d2hAfterGather, pagedControlH2D,
		&stage, project,
	)
	if ferr != nil {
		return result, fail(ferr)
	}
	result = Qwen35IndependentDecodeBatchResult{Logits: logits, Lanes: lanes, SharedProjectionPanels: panels, ProjectionMACs: macs, Transfers: transfers}
	completed = true
	if batchDiagEnabled {
		fmt.Fprintf(os.Stderr, "fak_batch_step_diag lanes=%d pre_us=%d kv_us=%d emb_us=%d gdn_us=%d attn_us=%d ffn_us=%d head_us=%d fence_us=%d total_us=%d lockwait_us=%d h2d=%d d2h=%d\n",
			lanes, diagPre.Microseconds(), diagKV.Microseconds(), diagEmb.Microseconds(), diagGDN.Microseconds(), diagAttn.Microseconds(), diagFFN.Microseconds(), diagHead.Microseconds(), diagFence.Microseconds(), time.Since(diagStart).Microseconds(), diagLockWait.Microseconds(), transfers.H2DBytes, transfers.D2HBytes)
	}
	return result, nil
}

func (c *cudaBackend) runCUDADecodeBatchLayerFFNLocked(
	layer Qwen35SequenceLayer,
	lanes, hidden, intermediate int,
	eps float32,
	x, postNorm Tensor,
	postNormBuf *cudaBuf,
	fused bool,
	project func(Tensor, Tensor, string) (Tensor, *cudaBuf, error),
) error {
	if !fused {
		var perr error
		postNorm, postNormBuf, perr = c.qwen35SequenceRMSNormLocked(x, layer.PostNorm, lanes, eps, "batch-post-attention-norm")
		if perr != nil {
			return perr
		}
	}
	gate, gateBuf, gerr := project(layer.Gate, postNorm, "batch-ffn-gate")
	if gerr != nil {
		return gerr
	}
	up, upBuf, uerr := project(layer.Up, postNorm, "batch-ffn-up")
	if uerr != nil {
		return uerr
	}
	activated, activatedBuf, allocErr := c.qwen35SequenceAllocLocked([]int{lanes, intermediate}, "batch-ffn-swiglu")
	if allocErr != nil {
		return allocErr
	}
	C.fcuda_swiglu_f32(c.cf(gate), c.cf(up), c.cf(activated), C.int(lanes*intermediate))
	delta, deltaBuf, derr := project(layer.Down, activated, "batch-ffn-down")
	if derr != nil {
		return derr
	}
	C.fcuda_add_f32(c.cf(x), c.cf(delta), C.int(lanes*hidden))
	c.releaseTransientBuffers([]*cudaBuf{postNormBuf, gateBuf, upBuf, activatedBuf, deltaBuf})
	return nil
}

func (c *cudaBackend) finalizeCUDADecodeBatchLocked(
	req Qwen35IndependentDecodeBatchRequest,
	first Qwen35SequencePrefillRequest,
	pagedBatch bool,
	paged []*cudaQwen35PagedSequence,
	x Tensor,
	xBuf *cudaBuf,
	eps float32,
	lanes, transientStart int,
	h2dStart, d2hStart, h2dAfterGather, d2hAfterGather, pagedControlH2D uint64,
	stage *string,
	project func(Tensor, Tensor, string) (Tensor, *cudaBuf, error),
) (Tensor, Qwen35SequenceTransferCounters, time.Duration, time.Duration, error) {
	*stage = "output-head"
	headMark := time.Now()
	finalPanel, finalPanelBuf, ferr := c.qwen35SequenceRMSNormLocked(x, first.OutputNorm, lanes, eps, "batch-output-norm")
	if ferr != nil {
		return Tensor{}, Qwen35SequenceTransferCounters{}, 0, 0, ferr
	}
	logits, logitsBuf, herr := project(first.Output, finalPanel, "batch-output-head")
	if herr != nil {
		return Tensor{}, Qwen35SequenceTransferCounters{}, 0, 0, herr
	}
	logits.Shape = []int{lanes, first.Output.Shape[0]}
	c.releaseTransientBuffers([]*cudaBuf{xBuf, finalPanelBuf})
	diagHead := time.Since(headMark)
	*stage = "final-fence"
	fenceMark := time.Now()
	if serr := c.qwen35SequenceSyncLocked(); serr != nil {
		atomic.StoreUint32(&logitsBuf.invalid, 1)
		c.faultLatch.ObserveError(serr, "qwen35-independent-decode-batch-final-fence")
		return Tensor{}, Qwen35SequenceTransferCounters{}, diagHead, 0, serr
	}
	diagFence := time.Since(fenceMark)
	if pagedBatch {
		for _, operation := range paged {
			operation.drained, operation.executing = true, false
		}
	}
	h2dEnd, d2hEnd := uint64(C.fcuda_h2dxfer_bytes()), uint64(C.fcuda_hostxfer_bytes())
	transfers := Qwen35SequenceTransferCounters{
		H2DBytes: h2dEnd - h2dStart, D2HBytes: d2hEnd - d2hStart,
		ActivationH2DBytes: h2dEnd - h2dAfterGather, ActivationD2HBytes: d2hEnd - d2hAfterGather,
	}
	if pagedControlH2D > ^uint64(0)-transfers.H2DBytes {
		return Tensor{}, transfers, diagHead, diagFence, fmt.Errorf("paged control H2D total overflows")
	}
	transfers.H2DBytes += pagedControlH2D
	if transfers.ActivationH2DBytes != 0 || transfers.ActivationD2HBytes != 0 {
		*stage = "transfer-witness"
		return Tensor{}, transfers, diagHead, diagFence, fmt.Errorf("activation traffic H2D=%d D2H=%d", transfers.ActivationH2DBytes, transfers.ActivationD2HBytes)
	}
	if pagedBatch {
		c.qwen35SequenceReleaseSinceLocked(transientStart, logitsBuf)
		for _, operation := range paged {
			if completeErr := operation.retireLocked(); completeErr != nil {
				return Tensor{}, transfers, diagHead, diagFence, completeErr
			}
		}
		for _, operation := range paged {
			operation.publishLocked()
		}
	} else {
		c.qwen35SequenceReleaseSinceLocked(transientStart, logitsBuf)
	}
	return logits, transfers, diagHead, diagFence, nil
}

// qwen35BatchGDNLocked runs one GDN mixer for every lane: shared-weight in/out projections
// over the [lanes, hidden] panel and per-lane conv/recurrent updates in lane-owned state.
func (c *cudaBackend) qwen35BatchGDNLocked(x Tensor, layer Qwen35SequenceLayer, req Qwen35IndependentDecodeBatchRequest, layerIndex int, scratch *qwen35DecodeBatchScratch[*cudaBuf]) (Tensor, *cudaBuf, error) {
	first := req.Lanes[0]
	lanes := len(req.Lanes)
	keyDim := first.NumKeyHeads * first.KeyHeadDim
	valueDim := first.NumValueHeads * first.ValueHeadDim
	convDim := 2*keyDim + valueDim
	allocations := qwen35GDNAllocations("gdn-batch-", "-", lanes, lanes, first.Hidden, keyDim, valueDim, first.NumValueHeads, convDim)
	tensors, buffers := scratch.prepare(len(allocations))
	defer scratch.reset()
	for _, allocation := range allocations {
		t, b, err := c.qwen35SequenceAllocLocked(allocation.shape, allocation.name)
		if err != nil {
			c.releaseTransientBuffers(buffers)
			return Tensor{}, nil, &Qwen35SequenceError{Stage: allocation.name, Layer: layerIndex, Cause: err}
		}
		tensors = append(tensors, t)
		buffers = append(buffers, b)
	}
	convStates := make([]*C.float, lanes)
	recurrentStates := make([]*C.float, lanes)
	for i, lane := range req.Lanes {
		convStates[i] = c.cf(lane.States[layerIndex].Conv)
		recurrentStates[i] = c.cf(lane.States[layerIndex].Recurrent)
	}
	qkvPtr, qkvScale, qkvQ8 := c.qwen35GDNQ8Args(layer.GDNInQKV)
	zPtr, zScale, zQ8 := c.qwen35GDNQ8Args(layer.GDNInZ)
	bPtr, bScale, bQ8 := c.qwen35GDNQ8Args(layer.GDNInB)
	aPtr, aScale, aQ8 := c.qwen35GDNQ8Args(layer.GDNInA)
	outPtr, outScale, outQ8 := c.qwen35GDNQ8Args(layer.GDNOut)
	status := int(C.fcuda_qwen35_gdn_decode_lanes_f32(c.cf(x), C.int(lanes), qkvPtr, qkvScale, qkvQ8, zPtr, zScale, zQ8, bPtr, bScale, bQ8, aPtr, aScale, aQ8, c.cf(layer.GDNConv), c.cf(layer.GDNALog), c.cf(layer.GDNDTBias), c.cf(layer.GDNNorm), outPtr, outScale, outQ8, &convStates[0], &recurrentStates[0], c.cf(tensors[8]), c.cf(tensors[0]), c.cf(tensors[1]), c.cf(tensors[2]), c.cf(tensors[3]), c.cf(tensors[4]), c.cf(tensors[5]), c.cf(tensors[6]), c.cf(tensors[7]), C.int(first.Hidden), C.int(first.NumKeyHeads), C.int(first.NumValueHeads), C.int(first.KeyHeadDim), C.int(first.ValueHeadDim), C.int(first.ConvKernel), C.float(first.RMSNormEpsilon)))
	if status != 0 {
		for _, b := range buffers {
			atomic.StoreUint32(&b.invalid, 1)
		}
		c.releaseTransientBuffers(buffers)
		kernelErr := &Qwen35GDNKernelError{Stage: qwen35GDNKernelStage(status), Code: status}
		c.faultLatch.ObserveError(kernelErr, "qwen35-batch-gdn")
		return Tensor{}, nil, &Qwen35SequenceError{Stage: "batch-gdn", Layer: layerIndex, Cause: kernelErr}
	}
	atomic.AddUint64(&c.fenceGen, 1)
	output, outputBuffer := tensors[8], buffers[8]
	c.releaseTransientBuffers(buffers[:8])
	return output, outputBuffer, nil
}

// Qwen35GDNLanePanelLaunches is the execution witness that the lane-panel GDN kernel, not a
// per-lane decode loop, carried the batch: one count per linear layer per batched step.
func (*cudaBackend) Qwen35GDNLanePanelLaunches() uint64 {
	return uint64(C.fcuda_qwen35_gdn_lane_panel_launches())
}
