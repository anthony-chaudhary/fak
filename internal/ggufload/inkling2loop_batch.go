package ggufload

import (
	"fmt"
	"log"
	"os"
	"slices"
	"strconv"
	"strings"

	"github.com/anthony-chaudhary/fak/internal/compute"
	"github.com/anthony-chaudhary/fak/internal/model"
)

// inkling2BatchCtx is the default global-slot KV capacity of each sequence of a
// batched decode; local slots keep their sliding-window ring.
const inkling2BatchCtx = 512

// inkling2Batch decodes C sequences in lockstep through one resident weight set,
// one row per sequence. Dense, mix, controller, routing and expert ops run the
// row-batched prefill kernels over the C rows, so each weight is streamed once per
// step for every sequence, and the looped core reuses that read on every pass. The
// ops that touch sequence state (k/v conv and cache append, attention, post convs,
// argmax) run against per-sequence rows of strided arenas: each slot owns one
// [C][cap][kvDim] k and v arena and one [C][histStride] conv history, all sequences
// sharing the slot's cap, so a sequence stride replaces any pointer table. With seq
// set those ops are one launch for all C rows; otherwise they loop per row.
type inkling2Batch struct {
	s        *inkling2Resident
	p        ink2Prefill
	C, ctx   int
	pos      []int
	seq      compute.Inkling2BatchDevice
	combConv compute.Inkling2BatchCombineConvDevice
	quantKV  compute.Inkling2BatchQuantKVDevice
	mem      compute.Inkling2BatchMemory
	need     int64
	kvHalf   bool
	kvMode   Inkling2KVDType
	half     compute.Inkling2PrefillHalfKV

	kc, vc, ks, vs, hist []ink2Ref
	kvOverflow           ink2Ref
	caps                 []int
	scores               ink2Ref
	histStride           int
	scoreStride          int

	in, meta, argIdx ink2Ref

	graph, graphReady, warm bool
	graphGen                uint64
	graphC, graphCtx        int
	graphScoreStride        int
	graphCaps               []int
	graphFewRows            bool
	graphGrouped            bool

	// prefillT is the token width of a cohort prefill chunk; 0 sizes the state for
	// lockstep prompts only
	prefillT int
	// capT is the prefill chunk the state was built for and capPrefillT the widest
	// prefillT its arenas and rings hold; a cohort that wants more rebuilds the state
	capT, capPrefillT int
	// sharedMin is the shortest common prompt prefix a cohort prefill computes once and
	// copies into every row sharing it; 0 prefills every row's whole prompt
	sharedMin int
	// store is the cohorts' cross-request prefix store, nil when it is off
	store *inkling2PrefixStore

	cascade   compute.Inkling2CascadeDevice
	cascadeOn bool
	prefLen   int
	sufCap    int
	prefKC    []ink2Ref
	prefVC    []ink2Ref

	// capC and capCtx are the shape the arenas were sized for; owned are the arenas
	owned        []compute.Tensor
	capC, capCtx int
	// prefillKeep and prefillScr are transient prefill-chunk arenas allocated when
	// prefillT > capC and released once all active lanes enter pure decode.
	prefillKeep, prefillScr             ink2Ref
	prefillKeepFloats, prefillScrFloats int
	prefillArenaT                       int
	prefillOwned                        []compute.Tensor
	keepPrefill                         bool
	decodeNeed                          int64
	err                                 error
}

// inkling2BatchGraph reports whether the batched step is captured and replayed as a
// device graph (FAK_INKLING2_BATCH_GRAPH=0 runs every step eagerly).
func inkling2BatchGraph() bool { return os.Getenv("FAK_INKLING2_BATCH_GRAPH") != "0" }

// inkling2BatchGraphAllowed refuses capture under expert LRU pools: their mid-forward id readback fails capture (status 1906).
func inkling2BatchGraphAllowed(s *inkling2Resident, lookup func(string) (string, bool)) bool {
	if s.hostRouting || len(s.layerPools) > 0 {
		return false
	}
	return inkling2BatchGraph() && inkling2DefaultOn(s.be, "FAK_INKLING2_GRAPH", lookup)
}

// inkling2BatchSeqOps returns the backend's sequence-batched state ops, or nil to loop
// them per sequence (no such ops, or FAK_INKLING2_BATCH_SEQOPS=0 for an A/B).
func inkling2BatchSeqOps(be any, lookup func(string) (string, bool)) compute.Inkling2BatchDevice {
	if v, ok := lookup("FAK_INKLING2_BATCH_SEQOPS"); ok && v == "0" {
		return nil
	}
	d, _ := be.(compute.Inkling2BatchDevice)
	return d
}

func inkling2SwarmCascade(lookup func(string) (string, bool)) bool {
	if lookup == nil {
		lookup = os.LookupEnv
	}
	v, ok := lookup("FAK_INKLING2_SWARM_CASCADE")
	return ok && strings.TrimSpace(v) == "1"
}

func inkling2MaxBatch(lookup func(string) (string, bool)) int {
	if lookup == nil {
		lookup = os.LookupEnv
	}
	maxCap := Inkling2LoopMaxBatch
	if inkling2SwarmCascade(lookup) {
		maxCap = 512
	}
	v, ok := lookup("FAK_INKLING2_MAX_BATCH")
	if !ok {
		return Inkling2LoopMaxBatch
	}
	n, err := strconv.Atoi(strings.TrimSpace(v))
	if err != nil || n < 1 {
		return Inkling2LoopMaxBatch
	}
	return min(n, maxCap)
}

// newInkling2Batch binds the weights and builds the state of one C x ctx cohort whose
// longest prompt is longest tokens.
func newInkling2Batch(m *Inkling2LoopModel, be compute.Backend, C, ctx, longest int) (*inkling2Batch, error) {
	return newInkling2BatchWithPrefix(m, be, C, ctx, longest, 0)
}

func newInkling2BatchWithPrefix(m *Inkling2LoopModel, be compute.Backend, C, ctx, longest, prefLen int) (*inkling2Batch, error) {
	s, err := newInkling2BatchResident(m, be)
	if err != nil {
		return nil, err
	}
	s.cascadePrefLen = prefLen
	limit := 0
	if _, ok := be.(compute.Inkling2CascadeDevice); ok && inkling2SwarmCascade(s.batchLookup) && prefLen > 0 {
		limit = ctx
	}
	b, err := newInkling2BatchStateLimit(s, C, ctx, inkling2CohortChunk(s.chunkWanted, longest), limit)
	if err != nil {
		s.close()
		inkling2TrimIdle(be)
		return nil, err
	}
	return b, nil
}

// newInkling2BatchResident binds the weights a batch forward reads. It draws scratch
// from the batch's own arenas, never the per-token one, and keeps every sequence's
// state in the batch's strided arenas, so it carries no cohort-sized state itself.
func newInkling2BatchResident(m *Inkling2LoopModel, be compute.Backend) (*inkling2Resident, error) {
	if _, ok := be.(compute.Inkling2PrefillDevice); !ok {
		return nil, fmt.Errorf("inkling2 batch: backend %s has no row-batched ops", be.Name())
	}
	s, err := newInkling2ResidentSized(m, be, 0, 64)
	if err != nil {
		return nil, err
	}
	for i := range s.layers {
		for _, e := range []ink2Experts{s.layers[i].gateUp, s.layers[i].down} {
			if !inkling2IndexedExpert(e.stack.Dtype) && (e.demandPaged || len(e.views) == 0) {
				s.close()
				inkling2TrimIdle(be)
				return nil, fmt.Errorf("inkling2 batch: un-indexed expert dtype %s requires per-expert views", e.stack.Dtype)
			}
		}
	}
	s.graph = false
	return s, nil
}

// inkling2BatchChunkLadder returns the sequence of prefill chunk widths to try for a
// cohort wanting want tokens, stepping down through powers of two under VRAM pressure
// down to 128 tokens so multi-sequence high-context cohorts stay together instead of
// splitting down to C=1. The shared planner also steps down to 64 for the Qwen serve
// path; the cohort ladder keeps its 128 floor, so its budget checks and the split plan
// size against the same smallest chunk. want itself is always kept.
func inkling2BatchChunkLadder(want int) []int {
	ladder := PrefillChunkPlanner{BaseChunkTokens: inkling2PrefillChunkBase}.ChunkLadder(want)
	floor := min(want, inkling2BatchChunkFloor)
	out := ladder[:0]
	for _, c := range ladder {
		if c >= floor {
			out = append(out, c)
		}
	}
	return out
}

// inkling2BatchChunkFloor is the smallest prefill chunk a cohort steps down to.
const inkling2BatchChunkFloor = 128

// newInkling2BatchState allocates the arenas of a C-sequence, ctx-position batch on
// the binding s and readies it for a cohort of that shape; begin re-readies it for
// any cohort no wider and no longer.
//
// want is the cohort prefill chunk the state is sized for. A chunk the device or the
// admission refuses steps down through smaller power-of-two chunks (1024 -> 512 ->
// 256 -> 128), whose rings and arenas are smaller; the returned state then reports
// capT below want.
func newInkling2BatchState(s *inkling2Resident, C, ctx, want int) (*inkling2Batch, error) {
	return newInkling2BatchStateLimit(s, C, ctx, want, 0)
}

func newInkling2BatchStateLimit(s *inkling2Resident, C, ctx, want, limit int) (*inkling2Batch, error) {
	var lastErr error
	for i, chunk := range inkling2BatchChunkLadder(want) {
		b, err := newInkling2BatchChunkLimit(s, C, ctx, chunk, limit)
		if err == nil {
			if i > 0 {
				log.Printf("inkling2 prefill: chunk %d refused (%v); using %d", want, lastErr, chunk)
			}
			return b, nil
		}
		lastErr = err
		if !inkling2ChunkRefusal(err) {
			return nil, err
		}
	}
	return nil, lastErr
}

func newInkling2BatchChunkLimit(s *inkling2Resident, C, ctx, chunk, limit int) (*inkling2Batch, error) {
	sh, err := s.batchShapeChunkLimit(C, ctx, chunk, limit)
	if err != nil {
		return nil, err
	}
	be := s.be
	pd := be.(compute.Inkling2PrefillDevice)
	hp := s.hp
	kvHalf, kvMode, keep, scr, caps, rowsT := sh.kvHalf, sh.kvMode, sh.keep, sh.scr, sh.caps, sh.rowsT
	lookup := s.batchLookup
	if lookup == nil {
		lookup = os.LookupEnv
	}
	combConv, _ := be.(compute.Inkling2BatchCombineConvDevice)
	quantKV, _ := be.(compute.Inkling2BatchQuantKVDevice)
	b := &inkling2Batch{s: s, capC: C, capCtx: ctx, seq: sh.seq, combConv: combConv, quantKV: quantKV,
		kvHalf: kvHalf, kvMode: kvMode, mem: inkling2BatchMem(be),
		prefillT: sh.prefillT, need: sh.need, decodeNeed: sh.decodeNeed, capT: chunk, capPrefillT: sh.prefillT,
		half: sh.half, keepPrefill: inkling2KeepPrefillArenas(lookup)}
	b.p = ink2Prefill{s: s, pd: pd, T: C}
	if b.mem != nil && inkling2BatchQ8RowTile(os.LookupEnv) {
		b.p.rows = b.mem
	}
	if inkling2BatchAdmitOn(os.LookupEnv) {
		// idle pool blocks count as used to the driver; return them before probing
		inkling2TrimIdle(be)
		_, free, known := inkling2DeviceFree(be)
		admit := inkling2BatchAdmit
		if b.prefillT > inkling2PrefillChunkBase {
			admit = inkling2WideAdmit
			free, known = inkling2WideFree(be, free, known)
		}
		if err := admit(C, b.need, free, known); err != nil {
			return nil, err
		}
	}
	b.p.keepFloats, b.p.scrFloats = keep, scr
	b.p.keep, b.p.scr = b.alloc(keep), b.alloc(scr)
	// each argmax takes a 4-int slot: the index, then its 8-byte reduction key
	b.in, b.meta, b.argIdx = b.alloc(rowsT*hp.Hidden), b.alloc(C), b.alloc(4*C)

	slots := len(caps)
	kvDim := hp.KVHeads * hp.HeadDim
	b.histStride = inkling2BatchHistStride(hp)
	b.kc, b.vc, b.hist = make([]ink2Ref, slots), make([]ink2Ref, slots), make([]ink2Ref, slots)
	if kvMode == Inkling2KVFP8 || kvMode == Inkling2KVNVFP4 {
		b.ks, b.vs = make([]ink2Ref, slots), make([]ink2Ref, slots)
		b.kvOverflow = b.alloc(1)
	}
	if cd, ok := be.(compute.Inkling2CascadeDevice); ok && inkling2SwarmCascade(lookup) && s.cascadePrefLen > 0 && inkling2CascadeSupportedKV(kvMode) && b.prefillT > 0 {
		b.cascade = cd
		b.cascadeOn = true
		b.prefLen = s.cascadePrefLen
		b.sufCap = max(1, ctx-b.prefLen)
		b.prefKC, b.prefVC = make([]ink2Ref, slots), make([]ink2Ref, slots)
	}
	maxCap := 0
	for slot, cap := range caps {
		if b.cascadeOn {
			prefCap := b.prefCapFor(slot, cap)
			pkv := inkling2BatchKVFloats(prefCap*kvDim, kvHalf)
			b.prefKC[slot], b.prefVC[slot] = b.alloc(pkv), b.alloc(pkv)
			skv := inkling2BatchKVFloats(C*b.sufCap*kvDim, kvHalf)
			b.kc[slot], b.vc[slot] = b.alloc(skv), b.alloc(skv)
			b.hist[slot] = b.alloc(C * b.histStride)
			continue
		}
		maxCap = max(maxCap, cap)
		switch {
		case b.kvNVFP4Slot(slot):
			kv := compute.Ink2NVFP4KVCodeFloats(C*cap, hp.KVHeads, hp.HeadDim)
			sc := compute.Ink2NVFP4KVScaleFloats(C*cap, hp.KVHeads, hp.HeadDim)
			b.kc[slot], b.vc[slot] = b.alloc(kv), b.alloc(kv)
			b.ks[slot], b.vs[slot] = b.alloc(sc), b.alloc(sc)
		case b.kvFP8Slot(slot):
			kv := compute.Ink2FP8KVCodeFloats(C*cap, hp.KVHeads, hp.HeadDim)
			sc := compute.Ink2FP8KVScaleFloats(C*cap, hp.KVHeads)
			b.kc[slot], b.vc[slot] = b.alloc(kv), b.alloc(kv)
			b.ks[slot], b.vs[slot] = b.alloc(sc), b.alloc(sc)
		default:
			kv := inkling2BatchKVFloats(C*cap*kvDim, kvHalf)
			b.kc[slot], b.vc[slot] = b.alloc(kv), b.alloc(kv)
		}
		b.hist[slot] = b.alloc(C * b.histStride)
	}
	if maxCap > 0 {
		b.scores = b.alloc(C * 2 * hp.Heads * maxCap)
	}
	if b.err != nil {
		err := b.err
		b.release()
		return nil, err
	}
	if err := b.begin(C, ctx); err != nil {
		b.release()
		return nil, err
	}
	return b, nil
}

// allocTensor allocates n zeroed floats on the device, refusing rather than spilling
// to managed memory when the backend supports strict device-only allocation.
func (b *inkling2Batch) allocTensor(n int) (compute.Tensor, error) {
	var t compute.Tensor
	var err error
	if b.mem != nil {
		t, err = b.mem.Ink2AllocDeviceOnly(n)
	} else {
		t, err = b.s.dev.Ink2Alloc(n)
	}
	if err != nil {
		return compute.Tensor{}, &Inkling2BatchMemoryError{Sequences: b.capC, Need: b.need, Free: compute.FreeUnknown, Alloc: err}
	}
	return t, nil
}

// alloc takes n zeroed floats of batch state, device-only when the backend can refuse
// rather than spill to managed memory.
func (b *inkling2Batch) alloc(n int) ink2Ref {
	if b.err != nil {
		return ink2Ref{}
	}
	t, err := b.allocTensor(n)
	if err != nil {
		b.err = err
		return ink2Ref{}
	}
	b.owned = append(b.owned, t)
	return compute.Ink2At(t, 0)
}

// inkling2KeepPrefillArenas reports whether transient prefill arenas stay pinned
// across pure decode (FAK_INKLING2_KEEP_PREFILL_ARENAS=1).
func inkling2KeepPrefillArenas(lookup func(string) (string, bool)) bool {
	v, ok := lookup("FAK_INKLING2_KEEP_PREFILL_ARENAS")
	return ok && strings.TrimSpace(v) == "1"
}

// ensurePrefillArenas allocates transient prefill-chunk arenas when prefillT > capC.
// When prefillT <= capC, the decode-lifetime arenas already cover the chunk.
func (b *inkling2Batch) ensurePrefillArenas() error {
	if b.prefillT <= b.capC {
		return nil
	}
	if len(b.prefillOwned) > 0 && b.prefillArenaT >= b.prefillT {
		return nil
	}
	if len(b.prefillOwned) > 0 {
		b.releasePrefillArenas()
	}
	keep, scr := b.s.prefillArenas(b.prefillT)
	scr += b.capC*b.s.output.rows + 64
	pk, err := b.allocTensor(keep)
	if err != nil {
		return err
	}
	ps, err := b.allocTensor(scr)
	if err != nil {
		b.s.be.Free(pk)
		inkling2TrimIdle(b.s.be)
		return err
	}
	b.prefillOwned = []compute.Tensor{pk, ps}
	b.prefillKeep, b.prefillScr = compute.Ink2At(pk, 0), compute.Ink2At(ps, 0)
	b.prefillKeepFloats, b.prefillScrFloats = keep, scr
	b.prefillArenaT = b.prefillT
	return nil
}

// releasePrefillArenas frees the transient prefill-chunk arenas and returns large
// idle blocks to the driver without invalidating b.graphReady.
func (b *inkling2Batch) releasePrefillArenas() {
	if len(b.prefillOwned) == 0 {
		return
	}
	for _, t := range b.prefillOwned {
		b.s.be.Free(t)
	}
	b.prefillOwned = nil
	b.prefillKeep, b.prefillScr = ink2Ref{}, ink2Ref{}
	b.prefillKeepFloats, b.prefillScrFloats, b.prefillArenaT = 0, 0, 0
	inkling2TrimIdle(b.s.be)
}

// arenaBytes reports the device memory currently held by the batch arenas.
func (b *inkling2Batch) arenaBytes() int64 {
	if len(b.prefillOwned) > 0 {
		return b.decodeNeed + 4*(int64(b.prefillKeepFloats)+int64(b.prefillScrFloats))
	}
	return b.decodeNeed
}

// inkling2BatchShape is the buffer plan of a C-sequence, ctx-position batch, computed
// without touching the device so a cohort can be sized before it is admitted.
type inkling2BatchShape struct {
	seq             compute.Inkling2BatchDevice
	kvHalf          bool
	kvMode          Inkling2KVDType
	half            compute.Inkling2PrefillHalfKV
	route           inkling2PrefillRoute
	prefillT, rowsT int
	keep, scr       int
	prefillKeep     int
	prefillScr      int
	caps            []int
	decodeNeed      int64
	need            int64
}

// batchShape is the plan of a cohort none of whose prompts passes the base chunk.
func (s *inkling2Resident) batchShape(C, ctx int) (inkling2BatchShape, error) {
	return s.batchShapeChunk(C, ctx, inkling2CohortChunk(s.chunkWanted, 0))
}

// batchShapeChunk is the plan at a cohort prefill chunk of chunk tokens (capped at the
// state's C*ctx tokens), its rings sized for that chunk alone.
func (s *inkling2Resident) batchShapeChunk(C, ctx, chunk int) (inkling2BatchShape, error) {
	return s.batchShapeChunkLimit(C, ctx, chunk, 0)
}

// batchShapeChunkLimit is batchShapeChunk with an explicit context upper bound when
// limit > 0, allowing cohorts to run at high contexts above Inkling2LoopResidentContext.
func (s *inkling2Resident) batchShapeChunkLimit(C, ctx, chunk, limit int) (inkling2BatchShape, error) {
	if C < 1 {
		return inkling2BatchShape{}, fmt.Errorf("inkling2 batch: %d sequences", C)
	}
	if limit <= 0 {
		limit = s.ctx
	}
	if limit <= 0 {
		// a cohort binding holds no global cache, so each cohort is bounded by the resident context
		limit = Inkling2LoopResidentContext
	}
	if ctx < 1 || ctx > limit {
		return inkling2BatchShape{}, fmt.Errorf("inkling2 batch: context %d outside 1..%d", ctx, limit)
	}
	be := s.be
	lookup := s.batchLookup
	if lookup == nil {
		lookup = os.LookupEnv
	}
	sh := inkling2BatchShape{seq: inkling2BatchSeqOps(be, lookup)}
	kvMode, err := inkling2BatchKVModeFor(be, sh.seq, lookup)
	if err != nil {
		return inkling2BatchShape{}, err
	}
	kvHalf := kvMode == Inkling2KVF16
	sh.kvHalf = kvHalf
	sh.kvMode = kvMode
	hp := s.hp
	route, half, err := inkling2CohortPrefillRoute(be, kvHalf, lookup)
	if err != nil {
		return inkling2BatchShape{}, err
	}
	sh.route = route
	if route.on {
		sh.half = half
		sh.prefillT = min(chunk, C*ctx)
	}
	// Decode-lifetime arenas are sized at T=C so pure-decode graph captures stay small
	// and never reference the transient prefill-chunk arenas.
	sh.rowsT = max(C, sh.prefillT)
	sh.keep, sh.scr = s.prefillArenas(C)
	sh.scr += C*s.output.rows + 64
	// a narrower cohort begun later may take the few-row path, so size for the widest one that can
	if few := min(C, inkling2BatchFewRowsMost(os.LookupEnv)); few > 0 && inkling2BatchFewRows(be, few, os.LookupEnv) != nil {
		sh.scr += inkling2BatchFewRowsScratch(hp, few)
	}
	if os.Getenv("FAK_MATCHED_VERIFY_Q8_MMQ") == "1" || os.Getenv("FAK_MATCHED_ORDINARY_Q8_MMQ") == "1" {
		q8Cols := max(hp.Hidden, hp.Heads*hp.HeadDim)
		sh.scr += 6*64*(q8Cols/4+q8Cols/16) + 6*64
	}
	sh.caps = inkling2BatchCaps(hp, s.baseCaps, ctx, sh.prefillT)
	if _, ok := be.(compute.Inkling2CascadeDevice); ok && inkling2SwarmCascade(lookup) && s.cascadePrefLen > 0 && inkling2CascadeSupportedKV(sh.kvMode) && sh.prefillT > 0 {
		sufCap := max(1, ctx-s.cascadePrefLen)
		sh.decodeNeed = inkling2BatchBytesCascade(hp, sh.caps, C, sh.keep, sh.scr, sh.kvHalf, s.cascadePrefLen, sufCap)
	} else {
		sh.decodeNeed = inkling2BatchBytesMode(hp, sh.caps, C, sh.keep, sh.scr, sh.kvMode)
	}
	sh.need = sh.decodeNeed
	if sh.prefillT > C {
		sh.prefillKeep, sh.prefillScr = s.prefillArenas(sh.prefillT)
		sh.prefillScr += C*s.output.rows + 64
		sh.need += 4 * (int64(sh.prefillKeep) + int64(sh.prefillScr))
	}
	return sh, nil
}

// inkling2CascadeSupportedKV reports whether fcuda_ink2_attend_cascade_seq supports mode (f16 only; quantized FP8/NVFP4 KV lacks cascade scale kernels).
func inkling2CascadeSupportedKV(mode Inkling2KVDType) bool {
	return mode == Inkling2KVF16
}

// inkling2BatchAdmitOn reports whether a batch is checked against free device memory
// before it allocates (FAK_INKLING2_BATCH_ADMIT=0 skips the check).
func inkling2BatchAdmitOn(lookup func(string) (string, bool)) bool {
	v, _ := lookup("FAK_INKLING2_BATCH_ADMIT")
	return v != "0"
}

// usePrefill sets the prefill chunk of the next cohort, at most the width the state
// holds, so a narrower cohort on a wide state forwards and addresses its rings exactly
// as it would on a state built for it.
func (b *inkling2Batch) usePrefill(want int) { b.prefillT = min(want, b.capPrefillT) }

// begin readies the arenas for a cohort of C sequences at ctx positions. Every
// stride is the cohort's own, so a narrower or shorter cohort addresses a prefix of
// each arena. Attention only reads positions the cohort has written, but a conv reads
// its history before the first write, so histories are cleared.
func (b *inkling2Batch) begin(C, ctx int) error {
	if C < 1 || C > b.capC || ctx < 1 || ctx > b.capCtx {
		return fmt.Errorf("inkling2 batch: cohort %dx%d outside the %dx%d state", C, ctx, b.capC, b.capCtx)
	}
	s := b.s
	hp := s.hp
	lookup := s.batchLookup
	if lookup == nil {
		lookup = os.LookupEnv
	}
	b.keepPrefill = inkling2KeepPrefillArenas(lookup)
	b.C, b.ctx, b.pos = C, ctx, make([]int, C)
	b.sharedMin = inkling2CohortSharedPrefixMin(os.LookupEnv)
	b.p.T = C
	b.p.keepOff, b.p.scrOff = 0, 0
	clear(b.p.q8)
	clear(b.p.q8MMQ)
	b.p.grouped = inkling2BatchGrouped(C, os.LookupEnv)
	b.p.vd, b.p.fewRows = nil, false
	if vd := inkling2BatchFewRows(s.be, C, os.LookupEnv); vd != nil {
		b.p.vd, b.p.fewRows = vd, true
	}
	b.caps = inkling2BatchCaps(hp, s.baseCaps, ctx, b.prefillT)
	maxCap := 0
	for slot, c := range b.caps {
		if b.cascadeOn {
			b.caps[slot] = b.sufCap
			continue
		}
		maxCap = max(maxCap, c)
	}
	b.scoreStride = 2 * hp.Heads * maxCap
	b.syncHotReloadGraphGen()
	b.graph = inkling2BatchGraphAllowed(s, os.LookupEnv)
	sameGraph := b.graphReady && b.graph &&
		b.graphC == C && b.graphCtx == ctx &&
		b.graphScoreStride == b.scoreStride &&
		b.graphFewRows == b.p.fewRows &&
		b.graphGrouped == b.p.grouped &&
		slices.Equal(b.graphCaps, b.caps)
	if !sameGraph {
		// a captured step bakes the previous cohort's width, strides, and kernel
		// selection; reset through the per-device owner only when the shape changed.
		if s.dev != nil {
			inkling2DeviceFor(s.dev).Reset()
		}
		b.graphReady, b.warm = false, false
	}
	if n := C * b.histStride; n > 0 {
		zero := make([]float32, n)
		for _, h := range b.hist {
			if err := s.dev.Ink2Write(h, zero); err != nil {
				return err
			}
		}
	}
	return nil
}

func (b *inkling2Batch) syncHotReloadGraphGen() {
	gen := compute.CUDAHotReloadGraphGeneration()
	if b.graphGen == gen {
		return
	}
	if b.graphReady && b.s != nil && b.s.dev != nil {
		b.s.dev.Ink2GraphReset()
	}
	b.graphGen = gen
	b.graphReady = false
}

// resetRow readies finished row i for a new sequence at position 0. Its KV needs no
// clearing: the row writes every position below its own before attention reads it.
// Its conv history is read before the first write, so it is cleared in every slot.
func (b *inkling2Batch) resetRow(row int) error {
	b.pos[row] = 0
	zero := make([]float32, b.histStride)
	for _, h := range b.hist {
		if err := b.s.dev.Ink2Write(at(h, row*b.histStride), zero); err != nil {
			return err
		}
	}
	return nil
}

// release frees the batch arenas and keeps the weight binding; the freed blocks go
// back to the driver so the next state's admission probe sees them free.
func (b *inkling2Batch) release() {
	for _, t := range b.prefillOwned {
		b.s.be.Free(t)
	}
	b.prefillOwned = nil
	b.prefillKeep, b.prefillScr = ink2Ref{}, ink2Ref{}
	b.prefillKeepFloats, b.prefillScrFloats, b.prefillArenaT = 0, 0, 0
	for _, t := range b.owned {
		b.s.be.Free(t)
	}
	b.owned = nil
	b.err = nil
	inkling2TrimIdle(b.s.be)
}

func (b *inkling2Batch) close() {
	b.release()
	b.s.close()
	inkling2TrimIdle(b.s.be)
}

// inkling2BatchGroupedMin is the smallest batch whose routed experts run the grouped
// GEMM; below it the sorted decode GEMV is faster per step.
const inkling2BatchGroupedMin = 3

// inkling2BatchGrouped reports whether a C-sequence batch runs its experts grouped:
// C >= FAK_INKLING2_BATCH_GROUPED_MIN (default inkling2BatchGroupedMin), unless
// FAK_INKLING2_PREFILL_GROUPED=0 forces the sorted path at every C.
func inkling2BatchGrouped(C int, lookup func(string) (string, bool)) bool {
	if v, ok := lookup("FAK_INKLING2_PREFILL_GROUPED"); ok && v == "0" {
		return false
	}
	least := inkling2BatchGroupedMin
	if v, ok := lookup("FAK_INKLING2_BATCH_GROUPED_MIN"); ok {
		if n, err := strconv.Atoi(strings.TrimSpace(v)); err == nil && n >= 1 {
			least = n
		}
	}
	return C >= least
}

// inkling2BatchFewRowsMax is the largest batch that runs the few-row verify kernels
// by default; the kernels themselves stop at inkling2FewRowsLimit rows.
const (
	inkling2BatchFewRowsMax = 8
	inkling2FewRowsLimit    = 9
)

// inkling2BatchFewRows returns the backend's few-row verify device when a C-sequence
// batch runs on it: C <= FAK_INKLING2_BATCH_ROWS_MAX (default inkling2BatchFewRowsMax,
// 0 disables, capped at inkling2FewRowsLimit); nil otherwise.
func inkling2BatchFewRows(be any, C int, lookup func(string) (string, bool)) compute.Inkling2VerifyDevice {
	vd, ok := be.(compute.Inkling2VerifyDevice)
	if !ok {
		return nil
	}
	if C > inkling2BatchFewRowsMost(lookup) {
		return nil
	}
	return vd
}

// inkling2BatchFewRowsMost is the widest batch the few-row kernels take under
// FAK_INKLING2_BATCH_ROWS_MAX.
func inkling2BatchFewRowsMost(lookup func(string) (string, bool)) int {
	most := inkling2BatchFewRowsMax
	if v, ok := lookup("FAK_INKLING2_BATCH_ROWS_MAX"); ok {
		if n, err := strconv.Atoi(strings.TrimSpace(v)); err == nil && n >= 0 {
			most = n
		}
	}
	return min(most, inkling2FewRowsLimit)
}

// inkling2BatchFewRowsScratch is the per-visit scratch the few-row path takes past the
// prefill arenas: Q8_0 codes for each distinct matmul activation (the three attention
// inputs, the router input or head input, and the attention output) and the
// pairwise expert input repeated per routed slot.
func inkling2BatchFewRowsScratch(hp model.Inkling2LoopHParams, C int) int {
	pad := func(n int) int { return (n + 63) &^ 63 }
	codes := func(n int) int { return pad(C * (n/4 + n/32)) }
	qd := hp.Heads * hp.HeadDim
	return 4*codes(hp.Hidden) + codes(qd) + pad(C*hp.ExpertsUsed*hp.Hidden)
}

// inkling2BatchMem returns the backend's strict allocator and row-tile matmul seam,
// or nil for a backend without it.
func inkling2BatchMem(be any) compute.Inkling2BatchMemory {
	m, _ := be.(compute.Inkling2BatchMemory)
	return m
}

// inkling2BatchQ8RowTile reports whether the batch pins its 2..127-row Q8_0 matmuls
// to the row-tile panel GEMM (FAK_INKLING2_BATCH_Q8_ROWTILE=0 leaves them on the
// backend's default small-panel kernel).
func inkling2BatchQ8RowTile(lookup func(string) (string, bool)) bool {
	v, ok := lookup("FAK_INKLING2_BATCH_Q8_ROWTILE")
	return !ok || v != "0"
}

// inkling2BatchHeadroom is device memory kept free past the batch's own buffers for
// kernel scratch that grows lazily on the first step and for the step's graph.
const inkling2BatchHeadroom = 64 << 20

// Inkling2BatchMemoryError refuses a batch whose buffers would not fit in free device
// memory (FAK_INKLING2_BATCH_ADMIT=0 skips the check), or whose allocation the device
// refused (Alloc). Either way no row of the cohort has run, so its rows can be served
// by a narrower cohort or the serialized engine.
type Inkling2BatchMemoryError struct {
	Sequences  int
	Need, Free int64
	Alloc      error
}

func (e *Inkling2BatchMemoryError) Error() string {
	if e.Alloc != nil {
		return fmt.Sprintf("inkling2 batch: %d sequences: %v", e.Sequences, e.Alloc)
	}
	return fmt.Sprintf("inkling2 batch: %d sequences need %.1f MiB + %d MiB headroom, %.1f MiB device memory free",
		e.Sequences, float64(e.Need)/(1<<20), inkling2BatchHeadroom>>20, float64(e.Free)/(1<<20))
}

func (e *Inkling2BatchMemoryError) Unwrap() error { return e.Alloc }

// inkling2BatchAdmit refuses need bytes against a probed free; a device that cannot
// report free memory fails open.
func inkling2BatchAdmit(C int, need, free int64, known bool) error {
	if !known || free < 0 || need+inkling2BatchHeadroom <= free {
		return nil
	}
	return &Inkling2BatchMemoryError{Sequences: C, Need: need, Free: free}
}

// inkling2BatchKVHalf reports whether FAK_INKLING2_BATCH_KV explicitly requests f16
// ("f16"/"fp16") rather than fp32 (unset, "f32"/"fp32").
func inkling2BatchKVHalf(lookup func(string) (string, bool)) (bool, error) {
	v, _ := lookup("FAK_INKLING2_BATCH_KV")
	switch strings.ToLower(strings.TrimSpace(v)) {
	case "f16", "fp16":
		return true, nil
	case "", "f32", "fp32":
		return false, nil
	}
	return false, fmt.Errorf("inkling2 batch: FAK_INKLING2_BATCH_KV=%q is not f32 or f16", v)
}

func inkling2BatchKVModeFor(be any, seq compute.Inkling2BatchDevice, lookup func(string) (string, bool)) (Inkling2KVDType, error) {
	v, _ := lookup("FAK_INKLING2_BATCH_KV")
	switch strings.ToLower(strings.TrimSpace(v)) {
	case "nvfp4", "fp4", "e2m1":
		if seq == nil {
			return Inkling2KVF32, fmt.Errorf("inkling2 batch: FAK_INKLING2_BATCH_KV=nvfp4 needs the sequence-batched device ops")
		}
		if _, ok := be.(compute.Inkling2BatchQuantKVDevice); !ok {
			return Inkling2KVF32, fmt.Errorf("inkling2 batch: FAK_INKLING2_BATCH_KV=nvfp4 needs quantized batch KV ops")
		}
		return Inkling2KVNVFP4, nil
	case "fp8", "e4m3", "e4m3fn":
		if seq == nil {
			return Inkling2KVF32, fmt.Errorf("inkling2 batch: FAK_INKLING2_BATCH_KV=fp8 needs the sequence-batched device ops")
		}
		if _, ok := be.(compute.Inkling2BatchQuantKVDevice); !ok {
			return Inkling2KVF32, fmt.Errorf("inkling2 batch: FAK_INKLING2_BATCH_KV=fp8 needs quantized batch KV ops")
		}
		return Inkling2KVFP8, nil
	case "f16", "fp16":
		if seq == nil {
			return Inkling2KVF32, fmt.Errorf("inkling2 batch: FAK_INKLING2_BATCH_KV=f16 needs the sequence-batched device ops")
		}
		return Inkling2KVF16, nil
	case "f32", "fp32":
		return Inkling2KVF32, nil
	case "":
		if seq != nil {
			if half, ok := be.(compute.Inkling2PrefillHalfKV); ok && half.Ink2PHalfKVReady() == nil {
				return Inkling2KVF16, nil
			}
		}
		return Inkling2KVF32, nil
	}
	return Inkling2KVF32, fmt.Errorf("inkling2 batch: FAK_INKLING2_BATCH_KV=%q is not f32, f16, fp8, or nvfp4", v)
}

func inkling2BatchKVHalfFor(be any, seq compute.Inkling2BatchDevice, lookup func(string) (string, bool)) (bool, error) {
	mode, err := inkling2BatchKVModeFor(be, seq, lookup)
	return mode == Inkling2KVF16, err
}

func (b *inkling2Batch) kvHalfSlot(slot int) bool {
	return b.kvMode == Inkling2KVF16
}

func (b *inkling2Batch) kvFP8Slot(slot int) bool {
	return b.kvMode == Inkling2KVFP8 && !inkling2LocalRing(b.s.hp, slot)
}

func (b *inkling2Batch) kvNVFP4Slot(slot int) bool {
	return b.kvMode == Inkling2KVNVFP4 && !inkling2LocalRing(b.s.hp, slot)
}

func (b *inkling2Batch) kvQuantized() bool {
	return b.kvMode == Inkling2KVFP8 || b.kvMode == Inkling2KVNVFP4
}

// inkling2BatchKVFloats is the float allocation holding n cache elements.
func inkling2BatchKVFloats(n int, half bool) int {
	if half {
		return (n + 1) / 2
	}
	return n
}

func inkling2BatchStateBytesMode(hp model.Inkling2LoopHParams, caps []int, C int, mode Inkling2KVDType) int64 {
	kvDim := hp.KVHeads * hp.HeadDim
	hist := int64(inkling2BatchHistStride(hp))
	var n int64
	for slot, c := range caps {
		local := len(hp.LocalLayer) > 0 && inkling2LocalRing(hp, slot)
		switch {
		case mode == Inkling2KVNVFP4 && !local:
			kv := compute.Ink2NVFP4KVCodeFloats(C*c, hp.KVHeads, hp.HeadDim)
			sc := compute.Ink2NVFP4KVScaleFloats(C*c, hp.KVHeads, hp.HeadDim)
			n += 2*int64(kv) + 2*int64(sc) + hist*int64(C)
		case mode == Inkling2KVFP8 && !local:
			kv := compute.Ink2FP8KVCodeFloats(C*c, hp.KVHeads, hp.HeadDim)
			sc := compute.Ink2FP8KVScaleFloats(C*c, hp.KVHeads)
			n += 2*int64(kv) + 2*int64(sc) + hist*int64(C)
		default:
			n += 2*int64(inkling2BatchKVFloats(C*c*kvDim, mode == Inkling2KVF16)) + hist*int64(C)
		}
	}
	if mode == Inkling2KVFP8 || mode == Inkling2KVNVFP4 {
		n++
	}
	return 4 * n
}

func inkling2BatchStateBytes(hp model.Inkling2LoopHParams, caps []int, C int, half bool) int64 {
	mode := Inkling2KVF32
	if half {
		mode = Inkling2KVF16
	}
	return inkling2BatchStateBytesMode(hp, caps, C, mode)
}

func inkling2BatchBytesMode(hp model.Inkling2LoopHParams, caps []int, C, keep, scr int, mode Inkling2KVDType) int64 {
	maxCap := 0
	for _, c := range caps {
		maxCap = max(maxCap, c)
	}
	floats := int64(keep) + int64(scr) + int64(C)*int64(hp.Hidden+1+4+2*hp.Heads*maxCap)
	return inkling2BatchStateBytesMode(hp, caps, C, mode) + 4*floats
}

func inkling2BatchBytes(hp model.Inkling2LoopHParams, caps []int, C, keep, scr int, half bool) int64 {
	mode := Inkling2KVF32
	if half {
		mode = Inkling2KVF16
	}
	return inkling2BatchBytesMode(hp, caps, C, keep, scr, mode)
}

func inkling2PrefCapFor(hp model.Inkling2LoopHParams, slot, localCap, prefLen int) int {
	if inkling2LocalRing(hp, slot) && localCap > 0 && localCap < prefLen {
		return localCap
	}
	return prefLen
}

func (b *inkling2Batch) prefCapFor(slot, localCap int) int {
	return inkling2PrefCapFor(b.s.hp, slot, localCap, b.prefLen)
}

func inkling2BatchStateBytesCascade(hp model.Inkling2LoopHParams, caps []int, C int, half bool, prefLen, sufCap int) int64 {
	kvDim := hp.KVHeads * hp.HeadDim
	hist := int64(inkling2BatchHistStride(hp))
	var n int64
	for slot, c := range caps {
		prefCap := inkling2PrefCapFor(hp, slot, c, prefLen)
		n += 2*int64(inkling2BatchKVFloats(prefCap*kvDim, half)) +
			2*int64(inkling2BatchKVFloats(C*sufCap*kvDim, half)) + hist*int64(C)
	}
	return 4 * n
}

func inkling2BatchBytesCascade(hp model.Inkling2LoopHParams, caps []int, C, keep, scr int, half bool, prefLen, sufCap int) int64 {
	floats := int64(keep) + int64(scr) + int64(C)*int64(hp.Hidden+1+4)
	return inkling2BatchStateBytesCascade(hp, caps, C, half, prefLen, sufCap) + 4*floats
}

func inkling2BatchHistStride(hp model.Inkling2LoopHParams) int {
	return (2*hp.KVHeads*hp.HeadDim + 2*hp.Hidden) * (hp.ConvKernel - 1)
}

// inkling2BatchTrimKeep is the largest idle allocator block a trim leaves cached, so
// the small per-step buffers stay pooled while the batch arenas go back to the device.
const inkling2BatchTrimKeep = 1 << 20

// inkling2TrimIdle returns idle cached device blocks to the driver, so the next batch
// and a free-memory probe see them free. A trim that fails leaves the blocks cached,
// which costs headroom but not correctness, so its panic is dropped.
func inkling2TrimIdle(be any) {
	t, ok := be.(interface{ TrimLarge(int) })
	if !ok {
		return
	}
	defer func() { _ = recover() }()
	t.TrimLarge(inkling2BatchTrimKeep)
}

func inkling2DeviceFree(be any) (total, free int64, known bool) {
	d, ok := be.(interface {
		DeviceMemory() (total, free int64, known bool)
	})
	if !ok {
		return 0, compute.FreeUnknown, false
	}
	return d.DeviceMemory()
}

// inkling2LocalRing reports whether a cache slot belongs to a sliding-window layer,
// whose cache is a ring of recent positions rather than the whole context.
func inkling2LocalRing(hp model.Inkling2LoopHParams, slot int) bool {
	return hp.LocalLayer[inkling2SlotLayer(hp, slot)]
}

// inkling2BatchCaps is the cache capacity of every slot: ctx for a global slot, the
// resident's ring size for a local one, sized to window+chunk when cohort prefill is
// active so a prefill chunk of chunk tokens never evicts a key an earlier query of the
// same chunk attends to (and shrinking cleanly when chunk steps down below 512).
func inkling2BatchCaps(hp model.Inkling2LoopHParams, local []int, ctx, chunk int) []int {
	caps := make([]int, len(local))
	for slot := range caps {
		caps[slot] = ctx
		if inkling2LocalRing(hp, slot) {
			ring := local[slot]
			if chunk > 0 {
				ring = hp.SlidingWindow + chunk
			}
			// a batch never passes position ctx-1, so a ring past ctx is never addressed
			caps[slot] = min(ring, ctx)
		}
	}
	return caps
}

func (b *inkling2Batch) StateBytes() int64 {
	if b.cascadeOn && b.prefLen > 0 {
		return inkling2BatchStateBytesCascade(b.s.hp, b.caps, b.C, b.kvHalf, b.prefLen, b.sufCap)
	}
	return inkling2BatchStateBytesMode(b.s.hp, b.caps, b.C, b.kvMode)
}

// inkling2SeqRow is sequence i's row of a strided operand; an absent operand stays
// absent, as the batched kernels keep a null pointer null.
