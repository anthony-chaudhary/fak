package ggufload

import (
	"fmt"
	"log"
	"math"
	"os"
	"runtime"
	"slices"
	"strconv"
	"strings"
	"time"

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

// inkling2BatchSeqOps returns the backend's sequence-batched state ops, or nil to loop
// them per sequence (no such ops, or FAK_INKLING2_BATCH_SEQOPS=0 for an A/B).
func inkling2BatchSeqOps(be any, lookup func(string) (string, bool)) compute.Inkling2BatchDevice {
	if v, ok := lookup("FAK_INKLING2_BATCH_SEQOPS"); ok && v == "0" {
		return nil
	}
	d, _ := be.(compute.Inkling2BatchDevice)
	return d
}

// newInkling2Batch binds the weights and builds the state of one C x ctx cohort whose
// longest prompt is longest tokens.
func newInkling2Batch(m *Inkling2LoopModel, be compute.Backend, C, ctx, longest int) (*inkling2Batch, error) {
	s, err := newInkling2BatchResident(m, be)
	if err != nil {
		return nil, err
	}
	b, err := newInkling2BatchState(s, C, ctx, inkling2CohortChunk(s.chunkWanted, longest))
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
	if s.hostRouting {
		s.close()
		inkling2TrimIdle(be)
		return nil, fmt.Errorf("inkling2 batch: an expert dtype has no indexed kernel")
	}
	s.graph = false
	return s, nil
}

// inkling2BatchChunkLadder returns the sequence of prefill chunk widths to try for a
// cohort wanting want tokens, stepping down through powers of two under VRAM pressure
// down to 128 tokens so multi-sequence high-context cohorts stay together instead of
// splitting down to C=1.
func inkling2BatchChunkLadder(want int) []int {
	return PrefillChunkPlanner{BaseChunkTokens: inkling2PrefillChunkBase}.ChunkLadder(want)
}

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
	maxCap := 0
	for slot, cap := range caps {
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
	// float64 scores rows per head per sequence, so sequences never serialize on them
	b.scores = b.alloc(C * 2 * hp.Heads * maxCap)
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
	sh.decodeNeed = inkling2BatchBytesMode(hp, sh.caps, C, sh.keep, sh.scr, kvMode)
	sh.need = sh.decodeNeed
	if sh.prefillT > C {
		sh.prefillKeep, sh.prefillScr = s.prefillArenas(sh.prefillT)
		sh.prefillScr += C*s.output.rows + 64
		sh.need += 4 * (int64(sh.prefillKeep) + int64(sh.prefillScr))
	}
	return sh, nil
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
	for _, c := range b.caps {
		maxCap = max(maxCap, c)
	}
	b.scoreStride = 2 * hp.Heads * maxCap
	b.graph = inkling2BatchGraph() && inkling2DefaultOn(s.be, "FAK_INKLING2_GRAPH", os.LookupEnv)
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
	return inkling2BatchStateBytesMode(b.s.hp, b.caps, b.C, b.kvMode)
}

// inkling2SeqRow is sequence i's row of a strided operand; an absent operand stays
// absent, as the batched kernels keep a null pointer null.
func inkling2SeqRow(r ink2Ref, stride, i int) ink2Ref {
	if r.T.Buf() == nil {
		return ink2Ref{}
	}
	return at(r, i*stride)
}

func (b *inkling2Batch) layer(slot, ip int, cur ink2Ref, blocks *[]ink2Ref, msgs []ink2Ref, c *ink2Ctrl) ink2Ref {
	p := &b.p
	s := b.s
	hp := s.hp
	l := &s.layers[ip]
	local := hp.LocalLayer[ip]
	h := hp.Hidden
	kvDim := hp.KVHeads * hp.HeadDim
	kn := hp.ConvKernel
	inpSA := cur

	in := [3]ink2Ref{cur, cur, cur}
	// the few-row path folds the input norms into the mix when no controller sits
	// between them, as a verify chunk does
	normed := false
	if l.resQRows > 0 {
		var norms []ink2Ref
		if p.fewRows && msgs == nil {
			normed = true
			norms = []ink2Ref{l.qNorm, l.kNorm, l.vNorm}
			if local {
				norms = []ink2Ref{l.attnNorm}
			}
		}
		if local {
			m := p.mixNorm(with(*blocks, cur), l.resQ, 1, norms)
			in = [3]ink2Ref{m[0], m[0], m[0]}
		} else {
			m := p.mixNorm(with(*blocks, cur), l.resQ, 3, norms)
			in = [3]ink2Ref{m[0], m[1], m[2]}
		}
	}
	if msgs != nil {
		if b.C == 1 {
			norms := []ink2Ref{l.qNorm, l.kNorm, l.vNorm}
			if local {
				norms = []ink2Ref{l.attnNorm, l.attnNorm, l.attnNorm}
			}
			o := b.controlC1(in[:], msgs[:3], c, []int{0, 1, 2}, norms)
			in = [3]ink2Ref{o, at(o, h), at(o, 2*h)}
			normed = true
		} else if p.fewRows {
			o := p.controls(in[:], msgs[:3], c)
			in = [3]ink2Ref{o[0], o[1], o[2]}
		} else {
			for j := 0; j < 3; j++ {
				in[j] = p.control(in[j], msgs[j], c, j)
			}
		}
	}
	switch {
	case normed:
	case local && msgs != nil && p.fewRows:
		// controls left its three outputs contiguous
		o := p.rmsRows(in[0], l.attnNorm, 3*b.C, h, hp.NormEps)
		in = [3]ink2Ref{o, at(o, b.C*h), at(o, 2*b.C*h)}
	case local && msgs != nil:
		for j := 0; j < 3; j++ {
			in[j] = p.rms(in[j], l.attnNorm, h, hp.NormEps)
		}
	case local:
		n0 := p.rms(in[0], l.attnNorm, h, hp.NormEps)
		in = [3]ink2Ref{n0, n0, n0}
	default:
		in[0] = p.rms(in[0], l.qNorm, h, hp.NormEps)
		in[1] = p.rms(in[1], l.kNorm, h, hp.NormEps)
		in[2] = p.rms(in[2], l.vNorm, h, hp.NormEps)
	}

	var q, kDyn, vDyn, k, v, r, sinks, gate ink2Ref
	if b.C == 1 {
		q = b.mvC1(l.wq, in[0])
		if !local {
			kDyn = b.mvC1(l.kconv, in[1])
			vDyn = b.mvC1(l.vconv, in[2])
		}
		k, v = b.mvC1(l.wk, in[1]), b.mvC1(l.wv, in[2])
		r = b.mvC1(l.rel, in[0])
		sinks = b.mvC1(l.sink, in[0])
	} else if p.fewRows {
		fm := []ink2Mat{l.wq, l.wk, l.wv, l.rel, l.sink, l.gate}
		fx := []ink2Ref{in[0], in[1], in[2], in[0], in[0], in[0]}
		if !local {
			fm = append(fm, l.kconv, l.vconv)
			fx = append(fx, in[1], in[2])
		}
		fy := p.mmMany(fm, fx)
		q, k, v, r, sinks, gate = fy[0], fy[1], fy[2], fy[3], fy[4], fy[5]
		if !local {
			kDyn, vDyn = fy[6], fy[7]
		}
	} else {
		q = p.mm(l.wq, in[0])
		if !local {
			kDyn = p.mm(l.kconv, in[1])
			vDyn = p.mm(l.vconv, in[2])
		}
		k, v = p.mm(l.wk, in[1]), p.mm(l.wv, in[2])
		r = p.mm(l.rel, in[0])
		sinks = p.mm(l.sink, in[0])
	}

	ap := compute.Ink2AttnParams{
		Heads: hp.Heads, KVHeads: hp.KVHeads, HeadDim: hp.HeadDim, RelLen: hp.RelLength,
		QKClip: hp.QKClip, RelClip: hp.RelClip, Eps: hp.NormEps, Global: !local,
		Alpha: hp.LogScaleAlpha, Floor: hp.LogScaleFloor, Scale: float32(1 / math.Sqrt(float64(hp.HeadDim))),
	}
	extent, window := hp.RelExtent, 0
	if local {
		extent, window = hp.SlidingWindow, hp.SlidingWindow
	}
	qd := hp.Heads * hp.HeadDim
	attn := p.tmp(b.C * qd)
	cap := b.caps[slot]
	cv := compute.Ink2KVConv{KW: l.kconvW, VW: l.vconvW, Kn: kn, KHist: b.hist[slot], VHist: at(b.hist[slot], kvDim*(kn-1))}
	if !local {
		cv.KDyn, cv.VDyn = kDyn, vDyn
	}
	cv.KNorm, cv.VNorm = inkling2ConvNorm(kn, cv.KDyn), inkling2ConvNorm(kn, cv.VDyn)
	st := compute.Ink2SeqStrides{Q: l.wq.rows, R: l.rel.rows, K: l.wk.rows, V: l.wv.rows, KDyn: l.kconv.rows, VDyn: l.vconv.rows,
		Sinks: l.sink.rows, KCache: cap * kvDim, VCache: cap * kvDim, Hist: b.histStride, Scores: b.scoreStride, Out: qd, Meta: 1}
	if b.kvNVFP4Slot(slot) {
		nvStride := cap * hp.KVHeads * (hp.HeadDim / 2)
		st.KCache, st.VCache = nvStride, nvStride
	}
	if b.seq != nil {
		if s.err == nil {
			switch {
			case b.kvNVFP4Slot(slot):
				s.fail(b.quantKV.Ink2BQKVPostNVFP4(q, r, k, v, l.qclip, l.relClip, b.kc[slot], b.vc[slot], b.ks[slot], b.vs[slot], b.kvOverflow, b.meta, ap, cap, &cv, st, b.C))
			case b.kvFP8Slot(slot):
				s.fail(b.quantKV.Ink2BQKVPostFP8(q, r, k, v, l.qclip, l.relClip, b.kc[slot], b.vc[slot], b.ks[slot], b.vs[slot], b.kvOverflow, b.meta, ap, cap, &cv, st, b.C))
			default:
				s.fail(b.seq.Ink2BQKVPost(q, r, k, v, l.qclip, l.relClip, b.kc[slot], b.vc[slot], b.meta, ap, cap, &cv, st, b.kvHalfSlot(slot), b.C))
			}
		}
		if s.err == nil {
			switch {
			case b.kvNVFP4Slot(slot):
				s.fail(b.quantKV.Ink2BAttendNVFP4(q, r, sinks, l.relBias, b.kc[slot], b.vc[slot], b.ks[slot], b.vs[slot], b.scores, attn, b.meta, ap, extent, window, cap, st, b.C))
			case b.kvFP8Slot(slot):
				s.fail(b.quantKV.Ink2BAttendFP8(q, r, sinks, l.relBias, b.kc[slot], b.vc[slot], b.ks[slot], b.vs[slot], b.scores, attn, b.meta, ap, extent, window, cap, st, b.C))
			default:
				s.fail(b.seq.Ink2BAttend(q, r, sinks, l.relBias, b.kc[slot], b.vc[slot], b.scores, attn, b.meta, ap, extent, window, cap, st, b.kvHalfSlot(slot), b.C))
			}
		}
	}
	for i := 0; b.seq == nil && i < b.C && s.err == nil; i++ {
		ci := cv
		ci.KDyn, ci.VDyn = inkling2SeqRow(cv.KDyn, st.KDyn, i), inkling2SeqRow(cv.VDyn, st.VDyn, i)
		ci.KHist, ci.VHist = inkling2SeqRow(cv.KHist, st.Hist, i), inkling2SeqRow(cv.VHist, st.Hist, i)
		qi, ri, meta := inkling2SeqRow(q, st.Q, i), inkling2SeqRow(r, st.R, i), inkling2SeqRow(b.meta, st.Meta, i)
		kci, vci := inkling2SeqRow(b.kc[slot], st.KCache, i), inkling2SeqRow(b.vc[slot], st.VCache, i)
		s.fail(s.dev.Ink2QKVPost(qi, ri, inkling2SeqRow(k, st.K, i), inkling2SeqRow(v, st.V, i), l.qclip, l.relClip, kci, vci, meta, ap, cap, &ci))
		if s.err == nil {
			s.fail(s.dev.Ink2Attend(qi, ri, inkling2SeqRow(sinks, st.Sinks, i), l.relBias, kci, vci, inkling2SeqRow(b.scores, st.Scores, i),
				inkling2SeqRow(attn, st.Out, i), meta, ap, extent, window, cap))
		}
	}
	var o ink2Ref
	if b.C == 1 {
		gate = b.mvC1(l.gate, in[0])
		o = b.mvGatedC1(l.wo, attn, gate, qd)
	} else if p.fewRows {
		o = p.mmGated(l.wo, attn, gate, qd)
	} else {
		gate = p.mm(l.gate, in[0])
		if s.err == nil {
			s.fail(s.dev.Ink2SigmoidMul(attn, gate, b.C*qd))
		}
		o = p.mm(l.wo, attn)
	}
	var ffnInp ink2Ref
	if ip%hp.AttnResBlock == 0 {
		*blocks = append(*blocks, inpSA)
		ffnInp = b.conv(slot, o, l.attnPostConv, ink2Ref{}, 2*kvDim, false)
	} else {
		ffnInp = b.conv(slot, o, l.attnPostConv, inpSA, 2*kvDim, false)
	}

	var x ink2Ref
	if b.C == 1 {
		if msgs != nil {
			x = p.mix(with(*blocks, ffnInp), l.ffnResQ, 1)[0]
			x = b.controlC1([]ink2Ref{x}, msgs[3:4], c, []int{3}, []ink2Ref{l.ffnNorm})
		} else {
			x = p.mixNorm(with(*blocks, ffnInp), l.ffnResQ, 1, []ink2Ref{l.ffnNorm})[0]
		}
		return b.moeConvC1(l, x, slot, ffnInp, 2*kvDim+h)
	}
	if p.fewRows && msgs == nil {
		x = p.mixNorm(with(*blocks, ffnInp), l.ffnResQ, 1, []ink2Ref{l.ffnNorm})[0]
	} else {
		x = p.mix(with(*blocks, ffnInp), l.ffnResQ, 1)[0]
		if msgs != nil {
			if p.fewRows {
				x = p.controlsAt([]ink2Ref{x}, msgs[3:4], c, 3)[0]
			} else {
				x = p.control(x, msgs[3], c, 3)
			}
		}
		x = p.rms(x, l.ffnNorm, h, hp.NormEps)
	}
	if b.combConv != nil {
		down, wts := p.moeRows(l, x)
		return b.combineConv(slot, down, wts, l.ffnPostConv, ffnInp, 2*kvDim+h)
	}
	x = p.moe(l, x)
	return b.conv(slot, x, l.ffnPostConv, ffnInp, 2*kvDim+h, true)
}

func (b *inkling2Batch) combineConv(slot int, down, wts, weight, resid ink2Ref, offset int) ink2Ref {
	s := b.s
	h, kn := s.hp.Hidden, s.hp.ConvKernel
	norm := inkling2ConvNorm(kn, ink2Ref{})
	out := b.p.hold(b.C * h)
	hist := at(b.hist[slot], offset*(kn-1))
	st := compute.Ink2SeqStrides{Out: h, Resid: h, Hist: b.histStride}
	if s.err == nil {
		s.fail(b.combConv.Ink2BCombineConv(down, wts, s.hp.ExpertsUsed, weight, hist, out, resid, h, kn, norm, st, b.C))
	}
	return out
}

// conv runs a hidden-width post conv on every row against its sequence's history at
// channel offset; keep holds the output past the layer visit.
func (b *inkling2Batch) conv(slot int, x, weight, resid ink2Ref, offset int, keep bool) ink2Ref {
	s := b.s
	h, kn := s.hp.Hidden, s.hp.ConvKernel
	norm := inkling2ConvNorm(kn, ink2Ref{})
	var out ink2Ref
	if keep {
		out = b.p.hold(b.C * h)
	} else {
		out = b.p.tmp(b.C * h)
	}
	hist := at(b.hist[slot], offset*(kn-1))
	st := compute.Ink2SeqStrides{X: h, Out: h, Resid: h, Hist: b.histStride}
	if b.seq != nil {
		if s.err == nil {
			s.fail(b.seq.Ink2BConv(x, weight, hist, out, resid, h, kn, norm, st, b.C))
		}
		return out
	}
	for i := 0; i < b.C && s.err == nil; i++ {
		s.fail(s.dev.Ink2Conv(inkling2SeqRow(x, st.X, i), weight, ink2Ref{}, inkling2SeqRow(hist, st.Hist, i), inkling2SeqRow(out, st.Out, i),
			inkling2SeqRow(resid, st.Resid, i), h, 1, kn, norm))
	}
	return out
}

func (b *inkling2Batch) mvC1(m ink2Mat, x ink2Ref) ink2Ref {
	p := &b.p
	s := b.s
	y := p.tmp(m.rows)
	if s.err != nil {
		return y
	}
	if m.t.Dtype == compute.Q8_0 && x.T.Buf() == p.scr.T.Buf() {
		if p.q8 == nil {
			p.q8 = make(map[int]ink2Ref)
		}
		q, seen := p.q8[x.Off]
		if !seen {
			q = p.tmp(m.cols/4 + m.cols/32)
			p.q8[x.Off] = q
		}
		ok, err := s.dev.Ink2MatVecQ8(m.t, x, ink2Ref{}, q, !seen, y)
		if err != nil || ok {
			s.fail(err)
			return y
		}
	}
	s.fail(s.dev.Ink2MatVec(m.t, x, y))
	return y
}

func (b *inkling2Batch) mvGatedC1(m ink2Mat, x, gate ink2Ref, n int) ink2Ref {
	p := &b.p
	s := b.s
	if s.err == nil && m.t.Dtype == compute.Q8_0 {
		y := p.tmp(m.rows)
		ok, err := s.dev.Ink2MatVecQ8(m.t, x, gate, p.tmp(m.cols/4+m.cols/32), true, y)
		if err != nil || ok {
			s.fail(err)
			return y
		}
	}
	if s.err == nil {
		s.fail(s.dev.Ink2SigmoidMul(x, gate, n))
	}
	return b.mvC1(m, x)
}

func (b *inkling2Batch) controlC1(curs, msgs []ink2Ref, c *ink2Ctrl, js []int, norms []ink2Ref) ink2Ref {
	p := &b.p
	s := b.s
	h := s.hp.Hidden
	weights := func(down, gain, forget *[4]ink2Ref) compute.Ink2Controls {
		ctl := compute.Ink2Controls{Cur: curs, Msg: msgs}
		for _, j := range js {
			ctl.Down = append(ctl.Down, down[j])
			ctl.Gain = append(ctl.Gain, gain[j])
			ctl.Forget = append(ctl.Forget, forget[j])
		}
		return ctl
	}
	g := p.tmp(len(js) * c.rank)
	out := p.tmp(len(js) * h)
	if s.err != nil {
		return out
	}
	if c.half != nil {
		if bf16, ok := s.dev.(ink2BF16Controls); ok {
			done, err := bf16.Ink2ControlBF16(weights(&c.half.down, &c.half.gain, &c.half.forget), g, out, h, c.rank, norms, s.hp.NormEps)
			if err != nil || done {
				s.fail(err)
				return out
			}
		}
	}
	s.fail(s.dev.Ink2Control(weights(&c.down, &c.gain, &c.forget), g, out, h, c.rank, norms, s.hp.NormEps))
	return out
}

func (b *inkling2Batch) expertMatVecC1(e *ink2Experts, ids, x ink2Ref, xStride int, y ink2Ref, rows int) {
	s := b.s
	hp := s.hp
	if s.err != nil {
		return
	}
	var ok bool
	var err error
	if e.devPtrs != nil && s.ptrDev != nil {
		ok, err = s.ptrDev.Ink2ExpertMatVecPtrs(e.stack, e.devPtrs, rows, ids, x, xStride, y, hp.ExpertsUsed, e.scale, nil)
	} else if !e.demandPaged {
		ok, err = s.dev.Ink2ExpertMatVec(e.stack, rows, ids, x, xStride, y, hp.ExpertsUsed, e.scale, nil)
	}
	if err != nil || ok {
		s.fail(err)
		return
	}
	if e.demandPaged || len(e.views) == 0 {
		s.fail(fmt.Errorf("inkling2 batch: demand-paged or un-viewed experts require pointer-table kernel"))
		return
	}
	got, err := s.dev.Ink2ReadInts(ids, hp.ExpertsUsed)
	if err != nil {
		s.fail(err)
		return
	}
	for t, id := range got {
		if s.err == nil {
			s.fail(s.dev.Ink2MatVec(e.views[id], at(x, t*xStride), at(y, t*rows)))
		}
	}
	if e.scale.T.Buf() != nil && s.err == nil {
		s.fail(s.dev.Ink2ExpertScale(y, ids, e.scale, hp.ExpertsUsed, rows))
	}
}

func (b *inkling2Batch) moeConvC1(l *ink2Layer, x ink2Ref, slot int, resid ink2Ref, offset int) ink2Ref {
	p := &b.p
	s := b.s
	hp := s.hp
	k, width := hp.ExpertsUsed, hp.ExpertWidth
	logits := b.mvC1(l.router, x)
	ids, wts := p.tmp(k), p.tmp(k)
	if s.err == nil {
		s.fail(s.dev.Ink2Route(logits, l.probsBias, ids, wts, l.router.rows, k, hp.ExpertWeightsScale))
	}
	if s.err == nil && l.gateUp.pool != nil {
		if got, rerr := s.dev.Ink2ReadInts(ids, k); rerr != nil {
			s.fail(rerr)
		} else {
			s.fail(l.gateUp.pool.apply(got))
		}
	}
	gu := p.tmp(k * 2 * width)
	b.expertMatVecC1(&l.gateUp, ids, x, 0, gu, 2*width)
	padK := l.down.padK
	act := p.tmp(k * padK)
	if s.err == nil {
		s.fail(s.dev.Ink2Situ(gu, act, k, width, padK, float64(hp.SituBeta), float64(hp.SituLinearBeta)))
	}
	down := p.tmp(k * hp.Hidden)
	b.expertMatVecC1(&l.down, ids, act, padK, down, hp.Hidden)
	kn := hp.ConvKernel
	out := p.hold(hp.Hidden)
	if s.err == nil {
		s.fail(s.dev.Ink2CombineConv(down, wts, k, l.ffnPostConv, at(b.hist[slot], offset*(kn-1)), out, resid,
			hp.Hidden, kn, float32(1/math.Sqrt(float64(kn+1)))))
	}
	return out
}

// forward enqueues one lockstep step from the uploaded rows through every row's argmax.
func (b *inkling2Batch) forward() {
	p := &b.p
	s := b.s
	hp := s.hp
	h := hp.Hidden
	p.keepOff, p.scrOff = 0, 0
	clear(p.q8)
	clear(p.q8MMQ)
	cur := p.hold(b.C * h)
	if s.err == nil {
		s.fail(s.dev.Ink2RMS(b.in, s.tokNorm, cur, b.C, h, hp.NormEps))
	}
	// the few-row matmuls key cached Q8_0 codes by scratch offset, so they go with it
	visit := func() {
		p.scrOff = 0
		clear(p.q8)
		clear(p.q8MMQ)
	}
	var blocks []ink2Ref
	for il := 0; il < hp.CoreStart; il++ {
		visit()
		cur = b.layer(il, il, cur, &blocks, nil, nil)
	}
	prelude := cur
	preludeBlocks := append([]ink2Ref(nil), blocks...)
	core := hp.CoreEnd - hp.CoreStart
	for pass := 0; pass < hp.Passes; pass++ {
		var bank []ink2Ref
		var bankOut ink2Ref
		if pass > 0 {
			bank = append(bank, blocks[len(preludeBlocks)+1:]...)
			bankOut = cur
			cur = prelude
			blocks = append([]ink2Ref(nil), preludeBlocks...)
		}
		for ip := hp.CoreStart; ip < hp.CoreEnd; ip++ {
			visit()
			if pass == 0 {
				cur = b.layer(ip, ip, cur, &blocks, nil, nil)
				continue
			}
			slot := hp.Layers + (pass-1)*core + (ip - hp.CoreStart)
			c := &s.ctrls[ip-hp.CoreStart]
			msgs := p.mix(with(bank, bankOut), c.msgQ, 4)
			cur = b.layer(slot, ip, cur, &blocks, msgs, c)
		}
	}
	for il := hp.CoreEnd; il < hp.Layers; il++ {
		visit()
		cur = b.layer(il, il, cur, &blocks, nil, nil)
	}
	visit()
	var xn ink2Ref
	if p.fewRows {
		xn = p.mixNorm(with(blocks, cur), s.outResQ, 1, []ink2Ref{s.outNorm})[0]
	} else {
		x := p.mix(with(blocks, cur), s.outResQ, 1)[0]
		xn = p.rms(x, s.outNorm, h, hp.NormEps)
	}
	var logits ink2Ref
	if b.C == 1 {
		logits = b.mvC1(s.output, xn)
	} else {
		logits = p.mm(s.output, xn)
	}
	if b.seq != nil {
		if s.err == nil {
			s.fail(b.seq.Ink2BSoftcapArgmax(logits, hp.VocabUnpadded, s.output.rows, hp.FinalLogitSoftcap, b.argIdx, b.C))
		}
		return
	}
	for i := 0; i < b.C && s.err == nil; i++ {
		s.fail(s.dev.Ink2SoftcapArgmax(at(logits, i*s.output.rows), hp.VocabUnpadded, hp.FinalLogitSoftcap, at(b.argIdx, 4*i)))
	}
}

// step feeds tokens[i] to sequence i at its next position and returns every
// sequence's greedy next token.
func (b *inkling2Batch) step(tokens []int) ([]int, error) {
	s := b.s
	hp := s.hp
	if len(tokens) != b.C {
		return nil, fmt.Errorf("inkling2 batch: %d tokens for %d sequences", len(tokens), b.C)
	}
	rows := make([]float32, b.C*hp.Hidden)
	meta := make([]float32, b.C)
	limit := b.ctx
	for i, t := range tokens {
		if b.pos[i] >= limit {
			return nil, fmt.Errorf("inkling2 batch: sequence %d position %d exceeds the %d-token cache", i, b.pos[i], limit)
		}
		s.w.TokEmbd.Row(t, rows[i*hp.Hidden:(i+1)*hp.Hidden])
		meta[i] = math.Float32frombits(uint32(int32(b.pos[i])))
	}
	s.fail(s.dev.Ink2Write(b.in, rows))
	s.fail(s.dev.Ink2Write(b.meta, meta))
	switch {
	case s.err != nil:
	case b.graphReady:
		s.fail(s.dev.Ink2GraphLaunch())
	case b.graph && b.warm:
		// capture after one eager step has grown every lazily sized kernel scratch
		if err := s.dev.Ink2GraphBegin(); err != nil {
			b.graph = false
			b.forward()
			break
		}
		b.forward()
		if err := s.dev.Ink2GraphEnd(); err != nil || s.err != nil {
			s.fail(err)
			b.graph = false
			break
		}
		b.graphReady = true
		b.graphC, b.graphCtx, b.graphScoreStride = b.C, b.ctx, b.scoreStride
		b.graphCaps = slices.Clone(b.caps)
		b.graphFewRows, b.graphGrouped = b.p.fewRows, b.p.grouped
		s.fail(s.dev.Ink2GraphLaunch())
	default:
		b.forward()
		b.warm = true
	}
	if s.err != nil {
		return nil, s.err
	}
	got, err := s.dev.Ink2ReadInts(b.argIdx, 4*b.C)
	if err != nil {
		return nil, err
	}
	out := make([]int, b.C)
	for i := range out {
		out[i] = int(got[4*i])
		b.pos[i]++
	}
	if r, ok := s.be.(interface{ Recycle() }); ok {
		r.Recycle()
	}
	return out, nil
}

// Inkling2LoopBatchStats times a lockstep batched greedy decode. Prompt covers the
// steps in which some sequence still feeds a prompt token; Decode covers the
// DecodeSteps steps in which every sequence feeds a generated token, and
// DecodeTokens counts the kept tokens those steps produced. NeedBytes is the batch's
// admission estimate; DeviceTotal, FreeBefore and FreeAfter probe device memory around
// building the batch (FreeBefore precedes the resident upload; compute.FreeUnknown
// when not probeable).
type Inkling2LoopBatchStats struct {
	Sequences    int
	StateBytes   int64
	NeedBytes    int64
	DeviceTotal  int64
	FreeBefore   int64
	FreeAfter    int64
	Prompt       time.Duration
	Decode       time.Duration
	DecodeSteps  int
	DecodeTokens int
}

// AggregateTokensPerSecond is the generated tokens of every sequence per second of
// the decode phase.
func (st Inkling2LoopBatchStats) AggregateTokensPerSecond() float64 {
	if st.Decode <= 0 {
		return 0
	}
	return float64(st.DecodeTokens) / st.Decode.Seconds()
}

// inkling2BatchGreedy decodes n greedy tokens after each prompt. With cohort prefill
// every prompt is prefilled first and every step feeds generated tokens; otherwise
// every sequence advances in lockstep from position 0, one step per token: a sequence
// still inside its prompt feeds its next prompt token, and the others feed their last
// generated token.
func inkling2BatchGreedy(m *Inkling2LoopModel, be compute.Backend, prompts [][]int, n, ctx int) ([][]int, Inkling2LoopBatchStats, error) {
	st := Inkling2LoopBatchStats{Sequences: len(prompts)}
	longest := 0
	for i, pr := range prompts {
		if len(pr) == 0 {
			return nil, st, fmt.Errorf("inkling2 batch: sequence %d has an empty prompt", i)
		}
		longest = max(longest, len(pr))
	}
	st.DeviceTotal, st.FreeBefore, _ = inkling2DeviceFree(be)
	b, err := newInkling2Batch(m, be, len(prompts), ctx, longest)
	if err != nil {
		return nil, st, err
	}
	defer b.close()
	_, st.FreeAfter, _ = inkling2DeviceFree(be)
	st.StateBytes, st.NeedBytes = b.StateBytes(), b.need
	// a CUDA stream capture is bound to the OS thread that opened it
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	outs := make([][]int, len(prompts))
	tokens := make([]int, len(prompts))
	start := time.Now()
	// skip is the prompt positions already fed before the first step
	skip := 0
	if b.prefillT > 0 {
		first := make([]int, len(prompts))
		if err := b.prefill(prompts, nil, func(row, token int) { first[row] = token }); err != nil {
			return nil, st, err
		}
		for i := range outs {
			outs[i] = append(outs[i], first[i])
		}
		skip = longest
		st.Prompt = time.Since(start)
		start = time.Now()
	}
	for t := skip; ; t++ {
		done := true
		for i, pr := range prompts {
			if t < len(pr) && skip == 0 {
				tokens[i] = pr[t]
			} else {
				tokens[i] = outs[i][len(outs[i])-1]
			}
			if len(outs[i]) < n {
				done = false
			}
		}
		if done {
			break
		}
		if t == longest && skip == 0 {
			st.Prompt = time.Since(start)
			start = time.Now()
		}
		next, err := b.step(tokens)
		if err != nil {
			return nil, st, err
		}
		if t >= longest {
			st.DecodeSteps++
		}
		for i, pr := range prompts {
			if (skip > 0 || t >= len(pr)-1) && len(outs[i]) < n {
				outs[i] = append(outs[i], next[i])
				if t >= longest {
					st.DecodeTokens++
				}
			}
		}
	}
	if st.DecodeSteps > 0 {
		st.Decode = time.Since(start)
	} else if skip == 0 {
		st.Prompt = time.Since(start)
	}
	return outs, st, nil
}
