package ggufload

import (
	"context"
	"errors"
	"fmt"
	"log"
	"math"
	"os"
	"runtime"
	"slices"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/anthony-chaudhary/fak/internal/compute"
	"github.com/anthony-chaudhary/fak/internal/model"
)

// inkling2SpecMaxDraft bounds the drafted tokens of one speculative step, so a
// verify chunk is at most inkling2SpecMaxDraft+1 tokens.
const inkling2SpecMaxDraft = 8

// Device graph slots of a speculative session beside the decode graph: the full-width
// verify and its commit, the draft (inkling2DraftSlot), then a verify and a commit
// slot for each shorter chunk width.
const (
	inkling2VerifySlot = 1
	inkling2CommitSlot = 2
	inkling2TailSlot0  = 4
)

// inkling2TailSlots returns the verify and commit graph slots of a T-token chunk
// shorter than the full width.
func inkling2TailSlots(T int) (verify, commit int) {
	return inkling2TailSlot0 + 2*(T-1), inkling2TailSlot0 + 2*(T-1) + 1
}

// intBits carries an int32 through a float32 device word.
func intBits(v int) float32 { return math.Float32frombits(uint32(int32(v))) }

func inkling2Lookup(lookup func(string) (string, bool), key string) (string, bool) {
	if lookup == nil {
		return os.LookupEnv(key)
	}
	return lookup(key)
}

// inkling2SpecDepth is the drafted-token count of a speculative step from
// FAK_INKLING2_SPEC (unset = the default depth 4; 0 = plain decode; 1 = depth 4).
func inkling2SpecDepth() int {
	return inkling2SpecDepthFrom(os.LookupEnv)
}

func inkling2SpecDepthFrom(lookup func(string) (string, bool)) int {
	v, _ := inkling2Lookup(lookup, "FAK_INKLING2_SPEC")
	v = strings.TrimSpace(v)
	if v == "" {
		return 4
	}
	if v == "0" {
		return 0
	}
	n, err := strconv.Atoi(v)
	if err != nil || n < 1 {
		return 0
	}
	if n == 1 {
		return 4
	}
	return min(n, inkling2SpecMaxDraft)
}

// inkling2Drafter proposes up to k tokens to follow history, whose last token is
// the one the next forward consumes. A nil proposal runs the plain decode step; an
// empty one still runs that token through the batched verify forward, which a
// drafter whose context only that forward commits needs. Observe reports each verify
// outcome: the tokens fed (fed[0] is that last token), how many were kept, and the
// session the kept positions now live in.
type inkling2Drafter interface {
	Draft(history []int, k int) []int
	Observe(s *inkling2Resident, fed []int, keep int) error
}

// inkling2CostObserver is a drafter that sizes its drafts from the wall time of
// plain steps (width 1) and verifies of each width.
type inkling2CostObserver interface {
	ObserveCost(width int, took time.Duration)
}

// Inkling2SpecStats extends the greedy stats with the speculative step counts.
type Inkling2SpecStats struct {
	Inkling2LoopGreedyStats
	Verifies, Drafted, Accepted, PlainSteps int
	Draft, Verify                           time.Duration
}

var inkling2SpecKVDisableOnce sync.Once

// inkling2SpecExplicit reports whether FAK_INKLING2_SPEC was explicitly set to a
// non-empty value in the environment.
func inkling2SpecExplicit(lookup func(string) (string, bool)) bool {
	v, set := inkling2Lookup(lookup, "FAK_INKLING2_SPEC")
	return set && strings.TrimSpace(v) != ""
}

// inkling2SpecLowBitKVDType reports whether dtype is a low-bit global KV mode
// eligible for DSpark speculative decode verify and rollback.
func inkling2SpecLowBitKVDType(dtype Inkling2KVDType) bool {
	switch dtype {
	case Inkling2KVFP8, Inkling2KVNVFP4, Inkling2KVAsym:
		return true
	default:
		return false
	}
}

// inkling2BackendSupportsSpecKV reports whether be supports speculative verify
// over the given global-slot KV dtype (including Ready() checks).
func inkling2BackendSupportsSpecKV(be compute.Backend, dtype Inkling2KVDType) bool {
	if be == nil {
		return false
	}
	switch dtype {
	case Inkling2KVF32:
		return true
	case Inkling2KVF16:
		if _, ok := be.(compute.Inkling2VerifyHalfKVDevice); !ok {
			return false
		}
		return inkling2BackendHalfKVErr(be) == nil
	case Inkling2KVFP8:
		if _, ok := be.(compute.Inkling2VerifyFP8KVDevice); !ok {
			return false
		}
		return inkling2BackendFP8KVErr(be) == nil
	case Inkling2KVNVFP4:
		if _, ok := be.(compute.Inkling2VerifyNVFP4KVDevice); !ok {
			return false
		}
		return inkling2BackendNVFP4KVErr(be) == nil
	case Inkling2KVAsym:
		if _, ok := be.(compute.Inkling2AsymKVDevice); !ok {
			return false
		}
		return inkling2BackendAsymKVErr(be) == nil
	default:
		return false
	}
}

// inkling2SpecAutoDisabledForKV checks default-on speculation against the backend's KV verify support.
func inkling2SpecAutoDisabledForKV(be compute.Backend, lookup func(string) (string, bool)) bool {
	if be == nil || inkling2SpecExplicit(lookup) {
		return false
	}
	effDType := Inkling2KVF32
	if lookup != nil {
		if dtype, err := Inkling2KVDTypeFrom(lookup); err == nil && dtype != Inkling2KVF32 {
			effDType = inkling2ResidentKVDType(be, dtype)
		}
	}
	if effDType == Inkling2KVF32 && inkling2ResidentHalfKV(be) {
		effDType = Inkling2KVF16
	}
	local, err := inkling2LocalSWAKVDType(be, lookup)
	return !inkling2BackendSupportsSpecKV(be, effDType) || (err == nil && inkling2SpecLocalKVError(be, local) != nil)
}

func inkling2SpecLocalKVError(be compute.Backend, dtype Inkling2KVDType) error {
	if dtype == Inkling2KVF32 || inkling2BackendSupportsSpecKV(be, dtype) {
		return nil
	}
	return fmt.Errorf("inkling2 spec: FAK_INKLING2_LOCAL_SWA_KV=%s has no speculative decode on backend %s; set FAK_INKLING2_SPEC=0",
		dtype, be.Name())
}

func inkling2SpecWarnKVDisable() {
	inkling2SpecKVDisableOnce.Do(func() {
		log.Printf("inkling2 spec: default speculative decode disabled because the backend cannot verify the selected KV storage dtype; set FAK_INKLING2_SPEC=0 to silence")
	})
}

// verifyGraphEligible reports whether CUDA graph capture/replay is eligible for
// speculative verify and rollback on s's active global KV dtype.
func (s *inkling2Resident) verifyGraphEligible() bool {
	if s == nil || !s.graph || s.hostRouting {
		return false
	}
	if _, ok := s.be.(compute.Inkling2VerifyDevice); !ok {
		return false
	}
	dtype := s.kvDType()
	if dtype == Inkling2KVF16 || s.localKVDtype == Inkling2KVF16 {
		return false
	}
	return inkling2GraphEligible(s.be, s.hostRouting, dtype, os.LookupEnv)
}

// enableSpec allocates the verify chunk state for up to depth drafted tokens.
func (s *inkling2Resident) enableSpec(depth int) error {
	if s.be != nil {
		if err := inkling2SpecLocalKVError(s.be, s.localKVDtype); err != nil {
			return err
		}
	}
	if (s.kvHalf || s.kvFP8) && s.kvAutoHalf && s.pos == 0 && !inkling2BackendSupportsSpecKV(s.be, s.kvDType()) {
		if err := s.downgradeAutoHalfToFP32(); err != nil {
			return err
		}
	}
	if !inkling2BackendSupportsSpecKV(s.be, s.kvDType()) {
		beName := "<nil>"
		if s.be != nil {
			beName = s.be.Name()
		}
		return fmt.Errorf("inkling2 spec: FAK_INKLING2_KV=%s has no speculative decode on backend %s; set FAK_INKLING2_SPEC=0 or unset FAK_INKLING2_KV", s.kvDType(), beName)
	}
	if s.be == nil {
		return fmt.Errorf("inkling2 spec: no backend attached for batched verify ops")
	}
	if _, ok := s.be.(compute.Inkling2VerifyDevice); !ok || !s.batched {
		return fmt.Errorf("inkling2 spec: backend %s has no batched verify ops", s.be.Name())
	}
	hp := s.hp
	T := depth + 1
	s.specMax = T
	s.ensurePrefillArenas(T)
	kvDim := hp.KVHeads * hp.HeadDim
	channels := 2*kvDim + 2*hp.Hidden
	L := hp.ConvKernel - 1 + T
	s.convLog = make([]ink2Ref, len(s.hist))
	for slot := range s.convLog {
		s.convLog[slot] = s.alloc(channels * L)
	}
	s.verifyLogits = s.alloc(T * s.output.rows)
	s.verifyIdx = s.alloc(4 * T)
	s.verifyPos, s.verifyKeep = s.alloc(4), s.alloc(4)
	return s.err
}

// verify runs tokens at positions pos..pos+len-1 in one batched forward and returns
// the greedy token after each. Caches and conv histories hold every row until
// commitVerify keeps a prefix.
func (s *inkling2Resident) verify(tokens []int) ([]int, error) {
	hp := s.hp
	T := len(tokens)
	if T < 1 || T > s.specMax {
		return nil, fmt.Errorf("inkling2 spec: verify of %d tokens, max %d", T, s.specMax)
	}
	ctx := s.ctx
	if ctx <= 0 {
		ctx = inkling2ResidentCtx
	}
	if s.pos+T > ctx {
		return nil, fmt.Errorf("inkling2 spec: %d tokens at %d exceed the %d-token global cache", T, s.pos, ctx)
	}
	pd := s.be.(compute.Inkling2PrefillDevice)
	vd := s.be.(compute.Inkling2VerifyDevice)
	vhalf, _ := s.be.(compute.Inkling2VerifyHalfKVDevice)
	vfp8, _ := s.be.(compute.Inkling2VerifyFP8KVDevice)
	vnvfp4, _ := s.be.(compute.Inkling2VerifyNVFP4KVDevice)
	rows := make([]float32, T*hp.Hidden)
	for i, tok := range tokens {
		s.w.TokEmbd.Row(tok, rows[i*hp.Hidden:(i+1)*hp.Hidden])
	}
	s.fail(s.dev.Ink2Write(s.prefillIn, rows))
	s.fail(s.dev.Ink2Write(s.verifyPos, []float32{intBits(s.pos)}))
	build := func() {
		// at verify widths the decode expert GEMV over the T*k pairs beats the
		// tensor-core grouped GEMM (11.4 vs 17.5 ms at T=1 on an RTX 5080)
		p := &ink2Prefill{s: s, pd: pd, vd: vd, vhalf: vhalf, vfp8: vfp8, vnvfp4: vnvfp4, grouped: inkling2VerifyGrouped(), verify: true}
		p.keepFloats, p.scrFloats = s.prefillArenas(s.prefillCap)
		p.keep, p.scr = s.prefillKeep, s.prefillScr
		p.T, p.pos0 = T, s.pos
		p.forward(true)
	}
	// each width is captured once, on its first run after an eager run of that width
	// and of the full width have grown the lazily sized batched scratch, which a
	// capture cannot allocate
	full := T == s.specMax
	slot, ready, warm := inkling2VerifySlot, &s.verifyReady, &s.verifyWarm
	if !full {
		slot, _ = inkling2TailSlots(T)
		ready, warm = &s.tailReady[T], &s.tailWarm[T]
	}
	switch {
	case *ready:
		s.fail(vd.Ink2GraphLaunchSlot(slot))
	case s.verifyGraphEligible() && s.verifyWarm && *warm:
		if err := s.dev.Ink2GraphBegin(); err != nil {
			if errors.Is(err, errors.ErrUnsupported) {
				// a device without capture verifies eagerly, as step decodes
				s.graph = false
				build()
				break
			}
			s.fail(err)
			break
		}
		build()
		s.fail(vd.Ink2GraphEndSlot(slot))
		*ready = s.err == nil
		s.fail(vd.Ink2GraphLaunchSlot(slot))
	default:
		build()
		*warm = true
	}
	if s.err != nil {
		return nil, s.err
	}
	got, err := s.dev.Ink2ReadInts(s.verifyIdx, 4*T)
	if err != nil {
		return nil, err
	}
	if overflow, oerr := s.checkKVOverflow(); oerr != nil {
		return nil, oerr
	} else if overflow {
		if s.kvNVFP4 {
			return nil, ErrInkling2NVFP4ScaleOverflow
		}
		return nil, ErrInkling2FP8ScaleOverflow
	}
	out := make([]int, T)
	for t := range out {
		out[t] = int(got[4*t])
	}
	return out, nil
}

// commitVerify keeps the first keep of the T tokens the last verify consumed: the
// conv histories rewind to the state after them and the position advances by keep.
// Cache rows of the dropped tokens stay behind the position and are overwritten.
func (s *inkling2Resident) commitVerify(T, keep int) error {
	if keep < 0 || keep > T {
		return fmt.Errorf("inkling2 spec: keep %d of %d", keep, T)
	}
	if keep < T {
		hp := s.hp
		vd := s.be.(compute.Inkling2VerifyDevice)
		kvDim := hp.KVHeads * hp.HeadDim
		channels := 2*kvDim + 2*hp.Hidden
		past := hp.ConvKernel - 1
		// the log row length depends on T, so each width has its own commit graph
		gslot, ready := inkling2CommitSlot, &s.keepReady
		if T != s.specMax {
			_, gslot = inkling2TailSlots(T)
			ready = &s.tailKeepReady[T]
		}
		s.fail(s.dev.Ink2Write(s.verifyKeep, []float32{intBits(keep)}))
		if !*ready && s.verifyGraphEligible() {
			if err := s.dev.Ink2GraphBegin(); err == nil {
				for slot := range s.hist {
					s.fail(vd.Ink2PConvCommitDev(s.hist[slot], s.convLog[slot], s.verifyKeep, channels, past, past+T))
				}
				s.fail(vd.Ink2GraphEndSlot(gslot))
				*ready = s.err == nil
			}
		}
		if *ready {
			s.fail(vd.Ink2GraphLaunchSlot(gslot))
		} else {
			for slot := range s.hist {
				s.fail(vd.Ink2PConvCommitDev(s.hist[slot], s.convLog[slot], s.verifyKeep, channels, past, past+T))
			}
		}
	}
	s.pos += keep
	if r, ok := s.be.(interface{ Recycle() }); ok {
		r.Recycle()
	}
	return s.err
}

// inkling2ResidentSpecGreedy is greedy decode where each step verifies the
// drafter's proposals in one batched forward and keeps the longest prefix the
// target agrees with, so its tokens are the target's greedy tokens. A step with
// no proposal runs the plain graph step.
func inkling2ResidentSpecGreedy(m *Inkling2LoopModel, be compute.Backend, prompt []int, n, depth int,
	mk func(*inkling2Resident) (inkling2Drafter, error)) ([]int, Inkling2SpecStats, error) {
	return inkling2ResidentSpecGreedyUntil(m, be, prompt, n, depth, -1, mk)
}

// inkling2ResidentSpecGreedyUntil is inkling2ResidentSpecGreedy that stops at eos
// the way inkling2GreedyStepsUntil does, also when eos is an accepted draft token.
func inkling2ResidentSpecGreedyUntil(m *Inkling2LoopModel, be compute.Backend, prompt []int, n, depth, eos int,
	mk func(*inkling2Resident) (inkling2Drafter, error)) ([]int, Inkling2SpecStats, error) {
	return inkling2ResidentSpecGreedyUntilContext(context.Background(), m, be, prompt, n, depth, eos, mk)
}

func inkling2ResidentSpecGreedyUntilContext(ctx context.Context, m *Inkling2LoopModel, be compute.Backend, prompt []int, n, depth, eos int,
	mk func(*inkling2Resident) (inkling2Drafter, error)) ([]int, Inkling2SpecStats, error) {
	var st Inkling2SpecStats
	if err := ctx.Err(); err != nil {
		return nil, st, err
	}
	s, err := newInkling2ResidentWithSpec(m, be, depth > 0)
	if err != nil {
		return nil, st, err
	}
	defer s.close()
	if err := s.enableSpec(depth); err != nil {
		return nil, st, err
	}
	d, err := mk(s)
	if err != nil {
		return nil, st, err
	}
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	start := time.Now()
	if len(prompt) == 0 {
		return nil, st, fmt.Errorf("inkling2 spec: empty prompt")
	}
	next, err := s.prefill(ctx, prompt)
	if err != nil {
		return nil, st, err
	}
	if err := d.Observe(s, prompt, len(prompt)); err != nil {
		return nil, st, err
	}
	if s.verifyGraphEligible() {
		// one full-width verify grows every batched scratch before the decode graph
		// is captured; keep 0 rewinds it. Shorter widths warm and capture on first use.
		warm := make([]int, depth+1)
		for i := range warm {
			warm[i] = next
		}
		if _, err := s.verify(warm); err != nil {
			return nil, st, err
		}
		if err := s.commitVerify(len(warm), 0); err != nil {
			return nil, st, err
		}
	}
	st.Prefill = time.Since(start)
	out := make([]int, 0, n+depth)
	costs, _ := d.(inkling2CostObserver)
	// verify rows that leave the decode GEMV's bits need plain steps of the same
	// arithmetic: a width-1 verify
	verifyPlain := inkling2VerifyMMA(be)
	start = time.Now()
	for len(out) < n && next != eos {
		out = append(out, next)
		if len(out) == n {
			break
		}
		if err := ctx.Err(); err != nil {
			return nil, st, err
		}
		t0 := time.Now()
		props := d.Draft(out, depth)
		st.Draft += time.Since(t0)
		t0 = time.Now()
		if s.err != nil {
			return nil, st, s.err
		}
		plain := props == nil
		if plain && !verifyPlain {
			if next, err = s.step(next); err != nil {
				return nil, st, err
			}
			if costs != nil {
				costs.ObserveCost(1, time.Since(t0))
			}
			st.PlainSteps++
			if err := d.Observe(s, []int{out[len(out)-1]}, 1); err != nil {
				return nil, st, err
			}
			continue
		}
		fed := append([]int{next}, props...)
		t0 = time.Now()
		g, err := s.verify(fed)
		if err != nil {
			return nil, st, err
		}
		a := 0
		for a < len(props) && props[a] == g[a] {
			a++
		}
		if err := s.commitVerify(len(fed), a+1); err != nil {
			return nil, st, err
		}
		took := time.Since(t0)
		if costs != nil {
			costs.ObserveCost(len(fed), took)
		}
		if plain {
			st.PlainSteps++
		} else {
			st.Verify += took
			st.Verifies++
			st.Drafted += len(props)
			st.Accepted += a
		}
		if err := d.Observe(s, fed, a+1); err != nil {
			return nil, st, err
		}
		if stop := slices.Index(props[:a], eos); stop >= 0 {
			out = append(out, props[:stop]...)
			next = eos
			break
		}
		out = append(out, props[:a]...)
		next = g[a]
	}
	st.Decode = time.Since(start)
	if len(out) >= n {
		out = out[:n]
		st.DecodeSteps = n - 1
	} else {
		// every kept token ran one forward, the last of which produced eos
		st.DecodeSteps = len(out)
	}
	return out, st, nil
}

// inkling2OracleDrafter proposes the continuation of a known greedy run, with every
// token whose index hits corrupt replaced, so verify sees both accepts and rejects.
type inkling2OracleDrafter struct {
	ref     []int
	corrupt func(i int) bool
}

func (o *inkling2OracleDrafter) Draft(history []int, k int) []int {
	i := len(history)
	if i >= len(o.ref) {
		return nil
	}
	props := append([]int(nil), o.ref[i:min(len(o.ref), i+k)]...)
	for j := range props {
		if o.corrupt != nil && o.corrupt(i+j) {
			props[j] = (props[j] + 1) % 1000
		}
	}
	return props
}

func (o *inkling2OracleDrafter) Observe(*inkling2Resident, []int, int) error { return nil }

// inkling2SpecGreedy routes Inkling2LoopGreedyTimed through the speculative
// step: FAK_INKLING2_SPEC sets the draft depth, FAK_INKLING2_SPEC_DRAFT the draft
// source, and FAK_INKLING2_MTP_DIR the HF snapshot holding mtp.safetensors.
func inkling2SpecGreedy(m *Inkling2LoopModel, be compute.Backend, prompt []int, n, depth int) ([]int, Inkling2LoopGreedyStats, error) {
	return inkling2SpecGreedyUntil(m, be, prompt, n, depth, -1)
}

// inkling2SpecGreedyUntil is inkling2SpecGreedy stopping at eos.
func inkling2SpecGreedyUntil(m *Inkling2LoopModel, be compute.Backend, prompt []int, n, depth, eos int) ([]int, Inkling2LoopGreedyStats, error) {
	return inkling2SpecGreedyUntilContext(context.Background(), m, be, prompt, n, depth, eos)
}

func inkling2SpecGreedyUntilContext(ctx context.Context, m *Inkling2LoopModel, be compute.Backend, prompt []int, n, depth, eos int) ([]int, Inkling2LoopGreedyStats, error) {
	if err := ctx.Err(); err != nil {
		return nil, Inkling2LoopGreedyStats{}, err
	}
	if inkling2SpecAutoDisabledForKV(be, os.LookupEnv) {
		inkling2SpecWarnKVDisable()
		inkling2LastSpec = Inkling2SpecStats{}
		return inkling2ResidentGreedyUntil(m, be, prompt, n, eos)
	}
	kind, err := inkling2SpecDraftKindFor(m)
	if err != nil {
		return nil, Inkling2LoopGreedyStats{}, err
	}
	dir := os.Getenv("FAK_INKLING2_MTP_DIR")
	var st Inkling2SpecStats
	var out []int
	dflashDir := inkling2DFlash2DirFor(m, be)
	switch inkling2ResolveSpecDraft(kind, dir, dflashDir) {
	case inkling2DraftLookup:
		out, st, err = inkling2ResidentSpecGreedyUntilContext(ctx, m, be, prompt, n, depth, eos, func(*inkling2Resident) (inkling2Drafter, error) {
			return newInkling2LookupDrafter(prompt), nil
		})
	case inkling2DraftDSpark:
		if dir == "" {
			return nil, Inkling2LoopGreedyStats{}, fmt.Errorf("inkling2 spec: the dspark draft needs FAK_INKLING2_MTP_DIR")
		}
		dm, oerr := OpenInkling2DSpark(dir, m)
		if oerr != nil {
			return nil, Inkling2LoopGreedyStats{}, oerr
		}
		defer dm.Close()
		depth = min(depth, dm.HP.Block-1)
		out, st, err = inkling2ResidentSpecGreedyUntilContext(ctx, m, be, prompt, n, depth, eos, func(s *inkling2Resident) (inkling2Drafter, error) {
			d, err := s.attachDraft(dm)
			if err != nil {
				return nil, err
			}
			d.steps = depth
			return newInkling2HybridDrafter(prompt, inkling2DSparkDrafter{d}), nil
		})
	case inkling2DraftDFlash:
		if dflashDir == "" {
			return nil, Inkling2LoopGreedyStats{}, fmt.Errorf("inkling2 spec: the dflash2 draft needs %s beside the GGUF and a backend with DFlash2 ops", Inkling2DFlash2DirName)
		}
		dm, oerr := OpenInkling2DFlash2(dflashDir)
		if oerr != nil {
			return nil, Inkling2LoopGreedyStats{}, oerr
		}
		defer dm.Close()
		depth = min(depth, dm.Config.DFlash.Block-1)
		var dd *ink2DFlash2Draft
		out, st, err = inkling2ResidentSpecGreedyUntilContext(ctx, m, be, prompt, n, depth, eos, func(s *inkling2Resident) (inkling2Drafter, error) {
			d, err := s.attachDFlash2(dm)
			dd = d
			return inkling2DFlash2Drafter{d}, err
		})
		dd.close()
	default:
		return nil, Inkling2LoopGreedyStats{}, fmt.Errorf("inkling2 spec: the %s draft has no device drafter in this host loop; use lookup, dspark or dflash2", kind)
	}
	inkling2LastSpec = st
	return out, st.Inkling2LoopGreedyStats, err
}

// inkling2LastSpec holds the speculative counts of the last spec run for tests and
// benches that read them after Inkling2LoopGreedyTimed.
var inkling2LastSpec Inkling2SpecStats

// inkling2VerifyGrouped reports whether verify chunks use the grouped expert GEMM;
// only FAK_INKLING2_VERIFY_GROUPED=1 selects it.
func inkling2VerifyGrouped() bool { return os.Getenv("FAK_INKLING2_VERIFY_GROUPED") == "1" }

// inkling2VerifyMMA reports whether be's verify rows run arithmetic other than
// its decode step's (Metal's FAK_INKLING2_VERIFY_MMA), so a spec session takes
// its plain steps as width-1 verifies.
func inkling2VerifyMMA(be compute.Backend) bool {
	m, ok := be.(interface{ Ink2VerifyMMA() bool })
	return ok && m.Ink2VerifyMMA()
}

// Inkling2ServeSpec holds a model-lifetime speculative decoding configuration and
// shared neural draft weights (DSpark or DFlash2) for fak serve, so cached slots
// open with forSpec and reuse one loaded draft model across requests.
type Inkling2ServeSpec struct {
	label   string
	depth   int
	kind    string
	m       *Inkling2LoopModel
	be      compute.Backend
	dspark  *Inkling2DSparkModel
	dflash2 *Inkling2DFlash2Model
	closed  bool
}

// Active reports whether greedy decode in fak serve uses speculative verification.
func (s *Inkling2ServeSpec) Active() bool {
	return s != nil && !s.closed && s.depth > 0 && s.m != nil && s.be != nil
}

// Depth is the resolved max draft length per verify step (0 when inactive).
func (s *Inkling2ServeSpec) Depth() int {
	if s == nil {
		return 0
	}
	return s.depth
}

// DraftKind is the resolved draft source ("lookup", "dspark", "dflash2") or "".
func (s *Inkling2ServeSpec) DraftKind() string {
	if !s.Active() {
		return ""
	}
	return s.kind
}

// Label formats the startup status summary ("spec=off" or "spec=<draft> depth=<n>").
func (s *Inkling2ServeSpec) Label() string {
	if s == nil || s.label == "" {
		return "spec=off"
	}
	return s.label
}

// Close releases any shared neural draft model owned by the serve spec config.
func (s *Inkling2ServeSpec) Close() error {
	if s == nil {
		return nil
	}
	s.closed = true
	var errs []error
	if s.dspark != nil {
		errs = append(errs, s.dspark.Close())
		s.dspark = nil
	}
	if s.dflash2 != nil {
		errs = append(errs, s.dflash2.Close())
		s.dflash2 = nil
	}
	return errors.Join(errs...)
}

// OpenInkling2ServeSpec resolves speculative decode configuration from lookup
// and eagerly opens any shared DSpark or DFlash2 weights once for fak serve.
func OpenInkling2ServeSpec(m *Inkling2LoopModel, be compute.Backend, lookup func(string) (string, bool)) (*Inkling2ServeSpec, error) {
	if lookup == nil {
		lookup = os.LookupEnv
	}
	depth := inkling2SpecDepthForFrom(m, lookup)
	if depth == 0 || m == nil || !inkling2SpecCapable(be) {
		return &Inkling2ServeSpec{label: "spec=off", m: m, be: be}, nil
	}
	if inkling2SpecAutoDisabledForKV(be, lookup) {
		inkling2SpecWarnKVDisable()
		return &Inkling2ServeSpec{label: "spec=off", m: m, be: be}, nil
	}
	local, err := inkling2LocalSWAKVDType(be, lookup)
	if err != nil {
		return nil, err
	}
	if err := inkling2SpecLocalKVError(be, local); err != nil {
		return nil, err
	}
	if kvRaw, set := inkling2Lookup(lookup, "FAK_INKLING2_KV"); set && strings.TrimSpace(kvRaw) != "" {
		dtype, err := Inkling2KVDTypeFrom(lookup)
		if err != nil {
			return nil, err
		}
		eff := inkling2ResidentKVDType(be, dtype)
		if !inkling2BackendSupportsSpecKV(be, eff) {
			return nil, fmt.Errorf("inkling2 spec: FAK_INKLING2_KV=%s has no speculative decode on backend %s; set FAK_INKLING2_SPEC=0 or unset FAK_INKLING2_KV", eff, be.Name())
		}
	}
	kind, err := inkling2SpecDraftKindForFrom(m, lookup)
	if err != nil {
		return nil, err
	}
	mtpDir, _ := inkling2Lookup(lookup, "FAK_INKLING2_MTP_DIR")
	mtpDir = strings.TrimSpace(mtpDir)
	dflashDir := inkling2DFlash2DirFor(m, be)
	resolved := inkling2ResolveSpecDraft(kind, mtpDir, dflashDir)
	spec := &Inkling2ServeSpec{depth: depth, kind: resolved, m: m, be: be}
	switch resolved {
	case inkling2DraftLookup:
	case inkling2DraftDSpark:
		if mtpDir == "" {
			return nil, fmt.Errorf("inkling2 spec: the dspark draft needs FAK_INKLING2_MTP_DIR")
		}
		dm, err := OpenInkling2DSpark(mtpDir, m)
		if err != nil {
			return nil, err
		}
		spec.dspark = dm
		spec.depth = min(depth, dm.HP.Block-1)
	case inkling2DraftDFlash:
		if dflashDir == "" {
			return nil, fmt.Errorf("inkling2 spec: the dflash2 draft needs %s beside the GGUF and a backend with DFlash2 ops", Inkling2DFlash2DirName)
		}
		dm, err := OpenInkling2DFlash2(dflashDir)
		if err != nil {
			return nil, err
		}
		spec.dflash2 = dm
		spec.depth = min(depth, dm.Config.DFlash.Block-1)
	default:
		return nil, fmt.Errorf("inkling2 spec: the %s draft has no device drafter in this host loop; use lookup, dspark or dflash2", resolved)
	}
	if spec.depth <= 0 {
		_ = spec.Close()
		return &Inkling2ServeSpec{label: "spec=off", m: m, be: be}, nil
	}
	spec.label = fmt.Sprintf("spec=%s depth=%d", spec.kind, spec.depth)
	return spec, nil
}

// OpenSession opens a prefix-cacheable resident session configured for spec when active.
func (s *Inkling2ServeSpec) OpenSession() (Inkling2LoopSession, error) {
	if s == nil || s.m == nil {
		return nil, fmt.Errorf("inkling2 spec: nil session model")
	}
	if s.closed {
		return nil, fmt.Errorf("inkling2 spec: closed")
	}
	if !s.Active() {
		return NewInkling2LoopSession(s.m, s.be)
	}
	return newInkling2LoopSpecResidentSession(s.m, s.be, s.depth, s.kind, s.dspark, s.dflash2)
}

const (
	inkling2HybridRingSize    = 8192
	inkling2HybridHashBuckets = 4096
	inkling2HybridMinMatch    = 16
	inkling2HybridMaxDraft    = 7
)

// inkling2HybridDrafter pairs an 8192-token prompt-lookup ring with a two-entry
// hash index in front of a neural fallback drafter (such as DSpark). A suffix
// match of at least 16 tokens proposes up to 7 tokens and skips the fallback;
// misses delegate to the fallback while keeping its state synchronized.
type inkling2HybridDrafter struct {
	prompt   []int
	fallback inkling2Drafter

	ring    [inkling2HybridRingSize]int
	buckets [inkling2HybridHashBuckets][2]int // stores absolute end position + 1 (0 = empty)
	total   int                               // total tokens ingested (prompt + seen history)
	seen    int                               // emitted history tokens ingested
}

func newInkling2HybridDrafter(prompt []int, fallback inkling2Drafter) *inkling2HybridDrafter {
	d := &inkling2HybridDrafter{
		prompt:   append([]int(nil), prompt...),
		fallback: fallback,
	}
	for _, tok := range prompt {
		d.push(tok)
	}
	return d
}

func (d *inkling2HybridDrafter) push(tok int) {
	pos := d.total
	d.ring[pos%inkling2HybridRingSize] = tok
	d.total++
	if d.total >= inkling2HybridMinMatch {
		b := d.suffixHash(pos) & (inkling2HybridHashBuckets - 1)
		// Two-entry shift: keep the two most recent positions for this suffix hash.
		d.buckets[b][1] = d.buckets[b][0]
		d.buckets[b][0] = pos + 1
	}
}

func (d *inkling2HybridDrafter) suffixHash(endPos int) uint32 {
	var h uint32 = 2166136261
	start := endPos - inkling2HybridMinMatch + 1
	for i := start; i <= endPos; i++ {
		h ^= uint32(d.ring[i%inkling2HybridRingSize])
		h *= 16777619
	}
	return h
}

func (d *inkling2HybridDrafter) sync(history []int) {
	if len(history) < d.seen || (d.seen > 0 && d.ring[(d.total-1)%inkling2HybridRingSize] != history[d.seen-1]) {
		d.total = 0
		d.seen = 0
		clear(d.buckets[:])
		for _, tok := range d.prompt {
			d.push(tok)
		}
	}
	for _, tok := range history[d.seen:] {
		d.push(tok)
	}
	d.seen = len(history)
}

func (d *inkling2HybridDrafter) lookup(k int) []int {
	if k <= 0 || d.total < inkling2HybridMinMatch {
		return nil
	}
	endPos := d.total - 1
	minValid := 0
	if d.total > inkling2HybridRingSize {
		minValid = d.total - inkling2HybridRingSize
	}
	b := d.suffixHash(endPos) & (inkling2HybridHashBuckets - 1)
	for _, slot := range d.buckets[b] {
		if slot == 0 {
			continue
		}
		candEnd := slot - 1
		if candEnd >= endPos || candEnd-inkling2HybridMinMatch+1 < minValid {
			continue
		}
		if candEnd+1 >= d.total {
			continue
		}
		match := true
		for j := 0; j < inkling2HybridMinMatch; j++ {
			if d.ring[(candEnd-j)%inkling2HybridRingSize] != d.ring[(endPos-j)%inkling2HybridRingSize] {
				match = false
				break
			}
		}
		if !match {
			continue
		}
		take := min(k, inkling2HybridMaxDraft, endPos-candEnd)
		out := make([]int, take)
		for j := 0; j < take; j++ {
			out[j] = d.ring[(candEnd+1+j)%inkling2HybridRingSize]
		}
		return out
	}
	return nil
}

func (d *inkling2HybridDrafter) Draft(history []int, k int) []int {
	d.sync(history)
	if props := d.lookup(k); len(props) > 0 {
		return props
	}
	if d.fallback == nil {
		return nil
	}
	return d.fallback.Draft(history, k)
}

func (d *inkling2HybridDrafter) Observe(s *inkling2Resident, fed []int, keep int) error {
	if d.fallback == nil {
		return nil
	}
	return d.fallback.Observe(s, fed, keep)
}

func (d *inkling2HybridDrafter) ObserveCost(w int, dur time.Duration) {
	if c, ok := d.fallback.(inkling2CostObserver); ok {
		c.ObserveCost(w, dur)
	}
}

// ink2SpecAcceptDevice is an optional compute extension that computes the
// accepted draft prefix, keep count, updated device position, and next anchor
// directly on the device without a host decision round-trip.
type ink2SpecAcceptDevice interface {
	Ink2SpecVerifyAccept(targetPreds, draftTokens, posDev, keepDev, nextAnchorDev ink2Ref, nDraft int) error
}

// inkling2SpecVerifyAcceptHost computes the greedy accepted draft prefix,
// committed token count (accepted+1), and next anchor token on the host.
func inkling2SpecVerifyAcceptHost(targetPreds, draftTokens []int, nDraft int) (accepted, keep, nextAnchor int) {
	limit := min(nDraft, len(draftTokens), len(targetPreds))
	for accepted < limit && draftTokens[accepted] == targetPreds[accepted] {
		accepted++
	}
	keep = accepted + 1
	if accepted < len(targetPreds) {
		nextAnchor = targetPreds[accepted]
	}
	return accepted, keep, nextAnchor
}

// verifyAccept dispatches device-side draft acceptance when the backend
// implements ink2SpecAcceptDevice, writing keep to s.verifyKeep, advancing
// s.verifyPos, and storing the next anchor token into nextAnchorRef.
func (s *inkling2Resident) verifyAccept(draftTokensRef, nextAnchorRef ink2Ref, nDraft int) (bool, error) {
	if s == nil || s.be == nil {
		return false, nil
	}
	ad, ok := s.be.(ink2SpecAcceptDevice)
	if !ok {
		return false, nil
	}
	if err := ad.Ink2SpecVerifyAccept(s.verifyIdx, draftTokensRef, s.verifyPos, s.verifyKeep, nextAnchorRef, nDraft); err != nil {
		return true, err
	}
	return true, nil
}

// commitVerifyDevice commits the conv histories for a T-token verify chunk
// using the keep count already written to s.verifyKeep by verifyAccept.
func (s *inkling2Resident) commitVerifyDevice(T int) error {
	if s == nil || s.be == nil {
		return nil
	}
	hp := s.hp
	vd := s.be.(compute.Inkling2VerifyDevice)
	kvDim := hp.KVHeads * hp.HeadDim
	channels := 2*kvDim + 2*hp.Hidden
	past := hp.ConvKernel - 1
	gslot, ready := inkling2CommitSlot, &s.keepReady
	if T != s.specMax {
		_, gslot = inkling2TailSlots(T)
		ready = &s.tailKeepReady[T]
	}
	if !*ready && s.verifyGraphEligible() {
		if err := s.dev.Ink2GraphBegin(); err == nil {
			for slot := range s.hist {
				s.fail(vd.Ink2PConvCommitDev(s.hist[slot], s.convLog[slot], s.verifyKeep, channels, past, past+T))
			}
			s.fail(vd.Ink2GraphEndSlot(gslot))
			*ready = s.err == nil
		}
	}
	if *ready {
		s.fail(vd.Ink2GraphLaunchSlot(gslot))
	} else {
		for slot := range s.hist {
			s.fail(vd.Ink2PConvCommitDev(s.hist[slot], s.convLog[slot], s.verifyKeep, channels, past, past+T))
		}
	}
	return s.err
}

const (
	inkling2HashU01Min = float32(1.0 / (1 << 24))
	inkling2HashU01Max = float32(1.0 - 1.0/(1<<24))
)

// inkling2HashU01 returns a stateless deterministic uniform sample in
// [2^-24, 1 - 2^-24] from SplitMix64(seed, pos, tok) for graph-captured sampling.
func inkling2HashU01(seed uint64, pos, tok int32) float32 {
	key := seed ^ (uint64(uint32(pos)) * 0x9e3779b97f4a7c15) ^ (uint64(uint32(tok)) * 0xbf58476d1ce4e5b9)
	h := model.SplitMix64(key)
	// Use top 24 bits to match float32 mantissa precision in [0, 1).
	u := float32(h>>40) * inkling2HashU01Min
	if u < inkling2HashU01Min {
		return inkling2HashU01Min
	}
	if u > inkling2HashU01Max {
		return inkling2HashU01Max
	}
	return u
}

// inkling2HashGumbel returns a stateless Gumbel(0, 1) sample -ln(-ln(u))
// derived from inkling2HashU01(seed, pos, tok).
func inkling2HashGumbel(seed uint64, pos, tok int32) float32 {
	u := float64(inkling2HashU01(seed, pos, tok))
	return float32(-math.Log(-math.Log(u)))
}

// inkling2SpecSampleConfig configures stochastic speculative verification.
// InvTemp <= 0 selects greedy argmax.
type inkling2SpecSampleConfig struct {
	Seed    uint64
	InvTemp float32
	TopP    float32
	TopK    int
}

func (c inkling2SpecSampleConfig) greedy() bool {
	return c.InvTemp <= 0
}

func inkling2SoftmaxProbs(logits []float32, invTemp, topP float32, topK int) []float32 {
	n := len(logits)
	if n == 0 {
		return nil
	}
	probs := make([]float32, n)
	maxLogit := float32(math.Inf(-1))
	for _, v := range logits {
		sv := v * invTemp
		if sv > maxLogit {
			maxLogit = sv
		}
	}
	var sum float64
	for i, v := range logits {
		p := math.Exp(float64(v*invTemp - maxLogit))
		probs[i] = float32(p)
		sum += p
	}
	if sum <= 0 || math.IsNaN(sum) || math.IsInf(sum, 0) {
		probs[0] = 1
		return probs
	}
	invSum := float32(1.0 / sum)
	for i := range probs {
		probs[i] *= invSum
	}
	if (topK <= 0 || topK >= n) && (topP <= 0 || topP >= 1) {
		return probs
	}
	type idxProb struct {
		idx int
		p   float32
	}
	ranked := make([]idxProb, n)
	for i, p := range probs {
		ranked[i] = idxProb{idx: i, p: p}
	}
	sort.Slice(ranked, func(i, j int) bool {
		if ranked[i].p != ranked[j].p {
			return ranked[i].p > ranked[j].p
		}
		return ranked[i].idx < ranked[j].idx
	})
	limit := n
	if topK > 0 && topK < limit {
		limit = topK
	}
	if topP > 0 && topP < 1 {
		var cum float32
		for i := 0; i < limit; i++ {
			cum += ranked[i].p
			if cum >= topP {
				limit = i + 1
				break
			}
		}
	}
	if limit < 1 {
		limit = 1
	}
	kept := make([]float32, n)
	var keptSum float64
	for i := 0; i < limit; i++ {
		kept[ranked[i].idx] = ranked[i].p
		keptSum += float64(ranked[i].p)
	}
	if keptSum > 0 {
		invKept := float32(1.0 / keptSum)
		for i := range kept {
			kept[i] *= invKept
		}
	}
	return kept
}

func inkling2SampleFromProbsGumbel(probs []float32, seed uint64, pos int32) int {
	bestIdx := 0
	bestScore := float32(math.Inf(-1))
	for v, p := range probs {
		if p <= 0 {
			continue
		}
		score := float32(math.Log(float64(p))) + inkling2HashGumbel(seed, pos, int32(v))
		if score > bestScore {
			bestScore = score
			bestIdx = v
		}
	}
	return bestIdx
}

func inkling2ArgmaxLogits(logits []float32) int {
	bestIdx := 0
	bestVal := float32(math.Inf(-1))
	for i, v := range logits {
		if v > bestVal {
			bestVal = v
			bestIdx = i
		}
	}
	return bestIdx
}

// inkling2SpecVerifySampled performs exact Leviathan/Chen stochastic rejection
// sampling over K drafted tokens and K+1 target logit rows using stateless
// SplitMix64 hash-Gumbel sampling (no host RNG). When cfg.InvTemp <= 0, it
// executes the exact greedy match.
func inkling2SpecVerifySampled(
	targetLogits [][]float32,
	draftTokens []int,
	draftProbs []float32,
	draftFullProbs [][]float32,
	cfg inkling2SpecSampleConfig,
	basePos int,
) (accepted int, bonus int, err error) {
	k := len(draftTokens)
	if len(targetLogits) != k+1 {
		return 0, 0, fmt.Errorf("inkling2 spec sample: got %d target rows, want %d", len(targetLogits), k+1)
	}
	if cfg.greedy() {
		for i := 0; i < k; i++ {
			g := inkling2ArgmaxLogits(targetLogits[i])
			if g != draftTokens[i] {
				return i, g, nil
			}
		}
		return k, inkling2ArgmaxLogits(targetLogits[k]), nil
	}
	if draftFullProbs == nil && len(draftProbs) != k {
		return 0, 0, fmt.Errorf("inkling2 spec sample: got %d draft probs, want %d", len(draftProbs), k)
	}
	if draftFullProbs != nil && len(draftFullProbs) != k {
		return 0, 0, fmt.Errorf("inkling2 spec sample: got %d full draft rows, want %d", len(draftFullProbs), k)
	}

	for i := 0; i < k; i++ {
		p := inkling2SoftmaxProbs(targetLogits[i], cfg.InvTemp, cfg.TopP, cfg.TopK)
		d := draftTokens[i]
		if d < 0 || d >= len(p) {
			return 0, 0, fmt.Errorf("inkling2 spec sample: draft token %d out of vocab range [0,%d)", d, len(p))
		}
		var qd float32
		if draftFullProbs != nil {
			if len(draftFullProbs[i]) != len(p) {
				return 0, 0, fmt.Errorf("inkling2 spec sample: draft row %d vocab %d != target %d", i, len(draftFullProbs[i]), len(p))
			}
			qd = draftFullProbs[i][d]
		} else {
			qd = draftProbs[i]
		}
		pd := p[d]
		var alpha float32
		if qd <= 0 {
			if pd > 0 {
				alpha = 1
			}
		} else {
			alpha = pd / qd
			if alpha > 1 {
				alpha = 1
			}
		}
		u := inkling2HashU01(cfg.Seed, int32(basePos+i), int32(d))
		if u <= alpha {
			accepted++
			continue
		}
		// Rejected: sample correction from normalized residual max(0, p - q).
		res := make([]float32, len(p))
		var resSum float64
		for v := range p {
			var qv float32
			if draftFullProbs != nil {
				qv = draftFullProbs[i][v]
			} else if v == d {
				qv = qd
			}
			diff := p[v] - qv
			if diff > 0 {
				res[v] = diff
				resSum += float64(diff)
			}
		}
		if resSum > 0 {
			inv := float32(1.0 / resSum)
			for v := range res {
				res[v] *= inv
			}
			return accepted, inkling2SampleFromProbsGumbel(res, cfg.Seed^0x517cc1b727220a95, int32(basePos+i)), nil
		}
		return accepted, inkling2SampleFromProbsGumbel(p, cfg.Seed^0x517cc1b727220a95, int32(basePos+i)), nil
	}

	pBonus := inkling2SoftmaxProbs(targetLogits[k], cfg.InvTemp, cfg.TopP, cfg.TopK)
	return accepted, inkling2SampleFromProbsGumbel(pBonus, cfg.Seed, int32(basePos+k)), nil
}
