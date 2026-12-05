package model

import (
	"errors"
	"fmt"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

const v41ExpertCohortRows = 32

// v41RoutedGroupGatherer is the grouped-union row gather that packs projected rows.
type v41RoutedGroupGatherer interface {
	V41RoutedExpertGroupGather(spans []compute.V41RowSpan, width int) (compute.Tensor, error)
}

// v41SameRoutedTripleRun returns how many rows from start (bounded by end) share the first
// row's gate, up and down weight handles. Mixed triples end the run, so the grouped union
// path never projects a row through another row's expert.
func v41SameRoutedTripleRun(triples [][3]compute.Tensor, start, end int) int {
	if start < 0 || start >= end || end > len(triples) {
		return 0
	}
	n := 1
	for start+n < end && v41SameRoutedTensorHandle(triples[start][0], triples[start+n][0]) &&
		v41SameRoutedTensorHandle(triples[start][1], triples[start+n][1]) &&
		v41SameRoutedTensorHandle(triples[start][2], triples[start+n][2]) {
		n++
	}
	return n
}

// v41SameRoutedTensorHandle reports whether two weight tensors name the same live buffer.
func v41SameRoutedTensorHandle(a, b compute.Tensor) bool {
	return a.Buf() != nil && a.Buf() == b.Buf() && a.Dtype == b.Dtype
}

// v41GroupedGEMMAdmitted reports whether `rows` rows through weight w may run as one
// BatchedMatMul while staying bit-identical to the per-row MatMul route. Q2_K is admitted
// only when the token-panel kernel (which preserves the pinned q2k_matvec reduction tree)
// admits the width; plain multi-row Q2_K uses a different reduction order and declines.
// Q4_K is admitted below the wide-row wave32 threshold and at or under the mm_cm1 matvec
// boundary so the fp16 tiled GEMM never fires. Every other dtype declines and keeps the
// historical per-row scalar path.
func v41GroupedGEMMAdmitted(be compute.Backend, w compute.Tensor, rows int) bool {
	switch w.Dtype {
	case compute.Q2_K:
		op, ok := be.(compute.V41Q2KTokenPanelBackend)
		return ok && op.SupportsV41Q2KTokenPanel(w, rows)
	case compute.Q4_K:
		return len(w.Shape) == 2 && w.Shape[0] < 65536 && rows <= 8
	default:
		return false
	}
}

// v41RoutedExpertCohort keeps the expert-major row order and shares the final
// status/output fence. An explicitly available Q2_K token tile may share only
// gate/up; scalar activation/down retain their row order. The ID panel's
// explicit opt-in takes precedence; this path selects no ID-table kernel.
func (s *Session) v41RoutedExpertCohort(layer int, stem string, inputs [][]float32, weights []float32) ([][]float32, v41RoutedExpertOutcome, error) {
	return s.v41RoutedExpertCohortRetained(layer, stem, inputs, weights, nil)
}

// A retained call transfers only checked publications. The layer owner remains
// responsible even if a later cohort-temporary or weight-release cleanup fails.
func (s *Session) v41RoutedExpertCohortRetained(layer int, stem string, inputs [][]float32, weights []float32, handoff *v41RoutedOutputHandoff) (result [][]float32, outcome v41RoutedExpertOutcome, cause error) {
	return s.v41RoutedExpertCohortInputs(layer, stem, inputs, weights, handoff, nil)
}

func (s *Session) v41RoutedExpertCohortInputs(layer int, stem string, inputs [][]float32, weights []float32, handoff *v41RoutedOutputHandoff, input *v41RoutedInputHandoff) (result [][]float32, outcome v41RoutedExpertOutcome, cause error) {
	return s.v41RoutedExpertCohortAdmitted(layer, stem, inputs, weights, handoff, input, false)
}

// v41RoutedExpertCohortPrefillUnion runs one cold-prefill cohort through the grouped-union
// arm. It takes no handoffs by construction: the union arm uploads its own activations and
// returns host rows, so retained output and input ownership never mix with union options.
// Every row of one cohort shares the admitted expert triple; the caller groups by expert.
func (s *Session) v41RoutedExpertCohortPrefillUnion(layer int, stem string, inputs [][]float32, weights []float32) (result [][]float32, outcome v41RoutedExpertOutcome, cause error) {
	return s.v41RoutedExpertCohortAdmitted(layer, stem, inputs, weights, nil, nil, true)
}

// v41PrefillUnionOptions binds one admitted expert triple to every prefill row. Cold rows are
// distinct tokens, so each row keys its own activation upload, and no row carries a sum.
func (s *Session) v41PrefillUnionOptions(rows int, triple [3]compute.Tensor) *v41ExpertCohortOptions {
	opts := &v41ExpertCohortOptions{triples: make([][3]compute.Tensor, rows), inputKeys: make([]int, rows), prefill: true}
	for r := range opts.triples {
		opts.triples[r], opts.inputKeys[r] = triple, r
	}
	for _, weight := range s.halW {
		if weight.Buf() != nil {
			opts.borrowed = append(opts.borrowed, weight)
		}
	}
	return opts
}

func (s *Session) v41RoutedExpertCohortAdmitted(layer int, stem string, inputs [][]float32, weights []float32, handoff *v41RoutedOutputHandoff, input *v41RoutedInputHandoff, prefillUnion bool) (result [][]float32, outcome v41RoutedExpertOutcome, cause error) {
	if input != nil && !input.valid(s, layer, inputs) {
		return nil, v41RoutedExpertDeclined, nil
	}
	if handoff != nil && (!handoff.owner.live() || handoff.owner.session != s || handoff.owner.layer != layer || len(handoff.rows) != len(inputs)) {
		return nil, v41RoutedExpertDeclined, nil
	}
	if s == nil || s.M == nil || s.Backend == nil || s.v41RoutedExpertFunc() == nil ||
		v41PrefillExpertPanelOptedIn() || len(inputs) < 2 || len(inputs) > v41ExpertCohortRows || len(weights) != len(inputs) {
		return nil, v41RoutedExpertDeclined, nil
	}
	H, I := s.M.Cfg.HiddenSize, s.M.Cfg.MoEIntermediateSize
	deferred, ok := v41RoutedDeferredBF16Publisher(s.Backend, H)
	publication, havePublication := s.Backend.(compute.V41BF16PublishBackend)
	if !ok || !deferred.SupportsV41DeferredStatus(I) || !havePublication || !publication.SupportsV41BF16Publish(H) {
		return nil, v41RoutedExpertDeclined, nil
	}
	// Admission may decline, never report a later row's payload fault ahead of
	// the scalar path. Every admitted input publication is already the identity.
	for r, input := range inputs {
		if len(input) != H || !v41BF16Widened(input) || !finite32(weights[r]) {
			return nil, v41RoutedExpertDeclined, nil
		}
	}
	gateName, upName := layerName(layer, stem+".w1.weight"), layerName(layer, stem+".w3.weight")
	downName := layerName(layer, stem+".w2.weight")
	if s.M.has(downName[:len(downName)-len("weight")] + "bias") {
		return nil, v41RoutedExpertDeclined, nil
	}
	s.ensureOpenBackendSession()
	stage := "gate/up"
	retire := func(err error) error {
		if handoff != nil {
			// Retire only after all retained rows have had a release attempt.
			// The selected compute/validation fault remains primary.
			handoff.owner.release(0, true)
		}
		if s.halFailure == nil {
			s.halFailure = &BackendForwardOperationError{Backend: s.Backend.Name(), Forward: ForwardPathKind("deepseek41"), Path: "v41-routed-expert", Layer: layer, Stage: stage, Cause: err}
		}
		if !s.halClosed {
			func() {
				defer func() { s.halClosed = true; _ = recover() }()
				s.closeBackendOwned()
			}()
		}
		return s.halFailure
	}
	defer func() {
		if p := recover(); p != nil {
			if err, ok := p.(error); ok {
				var backend *compute.BackendError
				var closed *BackendForwardOperationError
				if errors.As(err, &closed) {
					retire(err)
					panic(p)
				}
				if errors.As(err, &backend) {
					result, outcome, cause = nil, v41RoutedExpertError, retire(err)
					return
				}
			}
			if converted, ok := compute.ConvertCUDAPanic(p, "", ""); ok {
				if original, ok := p.(error); ok {
					converted = original
				}
				result, outcome, cause = nil, v41RoutedExpertError, retire(converted)
				return
			}
			err, ok := p.(error)
			if !ok {
				err = fmt.Errorf("unclassified backend panic: %v", p)
			}
			retire(err)
			panic(p)
		}
	}()
	releaseResident := s.v41HoldResidentExpertTriple(gateName, upName, downName)
	defer releaseResident()
	gate, releaseGate, up, releaseUp, _, admitted := expertInputDeviceAdmitted(s, gateName, upName, inputs[0], H)
	if !admitted {
		return nil, v41RoutedExpertDeclined, nil
	}
	defer releaseGate()
	defer releaseUp()
	down, releaseDown, admitted := s.q4kExpertDownDeviceWeight(downName)
	if !admitted {
		return nil, v41RoutedExpertDeclined, nil
	}
	defer releaseDown()
	outcome = v41RoutedExpertError
	recordingFailed := false
	var options *v41ExpertCohortOptions
	if prefillUnion {
		// Built after admission: the expert's gate/up/down device handles exist only now.
		options = s.v41PrefillUnionOptions(len(inputs), [3]compute.Tensor{gate, up, down})
	}
	result, cause = s.v41RunExpertCohortInputs(deferred, gate, up, down, inputs, weights, float32(s.M.Cfg.SwigluLimit), layer, &stage, &recordingFailed, options, handoff, input)
	if cause != nil {
		var numeric *V41ExpertOperationError
		if !errors.As(cause, &numeric) {
			cause = retire(cause)
		} else if recordingFailed {
			// The earlier numeric verdict remains the returned primary, but a
			// speculative selected failure still makes this session unusable.
			retire(cause)
		}
		return nil, outcome, cause
	}
	return result, v41RoutedExpertHandled, nil
}

// Only the owned decode adapter supplies sums and notes. Its prepared triples and sum
// indices are validated before selection. A prefill-union option set carries prefill=true
// and no sums or note: it is still union-armed (options != nil) but must take the historical
// prefill route wherever the union arm declines a chunk.
type v41ExpertCohortOptions struct {
	triples   [][3]compute.Tensor
	borrowed  []compute.Tensor
	inputKeys []int
	sums      [][]int
	note      func(row int, gateUp bool)
	prefill   bool
}

// historical reports whether a cohort uses the historical (env-off) route: nil options
// (cold prefill / scalar) or prefill-union options whose union arm declined the chunk.
func (o *v41ExpertCohortOptions) historical() bool { return o == nil || o.prefill }

func (s *Session) v41RunExpertCohortSelected(deferred compute.V41DeferredStatusBackend, gateW, upW, downW compute.Tensor, inputs [][]float32, weights []float32, limit float32, layer int, stage *string, recordingFailed *bool, options *v41ExpertCohortOptions) ([][]float32, error) {
	return s.v41RunExpertCohortRetained(deferred, gateW, upW, downW, inputs, weights, limit, layer, stage, recordingFailed, options, nil)
}

func (s *Session) v41RunExpertCohortRetained(deferred compute.V41DeferredStatusBackend, gateW, upW, downW compute.Tensor, inputs [][]float32, weights []float32, limit float32, layer int, stage *string, recordingFailed *bool, options *v41ExpertCohortOptions, handoff *v41RoutedOutputHandoff) (result [][]float32, cause error) {
	return s.v41RunExpertCohortInputs(deferred, gateW, upW, downW, inputs, weights, limit, layer, stage, recordingFailed, options, handoff, nil)
}

type v41CohortOwnedTensor struct {
	tensor   compute.Tensor
	previous int
}

type v41CohortState struct {
	s                    *Session
	deferred             compute.V41DeferredStatusBackend
	gateW, upW, downW    compute.Tensor
	inputs               [][]float32
	weights              []float32
	limit                float32
	layer                int
	stage                *string
	recordingFailed      *bool
	options              *v41ExpertCohortOptions
	handoff              *v41RoutedOutputHandoff
	input                *v41RoutedInputHandoff
	H, I, count          int
	ownedHeads           []int
	owned                []v41CohortOwnedTensor
	seen                 map[compute.Buffer]bool
	consumed             map[compute.Buffer]bool
	statuses             []compute.V41DeferredStatus
	statusRows           []int
	published            []compute.Tensor
	sums                 []compute.Tensor
	usedDownTile         bool
	usedActivationChunk  bool
	usedPublicationChunk bool
	publicationRows      []int
	panelRead            compute.V41DeferredPanelReader
	panelReadChecked     bool
	uploads              map[int]compute.Tensor
	faultRow             int
	current              int
	primary              any
	cause                error
	opened               int64
	coldDispatched       bool
}

func newV41CohortState(s *Session, deferred compute.V41DeferredStatusBackend, gateW, upW, downW compute.Tensor, inputs [][]float32, weights []float32, limit float32, layer int, stage *string, recordingFailed *bool, options *v41ExpertCohortOptions, handoff *v41RoutedOutputHandoff, input *v41RoutedInputHandoff) *v41CohortState {
	H, I, count := s.M.Cfg.HiddenSize, s.M.Cfg.MoEIntermediateSize, len(inputs)
	owners := count
	if options != nil && options.sums != nil {
		owners++
	}
	seen := map[compute.Buffer]bool{gateW.Buf(): true, upW.Buf(): true, downW.Buf(): true}
	if options != nil {
		for _, triple := range options.triples {
			for _, weight := range triple {
				seen[weight.Buf()] = true
			}
		}
		for _, weight := range options.borrowed {
			if weight.Buf() != nil {
				seen[weight.Buf()] = true
			}
		}
	}
	for _, weight := range s.halW {
		if weight.Buf() != nil {
			seen[weight.Buf()] = true
		}
	}
	return &v41CohortState{
		s: s, deferred: deferred, gateW: gateW, upW: upW, downW: downW,
		inputs: inputs, weights: weights, limit: limit, layer: layer,
		stage: stage, recordingFailed: recordingFailed, options: options,
		handoff: handoff, input: input, H: H, I: I, count: count,
		ownedHeads: make([]int, owners),
		seen:       seen,
		consumed:   map[compute.Buffer]bool{},
		uploads:    map[int]compute.Tensor{},
		faultRow:   count,
		opened:     s.M.v41NowNanos(),
	}
}

func (c *v41CohortState) valid(t compute.Tensor, n int) bool {
	return t.Buf() != nil && t.Dtype == compute.F32 && t.Layout == compute.RowMajor && t.Quant == nil && len(t.Shape) == 1 && t.Shape[0] == n
}

func (c *v41CohortState) panelValid(t compute.Tensor, n, width int) bool {
	return t.Buf() != nil && t.Dtype == compute.F32 && t.Layout == compute.RowMajor && t.Quant == nil && len(t.Shape) == 2 && t.Shape[0] == n && t.Shape[1] == width
}

func (c *v41CohortState) own(t compute.Tensor) bool {
	if t.Buf() == nil || t.Backend() != c.gateW.Backend() || c.seen[t.Buf()] || c.s.v41RoutedInputs.owns(t.Buf()) || c.handoff != nil && c.handoff.owner.owns(t.Buf()) {
		return false
	}
	c.seen[t.Buf()] = true
	previous := c.ownedHeads[c.current]
	c.owned = append(c.owned, v41CohortOwnedTensor{tensor: t, previous: previous})
	c.ownedHeads[c.current] = len(c.owned)
	return true
}

func (c *v41CohortState) borrow(t compute.Tensor) bool {
	if t.Buf() == nil || t.Backend() != c.gateW.Backend() || c.seen[t.Buf()] || c.handoff != nil && c.handoff.owner.owns(t.Buf()) {
		return false
	}
	c.seen[t.Buf()] = true
	return true
}

func (c *v41CohortState) appendPublication(t compute.Tensor, rows int) {
	c.published = append(c.published, t)
	if c.usedPublicationChunk {
		c.publicationRows = append(c.publicationRows, rows)
	}
}

func (c *v41CohortState) recordMany(t compute.Tensor, status compute.V41DeferredStatus, n, records int, kind compute.V41DeferredStatusKind, site uint32, err error) error {
	fresh, recordFresh := c.own(t), c.own(status.Record)
	recordOK := recordFresh && c.valid(status.Record, 4*records) && status.Kind == kind && status.Count == n && status.Site == site && (status.Records == records || records == 1 && status.Records == 0)
	if err != nil {
		return err
	}
	if recordOK {
		c.statuses = append(c.statuses, status)
		c.statusRows = append(c.statusRows, c.current)
	}
	if !fresh || !c.valid(t, n*records) || !recordOK {
		return errV41ExpertResult
	}
	return nil
}

func (c *v41CohortState) record(t compute.Tensor, status compute.V41DeferredStatus, n int, kind compute.V41DeferredStatusKind, site uint32, err error) error {
	return c.recordMany(t, status, n, 1, kind, site, err)
}

func (c *v41CohortState) publishDown(d compute.Tensor) error {
	p, st, err := c.deferred.V41BF16PublishDeferred(d, compute.V41BF16PublishRoutedDown)
	if err = c.record(p, st, c.H, compute.V41DeferredBF16Publish, compute.V41BF16PublishRoutedDown, err); err != nil {
		return err
	}
	c.appendPublication(p, 1)
	return nil
}

func (c *v41CohortState) noteUnion(row int, gateUp bool) {
	if c.options != nil && c.options.note != nil {
		c.options.note(row, gateUp)
	}
}

func (c *v41CohortState) noteDispatch(row int, gateUp bool) {
	if !c.options.historical() {
		c.noteUnion(row, gateUp)
		return
	}
	c.coldDispatched = true
	c.s.M.v41NoteIncrementalDeviceDispatch(gateUp, 0)
}

func (c *v41CohortState) closeColdDispatch() {
	if c.coldDispatched {
		c.s.M.v41NoteIncrementalDeviceDispatchElapsed(c.opened)
		c.coldDispatched = false
	}
}

func (c *v41CohortState) releaseAll() {
	for r, head := range c.ownedHeads {
		var cleanup any
		for at := head; at != 0; at = c.owned[at-1].previous {
			t := c.owned[at-1].tensor
			if c.consumed[t.Buf()] {
				continue
			}
			func() {
				defer func() {
					if p := recover(); p != nil {
						cleanup = p
					}
				}()
				c.s.Backend.Free(t)
			}()
		}
		if cleanup != nil {
			*c.recordingFailed = true
			if r <= c.faultRow {
				c.faultRow, c.cause, c.primary = r, nil, cleanup
			}
		}
	}
	if c.primary != nil {
		panic(c.primary)
	}
}

type v41GroupedArmPlan struct {
	runStart    int
	rows        int
	union       bool
	gGrouped    bool
	uGrouped    bool
	dGrouped    bool
	gatherRows  func([]compute.V41RowSpan, int) (compute.Tensor, error)
	swigluChunk compute.V41RoutedSwiGLUPanelChunkBackend
	haveSwChunk bool
	swigluRow   compute.V41RoutedSwiGLUPanelRowBackend
	haveSwRow   bool
	downChunk   compute.V41RoutedDownPanelChunkBackend
	haveDnChunk bool
	downRow     compute.V41RoutedDownPanelRowBackend
	haveDnRow   bool
	group       compute.V41RoutedExpertGroupBackend
}

func (c *v41CohortState) admitGroupedArm(gate, up, down compute.Tensor, union bool, chunkStart, groupEnd int, tile *v41ExpertTile, downTile *v41ExpertDownTile, activations []compute.Tensor, unionSkipEnd *int) (v41GroupedArmPlan, bool) {
	unionRunDeclined := func(reason v41UnionDecline) bool {
		if !union {
			return false
		}
		v41NoteUnionDecline(reason)
		*unionSkipEnd = c.current + v41SameRoutedTripleRun(c.options.triples, c.current, groupEnd)
		return false
	}
	if !union && c.options == nil && v41GroupedUnionEnvOn() {
		v41NoteUnionDecline(v41UnionDeclineNoOptions)
	}
	runStart := chunkStart
	if union {
		if c.current < *unionSkipEnd {
			return v41GroupedArmPlan{}, false
		}
		if len(activations) > 0 {
			return v41GroupedArmPlan{}, v41UnionDeclined(true, v41UnionDeclineTilePresent)
		}
		runStart = c.current
	} else if c.current != chunkStart {
		return v41GroupedArmPlan{}, false
	}
	if !union && (tile != nil || downTile != nil) {
		return v41GroupedArmPlan{}, v41UnionDeclined(union, v41UnionDeclineTilePresent)
	}
	rows := v41ExpertTileSize(groupEnd - c.current)
	if union {
		rows = v41ExpertTileSize(v41SameRoutedTripleRun(c.options.triples, c.current, groupEnd))
	}
	if rows < 2 {
		return v41GroupedArmPlan{}, v41UnionDeclined(union, v41UnionDeclineRowsLT2)
	}
	copies, haveCopies := c.s.Backend.(compute.V41RowLogBackend)
	swigluChunk, haveSwChunk := c.s.Backend.(compute.V41RoutedSwiGLUPanelChunkBackend)
	swigluRow, haveSwRow := c.s.Backend.(compute.V41RoutedSwiGLUPanelRowBackend)
	downChunk, haveDnChunk := c.s.Backend.(compute.V41RoutedDownPanelChunkBackend)
	downRow, haveDnRow := c.s.Backend.(compute.V41RoutedDownPanelRowBackend)
	group, haveGroup := c.s.Backend.(compute.V41RoutedExpertGroupBackend)
	if !haveSwChunk && !haveSwRow {
		return v41GroupedArmPlan{}, unionRunDeclined(v41UnionDeclineNoSwigluPanel)
	}
	if !haveDnChunk && !haveDnRow {
		return v41GroupedArmPlan{}, unionRunDeclined(v41UnionDeclineNoDownPanel)
	}
	plan := v41GroupedArmPlan{
		runStart: runStart, rows: rows, union: union,
		swigluChunk: swigluChunk, haveSwChunk: haveSwChunk,
		swigluRow: swigluRow, haveSwRow: haveSwRow,
		downChunk: downChunk, haveDnChunk: haveDnChunk,
		downRow: downRow, haveDnRow: haveDnRow,
		group: group,
	}
	if union {
		if !haveGroup {
			return v41GroupedArmPlan{}, unionRunDeclined(v41UnionDeclineNoGroupBackend)
		}
		plan.gGrouped = group.V41RoutedExpertGroupAvailable(gate.Dtype, rows)
		plan.uGrouped = group.V41RoutedExpertGroupAvailable(up.Dtype, rows)
		plan.dGrouped = group.V41RoutedExpertGroupAvailable(down.Dtype, rows)
		if !plan.gGrouped && !plan.uGrouped && !plan.dGrouped {
			return v41GroupedArmPlan{}, unionRunDeclined(v41UnionSupportDecline(gate.Dtype, rows))
		}
		packer, havePacker := c.s.Backend.(v41RoutedGroupGatherer)
		if !havePacker {
			return v41GroupedArmPlan{}, unionRunDeclined(v41UnionDeclineGroupGatherMissing)
		}
		plan.gatherRows = packer.V41RoutedExpertGroupGather
		return plan, true
	}
	if !haveCopies || !copies.V41RowLogAvailable() {
		return v41GroupedArmPlan{}, false
	}
	if !v41GroupedGEMMAdmitted(c.s.Backend, gate, rows) || !v41GroupedGEMMAdmitted(c.s.Backend, up, rows) || !v41GroupedGEMMAdmitted(c.s.Backend, down, rows) {
		return v41GroupedArmPlan{}, false
	}
	plan.gatherRows = copies.V41RowLogGather
	return plan, true
}

func (c *v41CohortState) gatherGroupedInput(plan v41GroupedArmPlan) (compute.Tensor, error) {
	var x compute.Tensor
	var inputErr error
	if plan.union {
		for r := 0; r < plan.rows; r++ {
			key := c.options.inputKeys[c.current+r]
			if c.uploads[key].Buf() != nil {
				continue
			}
			u := c.s.uploadHostF32([]int{c.H}, c.inputs[c.current+r], compute.MemoryActivation, "moe expert gate/up activation")
			if !c.own(u) || !c.valid(u, c.H) {
				return compute.Tensor{}, errV41ExpertResult
			}
			c.uploads[key] = u
		}
		spans := make([]compute.V41RowSpan, plan.rows)
		for r := range spans {
			u := c.uploads[c.options.inputKeys[c.current+r]]
			u.Shape = []int{1, c.H}
			spans[r] = compute.V41RowSpan{Src: u, Row: 0, Rows: 1}
		}
		x, inputErr = plan.gatherRows(spans, c.H)
		if inputErr == nil && c.panelValid(x, plan.rows, c.H) {
			x.Shape = []int{plan.rows * c.H}
		}
	} else if c.input != nil {
		x, inputErr = c.input.gather(c.current, plan.rows, c.borrow)
	} else {
		packed := make([]float32, plan.rows*c.H)
		for r := 0; r < plan.rows; r++ {
			copy(packed[r*c.H:(r+1)*c.H], c.inputs[c.current+r])
		}
		x = c.s.uploadHostF32([]int{plan.rows * c.H}, packed, compute.MemoryActivation, "V4.1 grouped expert gate/up activation")
	}
	freshX := c.own(x)
	if inputErr != nil {
		return compute.Tensor{}, inputErr
	}
	if !freshX || !c.valid(x, plan.rows*c.H) {
		return compute.Tensor{}, errV41ExpertResult
	}
	return x, nil
}

func (c *v41CohortState) projectUnionPanel(plan v41GroupedArmPlan, w, panel compute.Tensor, grouped bool, rowIn func(int) (compute.Tensor, error), width int, countPerRow func()) (compute.Tensor, error) {
	if grouped {
		return v41CountProjection(plan.group.V41RoutedExpertGroupProject(w, panel, plan.rows))
	}
	countPerRow()
	spans := make([]compute.V41RowSpan, plan.rows)
	for r := range spans {
		in, err := rowIn(r)
		if err != nil {
			return compute.Tensor{}, err
		}
		y := c.s.Backend.MatMul(w, in)
		if !c.own(y) {
			return compute.Tensor{}, errV41ExpertResult
		}
		y.Shape = []int{1, width}
		spans[r] = compute.V41RowSpan{Src: y, Row: 0, Rows: 1}
	}
	return plan.gatherRows(spans, width)
}

func (c *v41CohortState) runGroupedActivation(plan v41GroupedArmPlan, gPanel, uPanel compute.Tensor) ([]compute.Tensor, error) {
	*c.stage = "activation"
	rowAdmits := func(probe func(int) bool) bool {
		for r := 0; r < plan.rows; r++ {
			if !probe(r) {
				return false
			}
		}
		return true
	}
	var actChunk []compute.Tensor
	switch {
	case plan.haveSwChunk && plan.swigluChunk.SupportsV41RoutedSwiGLUPanelChunk(gPanel, uPanel, 0, plan.rows):
		c.usedActivationChunk = true
		a, st, err := plan.swigluChunk.V41RoutedSwiGLUPanelChunkDeferred(gPanel, uPanel, 0, c.limit, c.weights[c.current:c.current+plan.rows])
		if err := c.recordMany(a, st, c.I, plan.rows, compute.V41DeferredRoutedSwiGLU, 0, err); err != nil {
			return nil, err
		}
		return []compute.Tensor{a}, nil
	case plan.haveSwRow && rowAdmits(func(r int) bool { return plan.swigluRow.SupportsV41RoutedSwiGLUPanelRow(gPanel, uPanel, r) }):
		for r := 0; r < plan.rows; r++ {
			c.current = plan.runStart + r
			a, st, err := plan.swigluRow.V41RoutedSwiGLUPanelRowDeferred(gPanel, uPanel, r, c.limit, c.weights[c.current])
			if err := c.record(a, st, c.I, compute.V41DeferredRoutedSwiGLU, 0, err); err != nil {
				return nil, err
			}
			actChunk = append(actChunk, a)
		}
		return actChunk, nil
	default:
		for r := 0; r < plan.rows; r++ {
			c.current = plan.runStart + r
			gr, err := plan.gatherRows([]compute.V41RowSpan{{Src: gPanel, Row: r, Rows: 1}}, c.I)
			freshGr := c.own(gr)
			gr.Shape = []int{c.I}
			if err != nil || !freshGr || !c.valid(gr, c.I) {
				return nil, errV41ExpertResult
			}
			ur, err := plan.gatherRows([]compute.V41RowSpan{{Src: uPanel, Row: r, Rows: 1}}, c.I)
			freshUr := c.own(ur)
			ur.Shape = []int{c.I}
			if err != nil || !freshUr || !c.valid(ur, c.I) {
				return nil, errV41ExpertResult
			}
			a, st, err := c.deferred.V41RoutedSwiGLUDeferred(gr, ur, c.limit, c.weights[c.current])
			if err := c.record(a, st, c.I, compute.V41DeferredRoutedSwiGLU, 0, err); err != nil {
				return nil, err
			}
			actChunk = append(actChunk, a)
		}
		return actChunk, nil
	}
}

func (c *v41CohortState) runGroupedDownPublish(plan v41GroupedArmPlan, down compute.Tensor, actChunk []compute.Tensor) error {
	*c.stage = "down"
	var aPacked compute.Tensor
	if len(actChunk) == 1 {
		aPacked = actChunk[0]
	} else {
		spans := make([]compute.V41RowSpan, len(actChunk))
		for r, activation := range actChunk {
			activation.Shape = []int{1, c.I}
			spans[r] = compute.V41RowSpan{Src: activation, Rows: 1}
		}
		packedAct, err := plan.gatherRows(spans, c.I)
		if err != nil || !c.own(packedAct) || !c.panelValid(packedAct, plan.rows, c.I) {
			return errV41ExpertResult
		}
		packedAct.Shape = []int{plan.rows * c.I}
		aPacked = packedAct
	}
	aRows := aPacked
	aRows.Shape = []int{plan.rows, c.I}
	downRowIn := func(r int) (compute.Tensor, error) {
		d, err := plan.gatherRows([]compute.V41RowSpan{{Src: aRows, Row: r, Rows: 1}}, c.I)
		if err != nil || !c.own(d) {
			return compute.Tensor{}, errV41ExpertResult
		}
		d.Shape = []int{c.I}
		if !c.valid(d, c.I) {
			return compute.Tensor{}, errV41ExpertResult
		}
		return d, nil
	}
	var dPanel compute.Tensor
	if plan.union {
		for r := 0; r < plan.rows; r++ {
			c.noteUnion(plan.runStart+r, false)
		}
		var err error
		if dPanel, err = c.projectUnionPanel(plan, down, aPacked, plan.dGrouped, downRowIn, c.H, v41NoteUnionPerRowDown); err != nil {
			return err
		}
	} else {
		c.noteDispatch(plan.runStart, false)
		dPanel = c.s.Backend.BatchedMatMul(down, aPacked, plan.rows)
	}
	if !c.own(dPanel) || !c.panelValid(dPanel, plan.rows, c.H) {
		return errV41ExpertResult
	}
	downChunkOK := false
	if plan.haveDnChunk && (c.handoff == nil || c.handoff.canCompleteUnretained(c.count)) && plan.downChunk.SupportsV41RoutedDownPanelChunk(dPanel, 0, plan.rows) {
		if !c.panelReadChecked {
			c.panelRead = compute.BindV41DeferredPanelReader(c.deferred)
			c.panelReadChecked = true
		}
		downChunkOK = c.panelRead != nil
	}
	rowAdmits := func(probe func(int) bool) bool {
		for r := 0; r < plan.rows; r++ {
			if !probe(r) {
				return false
			}
		}
		return true
	}
	switch {
	case downChunkOK:
		if !c.usedPublicationChunk {
			c.publicationRows = make([]int, len(c.published))
			for i := range c.publicationRows {
				c.publicationRows[i] = 1
			}
			c.usedPublicationChunk = true
		}
		p, st, err := plan.downChunk.V41RoutedDownPanelChunkDeferred(dPanel, 0, plan.rows)
		if err := c.recordMany(p, st, c.H, plan.rows, compute.V41DeferredBF16Publish, compute.V41BF16PublishRoutedDown, err); err != nil {
			return err
		}
		c.appendPublication(p, plan.rows)
	case plan.haveDnRow && rowAdmits(func(r int) bool { return plan.downRow.SupportsV41RoutedDownPanelRow(dPanel, r) }):
		for r := 0; r < plan.rows; r++ {
			c.current = plan.runStart + r
			p, st, err := plan.downRow.V41RoutedDownPanelRowDeferred(dPanel, r)
			if err := c.record(p, st, c.H, compute.V41DeferredBF16Publish, compute.V41BF16PublishRoutedDown, err); err != nil {
				return err
			}
			c.appendPublication(p, 1)
		}
	default:
		for r := 0; r < plan.rows; r++ {
			c.current = plan.runStart + r
			dRow, err := plan.gatherRows([]compute.V41RowSpan{{Src: dPanel, Row: r, Rows: 1}}, c.H)
			freshDRow := c.own(dRow)
			dRow.Shape = []int{c.H}
			if err != nil || !freshDRow || !c.valid(dRow, c.H) {
				return errV41ExpertResult
			}
			if err := c.publishDown(dRow); err != nil {
				return err
			}
		}
	}
	return nil
}

func (c *v41CohortState) handleGroupedArm(gate, up, down compute.Tensor, union bool, chunkStart *int, groupEnd int, tile *v41ExpertTile, downTile *v41ExpertDownTile, activations []compute.Tensor, unionSkipEnd *int) bool {
	plan, ok := c.admitGroupedArm(gate, up, down, union, *chunkStart, groupEnd, tile, downTile, activations, unionSkipEnd)
	if !ok {
		return false
	}
	x, err := c.gatherGroupedInput(plan)
	if err != nil {
		c.cause, c.current = err, plan.runStart
		return true
	}
	uploadRow := func(r int) (compute.Tensor, error) {
		return c.uploads[c.options.inputKeys[c.current+r]], nil
	}
	*c.stage = "gate/up"
	if union {
		for r := 0; r < plan.rows; r++ {
			c.noteUnion(c.current+r, true)
		}
	} else {
		c.noteDispatch(c.current, true)
	}
	var gPanel, uPanel compute.Tensor
	if union {
		if gPanel, err = c.projectUnionPanel(plan, gate, x, plan.gGrouped, uploadRow, c.I, v41NoteUnionPerRowGate); err != nil {
			c.cause, c.current = err, plan.runStart
			return true
		}
	} else {
		gPanel = c.s.Backend.BatchedMatMul(gate, x, plan.rows)
	}
	if !c.own(gPanel) || !c.panelValid(gPanel, plan.rows, c.I) {
		c.cause, c.current = errV41ExpertResult, plan.runStart
		return true
	}
	if union {
		if uPanel, err = c.projectUnionPanel(plan, up, x, plan.uGrouped, uploadRow, c.I, v41NoteUnionPerRowUp); err != nil {
			c.cause, c.current = err, plan.runStart
			return true
		}
	} else {
		uPanel = c.s.Backend.BatchedMatMul(up, x, plan.rows)
	}
	if !c.own(uPanel) || !c.panelValid(uPanel, plan.rows, c.I) {
		c.cause, c.current = errV41ExpertResult, plan.runStart
		return true
	}
	actChunk, err := c.runGroupedActivation(plan, gPanel, uPanel)
	if err != nil {
		c.cause, c.current = err, plan.runStart
		return true
	}
	if err := c.runGroupedDownPublish(plan, down, actChunk); err != nil {
		c.cause, c.current = err, plan.runStart
		return true
	}
	last := plan.runStart + plan.rows - 1
	if union {
		v41NoteUnionChunk()
	} else {
		v41NoteHistoricalChunk()
	}
	c.current, *chunkStart = last, last+1
	return true
}

func (c *v41CohortState) recordRows() {
	defer func() {
		if p := recover(); p != nil {
			c.primary, c.faultRow = p, c.current
			*c.recordingFailed = true
		}
	}()
	var tile *v41ExpertTile
	var downTile *v41ExpertDownTile
	var activations []compute.Tensor
	groupStart, groupEnd, chunkStart, unionSkipEnd := 0, 0, 0, 0
recordRows:
	for c.current = 0; c.current < c.count; c.current++ {
		*c.stage = "gate/up"
		gate, up, down := c.gateW, c.upW, c.downW
		if c.options != nil {
			gate, up, down = c.options.triples[c.current][0], c.options.triples[c.current][1], c.options.triples[c.current][2]
		}
		if c.current == groupEnd {
			groupStart, groupEnd, chunkStart = c.current, c.options.tileEnd(c.current, c.count), c.current
			tile = newV41ExpertTile(c.s.Backend, gate, up, groupEnd-groupStart)
			if tile != nil && c.input != nil {
				start := groupStart
				tile.input = func(row, rows int) (compute.Tensor, error) { return c.input.gather(start+row, rows, c.borrow) }
			}
			downTile = newV41ExpertDownTile(c.s.Backend, down, groupEnd-groupStart)
			if c.options.historical() && downTile != nil {
				tile.qualifyColdGrid(groupEnd - groupStart)
			}
			c.usedDownTile = c.usedDownTile || downTile != nil
			if c.options.historical() || c.options.note != nil {
				if tile != nil {
					tile.note = func() { c.noteDispatch(c.current, true) }
				}
				if downTile != nil {
					downTile.note = func() { c.noteDispatch(c.current, false) }
				}
			}
		}
		handled := false
		if c.options != nil && c.options.historical() && c.handleGroupedArm(gate, up, down, true, &chunkStart, groupEnd, tile, downTile, activations, &unionSkipEnd) {
			handled = true
		} else {
			handled = c.handleGroupedArm(gate, up, down, c.options != nil && !c.options.historical(), &chunkStart, groupEnd, tile, downTile, activations, &unionSkipEnd)
		}
		if handled {
			if c.cause != nil {
				break
			}
			continue
		}
		chunkRows := 0
		if c.options.historical() && downTile != nil && c.current == chunkStart {
			chunkRows = v41ExpertTileSize(groupEnd - c.current)
		}
		g, u, tiled, panelRow, panelChunk, err := tile.project(c.s, c.inputs[groupStart:groupEnd], c.current-groupStart, c.H, c.I, c.options.historical(), chunkRows, c.own, c.valid)
		if c.cause = err; c.cause != nil {
			break
		}
		if !tiled {
			g, u, err = c.projectUntiledGateUp(gate, up)
			if c.cause = err; c.cause != nil {
				break
			}
		}
		*c.stage = "activation"
		var a compute.Tensor
		var st compute.V41DeferredStatus
		if panelChunk != nil {
			c.usedActivationChunk = true
			a, st, err = panelChunk.V41RoutedSwiGLUPanelChunkDeferred(g, u, c.current-groupStart-tile.start, c.limit, c.weights[c.current:c.current+chunkRows])
		} else if panelRow != nil {
			a, st, err = panelRow.V41RoutedSwiGLUPanelRowDeferred(g, u, c.current-groupStart-tile.start, c.limit, c.weights[c.current])
		} else {
			a, st, err = c.deferred.V41RoutedSwiGLUDeferred(g, u, c.limit, c.weights[c.current])
		}
		records := 1
		if panelChunk != nil {
			records = chunkRows
		}
		if c.cause = c.recordMany(a, st, c.I, records, compute.V41DeferredRoutedSwiGLU, 0, err); c.cause != nil {
			break
		}
		if panelChunk != nil {
			c.current += chunkRows - 1
		}
		*c.stage = "down"
		if downTile != nil && groupEnd-chunkStart > 1 {
			if panelChunk == nil {
				activations = append(activations, a)
				if len(activations) < v41ExpertTileSize(groupEnd-chunkStart) {
					continue
				}
			}
			if c.cause = c.flushDownTile(downTile, a, activations, chunkRows, &chunkStart, &activations); c.cause != nil {
				break recordRows
			}
			continue
		}
		c.noteDispatch(c.current, false)
		d := v41CountPerRowMatMul(c.s.Backend.MatMul(down, a))
		if !c.own(d) || !c.valid(d, c.H) {
			c.cause = errV41ExpertResult
			break
		}
		if c.cause = c.publishDown(d); c.cause != nil {
			break
		}
	}
	if c.cause == nil && c.options != nil && c.options.sums != nil {
		*c.stage = "routed-sum"
		for _, order := range c.options.sums {
			acc := c.s.uploadHostF32([]int{c.H}, make([]float32, c.H), compute.MemoryActivation, "V4.1 routed-sum accumulator")
			if !c.own(acc) || !c.valid(acc, c.H) {
				c.cause = errV41ExpertResult
				break
			}
			v41DeviceAccumulate(c.s.Backend, acc, c.published, order)
			c.sums = append(c.sums, acc)
		}
	}
	if c.cause != nil {
		c.faultRow = c.current
		*c.recordingFailed = true
	}
}

func (c *v41CohortState) projectUntiledGateUp(gate, up compute.Tensor) (compute.Tensor, compute.Tensor, error) {
	x := compute.Tensor{}
	if c.options != nil {
		x = c.uploads[c.options.inputKeys[c.current]]
	}
	if x.Buf() == nil {
		var inputErr error
		if c.input != nil {
			x, inputErr = c.input.gather(c.current, 1, c.borrow)
		} else {
			x = c.s.uploadHostF32([]int{c.H}, c.inputs[c.current], compute.MemoryActivation, "moe expert gate/up activation")
		}
		fresh := c.own(x)
		if inputErr != nil {
			return compute.Tensor{}, compute.Tensor{}, inputErr
		}
		if !fresh || !c.valid(x, c.H) {
			return compute.Tensor{}, compute.Tensor{}, errV41ExpertResult
		}
		if c.options != nil {
			c.uploads[c.options.inputKeys[c.current]] = x
		}
	}
	c.noteDispatch(c.current, true)
	g := v41CountPerRowMatMul(c.s.Backend.MatMul(gate, x))
	if !c.own(g) || !c.valid(g, c.I) {
		return compute.Tensor{}, compute.Tensor{}, errV41ExpertResult
	}
	u := v41CountPerRowMatMul(c.s.Backend.MatMul(up, x))
	if !c.own(u) || !c.valid(u, c.I) {
		return compute.Tensor{}, compute.Tensor{}, errV41ExpertResult
	}
	return g, u, nil
}

func (c *v41CohortState) flushDownTile(downTile *v41ExpertDownTile, a compute.Tensor, activations []compute.Tensor, chunkRows int, chunkStart *int, activationsOut *[]compute.Tensor) error {
	last := c.current
	var panel compute.Tensor
	var err error
	if chunkRows > 0 {
		panel, err = downTile.projectPacked(a, chunkRows, c.I, c.H, c.own, c.valid)
	} else {
		panel, err = downTile.project(activations, c.I, c.H, c.own, c.valid)
	}
	if err != nil {
		return err
	}
	if chunks, ok := c.s.Backend.(compute.V41RoutedDownPanelChunkBackend); c.options.historical() && ok &&
		(c.handoff == nil || c.handoff.canCompleteUnretained(c.count)) && chunks.SupportsV41RoutedDownPanelChunk(panel, 0, last-*chunkStart+1) {
		if !c.panelReadChecked {
			c.panelRead = compute.BindV41DeferredPanelReader(c.deferred)
			c.panelReadChecked = true
		}
		if c.panelRead != nil {
			if !c.usedPublicationChunk {
				c.publicationRows = make([]int, len(c.published))
				for i := range c.publicationRows {
					c.publicationRows[i] = 1
				}
				c.usedPublicationChunk = true
			}
			c.current = *chunkStart
			rows := last - *chunkStart + 1
			p, st, err := chunks.V41RoutedDownPanelChunkDeferred(panel, 0, rows)
			if err := c.recordMany(p, st, c.H, rows, compute.V41DeferredBF16Publish, compute.V41BF16PublishRoutedDown, err); err != nil {
				return err
			}
			c.appendPublication(p, rows)
			c.current, *chunkStart, *activationsOut = last, last+1, activations[:0]
			return nil
		}
	}
	for row := *chunkStart; row <= last; row++ {
		c.current = row
		if rows, ok := c.s.Backend.(compute.V41RoutedDownPanelRowBackend); c.options.historical() && ok && rows.SupportsV41RoutedDownPanelRow(panel, row-*chunkStart) {
			p, st, err := rows.V41RoutedDownPanelRowDeferred(panel, row-*chunkStart)
			if err := c.record(p, st, c.H, compute.V41DeferredBF16Publish, compute.V41BF16PublishRoutedDown, err); err != nil {
				return err
			}
			c.appendPublication(p, 1)
		} else {
			d, err := downTile.row(panel, row-*chunkStart, c.H, c.own, c.valid)
			if err != nil {
				return err
			}
			if err := c.publishDown(d); err != nil {
				return err
			}
		}
	}
	c.current, *chunkStart, *activationsOut = last, last+1, activations[:0]
	return nil
}

func (c *v41CohortState) finishReadback() ([][]float32, error) {
	if len(c.statuses) == 0 {
		c.closeColdDispatch()
		return nil, c.cause
	}
	if c.usedDownTile {
		for i := 1; i < len(c.statuses); i++ {
			for j := i; j > 0 && c.statusRows[j] < c.statusRows[j-1]; j-- {
				c.statuses[j], c.statuses[j-1] = c.statuses[j-1], c.statuses[j]
				c.statusRows[j], c.statusRows[j-1] = c.statusRows[j-1], c.statusRows[j]
			}
		}
	}
	var logicalRows []int
	var logicalKinds []compute.V41DeferredStatusKind
	var verdictOrder []int
	expectedVerdicts := len(c.statuses)
	if c.usedActivationChunk || c.usedPublicationChunk {
		for i, st := range c.statuses {
			n := st.Records
			if n == 0 {
				n = 1
			}
			for j := 0; j < n; j++ {
				logicalRows = append(logicalRows, c.statusRows[i]+j)
				logicalKinds = append(logicalKinds, st.Kind)
				verdictOrder = append(verdictOrder, len(verdictOrder))
			}
		}
		expectedVerdicts = len(verdictOrder)
		for i := 1; i < len(verdictOrder); i++ {
			for j := i; j > 0 && (logicalRows[verdictOrder[j]] < logicalRows[verdictOrder[j-1]] || logicalRows[verdictOrder[j]] == logicalRows[verdictOrder[j-1]] && logicalKinds[verdictOrder[j]] == compute.V41DeferredRoutedSwiGLU && logicalKinds[verdictOrder[j-1]] == compute.V41DeferredBF16Publish); j-- {
				verdictOrder[j], verdictOrder[j-1] = verdictOrder[j-1], verdictOrder[j]
			}
		}
	}
	readRows := c.published
	if c.options != nil && c.options.sums != nil {
		readRows = c.sums
	}
	if c.cause != nil || c.primary != nil {
		readRows = nil
	}
	for _, st := range c.statuses {
		c.consumed[st.Record.Buf()] = true
	}
	var verdicts []error
	var values [][]float32
	var readErr error
	var readResult compute.V41DeferredReadResult
	expectedReadRows := len(readRows)
	readLayout := c.publicationRows
	if c.usedPublicationChunk {
		expectedReadRows = c.count
		if c.cause != nil || c.primary != nil {
			expectedReadRows = 0
			readLayout = nil
		}
	}
	ownedRead := c.options == nil && (c.usedPublicationChunk || len(readRows) >= 2)
	readCount := 0
	func() {
		defer func() {
			if p := recover(); p != nil {
				c.primary, c.cause, c.faultRow, *c.stage = p, nil, c.statusRows[0], "readback"
			}
		}()
		if c.usedPublicationChunk {
			verdicts, readResult, readErr = c.panelRead(c.statuses, readRows, readLayout, c.H)
			readCount = readResult.RowCount()
		} else if ownedRead {
			verdicts, readResult, readErr = compute.ReadV41DeferredResult(c.deferred, c.statuses, readRows)
			readCount = readResult.RowCount()
		} else {
			verdicts, values, readErr = c.deferred.V41ReadDeferred(c.statuses, readRows)
			readCount = len(values)
		}
	}()
	c.closeColdDispatch()
	if readErr != nil {
		c.cause, c.primary, c.faultRow, *c.stage = readErr, nil, c.statusRows[0], "readback"
		return nil, c.cause
	}
	if len(verdicts) != expectedVerdicts || readCount != expectedReadRows {
		if c.cause == nil && c.primary == nil {
			c.cause, c.faultRow, *c.stage = errV41ExpertResult, 0, "readback"
		}
		return nil, c.cause
	}
	if err := c.checkVerdicts(verdicts, verdictOrder, logicalRows, logicalKinds); err != nil {
		return nil, err
	}
	independent := false
	if ownedRead {
		values, independent = readResult.TakeRows()
	}
	return c.validateAndAdoptOutput(values, independent)
}

func (c *v41CohortState) checkVerdicts(verdicts []error, verdictOrder, logicalRows []int, logicalKinds []compute.V41DeferredStatusKind) error {
	for position, verdict := range verdicts {
		row, kind := 0, compute.V41DeferredRoutedSwiGLU
		if c.usedActivationChunk || c.usedPublicationChunk {
			i := verdictOrder[position]
			verdict = verdicts[i]
			row, kind = logicalRows[i], logicalKinds[i]
		} else {
			row, kind = c.statusRows[position], c.statuses[position].Kind
		}
		if verdict == nil || !c.usedDownTile && row > c.faultRow {
			continue
		}
		*c.stage = "activation"
		var activation *compute.V41RoutedSwiGLUFault
		var publication *compute.V41BF16CheckedArithmeticError
		if errors.As(verdict, &activation) {
			name := "gate/up"
			if activation.Stage == compute.V41RoutedSwiGLUStageDownOperand {
				name = "down"
			}
			verdict = v41ExpertOperationErr(c.layer, name, errV41ExpertResult)
		} else if kind == compute.V41DeferredBF16Publish {
			*c.stage = "down"
			if errors.As(verdict, &publication) {
				verdict = v41ExpertOperationErr(c.layer, "down", errV41ExpertResult)
			}
		}
		c.faultRow, c.cause, c.primary = row, verdict, nil
		break
	}
	if c.cause != nil || c.primary != nil {
		return c.cause
	}
	return nil
}

func (c *v41CohortState) validateAndAdoptOutput(values [][]float32, independent bool) ([][]float32, error) {
	result := make([][]float32, len(values))
	for r, row := range values {
		validRow := len(row) == c.H
		if c.options != nil && c.options.sums != nil {
			for _, v := range row {
				validRow = validRow && finite32(v)
			}
		} else {
			validRow = validRow && v41BF16Widened(row)
		}
		if !validRow {
			c.faultRow, *c.stage = r, "readback"
			if c.options != nil && c.options.sums != nil {
				c.faultRow, *c.recordingFailed = c.count, true
				return nil, v41ExpertOperationErr(c.layer, "sum", errV41ExpertResult)
			}
			return nil, errV41ExpertResult
		}
		result[r] = v41CohortHostRow(row, independent)
		if c.options.historical() || c.options.sums == nil {
			c.s.M.v41NoteExpertActivation(1, 0, 16, v41FirstOpened(r, c.opened))
		}
	}
	if c.options != nil && c.options.sums != nil {
		for r := 0; r < c.count; r++ {
			c.s.M.v41NoteExpertActivation(1, 0, 16, v41FirstOpened(r, c.opened))
		}
	}
	if c.handoff != nil {
		if c.usedPublicationChunk {
			if err := c.handoff.completeUnretained(c.count); err != nil {
				c.faultRow, *c.stage, *c.recordingFailed = 0, "readback", true
				return nil, err
			}
			return result, nil
		}
		n, err := c.handoff.adopt(c.published)
		if err != nil {
			c.faultRow, *c.stage, *c.recordingFailed = 0, "readback", true
			return nil, err
		}
		for _, row := range c.published[:n] {
			c.consumed[row.Buf()] = true
		}
	}
	return result, nil
}

func (s *Session) v41RunExpertCohortInputs(deferred compute.V41DeferredStatusBackend, gateW, upW, downW compute.Tensor, inputs [][]float32, weights []float32, limit float32, layer int, stage *string, recordingFailed *bool, options *v41ExpertCohortOptions, handoff *v41RoutedOutputHandoff, input *v41RoutedInputHandoff) (result [][]float32, cause error) {
	H, I, count := s.M.Cfg.HiddenSize, s.M.Cfg.MoEIntermediateSize, len(inputs)
	if handoff != nil && (options != nil || !handoff.owner.live() || handoff.owner.session != s ||
		handoff.owner.layer != layer || handoff.owner.width != H || handoff.owner.inner != I || handoff.owner.limit != limit || len(handoff.rows) != count) {
		return nil, errV41ExpertResult
	}
	if input != nil && (options != nil || !input.valid(s, layer, inputs)) {
		return nil, errV41ExpertResult
	}
	c := newV41CohortState(s, deferred, gateW, upW, downW, inputs, weights, limit, layer, stage, recordingFailed, options, handoff, input)
	defer func() {
		c.releaseAll()
		if c.cause != nil {
			cause, result = c.cause, nil
		}
	}()
	c.recordRows()
	out, err := c.finishReadback()
	c.cause = err
	return out, err
}

// Only the canonical typed read result can authorize this transfer. Legacy
// readers and owned decode paths retain their independent defensive copy.
func v41CohortHostRow(row []float32, independent bool) []float32 {
	if independent {
		return row
	}
	return append([]float32(nil), row...)
}

// The first candidate admits one bounded cold panel. Larger prompts retain the
// historical route; no cache or device tensor survives this grouped layer.
const (
	v41RoutedInputMaxBytes = 30 << 20
	v41RoutedInputMaxRows  = 1536
)

type v41RoutedInputOwner struct {
	session      *Session
	model        *Model
	backend      compute.Backend
	scope        *backendExecutionScope
	layer, width int
	inputs       [][]float32
	packed       []float32
	copies       compute.V41RowLogBackend
	tensor       compute.Tensor
	closed       bool
}

func newV41RoutedInputOwner(s *Session, layer int, inputs [][]float32) *v41RoutedInputOwner {
	return newV41RoutedInputOwnerPacked(s, layer, inputs, nil)
}

func newV41RoutedInputOwnerPacked(s *Session, layer int, inputs [][]float32, packed []float32) *v41RoutedInputOwner {
	if s == nil || s.M == nil || s.Backend == nil || !backendHasComparableIdentity(s.Backend) || s.v41RoutedInputs != nil || s.halClosed || s.halFailure != nil || len(inputs) < 2 || len(inputs) > v41RoutedInputMaxRows || layer < 0 || layer >= s.M.Cfg.NumLayers {
		return nil
	}
	scope := s.backendExecutionScope
	if scope == nil || !scope.live || scope.owner == nil || backendExecutionOwner(s.Backend) != scope.owner {
		return nil
	}
	width := s.M.Cfg.HiddenSize
	if width <= 0 || width > v41RoutedInputMaxBytes/4/len(inputs) {
		return nil
	}
	copies, ok := s.Backend.(compute.V41RowLogBackend)
	if !ok || !copies.V41RowLogAvailable() {
		return nil
	}
	for _, row := range inputs {
		if len(row) != width || !v41BF16Widened(row) {
			return nil
		}
	}
	// The admitted row/byte bound above also bounds this multiplication. Only
	// the exact request-owned row backing is reusable, never equal-valued data.
	if len(packed) != len(inputs)*width {
		packed = nil
	} else {
		for i, row := range inputs {
			if &row[0] != &packed[i*width] {
				packed = nil
				break
			}
		}
	}
	o := &v41RoutedInputOwner{session: s, model: s.M, backend: s.Backend, scope: scope, layer: layer, width: width, inputs: inputs, packed: packed, copies: copies}
	s.v41RoutedInputs = o
	return o
}

func (o *v41RoutedInputOwner) live() bool {
	return o != nil && !o.closed && o.session.v41RoutedInputs == o && o.session.M == o.model && o.session.Backend == o.backend && o.session.backendExecutionScope == o.scope && o.scope.live && !o.session.halClosed && o.session.halFailure == nil && o.model.Cfg.HiddenSize == o.width
}
func (o *v41RoutedInputOwner) owns(buf compute.Buffer) bool {
	return o != nil && buf != nil && o.tensor.Buf() == buf
}

type v41RoutedInputHandoff struct {
	owner *v41RoutedInputOwner
	rows  []v41ExpertRow
}

func (o *v41RoutedInputOwner) handoff(rows []v41ExpertRow) *v41RoutedInputHandoff {
	if o == nil {
		return nil
	}
	return &v41RoutedInputHandoff{owner: o, rows: rows}
}
func (h *v41RoutedInputHandoff) valid(s *Session, layer int, inputs [][]float32) bool {
	if h == nil || !h.owner.live() || h.owner.session != s || h.owner.layer != layer || len(h.rows) != len(inputs) {
		return false
	}
	for i, row := range h.rows {
		if row.Token < 0 || row.Token >= len(h.owner.inputs) || len(inputs[i]) != h.owner.width || &inputs[i][0] != &h.owner.inputs[row.Token][0] {
			return false
		}
	}
	return true
}

// claim excludes weight/output aliases before ownership moves to the layer.
// The gather allocation belongs to the calling row even on a selected error.
func (h *v41RoutedInputHandoff) gather(first, count int, claim func(compute.Tensor) bool) (compute.Tensor, error) {
	o := h.owner
	if !o.live() || first < 0 || count <= 0 || first > len(h.rows)-count {
		return compute.Tensor{}, errV41ExpertResult
	}
	if o.tensor.Buf() == nil {
		packed := o.packed
		if packed == nil {
			packed = make([]float32, len(o.inputs)*o.width)
			for i, row := range o.inputs {
				copy(packed[i*o.width:(i+1)*o.width], row)
			}
		}
		t := o.session.uploadHostF32([]int{len(o.inputs), o.width}, packed, compute.MemoryActivation, "V4.1 layer routed input")
		if !claim(t) {
			return compute.Tensor{}, errV41ExpertResult
		}
		o.tensor = t
		if t.Dtype != compute.F32 || t.Layout != compute.RowMajor || t.Quant != nil || len(t.Shape) != 2 || t.Shape[0] != len(o.inputs) || t.Shape[1] != o.width {
			return compute.Tensor{}, errV41ExpertResult
		}
	}
	spans := make([]compute.V41RowSpan, count)
	for i, row := range h.rows[first : first+count] {
		spans[i] = compute.V41RowSpan{Src: o.tensor, Row: row.Token, Rows: 1}
	}
	x, err := o.copies.V41RowLogGather(spans, o.width)
	if err != nil {
		return x, err
	}
	if len(x.Shape) != 2 || x.Shape[0] != count || x.Shape[1] != o.width {
		return x, errV41ExpertResult
	}
	x.Shape = []int{count * o.width}
	return x, nil
}

// Detach before invoking backend code. A single buffer needs one release even
// when Free panics; selected retirement and normal layer finish are idempotent.
func (o *v41RoutedInputOwner) release() (cleanup v41RoutedOutputCleanup) {
	if o == nil || o.closed {
		return cleanup
	}
	o.closed = true
	if o.session.v41RoutedInputs == o {
		o.session.v41RoutedInputs = nil
	}
	t := o.tensor
	o.tensor, o.inputs, o.packed = compute.Tensor{}, nil, nil
	if t.Buf() == nil {
		return cleanup
	}
	complete := false
	defer func() {
		p := recover()
		if !complete {
			cleanup = v41RoutedOutputCleanup{value: p, present: true}
			// Goexit cannot return the cleanup receipt to finish/drain.
			// The detached owner must retire while unwinding instead.
			if p == nil {
				if o.session.halFailure == nil {
					o.session.halFailure = &BackendForwardOperationError{Backend: o.backend.Name(), Forward: ForwardPathKind("deepseek41"), Path: "v41-routed-input", Layer: o.layer, Stage: "cleanup", Cause: errors.New("model: incomplete routed input release")}
				}
				func() { defer func() { o.session.halClosed = true; _ = recover() }(); o.session.closeBackendOwned() }()
			}
		}
	}()
	o.backend.Free(t)
	complete = true
	return cleanup
}

func (o *v41RoutedInputOwner) finish(err *error, completed *bool) {
	primary := recover()
	cleanup := o.release()
	if cleanup.present || !*completed {
		cause := *err
		known := true
		if cause == nil {
			if primary != nil {
				cause = v41RoutedCohortUnknownPanic(primary)
			} else if cleanup.present {
				cause, known = v41RoutedCohortPanicCause(cleanup.value)
				if !known {
					cause = v41RoutedCohortUnknownPanic(cleanup.value)
				}
			} else {
				cause = errors.New("model: incomplete routed input owner")
			}
		}
		if o.session.halFailure == nil {
			o.session.halFailure = &BackendForwardOperationError{Backend: o.backend.Name(), Forward: ForwardPathKind("deepseek41"), Path: "v41-routed-input", Layer: o.layer, Stage: "cleanup", Cause: cause}
		}
		func() { defer func() { o.session.halClosed = true; _ = recover() }(); o.session.closeBackendOwned() }()
		if primary != nil {
			panic(primary)
		}
		if *err == nil {
			if cleanup.present && !known {
				panic(cleanup.value)
			}
			*err = o.session.halFailure
		}
	}
	if primary != nil {
		panic(primary)
	}
}
