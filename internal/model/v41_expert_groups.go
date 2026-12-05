package model

import (
	"fmt"
	"os"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

// v41_expert_groups.go -- bounded grouped execution of the V4.1 prefill MoE
// contraction (#13304).
//
// The historical contraction is TOKEN-MAJOR: for each token, for each routed
// pick, it materializes that expert's w1/w3/w2 triple, contracts the token's
// rmsnorm row through it, weights the result, and moves to the next pick. The
// #13296 layer-scoped f32 cache defers the fault of a repeated (expert,
// projection) only while the interleaved working set fits its bound; under the
// production prefill regime (distinct prompt tokens routing a broad expert union
// whose f32 expansion exceeds the resident bound) token-major order evicts an
// expert the NEXT token routes again, so the panel re-faults the same slabs and
// the resident hit fraction the #13294 first-token seam steers by collapses.
//
// The bounded fix here is NOT a larger cache (that is the #13288 uncharged-f32
// failure mode) and NOT a transient union pre-fault (that materializes the whole
// union at once). It is a GROUPING of the panel's picks by expert:
//
//  1. Build stable (expert, token, original-pick-slot) groups for one bounded
//     panel of tokens. Rows within a group are retained in (token, slot)
//     ascending order, so the replay is deterministic.
//  2. Materialize ONE expert triple, contract every row assigned to it, release
//     it before the next expert. Peak retained expert materialization is one
//     triple, never the panel's union.
//  3. Replay the per-token weighted sums into each token's row in ORIGINAL slot
//     order using the pick's own weight, so the arithmetic is byte-identical to
//     the token-major stream (duplicate experts and repeated routes apply their
//     weight exactly once per pick).
//
// The output is keyed by (token, slot), never by expert, so two picks that route
// the same expert remain two independent contributions -- grouping reorders the
// READS, it never merges a token's arithmetic.

// v41ExpertRow is one routed pick's assignment inside a group: the token whose
// rmsnorm row the expert contracts and the pick's original slot index, which the
// replay uses to apply the pick's own weight in the token's original slot order.
type v41ExpertRow struct {
	Token int
	Slot  int
}

// v41ExpertGroup is one expert's assigned rows in first-touch order. The expert
// is materialized once for the group and released before the next group.
type v41ExpertGroup struct {
	Expert int
	Rows   []v41ExpertRow
}

// v41PlanExpertGroups builds the stable expert-major grouping of a bounded
// panel's routed picks. `picks[t][k]` is token t's k-th pick in original slot
// order. The returned groups are ordered by FIRST TOUCH (the order the token-major
// loop first reaches each expert), so the grouped plan makes the same first
// materialization decision the token-major stream would; within a group rows are
// (token, slot) ascending.
//
// Purity: the planner reads picks and allocates only the grouping arrays; it
// materializes nothing and mutates no model state, so the caller controls the
// bounded allocation exactly. An empty panel or empty per-token pick set yields
// no groups, so the seam is inert off the multi-token path.
func v41PlanExpertGroups(picks [][]routePick) []v41ExpertGroup {
	total := 0
	for _, perToken := range picks {
		total += len(perToken)
	}
	if total == 0 {
		return nil
	}
	// Ordinary V4.1 has at most this many distinct experts, independent of
	// prompt length. Synthetic wider IDs still grow through append/the map.
	groupCapacity := min(total, V41RouterExperts)
	groups := make([]v41ExpertGroup, 0, groupCapacity)
	index := make(map[int]int, groupCapacity)
	for _, perToken := range picks {
		for _, pick := range perToken {
			if index[pick.expert] == 0 {
				groups = append(groups, v41ExpertGroup{Expert: pick.expert})
			}
			index[pick.expert]++
		}
	}
	// The whole plan has one synchronous owner. Count first so its rows need
	// one exact backing allocation, without per-expert append growth/copies.
	// Cap each view at its boundary: appending must never overwrite a peer.
	rows := make([]v41ExpertRow, total)
	offset := 0
	for gi := range groups {
		expert := groups[gi].Expert
		end := offset + index[expert]
		groups[gi].Rows = rows[offset:offset:end]
		offset = end
		index[expert] = gi // Counts are consumed; reuse the map for lookup.
	}
	for tok, perToken := range picks {
		for slot, pick := range perToken {
			gi := index[pick.expert]
			groups[gi].Rows = append(groups[gi].Rows, v41ExpertRow{Token: tok, Slot: slot})
		}
	}
	// Rows are appended in token-major then slot order, so each group is already
	// (token, slot) ascending; assert the invariant cheaply by construction rather
	// than sorting (the append order IS the sort order).
	return groups
}

// v41ForceTokenMajor, when true, disables the #13304 grouped contraction so a
// test can drive the historical token-major stream on the SAME model and compare
// the two paths' outputs. It is never set in production (the zero value keeps the
// grouped path on for multi-token panels) and exists only so the equivalence
// witness can assert the grouping is output-identical, not merely
// oracle-consistent.
var v41ForceTokenMajor bool

// v41TestLayerCacheBudgetOverride, when >0, replaces the layer-scoped expert
// cache budget a test's forward allocates. It lets the thrash witness shrink the
// cache below the panel's routed union so the token-major path's dependency on
// cache capacity is exercised at real reduced geometry (where the 810 MiB
// production default would hold the whole union and mask the difference). The
// zero value keeps the production budget; no non-test path sets it.
var v41TestLayerCacheBudgetOverride int64

// Full V4.1 extends this owner with weighted BF16 row outputs and ascending-ID
// accumulation. The historical unweighted/slot-order description below applies
// to reduced compatibility only; first-touch materialization is shared by both.
// v41ContractRoutedGrouped is the #13304 expert-major routed contraction for a
// multi-token panel. It plans stable expert groups over `perTokenPicks`, then for
// each group materializes the expert triple ONCE through the same
// v41ExpertTripleInto the token-major path uses (so residency, tier faults and
// the #13296 layer cache are shared, not forked), contracts every assigned row
// read-only through v41SwiGLU, and stores the row's UNWEIGHTED output keyed by
// (token, slot). After every group has been released it replays the per-token
// weighted sums in ORIGINAL SLOT ORDER, so the float accumulation order is
// byte-identical to the token-major loop (grouping reorders the READS, never a
// token's arithmetic). `out[t]` receives token t's routed sum.
//
// #13511: before falling back to the host triple, each row is offered to the
// session's optional device gate/up seam (st.expertGateUp) exactly as the
// token-major arm does (#13358). The engine choice is per (expert, encoding), so
// it is uniform across a group, but the gate/up MatMul consumes the ROW's own
// rmsnorm input, so the seam is invoked per row. A handled row keeps the gate/up
// f32 weights off the host and runs the down contraction over the device-produced
// intermediate; a declined row falls through to the historical host triple
// byte-for-byte. A nil `st` (Model.Forward, or no device backend) leaves the
// whole panel byte-identical to the pre-#13511 grouped path.
//
// The per-contraction telemetry (#13299) is noted once per contracted row exactly
// as the token-major loop noted it per pick, so the fault/dequant-vs-contraction
// attribution is unchanged in bucket counts. Any materialization error aborts
// before the weighted replay, so a partial panel never reaches `out`.
func (m *Model) v41ContractRoutedGrouped(l int, xnByToken [][]float32, perTokenPicks [][]routePick, scratch *v41ProjScratch, cfg Config, out [][]float32, st *v41ForwardState) error {
	// Preserve direct callers' eager output initialization, including partial
	// output and short-table panic behavior on errors.
	return m.v41ContractRoutedGroupedInto(l, xnByToken, perTokenPicks, scratch, cfg, out, st, false, nil)
}

// v41ContractRoutedGroupedFresh owns its exact-length output table and exposes
// it only on success. No callback or observer receives this table. Full-mode
// replay replaces each row with the existing sum result, so an eager H-wide
// zero row would be dead storage. Reduced mode still needs its zero accumulator.
func (m *Model) v41ContractRoutedGroupedFresh(l int, xnByToken [][]float32, perTokenPicks [][]routePick, scratch *v41ProjScratch, cfg Config, st *v41ForwardState) ([][]float32, error) {
	return m.v41ContractRoutedGroupedFreshPacked(l, xnByToken, perTokenPicks, scratch, cfg, st, nil)
}

func (m *Model) v41ContractRoutedGroupedFreshPacked(l int, xnByToken [][]float32, perTokenPicks [][]routePick, scratch *v41ProjScratch, cfg Config, st *v41ForwardState, packed []float32) ([][]float32, error) {
	out := make([][]float32, len(perTokenPicks))
	if err := m.v41ContractRoutedGroupedInto(l, xnByToken, perTokenPicks, scratch, cfg, out, st, true, packed); err != nil {
		return nil, err
	}
	return out, nil
}

func (m *Model) v41ContractRoutedGroupedInto(l int, xnByToken [][]float32, perTokenPicks [][]routePick, scratch *v41ProjScratch, cfg Config, out [][]float32, st *v41ForwardState, freshOutput bool, packed []float32) (err error) {
	H := cfg.HiddenSize
	full, err := v41ForwardGeometry(cfg)
	if err != nil {
		return err
	}
	completed := false
	var resident *v41RoutedOutputOwner
	if freshOutput && full && st != nil && st.callbackOwner != nil && st.callbackOwner.M == m &&
		cfg.MoEIntermediateSize == m.Cfg.MoEIntermediateSize && float32(cfg.SwigluLimit) == float32(m.Cfg.SwigluLimit) {
		resident = scratch.routedOutputOwner(st.callbackOwner, l, H, perTokenPicks)
		if resident != nil {
			defer resident.finish(&err, &completed)
		}
	}
	if full && st != nil && st.callbackOwner != nil && st.callbackOwner.M == m && cfg.HiddenSize == m.Cfg.HiddenSize && !v41PrefillExpertPanelOptedIn() {
		if inputs := newV41RoutedInputOwnerPacked(st.callbackOwner, l, xnByToken, packed); inputs != nil {
			defer inputs.finish(&err, &completed)
		}
	}
	err = m.v41ContractRoutedGroupedOwned(l, xnByToken, perTokenPicks, scratch, cfg, out, st, freshOutput, full, resident)
	completed = true
	return err
}

func (m *Model) v41ContractCohortGroup(l int, stem string, groupRows []v41ExpertRow, xnByToken [][]float32, perTokenPicks [][]routePick, unweighted [][][]float32, H int, st *v41ForwardState, resident *v41RoutedOutputOwner, cohortInputs *[][]float32) (bool, error) {
	union := v41GroupedUnionEnvOn() && v41UnionCohortAdmitted()
	cohortHandled := false
	for first := 0; first < len(groupRows); {
		last := min(first+v41ExpertCohortRows, len(groupRows))
		if len(groupRows)-last == 1 {
			last--
		}
		if *cohortInputs == nil {
			*cohortInputs = make([][]float32, v41ExpertCohortRows)
		}
		inputs := (*cohortInputs)[: last-first : last-first]
		weights := make([]float32, last-first)
		for p, row := range groupRows[first:last] {
			inputs[p] = xnByToken[row.Token]
			weights[p] = perTokenPicks[row.Token][row.Slot].weight
		}
		var rows [][]float32
		var outcome v41RoutedExpertOutcome
		var cause error
		if union {
			rows, outcome, cause = st.callbackOwner.v41RoutedExpertCohortPrefillUnion(l, stem, inputs, weights)
		} else {
			rows, outcome, cause = st.callbackOwner.v41RoutedExpertCohortInputs(l, stem, inputs, weights, resident.handoff(groupRows[first:last]), st.callbackOwner.v41RoutedInputs.handoff(groupRows[first:last]))
		}
		if outcome == v41RoutedExpertDeclined && !cohortHandled {
			break
		}
		if outcome != v41RoutedExpertHandled || cause != nil || len(rows) != len(inputs) {
			if cause == nil {
				cause = v41ExpertOperationErr(l, "gate/up", errV41ExpertResult)
			}
			return false, cause
		}
		for p, row := range groupRows[first:last] {
			if len(rows[p]) != H {
				return false, v41ExpertOperationErr(l, "down", errV41ExpertResult)
			}
			unweighted[row.Token][row.Slot] = rows[p]
			m.v41NoteExpertContraction()
		}
		cohortHandled, first = true, last
	}
	return cohortHandled, nil
}

func (m *Model) v41ContractRoutedPanelGroup(l int, stem string, groupRows []v41ExpertRow, xnByToken [][]float32, perTokenPicks [][]routePick, unweighted [][][]float32, H int, st *v41ForwardState) (bool, error) {
	panelHandled := false
	for first := 0; first < len(groupRows); {
		last := min(first+compute.V41RoutedIDMaxPicks, len(groupRows))
		if len(groupRows)-last == 1 {
			last--
		}
		inputs := make([][]float32, last-first)
		weights := make([]float32, last-first)
		for p, row := range groupRows[first:last] {
			inputs[p] = xnByToken[row.Token]
			weights[p] = perTokenPicks[row.Token][row.Slot].weight
		}
		rows, outcome, cause := st.callbackOwner.v41RoutedExpertPanel(l, stem, inputs, weights, st.gatherOps.bf16PublishFunc())
		switch outcome {
		case v41RoutedExpertHandled:
			if cause != nil || len(rows) != len(inputs) {
				return false, v41ExpertOperationErr(l, "down", errV41ExpertResult)
			}
			panelHandled = true
			for p, row := range groupRows[first:last] {
				if len(rows[p]) != H {
					return false, v41ExpertOperationErr(l, "down", errV41ExpertResult)
				}
				unweighted[row.Token][row.Slot] = rows[p]
				m.v41NoteExpertContraction()
			}
			first = last
		case v41RoutedExpertError:
			if cause == nil {
				cause = v41ExpertOperationErr(l, "gate/up", errV41ExpertResult)
			}
			return false, cause
		case v41RoutedExpertDeclined:
			if panelHandled {
				return false, v41ExpertOperationErr(l, "gate/up", errV41ExpertResult)
			}
			first = len(groupRows)
		default:
			return false, v41ExpertOperationErr(l, "gate/up", errV41ExpertResult)
		}
	}
	return panelHandled, nil
}

func (m *Model) v41ContractPrefillPanelGroup(l int, stem string, groupRows []v41ExpertRow, xnByToken [][]float32, perTokenPicks [][]routePick, unweighted [][][]float32, H int, st *v41ForwardState) (bool, error) {
	panelHandled := false
	for first := 0; ; {
		last, done := v41NextPrefillExpertPanelChunk(groupRows, first, compute.V41PrefillExpertPanelMaxRows)
		if done {
			break
		}
		inputs := make([][]float32, last-first)
		weights := make([]float32, last-first)
		for p, row := range groupRows[first:last] {
			inputs[p] = xnByToken[row.Token]
			weights[p] = perTokenPicks[row.Token][row.Slot].weight
		}
		rows, outcome, cause := st.expertPanel(l, stem, groupRows[first:last], inputs, weights)
		switch outcome {
		case v41PanelHandled:
			if cause != nil || len(rows) != last-first {
				return false, v41ExpertOperationErr(l, "down", errV41ExpertResult)
			}
			panelHandled = true
			for p, row := range groupRows[first:last] {
				if len(rows[p]) != H {
					return false, v41ExpertOperationErr(l, "down", errV41ExpertResult)
				}
				unweighted[row.Token][row.Slot] = rows[p]
				m.v41NoteExpertContraction()
			}
			first = last
		case v41PanelError:
			if cause == nil {
				cause = v41ExpertOperationErr(l, "gate/up", errV41ExpertResult)
			}
			return false, cause
		case v41PanelDeclined:
			if panelHandled {
				return false, v41ExpertOperationErr(l, "gate/up", errV41ExpertResult)
			}
			first = len(groupRows)
		default:
			return false, v41ExpertOperationErr(l, "gate/up", errV41ExpertResult)
		}
	}
	return panelHandled, nil
}

func (m *Model) v41ContractReducedExpertRow(l int, stem string, xn []float32, H, I int, cfg Config, st *v41ForwardState, hostDown func() ([]float32, error), hostTriple func() ([]float32, []float32, []float32, error)) ([]float32, error) {
	noteContraction := func(open int64) {
		if open != 0 {
			m.v41NoteExpertContractionNanos(m.v41NowNanos() - open)
		} else {
			m.v41NoteExpertContraction()
		}
	}
	if st != nil && st.expertGateUp != nil {
		h, outcome, gerr := st.expertGateUp(l, stem, xn)
		switch outcome {
		case v41GateUpDeclined:
		case v41GateUpError:
			return nil, v41StageErr(v41StageMoE, l, gerr)
		case v41GateUpHandled:
			if st.expertDown != nil {
				yd, dOutcome, derr := st.expertDown(l, stem, h)
				switch dOutcome {
				case v41DownDeclined:
				case v41DownError:
					return nil, v41StageErr(v41StageMoE, l, derr)
				case v41DownHandled:
					noteContraction(m.v41NowNanos())
					return yd, nil
				}
			}
			wd, err := hostDown()
			if err != nil {
				return nil, err
			}
			open := m.v41NowNanos()
			y := matRows(wd, h, H, I)
			noteContraction(open)
			return y, nil
		}
	}
	w1, w3, w2, err := hostTriple()
	if err != nil {
		return nil, err
	}
	open := m.v41NowNanos()
	y := v41SwiGLUParallel(w1, w3, w2, xn, I, H, cfg)
	noteContraction(open)
	return y, nil
}

func v41ReplayGroupedOutputs(l int, perTokenPicks [][]routePick, unweighted [][][]float32, out [][]float32, H int, full bool, scratch *v41ProjScratch, resident *v41RoutedOutputOwner) error {
	if full && resident.sumReadbackEnabled() {
		return resident.sumReadbackGroups(perTokenPicks, unweighted, out)
	}
	for t, picks := range perTokenPicks {
		if full {
			var values []float32
			var cause error
			if resident != nil {
				values, cause = resident.sum(t, picks, unweighted[t])
				if cause == nil && len(values) != H {
					cause = v41ExpertOperationErr(l, "sum", errV41DeviceSumResult)
				}
			} else {
				values, cause = v41FullRoutedSumWith(l, picks, unweighted[t], H, scratch.routedSumFunc())
			}
			if cause != nil {
				return cause
			}
			out[t] = values
			continue
		}
		dst := out[t]
		for slot, pick := range picks {
			y := unweighted[t][slot]
			if y == nil {
				return fmt.Errorf("v41 grouped contraction: pick (token=%d,slot=%d,expert=%d) was not materialized",
					t, slot, pick.expert)
			}
			for i := range dst {
				dst[i] += pick.weight * y[i]
			}
		}
	}
	return nil
}

func (m *Model) v41ContractRoutedGroupedOwned(l int, xnByToken [][]float32, perTokenPicks [][]routePick, scratch *v41ProjScratch, cfg Config, out [][]float32, st *v41ForwardState, freshOutput, full bool, resident *v41RoutedOutputOwner) error {
	H, I := cfg.HiddenSize, cfg.MoEIntermediateSize
	groups := v41PlanExpertGroups(perTokenPicks)
	if !freshOutput || !full || H <= 0 {
		for t := range perTokenPicks {
			out[t] = make([]float32, H)
		}
	}
	unweighted := make([][][]float32, len(perTokenPicks))
	slots := 0
	for _, group := range groups {
		slots += len(group.Rows)
	}
	outputs := make([][]float32, slots)
	at := 0
	for t, picks := range perTokenPicks {
		end := at + len(picks)
		unweighted[t] = outputs[at:end:end]
		at = end
	}
	var cohortInputs [][]float32
	for _, g := range groups {
		stem := "ffn.experts." + itoa(g.Expert)
		var (
			w1, w3, w2  []float32
			tripleReady bool
			downReady   bool
		)
		hostDown := func() ([]float32, error) {
			if !downReady {
				var err error
				w2, err = m.hostExpertDown(l, stem, scratch)
				if err != nil {
					return nil, err
				}
				downReady = true
			}
			return w2, nil
		}
		hostTriple := func() ([]float32, []float32, []float32, error) {
			if !tripleReady {
				var cause error
				w1, w3, w2, cause = m.v41GroupedHostTripleInto(l, stem, scratch)
				if cause != nil {
					return nil, nil, nil, cause
				}
				tripleReady = true
			}
			return w1, w3, w2, nil
		}
		if full && st != nil && st.callbackOwner != nil && !v41PrefillExpertPanelOptedIn() {
			handled, err := m.v41ContractCohortGroup(l, stem, g.Rows, xnByToken, perTokenPicks, unweighted, H, st, resident, &cohortInputs)
			if err != nil {
				return err
			}
			if handled {
				continue
			}
		}
		if full && st != nil && st.callbackOwner != nil {
			handled, err := m.v41ContractRoutedPanelGroup(l, stem, g.Rows, xnByToken, perTokenPicks, unweighted, H, st)
			if err != nil {
				return err
			}
			if handled {
				continue
			}
		}
		if full && st != nil && st.callbackOwner != nil && st.expertPanel != nil {
			handled, err := m.v41ContractPrefillPanelGroup(l, stem, g.Rows, xnByToken, perTokenPicks, unweighted, H, st)
			if err != nil {
				return err
			}
			if handled {
				continue
			}
		}
		if full {
			handled, cause := m.v41ContractHostExpertGroup(l, stem, g.Rows, xnByToken, perTokenPicks, unweighted, cfg, st, hostTriple, hostDown, scratch)
			if cause != nil {
				return cause
			}
			if handled {
				continue
			}
		}
		for _, row := range g.Rows {
			xn := xnByToken[row.Token]
			if full {
				var routedExpert v41RoutedExpertFunc
				var gateUp v41ExpertGateUpFunc
				var down v41ExpertDownFunc
				var publish v41BF16BoundaryFunc
				if st != nil {
					routedExpert, gateUp, down = st.routedExpert, st.expertGateUp, st.expertDown
					publish = st.gatherOps.bf16PublishFunc()
				}
				output, cause := m.v41FullRoutedExpertPublished(l, stem, xn, perTokenPicks[row.Token][row.Slot].weight, cfg, routedExpert, gateUp, down,
					hostTriple, hostDown, true, publish)
				if cause != nil {
					return cause
				}
				unweighted[row.Token][row.Slot] = output
				continue
			}
			y, err := m.v41ContractReducedExpertRow(l, stem, xn, H, I, cfg, st, hostDown, hostTriple)
			if err != nil {
				return err
			}
			unweighted[row.Token][row.Slot] = y
		}
	}
	return v41ReplayGroupedOutputs(l, perTokenPicks, unweighted, out, H, full, scratch, resident)
}

// v41HostExpertPrefetchEnv explicitly opts in to overlapping raw checkpoint
// slabs for grouped host prefill. Job-count admission is not a byte/RSS budget:
// deployment memory planning must separately cover the admitted artifact's raw
// strides and concurrent requests. Unset/other values keep serial demand reads.
const v41HostExpertPrefetchEnv = "FAK_V41_HOST_EXPERT_PREFETCH"

// v41GroupedHostTripleInto overlaps the ordinary unmapped checkpoint reads only
// after a grouped row actually selects its host triple. Device-only groups never
// enter here. Metadata screening neither dequantizes nor changes cache recency.
func (m *Model) v41GroupedHostTripleInto(l int, stem string, scratch *v41ProjScratch) ([]float32, []float32, []float32, error) {
	if os.Getenv(v41HostExpertPrefetchEnv) != "1" || m.expertCheckpoint == nil || scratch == nil {
		return m.v41ExpertTripleInto(l, stem, scratch, false)
	}
	names := m.v41ExpertStemNames(l, stem)
	var misses [3]string
	n := 0
	for i, name := range names {
		if _, cached := scratch.layerExperts[name]; cached {
			continue
		}
		// residentShape covers all resident matrix stores without expanding
		// quant weights. Manifest presence also excludes malformed/non-2D
		// entries, preserving their original first-resolution behavior.
		if _, present := m.manifest[name]; present {
			continue
		}
		if _, _, resident := m.residentShape(name); resident {
			continue
		}
		if m.expertCheckpoint.Has(name) {
			misses[i] = name
			n++
		}
	}
	if n < 2 {
		return m.v41ExpertTripleInto(l, stem, scratch, false)
	}
	fault, join := m.expertCheckpoint.prefetchDemandJoined(misses)
	defer join()
	return m.v41ExpertTripleIntoFault(l, stem, scratch, false, fault)
}
