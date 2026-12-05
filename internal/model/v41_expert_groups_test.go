package model

import (
	"errors"
	"math"
	"os"
	"reflect"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

type v41ExpertPanelRecorder struct {
	*v41RoutedIDTestBackend
	panels         int
	panelPicks     []int
	panelSlots     [][]int
	panelWeights   [][]float32
	panelInputs    [][]float32
	injectVerdict  error
	poisonReadback bool
	borrowed       []float32
	poisons        int
}

func newV41ExpertPanelRecorder() *v41ExpertPanelRecorder {
	b := newV41RoutedIDTestBackend()
	b.verdictFailure = map[float32]error{}
	return &v41ExpertPanelRecorder{v41RoutedIDTestBackend: b}
}

func (b *v41ExpertPanelRecorder) V41RoutedIDs(slots []int, weights []float32, order []int) (compute.Tensor, error) {
	if b.poisonReadback && b.borrowed != nil {
		for i := range b.borrowed {
			b.borrowed[i] = float32(math.Inf(1))
		}
		b.borrowed = nil
		b.poisons++
	}
	b.panelPicks = append(b.panelPicks, len(slots))
	b.panelSlots = append(b.panelSlots, append([]int(nil), slots...))
	b.panelWeights = append(b.panelWeights, append([]float32(nil), weights...))
	if b.injectVerdict != nil && len(weights) > 0 {
		b.verdictFailure[weights[0]] = b.injectVerdict
	}
	return b.v41RoutedIDTestBackend.V41RoutedIDs(slots, weights, order)
}

func (b *v41ExpertPanelRecorder) V41MatVecID(weights []compute.Tensor, ids compute.Tensor, picks int, x compute.Tensor) (compute.Tensor, error) {
	if b.idCalls["matvec"]%3 == 0 {
		b.panelInputs = append(b.panelInputs, append([]float32(nil), b.Backend.Read(x)...))
	}
	return b.v41RoutedIDTestBackend.V41MatVecID(weights, ids, picks, x)
}

func (b *v41ExpertPanelRecorder) V41ReadDeferred(statuses []compute.V41DeferredStatus, rows []compute.Tensor) ([]error, [][]float32, error) {
	if len(statuses) == 2 && statuses[0].Records > 0 && len(rows) == 1 {
		b.panels++
	}
	verdicts, values, err := b.v41RoutedIDTestBackend.V41ReadDeferred(statuses, rows)
	if err == nil && b.poisonReadback && len(values) == 1 {
		b.borrowed = values[0]
	}
	return verdicts, values, err
}

type v41IDWithoutDeferredBackend struct {
	compute.Backend
	idCalls int
}

func (b *v41IDWithoutDeferredBackend) Caps() compute.Caps {
	caps := b.Backend.Caps()
	caps.DeviceMemory = true
	return caps
}

func (b *v41IDWithoutDeferredBackend) V41RoutedIDAvailable() bool { return true }
func (b *v41IDWithoutDeferredBackend) SupportsV41RoutedIDWeight(compute.Dtype) bool {
	return true
}
func (b *v41IDWithoutDeferredBackend) V41RoutedIDs([]int, []float32, []int) (compute.Tensor, error) {
	b.idCalls++
	return compute.Tensor{}, errors.New("unexpected routed-ID dispatch")
}
func (b *v41IDWithoutDeferredBackend) V41MatVecID([]compute.Tensor, compute.Tensor, int, compute.Tensor) (compute.Tensor, error) {
	b.idCalls++
	return compute.Tensor{}, errors.New("unexpected routed-ID dispatch")
}
func (b *v41IDWithoutDeferredBackend) V41RoutedSwiGLUIDDeferred(compute.Tensor, compute.Tensor, compute.Tensor, int, float32) (compute.Tensor, compute.V41DeferredStatus, error) {
	b.idCalls++
	return compute.Tensor{}, compute.V41DeferredStatus{}, errors.New("unexpected routed-ID dispatch")
}
func (b *v41IDWithoutDeferredBackend) V41RoutedPublishSumDeferred(compute.Tensor, compute.Tensor, int, uint32) (compute.Tensor, compute.V41DeferredStatus, error) {
	b.idCalls++
	return compute.Tensor{}, compute.V41DeferredStatus{}, errors.New("unexpected routed-ID dispatch")
}

func v41GroupPicks(tokens, experts, perToken int) [][]routePick {
	out := make([][]routePick, tokens)
	for t := 0; t < tokens; t++ {
		picks := make([]routePick, perToken)
		for k := 0; k < perToken; k++ {
			e := (t*perToken + k) % experts
			picks[k] = routePick{expert: e, weight: 0.5 + float32((t+k)%3)*0.25}
		}
		out[t] = picks
	}
	return out
}

func TestV41ExpertGroupsReadsEachDistinctOnce(t *testing.T) {
	const (
		tokens   = 8
		experts  = 4
		perToken = 3
	)
	picks := v41GroupPicks(tokens, experts, perToken)

	plan := v41PlanExpertGroups(picks)
	if len(plan) != experts {
		t.Fatalf("panel grouped %d experts, want %d (each distinct routed expert materialized once)", len(plan), experts)
	}

	seen := make(map[[2]int]bool)
	rows := 0
	for _, g := range plan {
		if g.Expert < 0 || g.Expert >= experts {
			t.Fatalf("group expert %d outside the declared pool [0,%d)", g.Expert, experts)
		}
		for _, r := range g.Rows {
			key := [2]int{r.Token, r.Slot}
			if seen[key] {
				t.Fatalf("pick (token=%d,slot=%d) grouped twice", r.Token, r.Slot)
			}
			seen[key] = true
			rows++
			if want := picks[r.Token][r.Slot].expert; want != g.Expert {
				t.Fatalf("row (token=%d,slot=%d) grouped under expert %d, want %d", r.Token, r.Slot, g.Expert, want)
			}
		}
	}
	if rows != tokens*perToken {
		t.Fatalf("plan covers %d rows, want %d (every pick exactly once)", rows, tokens*perToken)
	}

	for _, g := range plan {
		for i := 1; i < len(g.Rows); i++ {
			a, b := g.Rows[i-1], g.Rows[i]
			if a.Token > b.Token || (a.Token == b.Token && a.Slot >= b.Slot) {
				t.Fatalf("group expert %d rows out of stable order at %d: (%d,%d) then (%d,%d)",
					g.Expert, i, a.Token, a.Slot, b.Token, b.Slot)
			}
		}
	}
}

func TestV41ExpertGroupsMatchTokenMajorReference(t *testing.T) {
	const (
		tokens   = 8
		experts  = 4
		perToken = 3
		H        = 8
	)
	picks := v41GroupPicks(tokens, experts, perToken)

	expertOut := make([][]float32, experts)
	for e := range expertOut {
		v := make([]float32, H)
		for i := range v {
			v[i] = float32(e+1) * 0.125 * float32(i+1)
		}
		expertOut[e] = v
	}

	ref := make([][]float32, tokens)
	for t := range ref {
		ref[t] = make([]float32, H)
	}
	contract := 0
	for t := 0; t < tokens; t++ {
		for _, p := range picks[t] {
			contract++
			y := expertOut[p.expert]
			for i := 0; i < H; i++ {
				ref[t][i] += p.weight * y[i]
			}
		}
	}
	_ = contract

	plan := v41PlanExpertGroups(picks)
	got := make([][]float32, tokens)
	for t := range got {
		got[t] = make([]float32, H)
	}
	materializations := 0
	for _, g := range plan {
		materializations++
		y := expertOut[g.Expert]
		for _, r := range g.Rows {
			p := picks[r.Token][r.Slot]
			for i := 0; i < H; i++ {
				got[r.Token][i] += p.weight * y[i]
			}
		}
	}
	if materializations != experts {
		t.Fatalf("grouped replay materialized %d expert triples, want %d", materializations, experts)
	}
	for tok := 0; tok < tokens; tok++ {
		for i := 0; i < H; i++ {
			if math.Abs(float64(got[tok][i]-ref[tok][i])) > 1e-6 {
				t.Fatalf("grouped replay token %d component %d = %g, token-major reference %g",
					tok, i, got[tok][i], ref[tok][i])
			}
		}
	}
}

func TestV41ExpertGroupsDuplicateExpertsWeightedOnce(t *testing.T) {
	picks := [][]routePick{
		{{expert: 2, weight: 0.5}, {expert: 0, weight: 0.25}, {expert: 2, weight: 0.75}},
		{{expert: 0, weight: 1.0}},
	}
	plan := v41PlanExpertGroups(picks)

	rows := 0
	for _, g := range plan {
		for _, r := range g.Rows {
			if want := picks[r.Token][r.Slot].expert; want != g.Expert {
				t.Fatalf("duplicate-expert row (token=%d,slot=%d) grouped under %d, want %d", r.Token, r.Slot, g.Expert, want)
			}
			rows++
		}
	}
	if rows != 4 {
		t.Fatalf("plan covers %d rows, want 4 (duplicates preserved, not de-duplicated)", rows)
	}
}

func TestV41ExpertGroupsEmptyAndSingle(t *testing.T) {
	if got := v41PlanExpertGroups(nil); len(got) != 0 {
		t.Fatalf("nil panel grouped %d experts, want 0", len(got))
	}
	if got := v41PlanExpertGroups([][]routePick{{}}); len(got) != 0 {
		t.Fatalf("empty per-token pick set grouped %d experts, want 0", len(got))
	}
	got := v41PlanExpertGroups([][]routePick{{{expert: 3, weight: 1}}})
	if len(got) != 1 || got[0].Expert != 3 || len(got[0].Rows) != 1 {
		t.Fatalf("single pick grouped to %+v, want one expert 3 with one row", got)
	}
}

func TestV41ExpertGroupsForwardMatchesTokenMajor(t *testing.T) {
	ids := []int{1, 1, 1, 1, 1, 1, 1, 1}

	grouped, _ := v41TierOnlyBudgetModel(t, 0)
	v41ForceTokenMajor = false
	gAct, gErr := grouped.forwardV41(ids, nil)
	if gErr != nil {
		t.Fatalf("grouped %d-token prefill: %v", len(ids), gErr)
	}
	gReads := grouped.expertCheckpoint.Stats().Reads

	tokenMajor, _ := v41TierOnlyBudgetModel(t, 0)
	v41ForceTokenMajor = true
	tmAct, tmErr := tokenMajor.forwardV41(ids, nil)
	v41ForceTokenMajor = false
	if tmErr != nil {
		t.Fatalf("token-major %d-token prefill: %v", len(ids), tmErr)
	}
	tmReads := tokenMajor.expertCheckpoint.Stats().Reads

	if len(gAct.Logits) != len(tmAct.Logits) {
		t.Fatalf("grouped emitted %d logit rows, token-major %d", len(gAct.Logits), len(tmAct.Logits))
	}
	for pos := range tmAct.Logits {
		if len(gAct.Logits[pos]) != len(tmAct.Logits[pos]) {
			t.Fatalf("position %d: grouped vocab %d, token-major %d", pos, len(gAct.Logits[pos]), len(tmAct.Logits[pos]))
		}
		for i := range tmAct.Logits[pos] {
			if gAct.Logits[pos][i] != tmAct.Logits[pos][i] {
				t.Fatalf("position %d component %d: grouped %g, token-major %g (grouping must be output-identical)",
					pos, i, gAct.Logits[pos][i], tmAct.Logits[pos][i])
			}
		}
	}

	if gReads > tmReads {
		t.Fatalf("grouped prefill faulted %d projections, token-major %d: grouping regressed the read count",
			gReads, tmReads)
	}
	if gReads == 0 {
		t.Fatal("fixture faulted no routed projections; the read comparison would be vacuous")
	}
	t.Logf("routed-projection tier reads: grouped=%d token-major=%d (distinct-set bound)", gReads, tmReads)
}

func TestV41ExpertGroupsThrashRegimeBoundsReads(t *testing.T) {
	t.Cleanup(func() {
		v41ForceTokenMajor = false
		v41TestLayerCacheBudgetOverride = 0
	})

	one := []int{1}
	long := []int{1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1}

	const slabBytes = int64(v41TierWidth) * (v41TierWidth / qkK) * q4kBlockBytes

	mDistinct, _ := v41TierOnlyBudgetModel(t, 0)
	v41TestLayerCacheBudgetOverride = slabBytes
	if _, err := mDistinct.forwardV41(one, nil); err != nil {
		v41TestLayerCacheBudgetOverride = 0
		t.Fatalf("1-token prefill: %v", err)
	}
	distinctReads := mDistinct.expertCheckpoint.Stats().Reads

	mTokenMajor, _ := v41TierOnlyBudgetModel(t, 0)
	v41ForceTokenMajor = true
	v41TestLayerCacheBudgetOverride = slabBytes
	_, tmErr := mTokenMajor.forwardV41(long, nil)
	v41ForceTokenMajor = false
	v41TestLayerCacheBudgetOverride = 0
	if tmErr != nil {
		t.Fatalf("token-major 16-token prefill: %v", tmErr)
	}
	tmReads := mTokenMajor.expertCheckpoint.Stats().Reads

	if tmReads <= distinctReads {
		t.Fatalf("fixture did not thrash: token-major 16-token reads %d, 1-token floor %d", tmReads, distinctReads)
	}

	mGrouped, _ := v41TierOnlyBudgetModel(t, 0)
	v41TestLayerCacheBudgetOverride = slabBytes
	if _, gErr := mGrouped.forwardV41(long, nil); gErr != nil {
		v41TestLayerCacheBudgetOverride = 0
		t.Fatalf("grouped 16-token prefill: %v", gErr)
	}
	gReads := mGrouped.expertCheckpoint.Stats().Reads

	if gReads >= tmReads {
		t.Fatalf("grouped 16-token reads %d did not beat token-major %d: grouping failed to bound the panel reads",
			gReads, tmReads)
	}
	if gReads != distinctReads {
		t.Fatalf("grouped 16-token reads %d != 1-token distinct floor %d: each distinct projection must be faulted once",
			gReads, distinctReads)
	}
	t.Logf("thrash regime (cache=%d B/slab): 16-token reads token-major=%d grouped=%d (1-token floor=%d)",
		slabBytes, tmReads, gReads, distinctReads)
}

// fak-test:runtime medium est=30s lane=default
func TestV41ExpertGroupsDeviceSeam(t *testing.T) {
	setQ4KSDOTForTest(false)
	t.Cleanup(func() { setQ4KSDOTForTest(true) })

	m := v41MixedQuantExpertModel(t)
	for _, limit := range []float64{0, 2} {
		name := "zero limit fused activation"
		if limit > 0 {
			name = "positive limit device projections"
		}
		t.Run(name, func(t *testing.T) {
			m.Cfg.SwigluLimit = limit
			ids := []int{1, 2, 3, 4}

			hostSess := &Session{M: m}
			hostState := hostSess.v41State()
			if hostState.expertGateUp != nil {
				t.Fatal("a session with no backend bound a device gate/up callback")
			}
			hostAct, err := m.forwardV41(ids, hostState)
			if err != nil {
				t.Fatalf("host grouped %d-token prefill: %v", len(ids), err)
			}
			if len(hostAct.Logits) != len(ids) {
				t.Fatalf("host arm emitted %d logit rows, want %d", len(hostAct.Logits), len(ids))
			}

			be := &v41HalSeamBackend{Backend: compute.Default()}
			devSess := &Session{M: m, Backend: be, halW: map[string]compute.Tensor{}}
			devState := devSess.v41State()
			devState.sharedActivation = nil
			if devState.expertGateUp == nil {
				t.Fatal("a DeviceMemory session did not bind the device gate/up callback")
			}
			denseBefore, groupedBefore := v41DenseTestPhase(t, m, "prefill"), v41GroupedPhase(t, m, "prefill")
			m.v41SetExpertFaultPhase(V41PhasePrefill)
			devAct, err := m.forwardV41(ids, devState)
			m.v41SetExpertFaultPhase(V41PhaseUnknown)
			if err != nil {
				t.Fatalf("device grouped %d-token prefill: %v", len(ids), err)
			}
			v41HalSeamDefaultProjectionRows(t, m, "prefill", len(ids), denseBefore, groupedBefore)

			rows := len(ids) * m.Cfg.NumExpertsPerTok * m.Cfg.NumLayers
			if expertMatMuls := v41HalSeamExpertMatMuls(t, devSess, be, rows); expertMatMuls != 3*rows {
				t.Fatalf("device expert MatMul count = %d, want %d (gate+up+down per grouped row)", expertMatMuls, 3*rows)
			}
			if limit == 0 && be.swiglu != rows {
				t.Fatalf("zero-limit device SwiGLU count = %d, want %d (one fused SwiGLU per grouped row)", be.swiglu, rows)
			}

			stagedDown := 0
			for l := 0; l < m.Cfg.NumLayers; l++ {
				for e := 0; e < m.Cfg.NumExperts; e++ {
					down := layerName(l, "ffn.experts."+itoa(e)+".w2.weight")
					if _, staged := devSess.halW["kquant-raw:"+down]; staged {
						stagedDown++
					}
				}
			}
			if stagedDown == 0 {
				t.Fatal("no Q3_K down projection was staged on the device; the fak#13704 grouped down seam did not fire")
			}

			if len(devAct.Logits) != len(hostAct.Logits) {
				t.Fatalf("device arm returned %d logit rows, want %d", len(devAct.Logits), len(hostAct.Logits))
			}
			for pos := range devAct.Logits {
				assertV41LogitsClose(t, devAct.Logits[pos], hostAct.Logits[pos],
					"grouped device Q2_K gate/up + host Q3_K down vs host triple")
			}
		})
	}
}

// fak-test:runtime slow est=30s lane=default
func TestV41ExpertGroupsRoutedIDPanels(t *testing.T) {
	v41PanelTestEnv(t, "FAK_V41_PREFILL_EXPERT_PANEL", "1", true)
	t.Setenv(v41RoutedIDEnv, "1")
	ids := []int{0, 1, 2, 3, 4, 5, 6, 7}
	panelModel, rowModel := v41PinnedSlateFixture(t, false), v41PinnedSlateFixture(t, false)
	panelBackend := newV41ExpertPanelRecorder()
	panelBackend.poisonReadback = true
	panelSession, err := panelModel.NewBackendSessionChecked(panelBackend)
	if err != nil {
		t.Fatal(err)
	}
	defer panelSession.Close()
	rowBackend := newV41RoutedLayerTestBackend()
	rowSession, err := rowModel.NewBackendSessionChecked(rowBackend)
	if err != nil {
		t.Fatal(err)
	}
	defer rowSession.Close()

	panelState := panelSession.v41State()
	panelState.sharedActivation = nil
	panelState.setRoutedSum(nil)
	got, err := panelModel.forwardV41(ids, panelState)
	if err != nil {
		t.Fatalf("panel prefill: %v", err)
	}
	rowState := rowSession.v41State()
	rowState.sharedActivation = nil
	rowState.setRoutedSum(nil)
	want, err := rowModel.forwardV41(ids, rowState)
	if err != nil {
		t.Fatalf("per-row prefill: %v", err)
	}
	if len(got.Logits) != len(want.Logits) {
		t.Fatalf("panel returned %d logit rows, want %d", len(got.Logits), len(want.Logits))
	}
	for pos := range want.Logits {
		if !v41SameBits(got.Logits[pos], want.Logits[pos]) {
			t.Fatalf("position %d: routed-ID panel changed BF16-visible logits", pos)
		}
	}
	if panelBackend.panels == 0 || len(panelBackend.panelPicks) != panelBackend.panels {
		t.Fatalf("routed-ID panels=%d ids=%d, want one ids image and read per panel", panelBackend.panels, len(panelBackend.panelPicks))
	}
	if panelBackend.idCalls["matvec"] != 3*panelBackend.panels || panelBackend.idCalls["swiglu"] != panelBackend.panels {
		t.Fatalf("panel calls matvec=%d swiglu=%d panels=%d, want three projections and one activation per panel",
			panelBackend.idCalls["matvec"], panelBackend.idCalls["swiglu"], panelBackend.panels)
	}
	if panelBackend.deferredReads != panelBackend.panels || panelBackend.publishes != panelBackend.panels {
		t.Fatalf("panel reads=%d publishes=%d panels=%d, want exactly one deferred read and publication per panel",
			panelBackend.deferredReads, panelBackend.publishes, panelBackend.panels)
	}
	if panelBackend.poisons == 0 {
		t.Fatal("readback storage was never reused and poisoned; owned-row witness is vacuous")
	}
	multi, diverseInputs, diverseWeights := false, false, false
	for i, picks := range panelBackend.panelPicks {
		if picks < 2 || picks > compute.V41RoutedIDMaxPicks {
			t.Fatalf("panel %d has %d rows, want 2..%d", i, picks, compute.V41RoutedIDMaxPicks)
		}
		if picks > 1 {
			multi = true
		}
		for _, slot := range panelBackend.panelSlots[i] {
			if slot != 0 {
				t.Fatalf("same-expert panel %d used weight-table slot %d, want shared slot 0", i, slot)
			}
		}
		if picks > 1 {
			width := len(panelBackend.panelInputs[i]) / picks
			for p := 1; p < picks; p++ {
				for lane := 0; lane < width; lane++ {
					if math.Float32bits(panelBackend.panelInputs[i][lane]) != math.Float32bits(panelBackend.panelInputs[i][p*width+lane]) {
						diverseInputs = true
						break
					}
				}
				if math.Float32bits(panelBackend.panelWeights[i][0]) != math.Float32bits(panelBackend.panelWeights[i][p]) {
					diverseWeights = true
				}
			}
		}
	}
	if !multi {
		t.Fatal("fixture produced no multi-row expert panel; batching witness is vacuous")
	}
	if !diverseInputs || !diverseWeights {
		t.Fatalf("same-expert panels did not retain distinct row payloads and weights: inputs=%v weights=%v", diverseInputs, diverseWeights)
	}
}

// fak-test:runtime medium est=5s lane=default
func TestV41ExpertGroupsRoutedIDPanelSingletonTail(t *testing.T) {
	v41PanelTestEnv(t, "FAK_V41_PREFILL_EXPERT_PANEL", "1", true)
	t.Setenv(v41RoutedIDEnv, "1")
	for _, tc := range []struct {
		name  string
		rows  int
		picks []int
	}{
		{"one_full_panel_plus_one", 9, []int{7, 2}},
		{"two_full_panels_plus_one", 17, []int{8, 7, 2}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			m := v41PinnedSlateFixture(t, false)
			b := newV41ExpertPanelRecorder()
			b.poisonReadback = true
			s, err := m.NewBackendSessionChecked(b)
			if err != nil {
				t.Fatal(err)
			}
			defer s.Close()
			rowSession, err := m.NewBackendSessionChecked(newV41RoutedLayerTestBackend())
			if err != nil {
				t.Fatal(err)
			}
			defer rowSession.Close()

			inputs := make([][]float32, tc.rows)
			picks := make([][]routePick, tc.rows)
			for token := range inputs {
				inputs[token] = make([]float32, m.Cfg.HiddenSize)
				for lane := range inputs[token] {
					inputs[token][lane] = float32((token+lane)%13-6) / 16
				}
				picks[token] = []routePick{{expert: 0, weight: float32(token+1) / 32}}
			}
			got, want := make([][]float32, tc.rows), make([][]float32, tc.rows)
			if err := m.v41ContractRoutedGrouped(0, inputs, picks, &v41ProjScratch{}, m.Cfg, got, s.v41State()); err != nil {
				t.Fatalf("panel contraction with %d rows: %v", tc.rows, err)
			}
			if err := m.v41ContractRoutedGrouped(0, inputs, picks, &v41ProjScratch{}, m.Cfg, want, rowSession.v41State()); err != nil {
				t.Fatalf("per-row contraction: %v", err)
			}
			if len(b.panelPicks) != len(tc.picks) || b.panels != len(tc.picks) {
				t.Fatalf("panel sizes=%v completed=%d, want %v", b.panelPicks, b.panels, tc.picks)
			}
			for i, size := range tc.picks {
				if b.panelPicks[i] != size {
					t.Fatalf("panel sizes=%v, want %v", b.panelPicks, tc.picks)
				}
			}
			if s.BackendSessionClosed() || b.poisons != len(tc.picks)-1 {
				t.Fatalf("closed=%v readback reuses=%d, want open session and %d reuses", s.BackendSessionClosed(), b.poisons, len(tc.picks)-1)
			}
			for token := range want {
				if !v41SameBits(got[token], want[token]) {
					t.Fatalf("token %d: panel repartition changed the weighted BF16 result", token)
				}
			}
		})
	}
}

// fak-test:runtime slow est=15s lane=default
func TestV41ExpertGroupsRoutedIDPanelFailureDoesNotReplay(t *testing.T) {
	v41PanelTestEnv(t, "FAK_V41_PREFILL_EXPERT_PANEL", "1", true)
	t.Setenv(v41RoutedIDEnv, "1")
	m := v41PinnedSlateFixture(t, false)
	b := newV41ExpertPanelRecorder()
	b.injectVerdict = errors.New("panel verdict")
	s, err := m.NewBackendSessionChecked(b)
	if err != nil {
		t.Fatal(err)
	}
	_, err = m.forwardV41([]int{1, 2, 3, 4}, s.v41State())
	var closed *BackendForwardOperationError
	if !errors.As(err, &closed) || !s.BackendSessionClosed() {
		t.Fatalf("selected panel verdict did not close the session: err=%v closed=%v", err, s.BackendSessionClosed())
	}
	if b.panels != 1 || b.idCalls["ids"] != 1 {
		t.Fatalf("selected panel failure replayed work: panels=%d ids=%d, want one attempted panel", b.panels, b.idCalls["ids"])
	}
}

// fak-test:runtime slow est=15s lane=default
func TestV41ExpertGroupsRoutedIDPanelDeclinesBeforeDispatch(t *testing.T) {
	v41PanelTestEnv(t, "FAK_V41_PREFILL_EXPERT_PANEL", "1", true)
	t.Setenv(v41RoutedIDEnv, "1")
	m := v41PinnedSlateFixture(t, false)
	host, err := m.forwardV41([]int{1, 2, 3, 4}, (&Session{M: m}).v41State())
	if err != nil {
		t.Fatalf("host grouped prefill: %v", err)
	}
	b := &v41IDWithoutDeferredBackend{Backend: compute.Default()}
	s := &Session{M: m, Backend: b, halW: map[string]compute.Tensor{}}
	got, err := m.forwardV41([]int{1, 2, 3, 4}, s.v41State())
	if err != nil {
		t.Fatalf("unsupported panel fallback: %v", err)
	}
	if b.idCalls != 0 {
		t.Fatalf("missing deferred-status interface reached %d routed-ID operations, want zero", b.idCalls)
	}
	for pos := range host.Logits {
		if !v41SameBits(got.Logits[pos], host.Logits[pos]) {
			t.Fatalf("position %d: pre-dispatch panel decline changed fallback logits", pos)
		}
	}
}

// fak-test:runtime slow est=30s lane=default
func TestV41ExpertGroupsRoutedIDPanelRequiresOptIn(t *testing.T) {
	v41PanelTestEnv(t, "FAK_V41_PREFILL_EXPERT_PANEL", "", false)
	original, hadOriginal := os.LookupEnv(v41RoutedIDEnv)
	t.Cleanup(func() {
		if hadOriginal {
			_ = os.Setenv(v41RoutedIDEnv, original)
		} else {
			_ = os.Unsetenv(v41RoutedIDEnv)
		}
	})
	for _, tc := range []struct {
		name  string
		value *string
	}{
		{name: "unset"},
		{name: "off", value: func() *string { value := "0"; return &value }()},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if tc.value == nil {
				_ = os.Unsetenv(v41RoutedIDEnv)
			} else {
				_ = os.Setenv(v41RoutedIDEnv, *tc.value)
			}
			ids := []int{1, 2, 3, 4}
			panelModel, rowModel := v41PinnedSlateFixture(t, false), v41PinnedSlateFixture(t, false)
			panelBackend := newV41ExpertPanelRecorder()
			panelSession, err := panelModel.NewBackendSessionChecked(panelBackend)
			if err != nil {
				t.Fatal(err)
			}
			defer panelSession.Close()
			rowBackend := newV41RoutedLayerTestBackend()
			rowSession, err := rowModel.NewBackendSessionChecked(rowBackend)
			if err != nil {
				t.Fatal(err)
			}
			defer rowSession.Close()

			got, err := panelModel.forwardV41(ids, panelSession.v41State())
			if err != nil {
				t.Fatalf("legacy grouped prefill: %v", err)
			}
			want, err := rowModel.forwardV41(ids, rowSession.v41State())
			if err != nil {
				t.Fatalf("legacy row prefill: %v", err)
			}
			if panelBackend.panels != 0 || len(panelBackend.panelPicks) != 0 || panelBackend.idCalls["ids"] != 0 || panelBackend.idCalls["matvec"] != 0 || panelBackend.idCalls["swiglu"] != 0 {
				t.Fatalf("disabled panel had effects: panels=%d picks=%d ids=%d matvec=%d swiglu=%d",
					panelBackend.panels, len(panelBackend.panelPicks), panelBackend.idCalls["ids"], panelBackend.idCalls["matvec"], panelBackend.idCalls["swiglu"])
			}
			for pos := range want.Logits {
				if !v41SameBits(got.Logits[pos], want.Logits[pos]) {
					t.Fatalf("position %d: disabled panel changed legacy logits", pos)
				}
			}
		})
	}
}

func TestV41ExpertGroupsDeviceSeamDeclinesWithoutDevice(t *testing.T) {
	setQ4KSDOTForTest(false)
	t.Cleanup(func() { setQ4KSDOTForTest(true) })

	m := v41MixedQuantExpertModel(t)
	ids := []int{1, 2, 3, 4}

	base, err := m.forwardV41(ids, (&Session{M: m}).v41State())
	if err != nil {
		t.Fatalf("base grouped prefill: %v", err)
	}
	noBackend := &Session{M: m}
	if noBackend.v41ExpertGateUpFunc() != nil {
		t.Fatal("a session with no backend bound a device gate/up callback")
	}
	alt, err := m.forwardV41(ids, noBackend.v41State())
	if err != nil {
		t.Fatalf("no-backend grouped prefill: %v", err)
	}
	if len(base.Logits) != len(alt.Logits) {
		t.Fatalf("no-backend arm returned %d rows, want %d", len(alt.Logits), len(base.Logits))
	}
	for pos := range base.Logits {
		for i := range base.Logits[pos] {
			if base.Logits[pos][i] != alt.Logits[pos][i] {
				t.Fatalf("no-backend grouped path not byte-identical at position %d idx %d: %v != %v",
					pos, i, base.Logits[pos][i], alt.Logits[pos][i])
			}
		}
	}
}

func TestV41ExpertGroupsDeviceSeamBoundsStreamedFaults(t *testing.T) {
	setQ4KSDOTForTest(false)
	t.Cleanup(func() { setQ4KSDOTForTest(true) })

	one := []int{1}
	long := []int{1, 1, 1, 1, 1, 1, 1, 1}

	deviceSession := func(m *Model) *Session {
		s := &Session{M: m, Backend: &v41HalSeamBackend{Backend: compute.Default()}, halW: map[string]compute.Tensor{}}
		if s.v41ExpertGateUpFunc() == nil {
			t.Fatal("a DeviceMemory session did not bind the device gate/up callback")
		}
		return s
	}

	mOne, _ := v41TierOnlyBudgetModel(t, 0)
	if _, err := mOne.forwardV41(one, deviceSession(mOne).v41State()); err != nil {
		t.Fatalf("1-token device prefill: %v", err)
	}
	floor := mOne.expertCheckpoint.Stats().Reads
	if floor == 0 {
		t.Fatal("fixture faulted no routed projections; the read comparison would be vacuous")
	}

	mLong, _ := v41TierOnlyBudgetModel(t, 0)
	if _, err := mLong.forwardV41(long, deviceSession(mLong).v41State()); err != nil {
		t.Fatalf("8-token grouped device prefill: %v", err)
	}
	got := mLong.expertCheckpoint.Stats().Reads
	if got != floor {
		t.Fatalf("grouped device 8-token prefill faulted %d projections, want the 1-token distinct floor %d "+
			"(token-independent): the per-row down resolution re-faulted w2", got, floor)
	}
}

func TestV41ExpertGroupsReplayIsSlotOrdered(t *testing.T) {
	picks := [][]routePick{
		{{expert: 5, weight: 0.1}, {expert: 1, weight: 0.2}, {expert: 3, weight: 0.3}},
		{{expert: 1, weight: 0.7}},
	}
	const H = 4
	expertOut := map[int][]float32{
		1: {0.3, -0.7, 1.1, 2.9},
		3: {-1.5, 0.25, 0.125, -0.5},
		5: {2.0, -0.125, 0.5, 0.0625},
	}

	ref := make([][]float32, len(picks))
	for tok := range picks {
		ref[tok] = make([]float32, H)
		for _, p := range picks[tok] {
			y := expertOut[p.expert]
			for i := 0; i < H; i++ {
				ref[tok][i] += p.weight * y[i]
			}
		}
	}

	plan := v41PlanExpertGroups(picks)
	got := make([][]float32, len(picks))
	for tok := range picks {
		got[tok] = make([]float32, H)
	}
	unweighted := make([][][]float32, len(picks))
	for tok := range picks {
		unweighted[tok] = make([][]float32, len(picks[tok]))
	}
	for _, g := range plan {
		y := expertOut[g.Expert]
		for _, r := range g.Rows {
			unweighted[r.Token][r.Slot] = y
		}
	}
	for tok := range picks {
		for slot, p := range picks[tok] {
			y := unweighted[tok][slot]
			for i := 0; i < H; i++ {
				got[tok][i] += p.weight * y[i]
			}
		}
	}
	for tok := range picks {
		for i := 0; i < H; i++ {
			if got[tok][i] != ref[tok][i] {
				t.Fatalf("token %d component %d: slot-ordered replay %g != oracle %g", tok, i, got[tok][i], ref[tok][i])
			}
		}
	}
}

// fak-test:justify why=regression when=changed:internal/model/v41_expert_groups.go
// fak-test:runtime fast est=100ms lane=default
func TestV41ExpertGroupsPackedRows(t *testing.T) {
	legacy := func(picks [][]routePick) []v41ExpertGroup {
		total := 0
		for _, row := range picks {
			total += len(row)
		}
		if total == 0 {
			return nil
		}
		groups := make([]v41ExpertGroup, 0, total)
		index := make(map[int]int, total)
		for tok, perToken := range picks {
			for slot := range perToken {
				expert := perToken[slot].expert
				gi, ok := index[expert]
				if !ok {
					gi = len(groups)
					groups = append(groups, v41ExpertGroup{Expert: expert})
					index[expert] = gi
				}
				groups[gi].Rows = append(groups[gi].Rows, v41ExpertRow{Token: tok, Slot: slot})
			}
		}
		return groups
	}
	cases := [][][]routePick{
		nil,
		{{}, {}},
		{{{expert: 3}}},
		{{{expert: 9}, {expert: -1}, {expert: 9}}, {}, {{expert: -1}, {expert: 9}, {expert: 4}}},
		{{{expert: math.MaxInt}, {expert: math.MinInt}}, {{expert: math.MaxInt}, {expert: 0}}},
		v41GroupPicks(9, 1, 1),
		v41GroupPicks(128, 32, 8),
	}
	for _, picks := range cases {
		var before [][]routePick
		if picks != nil {
			before = make([][]routePick, len(picks))
			for tok, row := range picks {
				if row != nil {
					before[tok] = make([]routePick, len(row))
					copy(before[tok], row)
				}
			}
		}
		want, got := legacy(picks), v41PlanExpertGroups(picks)
		if !reflect.DeepEqual(got, want) {
			t.Fatalf("group plan differs from first-touch/token-slot control: got %v want %v", got, want)
		}
		later := v41PlanExpertGroups(picks)
		for gi, group := range got {
			if cap(group.Rows) != len(group.Rows) {
				t.Fatalf("expert %d row capacity=%d, want exact length %d", group.Expert, cap(group.Rows), len(group.Rows))
			}
			extended := append(group.Rows, v41ExpertRow{Token: -1, Slot: -1})
			extended[len(group.Rows)].Token = -2
			if !reflect.DeepEqual(got, want) {
				t.Fatal("append overwrote a neighboring group's rows")
			}
			got[gi].Rows[0].Token = -3
			want[gi].Rows[0].Token = -3
			if !reflect.DeepEqual(got, want) {
				t.Fatal("group rows overlap")
			}
		}
		if !reflect.DeepEqual(later, legacy(picks)) {
			t.Fatal("separate plans share mutable storage")
		}
		if !reflect.DeepEqual(picks, before) {
			t.Fatal("planner mutated caller picks")
		}
	}
	picks := cases[len(cases)-1]
	var retained []v41ExpertGroup
	measure := func(plan func([][]routePick) []v41ExpertGroup) float64 {
		return testing.AllocsPerRun(20, func() { retained = plan(picks) })
	}
	old, current := measure(legacy), measure(v41PlanExpertGroups)
	if !reflect.DeepEqual(retained, legacy(picks)) {
		t.Fatal("allocation witness did not retain the complete plan")
	}
	if old-current < 31 {
		t.Fatalf("group-row allocation reduction missing: control=%g candidate=%g", old, current)
	}
	t.Logf("128-token/32-expert/8-pick grouping allocations: control=%g candidate=%g", old, current)
}
