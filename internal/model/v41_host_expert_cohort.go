package model

import (
	"fmt"
	"os"
)

type v41HostExpertProjection interface {
	project(w, x []float32, out, in int) []float32
	gateUpShape(w1, w3 []float32, out, in int) bool
	combinedHostStage() bool
}

func (m *Model) v41ContractHostExpertGroup(layer int, stem string, rows []v41ExpertRow, inputs [][]float32, picks [][]routePick, outputs [][][]float32, cfg Config, st *v41ForwardState, triple v41RoutedTripleLoader, downWeight v41RoutedDownLoader, scratch *v41ProjScratch) (bool, error) {
	H, I := cfg.HiddenSize, cfg.MoEIntermediateSize
	if len(rows) < 2 || I <= 0 || H <= 0 || I > H/2 || H > v41RoutedInputMaxBytes/4/v41ExpertCohortRows {
		return false, nil
	}
	work, ok := checkedMulInt(I, H)
	if !ok {
		return false, nil
	}
	if st != nil && (st.routedExpert != nil || st.expertGateUp != nil || st.expertDown != nil || st.expertPanel != nil || st.gatherOps.bf16PublishFunc() != nil) {
		return false, nil
	}
	for _, row := range rows {
		if len(inputs[row.Token]) != H || !v41BF16Widened(inputs[row.Token]) || !finite32(picks[row.Token][row.Slot].weight) {
			return false, nil
		}
	}
	var raw *v41HostRawGateUp
	if len(rows) <= v41ExpertCohortRows {
		raw = m.v41PlanHostRawGateUp(layer, stem, scratch, H, I)
	}
	if raw != nil {
		triple = func() ([]float32, []float32, []float32, error) {
			return raw.load(m, layer, scratch)
		}
	}
	var operand []float32
	for first := 0; first < len(rows); {
		last := min(first+v41ExpertCohortRows, len(rows))
		if len(rows)-last == 1 {
			last--
		}
		count := last - first
		cohort := v41HostExpertCohort{model: m, raw: raw, hidden: H, inner: I, count: count, parallel: work >= parThreshold, operand: operand}
		for r, row := range rows[first:last] {
			cohort.inputs[r] = inputs[row.Token]
		}
		for r, row := range rows[first:last] {
			cohort.row, cohort.stage = r, 0
			output, err := m.v41FullRoutedExpertProjected(layer, stem, inputs[row.Token], picks[row.Token][row.Slot].weight, cfg,
				nil, nil, nil, triple, downWeight, true, nil, &cohort)
			if err != nil {
				return true, err
			}
			outputs[row.Token][row.Slot] = output
		}
		operand = cohort.operand
		first = last
	}
	return true, nil
}

type v41HostExpertCohort struct {
	model                *Model
	raw                  *v41HostRawGateUp
	hidden, inner, count int
	row, stage           int
	parallel             bool
	gateReady, upReady   bool
	inputs, outputs      [v41ExpertCohortRows][]float32
	operand              []float32
	weightRows           []float32
}

func (c *v41HostExpertCohort) project(w, x []float32, out, in int) []float32 {
	stage := c.stage
	c.stage++
	if stage < 2 {
		if c.outputs[0] == nil {
			storage := make([]float32, c.count*c.hidden)
			for r := 0; r < c.count; r++ {
				c.outputs[r] = storage[r*c.hidden : (r+1)*c.hidden : (r+1)*c.hidden]
			}
		}
		ready, offset := &c.gateReady, 0
		if stage == 1 {
			ready, offset = &c.upReady, c.inner
		}
		if !*ready {
			var quant *kQuantTensor
			if c.raw != nil {
				quant = c.raw.weights[stage]
			}
			if quant == nil {
				c.run(out, func(lo, hi int) {
					for o := lo; o < hi; o++ {
						weight := w[o*in : (o+1)*in]
						for r := 0; r < c.count; r++ {
							c.outputs[r][offset+o] = fdot(weight, c.inputs[r])
						}
					}
				})
			} else {
				c.projectRawGateUp(quant, offset)
				// Count actual logical f32 values produced, not a retained panel.
				c.model.v41NoteExpertStreamedDequant(int64(out) * int64(in) * 4)
			}
			*ready = true
		}
		return c.outputs[c.row][offset : offset+out : offset+out]
	}
	if c.operand == nil {
		c.operand = make([]float32, c.inner)
	}
	copy(c.operand, x)
	y := c.outputs[c.row]
	c.run(out, func(lo, hi int) {
		for o := lo; o < hi; o++ {
			y[o] = fdot(w[o*in:(o+1)*in], c.operand)
		}
	})
	return y
}

const v41HostRawWeightRows = 32

func (c *v41HostExpertCohort) projectRawGateUp(q *kQuantTensor, offset int) {
	tasks := q.out / v41HostRawWeightRows
	if q.out%v41HostRawWeightRows != 0 {
		tasks++
	}
	if c.weightRows == nil {
		c.weightRows = make([]float32, tasks*q.in)
	}
	bb, rb := q.kind.blockBytes(), q.rowBytes()
	c.run(tasks, func(lo, hi int) {
		for task := lo; task < hi; task++ {
			weight := c.weightRows[task*q.in : (task+1)*q.in : (task+1)*q.in]
			first := task * v41HostRawWeightRows
			last := min(first+v41HostRawWeightRows, q.out)
			for o := first; o < last; o++ {
				rawRow := q.raw[o*rb : (o+1)*rb]
				for b := 0; b < q.nblk; b++ {
					kQuantDequantSuperBlock(weight[b*qkK:(b+1)*qkK], rawRow[b*bb:(b+1)*bb], q.kind)
				}
				for r := 0; r < c.count; r++ {
					c.outputs[r][offset+o] = fdot(weight, c.inputs[r])
				}
			}
		}
	})
}

func (c *v41HostExpertCohort) run(out int, body func(int, int)) {
	if c.parallel {
		parFor(out, currentWorkerCount(), body)
	} else {
		body(0, out)
	}
}

const v41HostExpertRowStreamEnv = "FAK_V41_HOST_EXPERT_ROW_STREAM"

type v41HostRawGateUp struct {
	names   [3]string
	entries [2]expertCheckpointEntry
	weights [2]*kQuantTensor
	down    []float32
	ready   bool
}

func (m *Model) v41PlanHostRawGateUp(layer int, stem string, scratch *v41ProjScratch, H, I int) *v41HostRawGateUp {
	if os.Getenv(v41HostExpertRowStreamEnv) != "1" || scratch == nil || m.expertCheckpoint == nil || H <= 0 || I <= 0 || H%qkK != 0 ||
		cap(scratch.exp1) != 0 || cap(scratch.exp3) != 0 {
		return nil
	}
	if _, ok := checkedMulInt(H, I); !ok {
		return nil
	}
	plan := &v41HostRawGateUp{names: m.v41ExpertStemNames(layer, stem)}
	for _, name := range plan.names[:2] {
		if _, cached := scratch.layerExperts[name]; cached {
			return nil
		}
		if _, present := m.manifest[name]; present {
			return nil
		}
		if _, _, resident := m.residentShape(name); resident {
			return nil
		}
	}
	tier := m.expertCheckpoint
	tier.mu.Lock()
	defer tier.mu.Unlock()
	if tier.pool.Budget() != 0 {
		return nil
	}
	for i, name := range plan.names[:2] {
		e, ok := tier.index[name]
		if !ok || (e.quant != ExpertCheckpointQ2K && e.quant != ExpertCheckpointQ3K) || e.rows != I || e.cols != H || e.nblk != H/qkK || tier.overlays[e.fused] != nil {
			return nil
		}
		bb := q2kBlockBytes
		if e.quant == ExpertCheckpointQ3K {
			bb = q3kBlockBytes
		}
		if e.stride != int64(I)*int64(H/qkK)*int64(bb) {
			return nil
		}
		plan.entries[i] = e
	}
	return plan
}

func (p *v41HostRawGateUp) load(m *Model, layer int, scratch *v41ProjScratch) ([]float32, []float32, []float32, error) {
	if p.ready {
		return nil, nil, p.down, nil
	}
	fault := m.expertCheckpoint.fault
	if os.Getenv(v41HostExpertPrefetchEnv) == "1" {
		misses := p.names
		_, cached := scratch.layerExperts[misses[2]]
		_, present := m.manifest[misses[2]]
		_, _, resident := m.residentShape(misses[2])
		if cached || present || resident {
			misses[2] = ""
		}
		var join func()
		fault, join = m.expertCheckpoint.prefetchDemandJoined(misses)
		defer join()
	}
	for i, name := range p.names[:2] {
		opened := m.v41NowNanos()
		w, err := fault(name)
		if err != nil {
			cause := v41StageErr(v41StageMoE, layer, fmt.Errorf("%w: tensor %s: %w", ErrV41ForwardStage, name, err))
			return nil, nil, nil, v41StageErr(v41StageMoE, layer, cause)
		}
		if opened != 0 {
			m.v41NoteExpertFaultDoorNanos(m.v41NowNanos() - opened)
		}
		e, q := p.entries[i], w.kq
		kind := kindQ2K
		if e.quant == ExpertCheckpointQ3K {
			kind = kindQ3K
		}
		if w.q4 != nil || q == nil || q.lazy != nil || q.kind != kind || q.out != e.rows || q.in != e.cols || q.nblk != e.nblk || int64(len(q.raw)) != e.stride {
			return nil, nil, nil, v41ExpertOperationErr(layer, "gate/up", errV41ExpertResult)
		}
		p.weights[i] = q
		m.v41NoteExpertTierFault(faultedRawBytes(w), 0)
	}
	if w, ok := scratch.v41LayerCacheGet(p.names[2]); ok {
		m.v41NoteExpertResidentHit()
		p.down = w
	} else {
		w, err := m.v41ExpertF32IntoNamedFault(layer, p.names[2], scratch.exp2, fault)
		if err != nil {
			return nil, nil, nil, v41StageErr(v41StageMoE, layer, err)
		}
		scratch.exp2, p.down = w, w
	}
	p.ready = true
	return nil, nil, p.down, nil
}

func (c *v41HostExpertCohort) gateUpShape(w1, w3 []float32, out, in int) bool {
	if c.raw == nil {
		return len(w1) == out*in && len(w3) == out*in
	}
	if !c.raw.ready || len(w1) != 0 || len(w3) != 0 {
		return false
	}
	for _, q := range c.raw.weights {
		if q == nil || q.out != out || q.in != in {
			return false
		}
	}
	return true
}

func (c *v41HostExpertCohort) combinedHostStage() bool {
	return c.raw != nil && !c.gateReady
}
