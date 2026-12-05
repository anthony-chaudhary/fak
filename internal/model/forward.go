package model

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"math"
	"sort"

	"github.com/anthony-chaudhary/fak/internal/codegraph"
	"github.com/anthony-chaudhary/fak/internal/compute"
	"github.com/anthony-chaudhary/fak/internal/model/activation"
	"github.com/anthony-chaudhary/fak/internal/model/norm"
	"github.com/anthony-chaudhary/fak/internal/model/softmax"
)

type GraphInlineInstruction struct {
	Operation string   `json:"operation"`
	Value     float32  `json:"value,omitempty"`
	Call      string   `json:"call,omitempty"`
	Reference string   `json:"reference,omitempty"`
	Arguments []string `json:"arguments,omitempty"`
	Results   []string `json:"results,omitempty"`
}

// GraphInlineFunction is a callable model-graph function.
type GraphInlineFunction struct {
	Name                string                   `json:"name"`
	Instructions        []GraphInlineInstruction `json:"instructions"`
	Arguments           []string                 `json:"arguments,omitempty"`
	Results             []string                 `json:"results,omitempty"`
	ReturnValues        []string                 `json:"return_values,omitempty"`
	Exported            bool                     `json:"exported,omitempty"`
	External            bool                     `json:"external,omitempty"`
	IndirectCallable    bool                     `json:"indirect_callable,omitempty"`
	CachedResultIndexes []int                    `json:"cached_result_indexes,omitempty"`
	AlwaysInline        bool                     `json:"always_inline,omitempty"`
	NeverInline         bool                     `json:"never_inline,omitempty"`
}

// GraphInlineProgram owns the callable functions rooted at Entry.
type GraphInlineProgram struct {
	Entry     string                `json:"entry"`
	Functions []GraphInlineFunction `json:"functions"`
}

type GraphInlineDecision struct {
	Function string `json:"function"`
	Action   string `json:"action"`
	Reason   string `json:"reason"`
	Retained bool   `json:"retained,omitempty"`
}

// GraphInlineReceipt is the deterministic witness for one inlining pass.
type GraphInlineReceipt struct {
	Decisions []GraphInlineDecision `json:"decisions"`
	Digest    string                `json:"digest"`
}

type GraphDeadArgumentDecision struct {
	Function       string `json:"function"`
	RemovedArgs    []int  `json:"removed_args,omitempty"`
	RemovedResults []int  `json:"removed_results,omitempty"`
	Fence          string `json:"fence,omitempty"`
}

// GraphDeadArgumentReceipt is the deterministic witness for dead graph-call ABI elimination.
type GraphDeadArgumentReceipt struct {
	Decisions []GraphDeadArgumentDecision `json:"decisions"`
	Digest    string                      `json:"digest"`
}

func EliminateDeadGraphArguments(program GraphInlineProgram) (GraphInlineProgram, GraphDeadArgumentReceipt, error) {
	functions := make(map[string]GraphInlineFunction, len(program.Functions))
	referenced := make(map[string]bool)
	for _, original := range program.Functions {
		if original.Name == "" {
			return GraphInlineProgram{}, GraphDeadArgumentReceipt{}, fmt.Errorf("function name is empty")
		}
		if _, exists := functions[original.Name]; exists {
			return GraphInlineProgram{}, GraphDeadArgumentReceipt{}, fmt.Errorf("duplicate function %q", original.Name)
		}
		fn := cloneGraphInlineFunction(original)
		if len(fn.ReturnValues) == 0 && len(fn.Results) != 0 {
			fn.ReturnValues = append([]string(nil), fn.Results...)
		}
		if len(fn.ReturnValues) != len(fn.Results) {
			return GraphInlineProgram{}, GraphDeadArgumentReceipt{}, fmt.Errorf("function %q has %d results but %d return values", fn.Name, len(fn.Results), len(fn.ReturnValues))
		}
		for _, index := range fn.CachedResultIndexes {
			if index < 0 || index >= len(fn.Results) {
				return GraphInlineProgram{}, GraphDeadArgumentReceipt{}, fmt.Errorf("function %q cached result index %d is out of range", fn.Name, index)
			}
		}
		functions[fn.Name] = fn
	}
	if _, ok := functions[program.Entry]; !ok {
		return GraphInlineProgram{}, GraphDeadArgumentReceipt{}, fmt.Errorf("entry function %q is missing", program.Entry)
	}
	for callerName, fn := range functions {
		for _, instruction := range fn.Instructions {
			if instruction.Reference != "" {
				if _, ok := functions[instruction.Reference]; !ok {
					return GraphInlineProgram{}, GraphDeadArgumentReceipt{}, fmt.Errorf("function %q references missing function %q", callerName, instruction.Reference)
				}
				referenced[instruction.Reference] = true
			}
			if instruction.Call == "" {
				continue
			}
			callee, ok := functions[instruction.Call]
			if !ok {
				return GraphInlineProgram{}, GraphDeadArgumentReceipt{}, fmt.Errorf("function %q calls missing function %q", callerName, instruction.Call)
			}
			if len(instruction.Arguments) != len(callee.Arguments) || len(instruction.Results) != len(callee.Results) {
				return GraphInlineProgram{}, GraphDeadArgumentReceipt{}, fmt.Errorf("function %q call to %q has %d arguments/%d results; want %d/%d", callerName, callee.Name, len(instruction.Arguments), len(instruction.Results), len(callee.Arguments), len(callee.Results))
			}
		}
	}

	liveArgs := make(map[string][]bool, len(functions))
	liveResults := make(map[string][]bool, len(functions))
	fences := make(map[string]string, len(functions))
	for name, fn := range functions {
		liveArgs[name] = make([]bool, len(fn.Arguments))
		liveResults[name] = make([]bool, len(fn.Results))
		fence := graphABIFence(program.Entry, fn, referenced[name])
		fences[name] = fence
		if fence != "" {
			fillBools(liveArgs[name])
			fillBools(liveResults[name])
		}
		for _, index := range fn.CachedResultIndexes {
			for i := 0; i <= index; i++ {
				liveResults[name][i] = true
			}
		}
	}

	for changed := true; changed; {
		changed = false
		for name, fn := range functions {
			used := make(map[string]bool)
			for i, value := range fn.ReturnValues {
				if liveResults[name][i] {
					used[value] = true
				}
			}
			for _, instruction := range fn.Instructions {
				if instruction.Call == "" {
					for _, value := range instruction.Arguments {
						used[value] = true
					}
					continue
				}
				for i, value := range instruction.Arguments {
					if liveArgs[instruction.Call][i] {
						used[value] = true
					}
				}
			}
			for i, argument := range fn.Arguments {
				if used[argument] && !liveArgs[name][i] {
					liveArgs[name][i] = true
					changed = true
				}
			}
			for _, instruction := range fn.Instructions {
				if instruction.Call == "" {
					continue
				}
				for i, value := range instruction.Results {
					if used[value] && !liveResults[instruction.Call][i] {
						liveResults[instruction.Call][i] = true
						changed = true
					}
				}
			}
		}
	}

	names := make([]string, 0, len(functions))
	for name := range functions {
		names = append(names, name)
	}
	sort.Strings(names)
	decisions := make([]GraphDeadArgumentDecision, 0, len(names))
	for _, name := range names {
		fn := functions[name]
		decision := GraphDeadArgumentDecision{Function: name, Fence: fences[name]}
		fn.Arguments, decision.RemovedArgs = filterStrings(fn.Arguments, liveArgs[name])
		fn.Results, decision.RemovedResults = filterStrings(fn.Results, liveResults[name])
		fn.ReturnValues, _ = filterStrings(fn.ReturnValues, liveResults[name])
		functions[name] = fn
		decisions = append(decisions, decision)
	}
	for name, fn := range functions {
		for i := range fn.Instructions {
			instruction := &fn.Instructions[i]
			if instruction.Call == "" {
				continue
			}
			instruction.Arguments, _ = filterStrings(instruction.Arguments, liveArgs[instruction.Call])
			instruction.Results, _ = filterStrings(instruction.Results, liveResults[instruction.Call])
		}
		functions[name] = fn
	}

	out := GraphInlineProgram{Entry: program.Entry, Functions: make([]GraphInlineFunction, 0, len(program.Functions))}
	for _, original := range program.Functions {
		out.Functions = append(out.Functions, functions[original.Name])
	}
	receipt := GraphDeadArgumentReceipt{Decisions: decisions}
	encoded, err := json.Marshal(struct {
		Program   GraphInlineProgram          `json:"program"`
		Decisions []GraphDeadArgumentDecision `json:"decisions"`
	}{out, decisions})
	if err != nil {
		return GraphInlineProgram{}, GraphDeadArgumentReceipt{}, err
	}
	digest := sha256.Sum256(encoded)
	receipt.Digest = "sha256:" + hex.EncodeToString(digest[:])
	return out, receipt, nil
}

func cloneGraphInlineFunction(fn GraphInlineFunction) GraphInlineFunction {
	fn.Arguments = append([]string(nil), fn.Arguments...)
	fn.Results = append([]string(nil), fn.Results...)
	fn.ReturnValues = append([]string(nil), fn.ReturnValues...)
	fn.CachedResultIndexes = append([]int(nil), fn.CachedResultIndexes...)
	fn.Instructions = append([]GraphInlineInstruction(nil), fn.Instructions...)
	for i := range fn.Instructions {
		fn.Instructions[i].Arguments = append([]string(nil), fn.Instructions[i].Arguments...)
		fn.Instructions[i].Results = append([]string(nil), fn.Instructions[i].Results...)
	}
	return fn
}

func graphABIFence(entry string, fn GraphInlineFunction, referenced bool) string {
	switch {
	case fn.Name == entry:
		return "entry-abi"
	case fn.Exported:
		return "exported-abi"
	case fn.External:
		return "external-abi"
	case fn.IndirectCallable:
		return "indirect-call"
	case referenced:
		return "symbol-reference"
	default:
		return ""
	}
}

func fillBools(values []bool) {
	for i := range values {
		values[i] = true
	}
}

func filterStrings(values []string, keep []bool) ([]string, []int) {
	var out []string
	var removed []int
	for i, value := range values {
		if keep[i] {
			out = append(out, value)
		} else {
			removed = append(removed, i)
		}
	}
	return out, removed
}

func InlineGraphFunctions(program GraphInlineProgram, maxInstructions int) (GraphInlineProgram, GraphInlineReceipt, error) {
	if maxInstructions <= 0 {
		return GraphInlineProgram{}, GraphInlineReceipt{}, fmt.Errorf("max instructions must be positive")
	}
	functions := make(map[string]GraphInlineFunction, len(program.Functions))
	for _, fn := range program.Functions {
		if fn.Name == "" {
			return GraphInlineProgram{}, GraphInlineReceipt{}, fmt.Errorf("function name is empty")
		}
		if _, exists := functions[fn.Name]; exists {
			return GraphInlineProgram{}, GraphInlineReceipt{}, fmt.Errorf("duplicate function %q", fn.Name)
		}
		fn.Instructions = append([]GraphInlineInstruction(nil), fn.Instructions...)
		functions[fn.Name] = fn
	}
	if _, ok := functions[program.Entry]; !ok {
		return GraphInlineProgram{}, GraphInlineReceipt{}, fmt.Errorf("entry function %q is missing", program.Entry)
	}

	calls := codegraph.NewGraph()
	referenced := make(map[string]bool)
	selfCall := make(map[string]bool)
	for name, fn := range functions {
		calls.AddNode(codegraph.NodeID(name), "model-graph-function")
		for _, instruction := range fn.Instructions {
			if instruction.Call != "" {
				if _, ok := functions[instruction.Call]; !ok {
					return GraphInlineProgram{}, GraphInlineReceipt{}, fmt.Errorf("function %q calls missing function %q", name, instruction.Call)
				}
				calls.AddEdge(codegraph.NodeID(name), codegraph.NodeID(instruction.Call), "calls")
				selfCall[instruction.Call] = selfCall[instruction.Call] || instruction.Call == name
			}
			if instruction.Reference != "" {
				if _, ok := functions[instruction.Reference]; !ok {
					return GraphInlineProgram{}, GraphInlineReceipt{}, fmt.Errorf("function %q references missing function %q", name, instruction.Reference)
				}
				referenced[instruction.Reference] = true
			}
		}
	}
	recursive := make(map[string]bool)
	for _, component := range calls.StronglyConnectedComponents("calls") {
		if len(component) > 1 {
			for _, id := range component {
				recursive[string(id)] = true
			}
		} else if selfCall[string(component[0])] {
			recursive[string(component[0])] = true
		}
	}

	names := make([]string, 0, len(functions))
	for name := range functions {
		if name != program.Entry {
			names = append(names, name)
		}
	}
	sort.Strings(names)
	decisions := make([]GraphInlineDecision, 0, len(names))
	inline := make(map[string]bool, len(names))
	for _, name := range names {
		fn := functions[name]
		decision := GraphInlineDecision{Function: name, Action: "keep", Retained: referenced[name]}
		switch {
		case recursive[name]:
			decision.Reason = "recursive-scc"
		case fn.NeverInline:
			decision.Reason = "never-inline"
		case fn.AlwaysInline:
			decision.Action, decision.Reason, inline[name] = "inline", "always-inline", true
		case instructionCost(fn.Instructions) > maxInstructions:
			decision.Reason = "over-threshold"
		default:
			decision.Action, decision.Reason, inline[name] = "inline", "within-threshold", true
		}
		decisions = append(decisions, decision)
	}

	ordered := append([]string{program.Entry}, names...)
	for changed := true; changed; {
		changed = false
		for _, name := range ordered {
			fn := functions[name]
			out := make([]GraphInlineInstruction, 0, len(fn.Instructions))
			for _, instruction := range fn.Instructions {
				callee, ok := functions[instruction.Call]
				if instruction.Call == "" || !ok || !inline[instruction.Call] {
					if instruction.Operation != "noop" {
						out = append(out, instruction)
					}
					continue
				}
				out = append(out, callee.Instructions...)
				changed = true
			}
			fn.Instructions = out
			functions[name] = fn
		}
	}

	out := GraphInlineProgram{Entry: program.Entry}
	for _, name := range append([]string{program.Entry}, names...) {
		if name != program.Entry && inline[name] && !referenced[name] {
			continue
		}
		out.Functions = append(out.Functions, functions[name])
	}
	receipt := GraphInlineReceipt{Decisions: decisions}
	encoded, err := json.Marshal(struct {
		Program   GraphInlineProgram    `json:"program"`
		Decisions []GraphInlineDecision `json:"decisions"`
	}{out, decisions})
	if err != nil {
		return GraphInlineProgram{}, GraphInlineReceipt{}, err
	}
	digest := sha256.Sum256(encoded)
	receipt.Digest = "sha256:" + hex.EncodeToString(digest[:])
	return out, receipt, nil
}

func instructionCost(instructions []GraphInlineInstruction) int {
	cost := 0
	for _, instruction := range instructions {
		if instruction.Operation != "noop" && instruction.Reference == "" {
			cost++
		}
	}
	return cost
}

type Activations struct {
	Seq    int
	Hidden [][]float32 // [NumLayers+1] each len seq*hidden
	Logits [][]float32 // [seq] each len vocab
}

// rope precomputes cos/sin for every (position, freq) once per forward.
type rope struct {
	cos, sin [][]float32 // [pos][half]
}

func newRope(cfg Config, seq int) rope {
	return newRopeForLayer(cfg, 0, seq)
}

func newRopeForLayer(cfg Config, layer, seq int) rope {
	r := rope{cos: make([][]float32, seq), sin: make([][]float32, seq)}
	inv := invFreq(cfg, layer)
	scale := cfg.ropeAttentionFactor()
	for p := 0; p < seq; p++ {
		r.cos[p], r.sin[p] = ropeRowFromInvScaled(inv, p, scale)
	}
	return r
}

func (r rope) apply(hv []float32, p int) {
	applyRopeRow(hv, r.cos[p], r.sin[p])
}

func (m *Model) requireV41NativeUnsupported(path string) {
	if err := refuseDeepSeekV41Native(m.Cfg); err != nil {
		panic(fmt.Errorf("%s: %w", path, err))
	}
}

func (m *Model) Forward(ids []int) *Activations {
	if m.Cfg.IsDeepSeekV41() {
		if err := m.v41ForwardAdmitted(); err != nil {
			panic(err)
		}
		act, err := m.forwardV41(ids, nil)
		if err != nil {
			panic(err)
		}
		return act
	}
	if m.Cfg.GLM5Next {
		return m.forwardGLM5Next(m.glm5NextEmbed(ids))
	}
	return m.forwardHiddenRows(m.embedBand(ids))
}

func (m *Model) forwardHiddenRows(x [][]float32) *Activations {
	cfg := m.Cfg
	seq := len(x)
	act := &Activations{Seq: seq, Hidden: [][]float32{flatten(x)}}
	var glmDsaSharedTopK [][]int
	var m4PostAttn [][][]float32
	if cfg.isMiniMaxM4() {
		m4PostAttn = make([][][]float32, cfg.NumLayers)
	}
	gemma4 := cfg.isGemma4()
	var gemma4RopeFreqs []float64
	if gemma4 {
		gemma4RopeFreqs = m.gemma4RopeFreqs()
	}
	for l := 0; l < cfg.NumLayers; l++ {
		switch {
		case gemma4:
			m.layerGemma4(l, x, gemma4RopeFreqs)
		case cfg.usesMLAMoELayout():
			m.layerGLMDsa(l, x, newRopeForLayer(cfg, l, seq), &glmDsaSharedTopK)
		case cfg.isMiniMaxM4():
			m4PostAttn[l] = m.layerMiniMaxM4(l, x, m4PostAttn, newRopeForLayer(cfg, l, seq))
		case cfg.isMiniMaxSparseAttn():
			m.layerMiniMax(l, x, newRopeForLayer(cfg, l, seq))
		default:
			m.layer(l, x, newRopeForLayer(cfg, l, seq))
		}
		act.Hidden = append(act.Hidden, flatten(x))
	}

	m.fillSeqLogits(act, x)
	return act
}

func (m *Model) fillSeqLogits(act *Activations, x [][]float32) {
	act.Logits = make([][]float32, act.Seq)
	for t := 0; t < act.Seq; t++ {
		act.Logits[t] = m.logitsFromHidden(x[t])
	}
}

func (m *Model) logitsFromHidden(x []float32) []float32 {
	cfg := m.Cfg
	mat := residentKernel{m}
	xf := m.finalNorm(x)
	logits := mat.mul(m.headName(), mat.prep(xf), cfg.VocabSize, cfg.HiddenSize)
	logitScaleInPlace(logits, cfg)
	return logits
}

func (m *Model) layer(l int, x [][]float32, rp rope) {
	cfg := m.Cfg
	eps := float32(cfg.RMSNormEps)
	attnNorm := m.attentionNorms(l)
	topo := cfg.BlockTopology

	attnSub := func(xn [][]float32) [][]float32 { return m.attnSeq(l, xn, rp) }
	// mlpSub returns the per-position SwiGLU MLP outputs for normalized inputs.
	mlpSub := func(xn [][]float32) [][]float32 { return m.mlpSeq(l, xn) }

	if cfg.isLinearAttnLayer(l) {
		linAttnSub := func(xn [][]float32) [][]float32 {
			if gdnBatchedPrefill {
				return m.linearAttnSeqBatched(l, xn)
			}
			return m.linearAttnSeq(l, xn)
		}
		composeSeqSublayer(topo, x, attnNorm, eps, cfg, linAttnSub)
		composeSeqSublayer(topo, x, m.mlpNorms(l), eps, cfg, mlpSub)
		return
	}

	m.composeSeqBlock(l, topo, x, attnNorm, eps, cfg, attnSub, mlpSub)
}

func (m *Model) layerGLMDsa(l int, x [][]float32, rp rope, sharedTopK *[][]int) {
	cfg := m.Cfg
	eps := float32(cfg.RMSNormEps)
	attnNorm := m.attentionNorms(l)
	topo := cfg.BlockTopology
	attnSub := func(xn [][]float32) [][]float32 {
		return m.glmDsaAttnSeqShared(l, xn, sharedTopK)
	}
	mlpSub := func(xn [][]float32) [][]float32 { return m.mlpSeq(l, xn) }

	m.composeSeqBlock(l, topo, x, attnNorm, eps, cfg, attnSub, mlpSub)
}

func (m *Model) attnSeq(l int, xn [][]float32, rp rope) [][]float32 {
	cfg := m.Cfg
	H, hd := cfg.HiddenSize, cfg.HeadDim
	if cfg.usesMLAMoELayout() {
		return m.glmDsaAttnSeqShared(l, xn, nil)
	}
	nH, nKV := cfg.NumHeads, cfg.NumKVHeads
	grp := cfg.GroupSize()
	seq := len(xn)
	attnCap := float32(cfg.AttnSoftcap)
	p := func(s string) string { return layerName(l, s) }
	mat := residentKernel{m}

	// per-position q,k,v after norm + projection (+ optional bias, + optional qk-norm).
	q := make([][]float32, seq) // [seq][nH*hd]
	k := make([][]float32, seq) // [seq][nKV*hd]
	v := make([][]float32, seq) // [seq][nKV*hd]
	gated := cfg.AttnOutputGate
	qWidth := nH * hd
	if gated {
		qWidth = 2 * nH * hd
	}
	var gates [][]float32
	if gated {
		gates = make([][]float32, seq)
	}
	for t := 0; t < seq; t++ {
		xp := mat.prep(xn[t])
		if gated {
			qf := mat.mul(p("self_attn.q_proj.weight"), xp, qWidth, H)
			q[t], gates[t] = splitPackedQueryGate(qf, nH, hd)
		} else {
			q[t] = mat.mul(p("self_attn.q_proj.weight"), xp, nH*hd, H)
		}
		k[t] = mat.mul(p("self_attn.k_proj.weight"), xp, nKV*hd, H)
		v[t] = mat.mul(p("self_attn.v_proj.weight"), xp, nKV*hd, H)
		m.applyProjBias(l, q[t], k[t], v[t])
		// qk-norm AFTER projection, BEFORE RoPE; no-op for Llama.
		m.applyLayerQKNorm(l, q[t], k[t])
		// RoPE per head on q and k, through the shared single-row builder.
		if !cfg.Alibi {
			ropeRowQKInto(q[t], k[t], rp.cos[t], rp.sin[t], hd, nH, nKV)
		}
	}

	W := cfg.windowForLayer(l)
	scale := cfg.attnScale()
	attnOut := make([][]float32, seq) // [seq][nH*hd]
	for t := 0; t < seq; t++ {
		attnOut[t] = make([]float32, nH*hd)
		lo := 0
		if W >= 0 {
			if lo = t - W + 1; lo < 0 {
				lo = 0
			}
		}
		for h := 0; h < nH; h++ {
			kvh := h / grp
			qh := q[t][h*hd : (h+1)*hd]
			// scores over keys lo..t (causal, optionally windowed)
			scores := make([]float32, t+1-lo)
			for j := lo; j <= t; j++ {
				kh := k[j][kvh*hd : (kvh+1)*hd]
				scores[j-lo] = dot(qh, kh)*scale + cfg.alibiScoreBias(h, j, seq)
			}
			softcapInPlace(scores, attnCap)
			m.softmaxAttentionScores(l, h, scores)
			if m.attnObs != nil { // #852: emit the post-softmax row (copy-out, math untouched)
				emitAttnRow(m.attnObs, l, t, h, lo, scores)
			}
			// weighted sum of values
			o := attnOut[t][h*hd : (h+1)*hd]
			for j := lo; j <= t; j++ {
				vh := v[j][kvh*hd : (kvh+1)*hd]
				w := scores[j-lo]
				saxpy(o, vh, w)
			}
		}
		if gated {
			gt := gates[t]
			for i := 0; i < nH*hd; i++ {
				attnOut[t][i] *= sigmoidf(gt[i])
			}
		}
		attnOut[t] = mat.mul(p("self_attn.o_proj.weight"), mat.prep(attnOut[t]), H, nH*hd)
		m.addBiasIfPresent(attnOut[t], p("self_attn.o_proj.bias"))
	}
	return attnOut
}

func splitPackedQueryGate(packed []float32, heads, headDim int) ([]float32, []float32) {
	query := make([]float32, heads*headDim)
	gate := make([]float32, heads*headDim)
	for h := 0; h < heads; h++ {
		copy(vectorHead(query, h, headDim), packed[h*2*headDim:h*2*headDim+headDim])
		copy(vectorHead(gate, h, headDim), packed[h*2*headDim+headDim:h*2*headDim+2*headDim])
	}
	return query, gate
}

func (m *Model) glmDsaAttnSeqShared(l int, xn [][]float32, sharedTopK *[][]int) [][]float32 {
	cfg := m.Cfg
	seq := len(xn)
	xnFlat := flatten(xn)
	var topK [][]int
	if cfg.IndexNHeads == 0 {
		full := glmDsaPositions(seq)
		topK = make([][]int, seq)
		for t := range topK {
			topK[t] = full
		}
	} else if glmDsaIndexerIsDense(cfg, l) {
		full := glmDsaPositions(seq)
		topK = make([][]int, seq)
		for t := range topK {
			topK[t] = full
		}
		if sharedTopK != nil {
			*sharedTopK = nil
		}
	} else if glmDsaIndexerIsShared(cfg, l) {
		if sharedTopK == nil || *sharedTopK == nil {
			panic("model: glm_moe_dsa shared indexer without previous full indexer")
		}
		topK = cloneIndexDecision(*sharedTopK)
	} else {
		if !glmDsaIndexerIsFull(cfg, l) {
			panic("model: glm_moe_dsa unknown indexer type")
		}
		var ok bool
		topK, ok = glmDsaTopKIndicesNormed(m, l, xnFlat, seq)
		if !ok {
			panic("model: glm_moe_dsa top-k failed")
		}
		if sharedTopK != nil {
			*sharedTopK = cloneIndexDecision(topK)
		}
	}
	out, ok := glmDsaAttentionOutputFromTopKNormed(m, l, xnFlat, seq, topK)
	if !ok {
		panic("model: glm_moe_dsa attention failed")
	}
	return splitFlatRows(out, seq, cfg.HiddenSize)
}

func (m *Model) mlpSeq(l int, xn [][]float32) [][]float32 {
	out := make([][]float32, len(xn))
	ffn := m.ffnForLayer(l)
	mat := residentKernel{m}
	for t := range xn {
		if m.routeObs != nil {
			m.routePos = t
		}
		out[t] = ffn.apply(m, l, mat.prep(xn[t]), mat)
	}
	return out
}

// normSeq normalizes each position's vector with the supplied norm weights.
func normSeq(x [][]float32, n normWeights, eps float32, cfg Config) [][]float32 {
	out := make([][]float32, len(x))
	for t := range x {
		out[t] = normCfg(x[t], n.pre, n.preBias, eps, cfg)
	}
	return out
}

type seqSublayer func(xn [][]float32) [][]float32

func (m *Model) composeSeqBlock(l int, topo BlockTopology, x [][]float32, attnNorm normWeights, eps float32, cfg Config, attnSub, mlpSub seqSublayer) {
	if topo == ParallelResidual {
		mlpNorm := m.parallelMLPNorms(l, attnNorm)
		o := attnSub(normSeq(x, attnNorm, eps, cfg))
		d := mlpSub(normSeq(x, mlpNorm, eps, cfg))
		for t := range x {
			for i := range x[t] {
				x[t][i] += o[t][i] + d[t][i]
			}
		}
		return
	}
	composeSeqSublayer(topo, x, attnNorm, eps, cfg, attnSub)
	composeSeqSublayer(topo, x, m.mlpNorms(l), eps, cfg, mlpSub)
}

func composeSeqSublayer(t BlockTopology, x [][]float32, n normWeights, eps float32, cfg Config, body seqSublayer) {
	H := len(x[0])
	switch t {
	case PostNorm:
		addPostNormed(x, body(x), n, eps, cfg, H) // sub-layer reads the RAW residual stream
	case SandwichNorm:
		addPostNormed(x, body(normSeq(x, n, eps, cfg)), n, eps, cfg, H)
	default: // PreNorm — verbatim Llama
		out := body(normSeq(x, n, eps, cfg))
		for tt := range x {
			for i := 0; i < H; i++ {
				x[tt][i] += out[tt][i]
			}
		}
	}
}

func addPostNormed(x, out [][]float32, n normWeights, eps float32, cfg Config, H int) {
	for tt := range x {
		nout := normCfg(out[tt], n.post, n.postBias, eps, cfg)
		for i := 0; i < H; i++ {
			x[tt][i] += nout[i]
		}
	}
}

func rmsnorm(x, w []float32, eps float32) []float32 {
	return norm.SerialRMSNorm(x, w, eps)
}

func rmsnormInto(dst, x, w []float32, eps float32) {
	ss := fdot(x, x)
	inv := float32(1.0 / math.Sqrt(float64(ss/float32(len(x))+eps)))
	for i, v := range x {
		dst[i] = v * inv * w[i]
	}
}

func matRows(w, x []float32, out, in int) []float32 {
	y := make([]float32, out)
	for o := 0; o < out; o++ {
		y[o] = fdot(w[o*in:o*in+in], x)
	}
	return y
}

func dot(a, b []float32) float32 {
	var s float32
	for i := range a {
		s += a[i] * b[i]
	}
	return s
}

func softmaxInPlace(s []float32) { softmax.InPlace(s) }

func silu(z float32) float32 { return activation.SiLU(z) }

func addBias(y, b []float32) {
	for i := range y {
		y[i] += b[i]
	}
}

func flatten(x [][]float32) []float32 {
	if len(x) == 0 {
		return nil
	}
	H := len(x[0])
	out := make([]float32, len(x)*H)
	for t := range x {
		copy(out[t*H:], x[t])
	}
	return out
}

func itoa(n int) string {
	if n == 0 {
		return "0"
	}
	var buf [20]byte
	i := len(buf)
	for n > 0 {
		i--
		buf[i] = byte('0' + n%10)
		n /= 10
	}
	return string(buf[i:])
}

func PromoteRegionSlots(graph compute.RegionSlotGraph) (compute.RegionSlotGraph, compute.RegionSlotReceipt, error) {
	declared := make(map[string]bool)
	blocked := make(map[string]bool)
	if err := inspectRegionSlots(graph.Ops, declared, blocked, false); err != nil {
		return compute.RegionSlotGraph{}, compute.RegionSlotReceipt{}, err
	}

	names := make([]string, 0, len(declared))
	for name := range declared {
		names = append(names, name)
	}
	sort.Strings(names)

	receipt := compute.RegionSlotReceipt{Promotions: make([]compute.RegionSlotPromotion, 0, len(names))}
	promoted := make(map[string]bool, len(names))
	for _, name := range names {
		promotion := compute.RegionSlotPromotion{Slot: name, Action: "promote"}
		if blocked[name] {
			promotion.Action = "keep"
			promotion.Reason = "unknown-region-use"
		} else {
			promoted[name] = true
		}
		receipt.Promotions = append(receipt.Promotions, promotion)
	}

	state := make(map[string]string, len(promoted))
	debug := make(map[string]string, len(promoted))
	for name := range promoted {
		state[name] = "undef." + name
	}
	ops, _, _ := promoteRegionOps(graph.Ops, state, debug, promoted)
	return compute.RegionSlotGraph{Ops: ops}, receipt, nil
}

func inspectRegionSlots(ops []compute.RegionSlotOp, declared, blocked map[string]bool, unknown bool) error {
	for _, op := range ops {
		if op.Slot != "" && unknown {
			blocked[op.Slot] = true
		}
		switch op.Kind {
		case compute.RegionSlotDeclare:
			if op.Slot == "" {
				return fmt.Errorf("slot declaration is missing a name")
			}
			if declared[op.Slot] {
				return fmt.Errorf("duplicate slot %q", op.Slot)
			}
			declared[op.Slot] = true
		case compute.RegionSlotLoad, compute.RegionSlotStore:
			if op.Slot == "" {
				return fmt.Errorf("%s is missing a slot", op.Kind)
			}
		case compute.RegionSlotIf:
			if err := inspectRegionSlots(op.Then, declared, blocked, unknown); err != nil {
				return err
			}
			if err := inspectRegionSlots(op.Else, declared, blocked, unknown); err != nil {
				return err
			}
		case compute.RegionSlotLoop:
			if err := inspectRegionSlots(op.Body, declared, blocked, unknown); err != nil {
				return err
			}
		case compute.RegionSlotUnknown:
			if err := inspectRegionSlots(op.Body, declared, blocked, true); err != nil {
				return err
			}
		}
	}
	return nil
}

func promoteRegionOps(ops []compute.RegionSlotOp, state, debug map[string]string, promoted map[string]bool) ([]compute.RegionSlotOp, map[string]string, map[string]string) {
	out := make([]compute.RegionSlotOp, 0, len(ops))
	for _, op := range ops {
		switch op.Kind {
		case compute.RegionSlotDeclare:
			if promoted[op.Slot] {
				state[op.Slot] = "undef." + op.Slot
				if op.Debug != "" {
					debug[op.Slot] = op.Debug
				}
				continue
			}
		case compute.RegionSlotStore:
			if promoted[op.Slot] {
				state[op.Slot] = op.Value
				if op.Debug != "" {
					debug[op.Slot] = op.Debug
				}
				continue
			}
		case compute.RegionSlotLoad:
			if promoted[op.Slot] {
				slot := op.Slot
				op.Kind = compute.RegionSlotConst
				op.Value = state[slot]
				op.Slot = ""
				if op.Debug == "" {
					op.Debug = debug[slot]
				}
			}
		case compute.RegionSlotIf:
			thenState, thenDebug := cloneRegionState(state), cloneRegionState(debug)
			elseState, elseDebug := cloneRegionState(state), cloneRegionState(debug)
			op.Then, thenState, thenDebug = promoteRegionOps(op.Then, thenState, thenDebug, promoted)
			op.Else, elseState, elseDebug = promoteRegionOps(op.Else, elseState, elseDebug, promoted)
			for _, slot := range sortedChangedSlots(state, thenState, elseState) {
				input := state[slot]
				result := nextRegionValue(op.Name, slot)
				binding := firstRegionDebug(thenDebug[slot], elseDebug[slot], debug[slot])
				op.Then = append(op.Then, compute.RegionSlotOp{Kind: compute.RegionSlotConst, Name: "yield." + slot, Value: thenState[slot], Debug: thenDebug[slot]})
				op.Else = append(op.Else, compute.RegionSlotOp{Kind: compute.RegionSlotConst, Name: "yield." + slot, Value: elseState[slot], Debug: elseDebug[slot]})
				op.Carries = append(op.Carries, compute.RegionSlotCarry{Slot: slot, Input: input, Output: result, Debug: binding})
				state[slot], debug[slot] = result, binding
			}
		case compute.RegionSlotLoop:
			before := cloneRegionState(state)
			bodyState, bodyDebug := cloneRegionState(state), cloneRegionState(debug)
			op.Body, bodyState, bodyDebug = promoteRegionOps(op.Body, bodyState, bodyDebug, promoted)
			for _, slot := range sortedChangedSlots(before, bodyState) {
				result := nextRegionValue(op.Name, slot)
				argument := result + ".arg"
				rewriteRegionValue(op.Body, before[slot], argument)
				op.Body = append(op.Body, compute.RegionSlotOp{Kind: compute.RegionSlotConst, Name: "yield." + slot, Value: bodyState[slot], Debug: bodyDebug[slot]})
				binding := firstRegionDebug(bodyDebug[slot], debug[slot])
				op.Carries = append(op.Carries, compute.RegionSlotCarry{Slot: slot, Input: before[slot], Argument: argument, Output: result, Debug: binding})
				state[slot], debug[slot] = result, binding
			}
		}
		out = append(out, op)
	}
	return out, state, debug
}

func cloneRegionState(in map[string]string) map[string]string {
	out := make(map[string]string, len(in))
	for key, value := range in {
		out[key] = value
	}
	return out
}

func sortedChangedSlots(base map[string]string, variants ...map[string]string) []string {
	changed := make([]string, 0)
	for slot, value := range base {
		for _, variant := range variants {
			if variant[slot] != value {
				changed = append(changed, slot)
				break
			}
		}
	}
	sort.Strings(changed)
	return changed
}

func nextRegionValue(region, slot string) string {
	if region == "" {
		region = "region"
	}
	return region + "." + slot
}

func firstRegionDebug(values ...string) string {
	for _, value := range values {
		if value != "" {
			return value
		}
	}
	return ""
}

func rewriteRegionValue(ops []compute.RegionSlotOp, from, to string) {
	for i := range ops {
		if ops[i].Value == from {
			ops[i].Value = to
		}
		for carry := range ops[i].Carries {
			if ops[i].Carries[carry].Input == from {
				ops[i].Carries[carry].Input = to
			}
		}
		rewriteRegionValue(ops[i].Then, from, to)
		rewriteRegionValue(ops[i].Else, from, to)
		rewriteRegionValue(ops[i].Body, from, to)
	}
}
