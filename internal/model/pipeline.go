package model

import (
	"encoding/binary"
	"fmt"
	"math"
)

type StageSpec struct {
	Lo, Hi int
	First  bool
	Last   bool
}

type PipelineStage struct {
	Spec  StageSpec
	Model *Model
}

// PartitionPlan is an ordered, validated tiling of [0,NumLayers) into stages.
type PartitionPlan struct {
	NumLayers int
	Stages    []StageSpec
}

func NewPartitionPlan(cfg Config, cuts []int) (PartitionPlan, error) {
	n := cfg.NumLayers
	bounds := make([]int, 0, len(cuts)+2)
	bounds = append(bounds, 0)
	bounds = append(bounds, cuts...)
	bounds = append(bounds, n)
	stages := make([]StageSpec, 0, len(bounds)-1)
	for i := 0; i+1 < len(bounds); i++ {
		stages = append(stages, StageSpec{
			Lo:    bounds[i],
			Hi:    bounds[i+1],
			First: i == 0,
			Last:  i+2 == len(bounds),
		})
	}
	p := PartitionPlan{NumLayers: n, Stages: stages}
	if err := p.Validate(cfg); err != nil {
		return PartitionPlan{}, err
	}
	return p, nil
}

func (p PartitionPlan) Validate(cfg Config) error {
	if len(p.Stages) == 0 {
		return fmt.Errorf("model: partition plan has no stages")
	}
	if p.NumLayers <= 0 {
		return fmt.Errorf("model: partition plan NumLayers = %d, want > 0", p.NumLayers)
	}
	var firstCount, lastCount int
	for i, s := range p.Stages {
		if s.Lo < 0 || s.Hi <= s.Lo || s.Hi > p.NumLayers {
			return fmt.Errorf("model: stage %d band [%d,%d) invalid for %d layers", i, s.Lo, s.Hi, p.NumLayers)
		}
		if i == 0 {
			if s.Lo != 0 {
				return fmt.Errorf("model: first stage band starts at %d, want 0", s.Lo)
			}
		} else if s.Lo != p.Stages[i-1].Hi {
			return fmt.Errorf("model: stage %d starts at %d but stage %d ends at %d (gap or overlap)", i, s.Lo, i-1, p.Stages[i-1].Hi)
		}
		if s.First {
			firstCount++
			if i != 0 {
				return fmt.Errorf("model: stage %d is marked First but is not the first stage", i)
			}
		}
		if s.Last {
			lastCount++
			if i != len(p.Stages)-1 {
				return fmt.Errorf("model: stage %d is marked Last but is not the last stage", i)
			}
		}
		if i > 0 && cfg.isGLMMoeDsa() && !glmDsaBandStartOK(cfg, s.Lo) {
			return fmt.Errorf("model: stage %d boundary at GLM shared-indexer layer %d (boundaries must fall on full- or dense-indexer layers)", i, s.Lo)
		}
	}
	if p.Stages[len(p.Stages)-1].Hi != p.NumLayers {
		return fmt.Errorf("model: last stage ends at %d, want %d (incomplete coverage)", p.Stages[len(p.Stages)-1].Hi, p.NumLayers)
	}
	if firstCount != 1 {
		return fmt.Errorf("model: partition plan has %d stages marked First, want exactly 1", firstCount)
	}
	if lastCount != 1 {
		return fmt.Errorf("model: partition plan has %d stages marked Last, want exactly 1", lastCount)
	}
	return nil
}

const hiddenHeaderBytes = 12

func MarshalHidden(x [][]float32, nextLo int) ([]byte, error) {
	seq := len(x)
	hidden := 0
	if seq > 0 {
		hidden = len(x[0])
	}
	for t := range x {
		if len(x[t]) != hidden {
			return nil, fmt.Errorf("model: MarshalHidden row %d len = %d, want uniform %d", t, len(x[t]), hidden)
		}
	}
	buf := make([]byte, hiddenHeaderBytes+seq*hidden*4)
	binary.LittleEndian.PutUint32(buf[0:4], uint32(seq))
	binary.LittleEndian.PutUint32(buf[4:8], uint32(hidden))
	binary.LittleEndian.PutUint32(buf[8:12], uint32(nextLo))
	off := hiddenHeaderBytes
	for t := 0; t < seq; t++ {
		for i := 0; i < hidden; i++ {
			binary.LittleEndian.PutUint32(buf[off:off+4], math.Float32bits(x[t][i]))
			off += 4
		}
	}
	return buf, nil
}

func UnmarshalHidden(b []byte) ([][]float32, int, error) {
	if len(b) < hiddenHeaderBytes {
		return nil, 0, fmt.Errorf("model: UnmarshalHidden buffer %d bytes, want >= %d header", len(b), hiddenHeaderBytes)
	}
	seq := int(int32(binary.LittleEndian.Uint32(b[0:4])))
	hidden := int(int32(binary.LittleEndian.Uint32(b[4:8])))
	nextLo := int(int32(binary.LittleEndian.Uint32(b[8:12])))
	if seq < 0 || hidden < 0 {
		return nil, 0, fmt.Errorf("model: UnmarshalHidden negative seq=%d hidden=%d", seq, hidden)
	}
	want := hiddenHeaderBytes + seq*hidden*4
	if len(b) != want {
		return nil, 0, fmt.Errorf("model: UnmarshalHidden buffer %d bytes, want %d for seq=%d hidden=%d", len(b), want, seq, hidden)
	}
	x := make([][]float32, seq)
	off := hiddenHeaderBytes
	for t := 0; t < seq; t++ {
		row := make([]float32, hidden)
		for i := 0; i < hidden; i++ {
			row[i] = math.Float32frombits(binary.LittleEndian.Uint32(b[off : off+4]))
			off += 4
		}
		x[t] = row
	}
	return x, nextLo, nil
}

type StageTransport interface {
	Send(hidden [][]float32, nextLo, dstStage int) ([][]float32, int, error)
}

type LocalTransport struct{}

func (LocalTransport) Send(hidden [][]float32, nextLo, dstStage int) ([][]float32, int, error) {
	payload, err := MarshalHidden(hidden, nextLo)
	if err != nil {
		return nil, 0, fmt.Errorf("model: marshal handoff into stage %d: %w", dstStage, err)
	}
	recv, gotLo, err := UnmarshalHidden(payload)
	if err != nil {
		return nil, 0, fmt.Errorf("model: unmarshal handoff into stage %d: %w", dstStage, err)
	}
	return recv, gotLo, nil
}

func handoff(transport StageTransport, hidden [][]float32, wantLo, dstStage int) ([][]float32, error) {
	if transport == nil {
		transport = LocalTransport{}
	}
	recv, gotLo, err := transport.Send(hidden, wantLo, dstStage)
	if err != nil {
		return nil, err
	}
	if gotLo != wantLo {
		return nil, fmt.Errorf("model: handoff resume layer %d != stage %d band start %d", gotLo, dstStage, wantLo)
	}
	return recv, nil
}

func RunPipeline(ids []int, stages []PipelineStage) ([][]float32, error) {
	return RunPipelineWith(ids, stages, LocalTransport{})
}

func RunPipelineWith(ids []int, stages []PipelineStage, transport StageTransport) ([][]float32, error) {
	if len(stages) == 0 {
		return nil, fmt.Errorf("model: RunPipeline has no stages")
	}
	cfg := stages[0].Model.Cfg
	specs := make([]StageSpec, len(stages))
	for i, st := range stages {
		if st.Model == nil {
			return nil, fmt.Errorf("model: RunPipeline stage %d has nil model", i)
		}
		if st.Model.Cfg.NumLayers != cfg.NumLayers {
			return nil, fmt.Errorf("model: RunPipeline stage %d NumLayers = %d, stage 0 = %d (mismatched checkpoints)", i, st.Model.Cfg.NumLayers, cfg.NumLayers)
		}
		specs[i] = st.Spec
	}
	plan := PartitionPlan{NumLayers: cfg.NumLayers, Stages: specs}
	if err := plan.Validate(cfg); err != nil {
		return nil, err
	}

	var x [][]float32
	for i, st := range stages {
		if i == 0 {
			x = st.Model.embedBand(ids)
		} else {
			recv, err := handoff(transport, x, st.Spec.Lo, i)
			if err != nil {
				return nil, err
			}
			x = recv
		}
		hidden, logits, err := st.Model.ForwardBand(x, st.Spec.Lo, st.Spec.Hi, st.Spec.Last)
		if err != nil {
			return nil, fmt.Errorf("model: stage %d ForwardBand [%d,%d): %w", i, st.Spec.Lo, st.Spec.Hi, err)
		}
		if st.Spec.Last {
			return logits, nil
		}
		x = hidden
	}
	return nil, fmt.Errorf("model: RunPipeline reached end without a Last stage")
}

func PipelineGenerate(prompt []int, n int, stages []PipelineStage) ([]int, error) {
	if len(prompt) == 0 {
		return nil, fmt.Errorf("model: PipelineGenerate needs a non-empty prompt")
	}
	if len(stages) == 0 {
		return nil, fmt.Errorf("model: PipelineGenerate has no stages")
	}
	cfg := stages[0].Model.Cfg
	ids := append([]int(nil), prompt...)
	out := make([]int, 0, n)
	for i := 0; i < n; i++ {
		logits, err := RunPipeline(ids, stages)
		if err != nil {
			return nil, fmt.Errorf("model: PipelineGenerate step %d: %w", i, err)
		}
		if len(logits) == 0 {
			return nil, fmt.Errorf("model: PipelineGenerate step %d produced no logits", i)
		}
		next := argmaxF32(logits[len(logits)-1])
		out = append(out, next)
		if cfg.IsEOS(next) {
			break
		}
		ids = append(ids, next)
	}
	return out, nil
}

type PipelineStageDecoder struct {
	Spec    StageSpec
	Session *Session
}

func NewPipelineStageDecoder(spec StageSpec, m *Model) *PipelineStageDecoder {
	s := m.NewSession()
	s.requireGLMDsaSession()
	return &PipelineStageDecoder{Spec: spec, Session: s}
}

func (d *PipelineStageDecoder) decode(id int, x []float32, pos int) ([]float32, error) {
	return d.Session.decodeBandGLMDsa(id, x, d.Spec.Lo, d.Spec.Hi, pos, d.Spec.First, d.Spec.Last)
}

func validateDecoderPlan(stages []*PipelineStageDecoder) (Config, error) {
	if len(stages) == 0 {
		return Config{}, fmt.Errorf("model: pipeline decode has no stages")
	}
	if stages[0] == nil || stages[0].Session == nil || stages[0].Session.M == nil {
		return Config{}, fmt.Errorf("model: pipeline decode stage 0 is nil")
	}
	cfg := stages[0].Session.M.Cfg
	specs := make([]StageSpec, len(stages))
	for i, st := range stages {
		if st == nil || st.Session == nil || st.Session.M == nil {
			return Config{}, fmt.Errorf("model: pipeline decode stage %d is nil", i)
		}
		if st.Session.M.Cfg.NumLayers != cfg.NumLayers {
			return Config{}, fmt.Errorf("model: pipeline decode stage %d NumLayers = %d, stage 0 = %d (mismatched checkpoints)", i, st.Session.M.Cfg.NumLayers, cfg.NumLayers)
		}
		specs[i] = st.Spec
	}
	plan := PartitionPlan{NumLayers: cfg.NumLayers, Stages: specs}
	if err := plan.Validate(cfg); err != nil {
		return Config{}, err
	}
	return cfg, nil
}

func ResetStageDecoders(stages []*PipelineStageDecoder) {
	for _, st := range stages {
		if st == nil || st.Session == nil || st.Session.M == nil {
			continue
		}
		st.Session.Cache = st.Session.M.NewSession().Cache
		st.Session.requireGLMDsaSession()
		st.Session.glmDsaSharedTopK = nil
	}
}

func assertBandAtPos(st *PipelineStageDecoder, pos int) error {
	c := st.Session.Cache.glm
	stride := glmDsaAttentionKStride(st.Session.M.Cfg)
	if stride <= 0 {
		return fmt.Errorf("model: bad GLM DSA K stride %d", stride)
	}
	have := len(c.K[st.Spec.Lo]) / stride
	if have != pos {
		return fmt.Errorf("band at position %d, want %d (cache drift)", have, pos)
	}
	return nil
}

func StepPipelineDecode(id, pos int, stages []*PipelineStageDecoder) ([]float32, error) {
	return StepPipelineDecodeWith(id, pos, stages, LocalTransport{})
}

func StepPipelineDecodeWith(id, pos int, stages []*PipelineStageDecoder, transport StageTransport) ([]float32, error) {
	var x []float32
	for i, st := range stages {
		if err := assertBandAtPos(st, pos); err != nil {
			return nil, fmt.Errorf("model: StepPipelineDecode stage %d: %w", i, err)
		}
		var xrow []float32
		if !st.Spec.First {
			recv, err := handoff(transport, [][]float32{x}, st.Spec.Lo, i)
			if err != nil {
				return nil, err
			}
			xrow = recv[0]
		}
		h, err := st.decode(id, xrow, pos)
		if err != nil {
			return nil, err
		}
		if st.Spec.Last {
			return st.Session.glmDsaHead(h), nil
		}
		x = h
	}
	return nil, fmt.Errorf("model: StepPipelineDecode reached end without a Last stage")
}

func PipelineGenerateIncremental(prompt []int, n int, stages []*PipelineStageDecoder) ([]int, error) {
	if len(prompt) == 0 {
		return nil, fmt.Errorf("model: PipelineGenerateIncremental needs a non-empty prompt")
	}
	cfg, err := validateDecoderPlan(stages)
	if err != nil {
		return nil, err
	}
	ResetStageDecoders(stages)
	var logits []float32
	for pos, id := range prompt {
		l, err := StepPipelineDecode(id, pos, stages)
		if err != nil {
			return nil, fmt.Errorf("model: PipelineGenerateIncremental prefill pos %d: %w", pos, err)
		}
		logits = l
	}
	out := make([]int, 0, n)
	pos := len(prompt)
	for i := 0; i < n; i++ {
		next := argmaxF32(logits)
		out = append(out, next)
		if cfg.IsEOS(next) {
			break
		}
		l, err := StepPipelineDecode(next, pos, stages)
		if err != nil {
			return nil, fmt.Errorf("model: PipelineGenerateIncremental decode %d: %w", i, err)
		}
		logits = l
		pos++
	}
	return out, nil
}
