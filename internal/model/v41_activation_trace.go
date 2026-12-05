package model

import (
	"fmt"
	"sort"
	"strconv"
	"strings"

	"github.com/anthony-chaudhary/fak/internal/computetrace"
)

const (
	v41ActivationTraceOperation = "v41.activation"

	v41ActivationTraceMaxSamples = 8

	v41TraceStageQLatent     = "q_latent"
	v41TraceStageKVLatent    = "kv_latent"
	v41TraceStageAttnOut     = "attention_projected"
	v41TraceStageMoESum      = "moe_sum"
	v41TraceStageResidual    = "residual_streams"
	v41TraceCaptureBackend   = "host"
	v41TraceCaptureDeviceTag = "host"
)

type v41ActivationTraceState struct {
	inputDigest  string
	weightDigest string
	recorder     *computetrace.Recorder
	captureID    string
}

func (m *Model) v41ActivationTracer(ids []int) *v41ActivationTraceState {
	if m == nil || !computetrace.Enabled() {
		return nil
	}
	return &v41ActivationTraceState{
		inputDigest:  m.v41ActivationInputIdentity(ids),
		weightDigest: m.v41ActivationWeightIdentity(),
	}
}

func (s *v41ActivationTraceState) record(layer, token int, stage string, values []float32) bool {
	if s == nil || len(values) == 0 {
		return false
	}
	width := len(values)
	idx := computetrace.ActivationSampleIndices(width, v41ActivationTraceMaxSamples)
	vals := make([]float32, len(idx))
	for i, j := range idx {
		vals[i] = values[j]
	}
	s.emit(layer, token, stage, width, idx, vals)
	return true
}

func (s *v41ActivationTraceState) recordStreams(layer, token int, streams [][]float32) bool {
	if s == nil || len(streams) == 0 {
		return false
	}
	H := len(streams[0])
	for _, stream := range streams {
		if len(stream) != H {
			return false
		}
	}
	width := H * len(streams)
	if width == 0 {
		return false
	}
	idx := computetrace.ActivationSampleIndices(width, v41ActivationTraceMaxSamples)
	vals := make([]float32, len(idx))
	for i, j := range idx {
		vals[i] = streams[j/H][j%H]
	}
	s.emit(layer, token, v41TraceStageResidual, width, idx, vals)
	return true
}

func (s *v41ActivationTraceState) recordLayerStreams(layer int, streams [][][]float32, resident *v41MHCResident) error {
	if s == nil {
		return nil
	}
	if resident != nil {
		host, err := resident.hostStreams(layer)
		if err != nil {
			return err
		}
		streams = host
	}
	for t := range streams {
		s.recordStreams(layer, t, streams[t])
	}
	return nil
}

func (s *v41ActivationTraceState) recordStepStreams(layer, token int, streams [][]float32, resident *v41MHCResident) error {
	if s == nil {
		return nil
	}
	if resident != nil {
		host, err := resident.hostStreams(layer)
		if err != nil {
			return err
		}
		if len(host) != 1 {
			return fmt.Errorf("model: incremental activation readback has %d rows, want one", len(host))
		}
		streams = host[0]
	}
	s.recordStreams(layer, token, streams)
	return nil
}

func (s *v41ActivationTraceState) emit(layer, token int, stage string, width int, idx []int, vals []float32) {
	event := computetrace.Event{
		RunID:            s.captureID,
		RequestID:        s.captureID,
		Operation:        v41ActivationTraceOperation,
		Phase:            stage,
		Backend:          v41TraceCaptureBackend,
		Device:           v41TraceCaptureDeviceTag,
		Layer:            layer,
		Token:            token,
		InputDigest:      s.inputDigest,
		WeightDigest:     s.weightDigest,
		Shapes:           [][]int{{width}},
		SampleIndices:    idx,
		SampleValues:     vals,
		ProvenanceDigest: computetrace.Digest("v41-activation", s.weightDigest, stage),
		Status:           "ok",
	}
	if s.recorder != nil {
		s.recorder.Record(event)
		return
	}
	computetrace.Record(event)
}

func (m *Model) v41ActivationInputIdentity(ids []int) string {
	var b strings.Builder
	b.WriteString("tokens=")
	for i, id := range ids {
		if i != 0 {
			b.WriteByte(',')
		}
		b.WriteString(strconv.Itoa(id))
	}
	return computetrace.Digest(
		"v41-input",
		"deepseek-v4.1",
		m.v41ActivationConfigIdentity(),
		b.String(),
	)
}

func (m *Model) v41ActivationConfigIdentity() string {
	c := m.Cfg
	return strings.Join([]string{
		"layers=" + strconv.Itoa(c.NumLayers),
		"hidden=" + strconv.Itoa(c.HiddenSize),
		"heads=" + strconv.Itoa(c.NumHeads),
		"head_dim=" + strconv.Itoa(c.HeadDim),
		"experts=" + strconv.Itoa(c.NumExperts),
		"topk=" + strconv.Itoa(c.NumExpertsPerTok),
		"qlora=" + strconv.Itoa(c.QLoraRank),
		"olorank=" + strconv.Itoa(c.OLoraRank),
		"ogroups=" + strconv.Itoa(c.OGroups),
		"moe_inter=" + strconv.Itoa(c.MoEIntermediateSize),
	}, ";")
}

func (m *Model) v41ActivationWeightIdentity() string {
	if id, ok := m.AuthenticatedArtifactIdentity(); ok {
		return computetrace.Digest("v41-authenticated-weights/v1", id.ShardSetSHA256)
	}
	names := make([]string, 0, len(m.manifest))
	for name := range m.manifest {
		names = append(names, name)
	}
	sort.Strings(names)
	var b strings.Builder
	b.WriteString("manifest=")
	for i, name := range names {
		if i != 0 {
			b.WriteByte(';')
		}
		b.WriteString(name)
		b.WriteByte(':')
		shape := m.manifest[name].Shape
		for j, d := range shape {
			if j != 0 {
				b.WriteByte('x')
			}
			b.WriteString(strconv.Itoa(d))
		}
	}
	return computetrace.Digest("v41-unverified-manifest/v1", b.String())
}
