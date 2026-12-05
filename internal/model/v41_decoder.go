package model

import (
	"errors"
	"fmt"
)

var ErrV41DecoderGeometry = errors.New("model: DeepSeek V4.1 decoder geometry is not admitted")

var ErrV41DecoderToken = errors.New("model: DeepSeek V4.1 decoder token id is malformed")

type V41DecoderTail string

const (
	V41TailFinalNorm V41DecoderTail = "final_norm"
	V41TailHead      V41DecoderTail = "head"
	V41TailLogits    V41DecoderTail = "logits"
)

type V41DecoderError struct {
	Stage V41DecoderTail
	Err   error
}

func (e *V41DecoderError) Error() string {
	if e == nil {
		return "model: nil V4.1 decoder error"
	}
	if e.Err != nil {
		return fmt.Sprintf("model: V4.1 decoder tail %s: %v", e.Stage, e.Err)
	}
	return fmt.Sprintf("model: V4.1 decoder tail %s failed", e.Stage)
}

func (e *V41DecoderError) Unwrap() error {
	if e == nil {
		return nil
	}
	return e.Err
}

func v41DecoderTailErr(stage V41DecoderTail, err error) error {
	if err == nil {
		err = ErrV41DecoderGeometry
	}
	return &V41DecoderError{Stage: stage, Err: err}
}

const V41DecoderWidth = 5120

const V41DecoderLayers = 40

type V41TextDecoderGeometry struct {
	HiddenSize int
	NumLayers  int
	VocabSize  int
}

func V41DecoderGeometryFor(cfg Config) (V41TextDecoderGeometry, error) {
	geom, err := v41DecoderGeometryOf(cfg)
	if err != nil {
		return V41TextDecoderGeometry{}, err
	}
	if geom.HiddenSize != V41DecoderWidth {
		return V41TextDecoderGeometry{}, v41DecoderTailErr(V41TailFinalNorm,
			fmt.Errorf("%w: hidden size %d, want pinned %d", ErrV41DecoderGeometry, geom.HiddenSize, V41DecoderWidth))
	}
	if geom.NumLayers != V41DecoderLayers {
		return V41TextDecoderGeometry{}, v41DecoderTailErr(V41TailFinalNorm,
			fmt.Errorf("%w: decoder depth %d, want pinned %d", ErrV41DecoderGeometry, geom.NumLayers, V41DecoderLayers))
	}
	return geom, nil
}

func v41DecoderGeometryOf(cfg Config) (V41TextDecoderGeometry, error) {
	if !cfg.IsDeepSeekV41() {
		return V41TextDecoderGeometry{}, v41DecoderTailErr(V41TailFinalNorm,
			fmt.Errorf("%w: config is not DeepSeek V4.1", ErrV41DecoderGeometry))
	}
	if cfg.HiddenSize <= 0 {
		return V41TextDecoderGeometry{}, v41DecoderTailErr(V41TailFinalNorm,
			fmt.Errorf("%w: hidden size %d is not positive", ErrV41DecoderGeometry, cfg.HiddenSize))
	}
	if cfg.NumLayers <= 0 {
		return V41TextDecoderGeometry{}, v41DecoderTailErr(V41TailFinalNorm,
			fmt.Errorf("%w: decoder depth %d is not positive", ErrV41DecoderGeometry, cfg.NumLayers))
	}
	if cfg.VocabSize <= 0 {
		return V41TextDecoderGeometry{}, v41DecoderTailErr(V41TailHead,
			fmt.Errorf("%w: vocabulary size %d is not positive", ErrV41DecoderGeometry, cfg.VocabSize))
	}
	return V41TextDecoderGeometry{HiddenSize: cfg.HiddenSize, NumLayers: cfg.NumLayers, VocabSize: cfg.VocabSize}, nil
}

func (m *Model) v41FinalNorm(x []float32, geom V41TextDecoderGeometry) ([]float32, error) {
	if m == nil || len(m.manifest) == 0 {
		return nil, v41DecoderTailErr(V41TailFinalNorm,
			fmt.Errorf("%w: final norm weights absent", ErrV41NativeUnsupported))
	}
	if len(x) != geom.HiddenSize {
		return nil, v41DecoderTailErr(V41TailFinalNorm,
			fmt.Errorf("%w: final norm width %d, want %d", ErrV41DecoderGeometry, len(x), geom.HiddenSize))
	}
	w, ok := m.manifest["model.norm.weight"]
	if !ok {
		return nil, v41DecoderTailErr(V41TailFinalNorm,
			fmt.Errorf("%w: missing model.norm.weight", ErrV41DecoderGeometry))
	}
	if len(w.Shape) != 1 || w.Shape[0] != geom.HiddenSize {
		return nil, v41DecoderTailErr(V41TailFinalNorm,
			fmt.Errorf("%w: model.norm.weight shape %v, want [%d]", ErrV41DecoderGeometry, w.Shape, geom.HiddenSize))
	}
	return rmsnormCfg(x, m.tensor("model.norm.weight"), float32(m.Cfg.RMSNormEps), m.Cfg), nil
}

func (m *Model) v41OutputHead(xf []float32, geom V41TextDecoderGeometry) ([]float32, error) {
	if m == nil || len(m.manifest) == 0 {
		return nil, v41DecoderTailErr(V41TailHead,
			fmt.Errorf("%w: output head weights absent", ErrV41NativeUnsupported))
	}
	headName := "lm_head.weight"
	if !m.has(headName) {
		if !m.has("model.embed_tokens.weight") {
			return nil, v41DecoderTailErr(V41TailHead,
				fmt.Errorf("%w: neither lm_head.weight nor a tied embedding is present", ErrV41DecoderGeometry))
		}
		headName = "model.embed_tokens.weight"
	}
	meta := m.manifest[headName]
	if len(meta.Shape) != 2 || meta.Shape[0] != geom.VocabSize || meta.Shape[1] != geom.HiddenSize {
		return nil, v41DecoderTailErr(V41TailHead,
			fmt.Errorf("%w: %s shape %v, want [%d,%d]", ErrV41DecoderGeometry, headName, meta.Shape, geom.VocabSize, geom.HiddenSize))
	}
	if len(xf) != geom.HiddenSize {
		return nil, v41DecoderTailErr(V41TailHead,
			fmt.Errorf("%w: head input width %d, want %d", ErrV41DecoderGeometry, len(xf), geom.HiddenSize))
	}
	logits := matRows(m.tensor(headName), xf, geom.VocabSize, geom.HiddenSize)
	logitScaleInPlace(logits, m.Cfg)
	return logits, nil
}

func (m *Model) v41OutputTail(x []float32, geom V41TextDecoderGeometry) ([]float32, error) {
	xf, err := m.v41FinalNorm(x, geom)
	if err != nil {
		return nil, err
	}
	logits, err := m.v41OutputHead(xf, geom)
	if err != nil {
		return nil, err
	}
	if len(logits) != geom.VocabSize {
		return nil, v41DecoderTailErr(V41TailLogits,
			fmt.Errorf("%w: head emitted %d logits, want %d", ErrV41DecoderGeometry, len(logits), geom.VocabSize))
	}
	return logits, nil
}

type V41DecodeState struct {
	fwd *v41ForwardState
}

// fwd returns the persistent assembly state, allocating it on first use.
func (s *V41DecodeState) forwardState() *v41ForwardState {
	if s.fwd == nil {
		s.fwd = &v41ForwardState{}
	}
	return s.fwd
}

func (s *V41DecodeState) History() []int {
	if s == nil || s.fwd == nil {
		return nil
	}
	return append([]int(nil), s.fwd.history...)
}

// Reset clears the continuation state so the next Prefill starts a new session.
func (s *V41DecodeState) Reset() {
	if s != nil {
		s.fwd = nil
	}
}

type V41TextDecoder struct {
	Model *Model
	State *V41DecodeState
}

func NewV41TextDecoder(m *Model) (*V41TextDecoder, error) {
	if m == nil {
		return nil, v41DecoderTailErr(V41TailFinalNorm,
			fmt.Errorf("%w: nil model", ErrV41DecoderGeometry))
	}
	if !m.Cfg.IsDeepSeekV41() {
		return nil, v41DecoderTailErr(V41TailFinalNorm,
			fmt.Errorf("%w: config is not DeepSeek V4.1", ErrV41DecoderGeometry))
	}
	if _, err := v41DecoderGeometryOf(m.Cfg); err != nil {
		return nil, err
	}
	return &V41TextDecoder{Model: m, State: &V41DecodeState{}}, nil
}

func (d *V41TextDecoder) v41CheckIDs(ids []int, geom V41TextDecoderGeometry) error {
	for _, id := range ids {
		if id < 0 || id >= geom.VocabSize {
			return v41DecoderTailErr(V41TailLogits,
				fmt.Errorf("%w: token id %d out of range [0,%d)", ErrV41DecoderToken, id, geom.VocabSize))
		}
	}
	return nil
}

func (d *V41TextDecoder) Prefill(ids []int) ([]float32, error) {
	if d == nil || d.Model == nil {
		return nil, v41DecoderTailErr(V41TailFinalNorm,
			fmt.Errorf("%w: nil decoder", ErrV41DecoderGeometry))
	}
	if d.State == nil {
		d.State = &V41DecodeState{}
	}
	if len(ids) == 0 {
		return nil, nil
	}
	geom, err := v41DecoderGeometryOf(d.Model.Cfg)
	if err != nil {
		return nil, err
	}
	if err := d.v41CheckIDs(ids, geom); err != nil {
		return nil, err
	}
	if err := d.Model.v41ForwardAdmitted(); err != nil {
		return nil, err
	}
	act, err := d.Model.forwardV41(ids, d.State.v41ForwardState())
	if err != nil {
		return nil, err
	}
	logits := lastLogits(act)
	if len(logits) == 0 {
		return nil, v41DecoderTailErr(V41TailLogits,
			fmt.Errorf("%w: prefill produced no logits", ErrV41DecoderGeometry))
	}
	return logits, nil
}

func (d *V41TextDecoder) Step(id int) ([]float32, error) {
	if d == nil || d.Model == nil {
		return nil, v41DecoderTailErr(V41TailFinalNorm,
			fmt.Errorf("%w: nil decoder", ErrV41DecoderGeometry))
	}
	if d.State == nil {
		d.State = &V41DecodeState{}
	}
	if len(d.State.History()) == 0 {
		return nil, v41DecoderTailErr(V41TailLogits,
			fmt.Errorf("%w: step before any prefill has no committed history", ErrV41DecoderGeometry))
	}
	geom, err := v41DecoderGeometryOf(d.Model.Cfg)
	if err != nil {
		return nil, err
	}
	if err := d.v41CheckIDs([]int{id}, geom); err != nil {
		return nil, err
	}
	if err := d.Model.v41ForwardAdmitted(); err != nil {
		return nil, err
	}
	act, err := d.Model.forwardV41([]int{id}, d.State.v41ForwardState())
	if err != nil {
		return nil, err
	}
	logits := lastLogits(act)
	if len(logits) == 0 {
		return nil, v41DecoderTailErr(V41TailLogits,
			fmt.Errorf("%w: step produced no logits", ErrV41DecoderGeometry))
	}
	return logits, nil
}

func (d *V41TextDecoder) Tail(x []float32) ([]float32, error) {
	if d == nil || d.Model == nil {
		return nil, v41DecoderTailErr(V41TailFinalNorm,
			fmt.Errorf("%w: nil decoder", ErrV41DecoderGeometry))
	}
	geom, err := v41DecoderGeometryOf(d.Model.Cfg)
	if err != nil {
		return nil, err
	}
	return d.Model.v41OutputTail(x, geom)
}

func (s *V41DecodeState) v41ForwardState() *v41ForwardState {
	if s == nil {
		return &v41ForwardState{}
	}
	return s.forwardState()
}
