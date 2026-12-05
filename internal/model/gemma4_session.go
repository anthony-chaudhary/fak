package model

import (
	"context"
	"errors"
	"fmt"
)

func (c Config) KVPrefixReuseSupported() bool { return !c.isGemma4() && !c.IsDeepSeekV41() }

func (s *Session) gemma4SessionModeWired() bool {
	return s.Backend == nil && !s.Metal && !s.MetalQ4K && s.PrecisionPolicy == nil
}

func (s *Session) requireGemma4Session() {
	if s.gemma4SessionModeWired() {
		return
	}
	panic(&ResidentQuantUnsupportedError{
		Arch:   s.M.Cfg.archFamilyKey(),
		Format: s.residentQuantForwardFormat(),
		Mode:   s.unwiredGemma4ModeName(),
	})
}

func (s *Session) unwiredGemma4ModeName() string {
	switch {
	case s.Backend != nil:
		return "compute.Backend (device HAL)"
	case s.Metal:
		return "Metal prefill"
	case s.MetalQ4K:
		return "Metal Q4_K prefill"
	case s.PrecisionPolicy != nil:
		return "dynamic whole-token precision"
	default:
		return ""
	}
}

func (s *Session) gemma4Ingest(ids []int) {
	s.requireGemma4Session()
	s.gemma4Hist = append(s.gemma4Hist, ids...)
}

func (s *Session) gemma4StackLast(ids []int) []float32 {
	s.gemma4Ingest(ids)
	m := s.M
	x := m.embedBand(s.gemma4Hist)
	ropeFreqs := m.gemma4RopeFreqs()
	for l := 0; l < m.Cfg.NumLayers; l++ {
		m.layerGemma4(l, x, ropeFreqs)
	}
	return x[len(x)-1]
}

func (s *Session) prefillGemma4(ids []int) []float32 {
	return s.prefillGemma4Context(nil, ids)
}

func (s *Session) prefillGemma4Context(ctx context.Context, ids []int) []float32 {
	if s.gemma4Cached != nil {
		return s.gemma4CachedForward(ctx, ids, true)
	}
	return s.M.logitsFromHidden(s.gemma4StackLast(ids))
}

func (s *Session) prefillNoLogitsGemma4Context(ctx context.Context, ids []int) {
	if s.gemma4Cached != nil {
		s.gemma4CachedForward(ctx, ids, false)
		return
	}
	s.gemma4Ingest(ids)
}

func (s *Session) stepGemma4(id int) []float32 {
	return s.prefillGemma4([]int{id})
}

type Gemma4CachedContinuationOptions struct {
	MaxTokens     int
	MaxStateBytes int64
}

// ErrGemma4CachedContinuation is a fail-closed selection, state or lifetime refusal.
var ErrGemma4CachedContinuation = errors.New("model: Gemma4 cached continuation unavailable")

type Gemma4CachedContinuationObservation struct {
	Selected       bool
	Tokens         int
	ComputedTokens uint64
	StateBytes     int64
	Failed, Closed bool
}

type gemma4CachedContinuation struct {
	model                    *Model
	epoch                    uint64
	configDigest             [32]byte
	options                  Gemma4CachedContinuationOptions
	rows                     *attentionStateRows
	skipRopeFreqs, scaleSqrt bool
	computed                 uint64
	failure                  error
	closed                   bool
}

func (s *Session) ConfigureGemma4CachedContinuation(options Gemma4CachedContinuationOptions) error {
	if s == nil || s.M == nil || !s.M.Cfg.isGemma4() {
		return fmt.Errorf("%w: requires a Gemma4 model", ErrGemma4CachedContinuation)
	}
	s.cacheGeometryMu.Lock()
	defer s.cacheGeometryMu.Unlock()
	if s.gemma4Closed || s.halClosed || s.gemma4Cached != nil ||
		s.Cache == nil || s.Cache.Len() != 0 || len(s.gemma4Hist) != 0 {
		return fmt.Errorf("%w: selection requires a fresh open session", ErrGemma4CachedContinuation)
	}
	if err := s.gemma4CachedModeError(); err != nil {
		return err
	}
	cfg := s.M.Cfg
	if options.MaxTokens <= 0 || options.MaxStateBytes <= 0 ||
		cfg.NumLayers <= 0 || int64(cfg.NumLayers) > options.MaxStateBytes/8 ||
		cfg.HiddenSize <= 0 || cfg.VocabSize <= 0 || cfg.NumHeads <= 0 {
		return fmt.Errorf("%w: invalid bounded geometry", ErrGemma4CachedContinuation)
	}
	digest, err := spanConfigDigest(cfg)
	if err != nil {
		return fmt.Errorf("%w: config identity: %v", ErrGemma4CachedContinuation, err)
	}
	specs := make([]attentionRowSpec, cfg.NumLayers)
	for l := range specs {
		hd, kv, rd := cfg.headDimForLayer(l), cfg.numKVHeadsForLayer(l), cfg.ropeDimForLayer(l)
		if rd > hd {
			rd = hd
		}
		if hd <= 0 || kv <= 0 || cfg.NumHeads%kv != 0 || rd <= 0 || rd%2 != 0 || cfg.windowForLayer(l) == 0 || cfg.ropeThetaForLayer(l) <= 0 {
			return fmt.Errorf("%w: invalid layer %d geometry", ErrGemma4CachedContinuation, l)
		}
		qwidth, qok := checkedMulInt(cfg.NumHeads, hd)
		kvwidth, kvok := checkedMulInt(kv, hd)
		_, qmatOK := checkedMulInt(qwidth, cfg.HiddenSize)
		_, kvmatOK := checkedMulInt(kvwidth, cfg.HiddenSize)
		if !qok || !kvok || !qmatOK || !kvmatOK {
			return fmt.Errorf("%w: layer %d dimensions overflow", ErrGemma4CachedContinuation, l)
		}
		specs[l] = attentionRowSpec{KVHeads: kv, HeadDim: hd, Window: cfg.windowForLayer(l)}
	}
	rows, err := newAttentionStateRows(specs, options.MaxTokens, options.MaxStateBytes)
	if err != nil {
		return fmt.Errorf("%w: %v", ErrGemma4CachedContinuation, err)
	}
	s.gemma4Cached = &gemma4CachedContinuation{model: s.M, epoch: s.cacheGeometryEpoch,
		configDigest: digest, options: options, rows: rows,
		skipRopeFreqs: gemma4SkipRopeFreqs(), scaleSqrt: gemma4ScaleSqrt()}
	return nil
}

func (s *Session) gemma4CachedModeError() error {
	if s.M.routeObs != nil {
		return fmt.Errorf("%w: routing observer is not bound to cached positions", ErrGemma4CachedContinuation)
	}
	if !s.gemma4SessionModeWired() || s.DenseGPULayers != 0 || s.GPULayers != 0 ||
		s.executionPolicy == ExecutionPolicyDeviceOnly ||
		(s.KVPrecision != "" && s.KVPrecision != KVPrecisionFP32) {
		return fmt.Errorf("%w: only the host resident, F32-state mode is selected", ErrGemma4CachedContinuation)
	}
	return nil
}

func (st *gemma4CachedContinuation) validate(s *Session) error {
	if st == nil || s == nil || st.closed || s.gemma4Closed || s.halClosed || st.failure != nil || st.rows == nil {
		return fmt.Errorf("%w: closed, failed or absent owner", ErrGemma4CachedContinuation)
	}
	if st.model != s.M || st.epoch != s.cacheGeometryEpoch || s.Cache == nil || s.Cache.Len() != 0 || len(s.gemma4Hist) != 0 {
		return fmt.Errorf("%w: model, epoch or position authority mismatch", ErrGemma4CachedContinuation)
	}
	if err := s.gemma4CachedModeError(); err != nil {
		return err
	}
	digest, err := spanConfigDigest(s.M.Cfg)
	if err != nil || digest != st.configDigest || gemma4SkipRopeFreqs() != st.skipRopeFreqs || gemma4ScaleSqrt() != st.scaleSqrt {
		return fmt.Errorf("%w: model configuration or rotary/scale mode changed", ErrGemma4CachedContinuation)
	}
	return nil
}

func (s *Session) Gemma4CachedContinuationObservation() Gemma4CachedContinuationObservation {
	if s == nil || s.gemma4Cached == nil {
		return Gemma4CachedContinuationObservation{}
	}
	st := s.gemma4Cached
	out := Gemma4CachedContinuationObservation{Selected: true, ComputedTokens: st.computed, Failed: st.failure != nil, Closed: st.closed}
	if st.rows != nil {
		out.Tokens, out.StateBytes = len(st.rows.history), st.rows.payloadBytes
	}
	return out
}

func (s *Session) failGemma4CachedContinuation(err error) {
	if s != nil && s.gemma4Cached != nil && s.gemma4Cached.failure == nil {
		s.gemma4Cached.failure = err
	}
}

func (s *Session) closeGemma4CachedContinuation() {
	s.gemma4Closed = true
	if st := s.gemma4Cached; st != nil {
		st.closed = true
		st.rows.close()
	}
}

func (s *Session) gemma4CachedForward(ctx context.Context, ids []int, wantLogits bool) []float32 {
	st := s.gemma4Cached
	if err := st.validate(s); err != nil {
		panic(err)
	}
	if len(ids) > st.rows.maxTokens-len(st.rows.history) {
		panic(fmt.Errorf("%w: token reservation exhausted", ErrGemma4CachedContinuation))
	}
	for _, id := range ids {
		if id < 0 || id >= s.M.Cfg.VocabSize {
			panic(fmt.Errorf("%w: token ID %d outside vocabulary", ErrGemma4CachedContinuation, id))
		}
	}
	complete := false
	defer func() {
		if !complete {
			s.failGemma4CachedContinuation(fmt.Errorf("%w: interrupted forward", ErrGemma4CachedContinuation))
		}
	}()
	var logits []float32
	ropeFreqs := s.M.gemma4RopeFreqs()
	for i, id := range ids {
		if ctx != nil && ctx.Err() != nil {
			s.failGemma4CachedContinuation(ctx.Err())
			return nil
		}
		position := len(st.rows.history)
		x := s.M.embedBand([]int{id})
		pending := make([]attentionPendingRow, len(st.rows.layers))
		for l := range st.rows.layers {
			s.M.layerGemma4WithAttention(l, x, func(xn [][]float32) [][]float32 {
				q, k, v := s.M.gemma4ProjectQKV(l, xn, ropeFreqs, position)
				pending[l] = attentionPendingRow{k: k[0], v: v[0]}
				return s.M.gemma4AttentionRows(l, q, k, v, position, st.rows)
			})
		}
		if wantLogits && i == len(ids)-1 {
			logits = s.M.logitsFromHidden(x[0])
		}
		st.rows.publish(id, pending)
		st.computed++
	}
	if ctx != nil && ctx.Err() != nil {
		s.failGemma4CachedContinuation(ctx.Err())
		return nil
	}
	complete = true
	return logits
}

func (st *gemma4CachedContinuation) clone() *gemma4CachedContinuation {
	if st == nil {
		return nil
	}
	out := *st
	out.rows = st.rows.clone()
	out.computed = 0
	return &out
}

func (st *gemma4CachedContinuation) validateRestore(s *Session, tokens int) error {
	if st == nil || s == nil || s.gemma4Cached == nil {
		return fmt.Errorf("%w: restore requires complete selected state", ErrGemma4CachedContinuation)
	}
	if err := s.gemma4Cached.validate(s); err != nil {
		return err
	}
	if st.closed || st.failure != nil || st.rows == nil || st.model != s.M ||
		st.configDigest != s.gemma4Cached.configDigest || st.options != s.gemma4Cached.options ||
		st.skipRopeFreqs != s.gemma4Cached.skipRopeFreqs || st.scaleSqrt != s.gemma4Cached.scaleSqrt ||
		len(st.rows.history) != tokens {
		return fmt.Errorf("%w: snapshot identity, profile or token count mismatch", ErrGemma4CachedContinuation)
	}
	return nil
}
