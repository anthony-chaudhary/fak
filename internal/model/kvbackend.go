package model

import (
	"context"

	"github.com/anthony-chaudhary/fak/internal/abi"
)

type kvBackend struct{ s *Session }

// Len reports the session cache's live position count.
func (b kvBackend) Len() int {
	if b.s.Backend != nil && b.s.halKV != nil {
		return b.s.halKV.Len()
	}
	return b.s.Cache.Len()
}

// Prefill prefills a token span into the session cache and returns next-token logits.
func (b kvBackend) Prefill(ids []int) []float32 { return b.s.Prefill(ids) }

func (b kvBackend) Evict(from, n int) int { return b.s.evictKV(from, n) }

func (b kvBackend) CanEvict() error { return b.s.Cache.CanEvict() }

func (b kvBackend) StageSpan(_ context.Context, digest string, _, n int) (abi.KVResidency, error) {
	return abi.KVResidency{Outcome: abi.KVResidencyOK, Digest: digest, Positions: n}, nil
}

func (b kvBackend) RestoreSpan(_ context.Context, digest string) (abi.KVResidency, error) {
	return abi.KVResidency{Outcome: abi.KVResidencyMiss, Digest: digest, Reason: "no off-box residency tier (in-process backend)"}, nil
}

func (b kvBackend) ModelID() string {
	if b.s == nil || b.s.M == nil {
		return ""
	}
	if id := b.s.M.Cfg.ModelType; id != "" {
		return id
	}
	if len(b.s.M.Cfg.Architectures) > 0 {
		return b.s.M.Cfg.Architectures[0]
	}
	return ""
}

func (b kvBackend) WeightEpoch() WeightEpochStamp {
	if b.s == nil || b.s.M == nil {
		return WeightEpochStamp{}
	}
	return b.s.M.WeightEpoch()
}

func KVBackend(s *Session) (abi.KVBackend, bool) {
	if s == nil {
		return nil, false
	}
	return kvBackend{s: s}, true
}

func KVBackendFor(session any) (abi.KVBackend, bool) {
	s, ok := session.(*Session)
	if !ok {
		return nil, false
	}
	return KVBackend(s)
}
