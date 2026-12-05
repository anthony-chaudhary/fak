package gateway

import (
	"context"
	"os"
	"strconv"
	"strings"
)

const defaultKVHighWater = 0.80

type KVPressureCandidate struct {
	SpanDigest           string
	From                 int
	N                    int
	ModelID              string
	TokenizerID          string
	SizeBytes            int64
	Tokens               int
	PerTokenPrefillNanos int64
}

type KVPressureCandidateProvider interface {
	PressuredCandidates() (residentBytes int64, candidates []KVPressureCandidate)
}

type KVPressureRelief struct {
	Known          bool
	AppliedMoves   int
	Faults         int
	ReclaimedBytes int64
	FinalPressure  float64
}

type KVPressureSweeper func(ctx context.Context, residentBytes int64, target float64, candidates []KVPressureCandidate) KVPressureRelief

func (s *Server) SetKVPressureRelief(provider KVPressureCandidateProvider, sweeper KVPressureSweeper) {
	if s == nil {
		return
	}
	s.kvPressureMu.Lock()
	s.kvPressureProvider = provider
	s.kvPressureSweeper = sweeper
	s.kvPressureMu.Unlock()
}

func (s *Server) RelieveKVPressure(ctx context.Context) (relief KVPressureRelief, fired bool) {
	return s.maybeRelieveKVPressure(ctx)
}

func (s *Server) maybeRelieveKVPressure(ctx context.Context) (relief KVPressureRelief, fired bool) {
	if s == nil {
		return KVPressureRelief{}, false
	}
	if !kvPressureReliefEnabled() {
		return KVPressureRelief{}, false
	}
	s.kvPressureMu.RLock()
	provider := s.kvPressureProvider
	sweeper := s.kvPressureSweeper
	s.kvPressureMu.RUnlock()
	if provider == nil || sweeper == nil {
		// No device / no host wiring: behave exactly as today (the issue's fail-open fence).
		return KVPressureRelief{}, false
	}
	residentBytes, cands := provider.PressuredCandidates()
	if len(cands) == 0 {
		return KVPressureRelief{}, false
	}
	relief = sweeper(ctx, residentBytes, kvHighWaterTarget(), cands)
	if (relief.AppliedMoves > 0 || relief.Faults > 0) && s.logf != nil {
		s.logf("gateway: KV pressure sweep applied=%d faults=%d reclaimed=%dB final_pressure=%.3f",
			relief.AppliedMoves, relief.Faults, relief.ReclaimedBytes, relief.FinalPressure)
	}
	return relief, true
}

const kvPressureReliefDisableEnv = "FAK_KV_PRESSURE_RELIEF"

func kvPressureReliefEnabled() bool {
	switch strings.ToLower(strings.TrimSpace(os.Getenv(kvPressureReliefDisableEnv))) {
	case "off", "0", "false", "no":
		return false
	}
	return true
}

func kvHighWaterTarget() float64 {
	v := strings.TrimSpace(os.Getenv("FAK_KV_HIGHWATER"))
	if v == "" {
		return defaultKVHighWater
	}
	f, err := strconv.ParseFloat(v, 64)
	if err != nil || f <= 0 || f > 1 {
		return defaultKVHighWater
	}
	return f
}
