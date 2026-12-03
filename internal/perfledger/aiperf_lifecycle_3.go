package perfledger

import (
	"fmt"
	"hash/fnv"
	"math"
	"math/rand"
	"strings"
	"sync"
)

// ArrivalPattern names an inter-arrival distribution for request pacing.
type ArrivalPattern string

const (
	ArrivalPatternPoisson          ArrivalPattern = "poisson"
	ArrivalPatternGamma            ArrivalPattern = "gamma"
	ArrivalPatternConstant         ArrivalPattern = "constant"
	ArrivalPatternConcurrencyBurst ArrivalPattern = "concurrency_burst"
)

// ParseArrivalPattern validates and normalizes an arrival pattern name.
func ParseArrivalPattern(raw string) (ArrivalPattern, error) {
	norm := ArrivalPattern(strings.ToLower(strings.TrimSpace(raw)))
	switch norm {
	case ArrivalPatternPoisson, ArrivalPatternGamma, ArrivalPatternConstant, ArrivalPatternConcurrencyBurst:
		return norm, nil
	default:
		return "", fmt.Errorf("unknown arrival pattern %q (valid: poisson, gamma, constant, concurrency_burst)", raw)
	}
}

// IntervalGenerator yields inter-arrival delays in seconds and supports live
// rate updates for mid-run ramping.
type IntervalGenerator interface {
	NextInterval() float64
	SetRate(newRate float64) error
	Rate() float64
	Pattern() ArrivalPattern
}

// IntervalConfig configures an arrival-pattern interval generator.
type IntervalConfig struct {
	Pattern    ArrivalPattern
	Rate       float64
	Smoothness float64 // Gamma shape parameter (defaults to 1.0 when <= 0)
	Seed       int64
}

// NewIntervalGenerator constructs a seeded, concurrency-safe IntervalGenerator.
func NewIntervalGenerator(cfg IntervalConfig) (IntervalGenerator, error) {
	pat, err := ParseArrivalPattern(string(cfg.Pattern))
	if err != nil {
		return nil, err
	}
	if pat == ArrivalPatternConcurrencyBurst {
		return &burstIntervalGenerator{}, nil
	}
	if err := validateRate(cfg.Rate); err != nil {
		return nil, err
	}
	smoothness := cfg.Smoothness
	if smoothness == 0 {
		smoothness = 1.0
	}
	if pat == ArrivalPatternGamma && (math.IsNaN(smoothness) || math.IsInf(smoothness, 0) || smoothness <= 0) {
		return nil, fmt.Errorf("gamma smoothness must be finite and > 0, got %v", smoothness)
	}
	return &pacedIntervalGenerator{
		pattern:    pat,
		rate:       cfg.Rate,
		smoothness: smoothness,
		rng:        deriveIntervalRNG(cfg.Seed, string(pat)),
	}, nil
}

func validateRate(r float64) error {
	if math.IsNaN(r) || math.IsInf(r, 0) || r <= 0 {
		return fmt.Errorf("request rate must be finite and > 0, got %v", r)
	}
	return nil
}

func deriveIntervalRNG(seed int64, name string) *rand.Rand {
	h := fnv.New64a()
	_, _ = h.Write([]byte(name))
	return rand.New(rand.NewSource(seed ^ int64(h.Sum64()))) //nolint:gosec // deterministic simulation stream
}

type burstIntervalGenerator struct{}

func (g *burstIntervalGenerator) NextInterval() float64   { return 0 }
func (g *burstIntervalGenerator) SetRate(float64) error   { return nil }
func (g *burstIntervalGenerator) Rate() float64           { return 0 }
func (g *burstIntervalGenerator) Pattern() ArrivalPattern { return ArrivalPatternConcurrencyBurst }

type pacedIntervalGenerator struct {
	mu         sync.Mutex
	pattern    ArrivalPattern
	rate       float64
	smoothness float64
	rng        *rand.Rand
}

func (g *pacedIntervalGenerator) Pattern() ArrivalPattern { return g.pattern }

func (g *pacedIntervalGenerator) Rate() float64 {
	g.mu.Lock()
	defer g.mu.Unlock()
	return g.rate
}

func (g *pacedIntervalGenerator) SetRate(newRate float64) error {
	if err := validateRate(newRate); err != nil {
		return err
	}
	g.mu.Lock()
	g.rate = newRate
	g.mu.Unlock()
	return nil
}

func (g *pacedIntervalGenerator) NextInterval() float64 {
	g.mu.Lock()
	defer g.mu.Unlock()
	switch g.pattern {
	case ArrivalPatternConstant:
		return 1.0 / g.rate
	case ArrivalPatternPoisson:
		return g.rng.ExpFloat64() / g.rate
	case ArrivalPatternGamma:
		scale := 1.0 / (g.rate * g.smoothness)
		return sampleGamma(g.rng, g.smoothness) * scale
	default:
		return 0
	}
}

// sampleGamma draws from Gamma(shape, scale=1) using Marsaglia-Tsang (with
// Johnk's boost for shape < 1).
func sampleGamma(rng *rand.Rand, shape float64) float64 {
	if shape < 1.0 {
		u := rng.Float64()
		for u == 0 {
			u = rng.Float64()
		}
		return sampleGamma(rng, shape+1.0) * math.Pow(u, 1.0/shape)
	}
	d := shape - 1.0/3.0
	c := 1.0 / math.Sqrt(9.0*d)
	for {
		x := rng.NormFloat64()
		v := 1.0 + c*x
		if v <= 0 {
			continue
		}
		v = v * v * v
		u := rng.Float64()
		if u < 1.0-0.0331*(x*x)*(x*x) {
			return d * v
		}
		if math.Log(u) < 0.5*x*x+d*(1.0-v+math.Log(v)) {
			return d * v
		}
	}
}
