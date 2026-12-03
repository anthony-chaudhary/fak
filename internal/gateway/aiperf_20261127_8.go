package gateway

import (
	"math"
	"sort"
	"sync"
)

// RouterPongSample records one client<->router RTT probe exchange with the
// router's wall-clock timestamp carried in the pong.
type RouterPongSample struct {
	ClientSendPerfNS int64
	ClientRecvPerfNS int64
	RouterSentWallNS int64
	IsRouterPong     bool
}

// RTTNS returns the probe round-trip time in nanoseconds.
func (s RouterPongSample) RTTNS() int64 {
	return s.ClientRecvPerfNS - s.ClientSendPerfNS
}

// OffsetNS returns the implied clock offset (router_wall_ns - midpoint_perf_ns)
// in nanoseconds.
func (s RouterPongSample) OffsetNS() float64 {
	midpoint := float64(s.ClientSendPerfNS) + float64(s.ClientRecvPerfNS-s.ClientSendPerfNS)/2.0
	return float64(s.RouterSentWallNS) - midpoint
}

// RouterClockCalibrator tracks clock offset from RTT probes and optionally
// observes router-pong wall timestamps during startup and periodic RTT probes.
type RouterClockCalibrator struct {
	mu                 sync.RWMutex
	observeRouterPongs bool
	windowCap          int
	minActiveSamples   int
	maxWindowAgeNS     int64
	madK               float64
	window             []RouterPongSample
	lastSamplePerfNS   int64
}

// RouterClockConfig configures a RouterClockCalibrator.
type RouterClockConfig struct {
	ObserveRouterPongs bool
	WindowCap          int
	MinActiveSamples   int
	MaxWindowAgeNS     int64
	MADK               float64
}

// NewRouterClockCalibrator creates a RouterClockCalibrator with sensible
// defaults for any zero-valued fields.
func NewRouterClockCalibrator(cfg RouterClockConfig) *RouterClockCalibrator {
	if cfg.WindowCap <= 0 {
		cfg.WindowCap = 32
	}
	if cfg.MinActiveSamples <= 0 {
		cfg.MinActiveSamples = 3
	}
	if cfg.MADK <= 0 || math.IsNaN(cfg.MADK) || math.IsInf(cfg.MADK, 0) {
		cfg.MADK = 3.5
	}
	return &RouterClockCalibrator{
		observeRouterPongs: cfg.ObserveRouterPongs,
		windowCap:          cfg.WindowCap,
		minActiveSamples:   cfg.MinActiveSamples,
		maxWindowAgeNS:     cfg.MaxWindowAgeNS,
		madK:               cfg.MADK,
	}
}

// ObservePong records a probe sample into the rolling window. When
// sample.IsRouterPong is true and ObserveRouterPongs is false, the sample is
// ignored and false is returned.
func (c *RouterClockCalibrator) ObservePong(sample RouterPongSample) bool {
	if sample.IsRouterPong && !c.observeRouterPongs {
		return false
	}
	if sample.ClientRecvPerfNS < sample.ClientSendPerfNS || sample.RouterSentWallNS <= 0 {
		return false
	}

	c.mu.Lock()
	defer c.mu.Unlock()

	if len(c.window) >= c.windowCap {
		copy(c.window, c.window[1:])
		c.window[len(c.window)-1] = sample
	} else {
		c.window = append(c.window, sample)
	}
	if sample.ClientRecvPerfNS > c.lastSamplePerfNS {
		c.lastSamplePerfNS = sample.ClientRecvPerfNS
	}
	return true
}

// IsCurrentlyCalibrating reports true while the active window has fewer than
// MinActiveSamples or has gone stale relative to nowPerfNS.
func (c *RouterClockCalibrator) IsCurrentlyCalibrating(nowPerfNS int64) bool {
	return !c.IsCurrentlyCalibrated(nowPerfNS)
}

// IsCurrentlyCalibrated reports true when the active window has at least
// MinActiveSamples and (if MaxWindowAgeNS > 0) the latest sample is within
// MaxWindowAgeNS of nowPerfNS.
func (c *RouterClockCalibrator) IsCurrentlyCalibrated(nowPerfNS int64) bool {
	c.mu.RLock()
	defer c.mu.RUnlock()

	if len(c.window) < c.minActiveSamples {
		return false
	}
	if c.maxWindowAgeNS > 0 && nowPerfNS > 0 && nowPerfNS-c.lastSamplePerfNS > c.maxWindowAgeNS {
		return false
	}
	return true
}

// OffsetNS returns the MAD-filtered minimum-RTT clock offset estimate in
// nanoseconds and whether an estimate is available.
func (c *RouterClockCalibrator) OffsetNS() (int64, bool) {
	c.mu.RLock()
	defer c.mu.RUnlock()

	if len(c.window) == 0 {
		return 0, false
	}

	offsets := make([]float64, len(c.window))
	for i, s := range c.window {
		offsets[i] = s.OffsetNS()
	}
	med := pongCalibratorMedianFloat64(offsets)
	absDevs := make([]float64, len(offsets))
	for i, o := range offsets {
		absDevs[i] = math.Abs(o - med)
	}
	mad := pongCalibratorMedianFloat64(absDevs)
	threshold := c.madK * mad

	best := -1
	var bestRTT int64
	for i, s := range c.window {
		if mad == 0 {
			if offsets[i] != med {
				continue
			}
		} else if absDevs[i] > threshold {
			continue
		}
		rtt := s.RTTNS()
		if best == -1 || rtt < bestRTT {
			best = i
			bestRTT = rtt
		}
	}
	if best == -1 {
		return 0, false
	}
	return int64(math.Round(c.window[best].OffsetNS())), true
}

// WallNSAt converts a client monotonic perfNS timestamp to estimated router
// wall-clock nanoseconds using the current offset estimate.
func (c *RouterClockCalibrator) WallNSAt(perfNS int64) (int64, bool) {
	offset, ok := c.OffsetNS()
	if !ok {
		return 0, false
	}
	return perfNS + offset, true
}

// ActiveWindowLen returns the number of samples currently in the rolling window.
func (c *RouterClockCalibrator) ActiveWindowLen() int {
	c.mu.RLock()
	defer c.mu.RUnlock()
	return len(c.window)
}

func pongCalibratorMedianFloat64(vals []float64) float64 {
	sorted := append([]float64(nil), vals...)
	sort.Float64s(sorted)
	n := len(sorted)
	if n%2 == 1 {
		return sorted[n/2]
	}
	return (sorted[n/2-1] + sorted[n/2]) / 2
}
