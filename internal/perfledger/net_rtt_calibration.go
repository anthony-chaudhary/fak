package perfledger

import (
	"context"
	"errors"
	"net"
	"time"
)

const (
	defaultNetRTTSampleCount = 5
	defaultNetRTTTimeout     = 2 * time.Second
)

// NetRTTProbeConfig configures an unpooled TCP-connect RTT calibration probe.
type NetRTTProbeConfig struct {
	TargetAddr  string
	SampleCount int
	Timeout     time.Duration
	Interval    time.Duration
}

// NetRTTSample records one fresh TCP-connect probe outcome.
type NetRTTSample struct {
	RTT time.Duration
	Err error
}

// NetRTTCalibration summarizes run-level network RTT calibration results.
type NetRTTCalibration struct {
	ResolvedAddr string
	Samples      []NetRTTSample
	SuccessCount int
	FailureCount int
	MeanRTTNS    float64
	MinRTTNS     float64
	Valid        bool
}

// LatencySampleKind identifies whether a latency sample is subject to
// single-trip network RTT or is a differential metric where RTT cancels out.
type LatencySampleKind string

const (
	LatencyKindTTFT    LatencySampleKind = "ttft"
	LatencyKindRequest LatencySampleKind = "request"
	LatencyKindITL     LatencySampleKind = "itl"
)

// LatencyRecord represents a single measured latency value in nanoseconds.
type LatencyRecord struct {
	Kind  LatencySampleKind
	RawNS float64
}

// AdjustedLatencyRecord pairs the raw latency with its network-adjusted value.
type AdjustedLatencyRecord struct {
	Kind       LatencySampleKind
	RawNS      float64
	AdjustedNS float64
}

// ResolveTargetOnce resolves host:port once so subsequent connect probes do not
// include repeated DNS lookup latency.
func ResolveTargetOnce(ctx context.Context, addr string) (string, error) {
	host, port, err := net.SplitHostPort(addr)
	if err != nil {
		return "", err
	}
	ips, err := net.DefaultResolver.LookupHost(ctx, host)
	if err != nil {
		return "", err
	}
	if len(ips) == 0 {
		return "", errors.New("dns lookup returned no addresses")
	}
	return net.JoinHostPort(ips[0], port), nil
}

// ProbeNetRTT runs fresh unpooled TCP-connect probes (without TLS) against
// TargetAddr after resolving DNS once. Failed samples are recorded and never
// crash or abort remaining samples.
func ProbeNetRTT(ctx context.Context, cfg NetRTTProbeConfig) NetRTTCalibration {
	samplesN := cfg.SampleCount
	if samplesN <= 0 {
		samplesN = defaultNetRTTSampleCount
	}
	timeout := cfg.Timeout
	if timeout <= 0 {
		timeout = defaultNetRTTTimeout
	}

	resolved, err := ResolveTargetOnce(ctx, cfg.TargetAddr)
	if err != nil {
		return NetRTTCalibration{
			Samples:      []NetRTTSample{{Err: err}},
			FailureCount: 1,
			Valid:        false,
		}
	}

	cal := NetRTTCalibration{
		ResolvedAddr: resolved,
		Samples:      make([]NetRTTSample, 0, samplesN),
	}

	dialer := net.Dialer{Timeout: timeout}
	var sumNS float64
	var minNS float64
	for i := 0; i < samplesN; i++ {
		if ctx.Err() != nil {
			cal.Samples = append(cal.Samples, NetRTTSample{Err: ctx.Err()})
			cal.FailureCount++
			continue
		}
		start := time.Now()
		conn, dialErr := dialer.DialContext(ctx, "tcp", resolved)
		elapsed := time.Since(start)
		if dialErr != nil {
			cal.Samples = append(cal.Samples, NetRTTSample{Err: dialErr})
			cal.FailureCount++
		} else {
			_ = conn.Close()
			ns := float64(elapsed.Nanoseconds())
			cal.Samples = append(cal.Samples, NetRTTSample{RTT: elapsed})
			cal.SuccessCount++
			sumNS += ns
			if cal.SuccessCount == 1 || ns < minNS {
				minNS = ns
			}
		}
		if cfg.Interval > 0 && i+1 < samplesN {
			timer := time.NewTimer(cfg.Interval)
			select {
			case <-ctx.Done():
				timer.Stop()
			case <-timer.C:
			}
		}
	}

	if cal.SuccessCount > 0 {
		cal.MeanRTTNS = sumNS / float64(cal.SuccessCount)
		cal.MinRTTNS = minNS
		cal.Valid = true
	}
	return cal
}

// NetworkAdjustedLatency subtracts meanRTTNS from rawNS and clamps to >= 0.
// Inter-token latency (isITL == true) is exempt because network RTT cancels
// between consecutive token arrivals.
func NetworkAdjustedLatency(rawNS float64, meanRTTNS float64, isITL bool) float64 {
	if isITL {
		return rawNS
	}
	adj := rawNS - meanRTTNS
	if adj < 0 {
		return 0
	}
	return adj
}

// ApplyNetworkAdjustment computes network-adjusted latency variants for a
// slice of records using cal.MeanRTTNS. If calibration is invalid, raw values
// are preserved unchanged.
func ApplyNetworkAdjustment(records []LatencyRecord, cal NetRTTCalibration) []AdjustedLatencyRecord {
	out := make([]AdjustedLatencyRecord, len(records))
	for i, r := range records {
		adj := r.RawNS
		if cal.Valid {
			adj = NetworkAdjustedLatency(r.RawNS, cal.MeanRTTNS, r.Kind == LatencyKindITL)
		}
		out[i] = AdjustedLatencyRecord{
			Kind:       r.Kind,
			RawNS:      r.RawNS,
			AdjustedNS: adj,
		}
	}
	return out
}
