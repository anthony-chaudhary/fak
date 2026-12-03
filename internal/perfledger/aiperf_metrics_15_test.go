package perfledger

import (
	"context"
	"net"
	"testing"
	"time"
)

func TestNetRTTProbeLocalListener(t *testing.T) {
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatalf("net.Listen failed: %v", err)
	}
	defer ln.Close()

	done := make(chan struct{})
	go func() {
		defer close(done)
		for {
			conn, err := ln.Accept()
			if err != nil {
				return
			}
			_ = conn.Close()
		}
	}()

	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()

	cal := ProbeNetRTT(ctx, NetRTTProbeConfig{
		TargetAddr:  ln.Addr().String(),
		SampleCount: 4,
		Timeout:     time.Second,
	})
	_ = ln.Close()
	<-done

	if !cal.Valid {
		t.Fatalf("expected valid calibration, got %+v", cal)
	}
	if cal.SuccessCount != 4 || cal.FailureCount != 0 {
		t.Fatalf("expected 4/4 successes, got success=%d fail=%d", cal.SuccessCount, cal.FailureCount)
	}
	if cal.ResolvedAddr == "" || cal.MeanRTTNS < 0 || cal.MinRTTNS < 0 {
		t.Fatalf("unexpected calibration stats: %+v", cal)
	}
}

func TestNetRTTProbeFailedSamplesNeverCrash(t *testing.T) {
	// Bind and immediately close a listener to obtain a closed local port.
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatalf("net.Listen failed: %v", err)
	}
	closedAddr := ln.Addr().String()
	_ = ln.Close()

	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()

	cal := ProbeNetRTT(ctx, NetRTTProbeConfig{
		TargetAddr:  closedAddr,
		SampleCount: 3,
		Timeout:     200 * time.Millisecond,
	})
	if cal.Valid {
		t.Fatalf("expected invalid calibration on closed port, got %+v", cal)
	}
	if cal.FailureCount != 3 || cal.SuccessCount != 0 {
		t.Fatalf("expected 3 failures, got success=%d fail=%d", cal.SuccessCount, cal.FailureCount)
	}
}

func TestNetRTTAdjustmentClampAndITLExempt(t *testing.T) {
	cal := NetRTTCalibration{
		MeanRTTNS: 1_000_000, // 1ms
		Valid:     true,
	}
	records := []LatencyRecord{
		{Kind: LatencyKindTTFT, RawNS: 2_500_000},
		{Kind: LatencyKindRequest, RawNS: 400_000}, // smaller than RTT -> clamps to 0
		{Kind: LatencyKindITL, RawNS: 350_000},     // ITL exempt -> stays 350_000
	}

	got := ApplyNetworkAdjustment(records, cal)
	if len(got) != 3 {
		t.Fatalf("expected 3 records, got %d", len(got))
	}
	if got[0].AdjustedNS != 1_500_000 {
		t.Fatalf("expected TTFT adjusted 1_500_000, got %v", got[0].AdjustedNS)
	}
	if got[1].AdjustedNS != 0 {
		t.Fatalf("expected Request clamped to 0, got %v", got[1].AdjustedNS)
	}
	if got[2].AdjustedNS != 350_000 {
		t.Fatalf("expected ITL exempt 350_000, got %v", got[2].AdjustedNS)
	}

	// Invalid calibration leaves raw values untouched.
	uncalibrated := ApplyNetworkAdjustment(records, NetRTTCalibration{MeanRTTNS: 1_000_000, Valid: false})
	if uncalibrated[0].AdjustedNS != 2_500_000 {
		t.Fatalf("expected raw value when invalid, got %v", uncalibrated[0].AdjustedNS)
	}
}
