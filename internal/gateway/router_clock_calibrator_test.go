package gateway

import "testing"

func TestAIPerf202611278RouterPongAndCalibration(t *testing.T) {
	// Disabled router pong observation ignores router pongs.
	disabled := NewRouterClockCalibrator(RouterClockConfig{
		ObserveRouterPongs: false,
		MinActiveSamples:   2,
	})
	if disabled.ObservePong(RouterPongSample{
		ClientSendPerfNS: 1000,
		ClientRecvPerfNS: 1100,
		RouterSentWallNS: 5000,
		IsRouterPong:     true,
	}) {
		t.Fatal("expected router pong to be ignored when ObserveRouterPongs=false")
	}

	cal := NewRouterClockCalibrator(RouterClockConfig{
		ObserveRouterPongs: true,
		MinActiveSamples:   3,
		MaxWindowAgeNS:     1000,
	})
	if !cal.IsCurrentlyCalibrating(100) {
		t.Fatal("expected IsCurrentlyCalibrating=true before MinActiveSamples")
	}

	// True offset is +1_000_000 ns; include one outlier with large RTT.
	samples := []RouterPongSample{
		{ClientSendPerfNS: 1000, ClientRecvPerfNS: 1200, RouterSentWallNS: 1001100, IsRouterPong: true}, // rtt=200, offset=1_000_000
		{ClientSendPerfNS: 2000, ClientRecvPerfNS: 2040, RouterSentWallNS: 1002020, IsRouterPong: true}, // rtt=40,  offset=1_000_000 (best)
		{ClientSendPerfNS: 3000, ClientRecvPerfNS: 3500, RouterSentWallNS: 1053250, IsRouterPong: true}, // outlier
	}
	for _, s := range samples {
		if !cal.ObservePong(s) {
			t.Fatalf("expected sample %+v to be admitted", s)
		}
	}

	if cal.IsCurrentlyCalibrating(3600) {
		t.Fatal("expected IsCurrentlyCalibrating=false once MinActiveSamples reached and fresh")
	}
	if !cal.IsCurrentlyCalibrating(5000) {
		t.Fatal("expected IsCurrentlyCalibrating=true when active window goes stale")
	}

	wall, ok := cal.WallNSAt(4000)
	if !ok {
		t.Fatal("expected WallNSAt to succeed")
	}
	if wall != 1004000 {
		t.Fatalf("got WallNSAt(4000)=%d, want 1004000", wall)
	}
}
