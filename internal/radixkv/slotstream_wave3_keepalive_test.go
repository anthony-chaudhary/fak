package radixkv

import "testing"

func TestSlotstreamWave3KeepAlivePolicy(t *testing.T) {
	g := NewKeepAliveGuard(KeepAliveAuto, 2)
	if g.ShouldEnable(PowerState{OnACPower: false, LowPowerMode: false}) {
		t.Fatal("auto must stay off on battery")
	}
	if g.ShouldEnable(PowerState{OnACPower: true, LowPowerMode: true}) {
		t.Fatal("auto must stay off in Low Power Mode")
	}
	ac := PowerState{OnACPower: true, LowPowerMode: false}
	if !g.Begin(ac) || !g.Begin(ac) || !g.Begin(ac) {
		t.Fatal("expected nested Begin calls on AC to succeed")
	}
	d, inf := g.DepthAndInFlight()
	if d != 3 || inf != 2 {
		t.Fatalf("DepthAndInFlight=(%d, %d), want (3, 2)", d, inf)
	}
	g.End()
	g.End()
	g.End()
	d, inf = g.DepthAndInFlight()
	if d != 0 || inf != 0 {
		t.Fatalf("after final End DepthAndInFlight=(%d, %d), want (0, 0)", d, inf)
	}
}
