package compute

import (
	"math"
)

// Keep the bit witness available without a device so its negative control also
// runs in ordinary tests. Numeric equality must not hide a signed-zero change.
func v41MHCRequireBits(t interface {
	Helper()
	Fatalf(string, ...any)
}, name string, got, want []float32) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s: got %d values want %d", name, len(got), len(want))
	}
	for i := range want {
		if math.Float32bits(got[i]) != math.Float32bits(want[i]) {
			t.Fatalf("%s[%d]: got %g (%#08x) want %g (%#08x)", name, i, got[i], math.Float32bits(got[i]), want[i], math.Float32bits(want[i]))
		}
	}
}

type v41MHCBitsFailure struct{}

// Fatalf must stop the assertion just as testing.T.Fatalf does. A unique panic
// lets the negative control observe that failure without swallowing other bugs.
type v41MHCBitsReporter struct{}

func (v41MHCBitsReporter) Helper()               {}
func (v41MHCBitsReporter) Fatalf(string, ...any) { panic(v41MHCBitsFailure{}) }
