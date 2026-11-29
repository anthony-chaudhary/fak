package radixkv

import "errors"

var ErrFootprintInvalidCount = errors.New("radixkv: footprint sample field count below minimum")

// MinFootprintFieldCount is the minimum VM-info field count required for
// phys_footprint + ledger_phys_footprint_peak to be valid.
const MinFootprintFieldCount = 42

// ProcessFootprintSample captures process memory truth beyond RSS.
type ProcessFootprintSample struct {
	FieldCount         int
	PhysFootprintBytes uint64
	LedgerPeakBytes    uint64
	ResidentSizeBytes  uint64
}

// ValidateFootprintSample verifies the count-checked sample and returns
// (currentBytes, peakBytes) using phys_footprint and ledger peak rather than RSS.
func ValidateFootprintSample(s ProcessFootprintSample) (current, peak uint64, err error) {
	if s.FieldCount < MinFootprintFieldCount {
		return 0, 0, ErrFootprintInvalidCount
	}
	peak = max(s.LedgerPeakBytes, s.PhysFootprintBytes)
	return s.PhysFootprintBytes, peak, nil
}
