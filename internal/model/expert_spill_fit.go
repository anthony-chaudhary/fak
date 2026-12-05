package model

import (
	"fmt"
	"math"

	"github.com/anthony-chaudhary/fak/internal/kvbudget"
)

type ExpertSpillBudget struct {
	MoELayers           int
	ExpertBytesPerLayer int64
	ExpertBytesByLayer  []int64
	DeviceBaseBytes     int64
	// BudgetBytes is the measured device byte budget the resident remainder must fit within.
	BudgetBytes int64
}

type ExpertSpillFit struct {
	SpillLayers int
	// HostSpillBytes is the byte volume moved to host RAM by this spill (SpillLayers * per-layer).
	HostSpillBytes      int64
	DeviceResidentBytes int64
	// Fits is true when DeviceResidentBytes <= BudgetBytes.
	Fits bool
}

type ExpertSpillRangeError struct {
	N      int
	Layers int
}

func (e *ExpertSpillRangeError) Error() string {
	return fmt.Sprintf("model: expert spill N = %d out of range [0, %d]", e.N, e.Layers)
}

func (b ExpertSpillBudget) validate() error {
	if b.MoELayers < 0 {
		return fmt.Errorf("model: ExpertSpillBudget MoELayers = %d, want >= 0", b.MoELayers)
	}
	if b.ExpertBytesPerLayer < 0 {
		return fmt.Errorf("model: ExpertSpillBudget ExpertBytesPerLayer = %d, want >= 0", b.ExpertBytesPerLayer)
	}
	if b.DeviceBaseBytes < 0 {
		return fmt.Errorf("model: ExpertSpillBudget DeviceBaseBytes = %d, want >= 0", b.DeviceBaseBytes)
	}
	if b.BudgetBytes < 0 {
		return fmt.Errorf("model: ExpertSpillBudget BudgetBytes = %d, want >= 0", b.BudgetBytes)
	}
	if b.ExpertBytesByLayer != nil {
		if len(b.ExpertBytesByLayer) != b.MoELayers {
			return fmt.Errorf("model: ExpertSpillBudget ExpertBytesByLayer length = %d, want MoELayers = %d", len(b.ExpertBytesByLayer), b.MoELayers)
		}
		var totalExpert int64
		for idx, c := range b.ExpertBytesByLayer {
			if c < 0 {
				return fmt.Errorf("model: ExpertSpillBudget ExpertBytesByLayer[%d] = %d, want >= 0", idx, c)
			}
			if c > math.MaxInt64-totalExpert {
				return fmt.Errorf("model: ExpertSpillBudget total expert bytes overflow int64")
			}
			totalExpert += c
		}
		if b.DeviceBaseBytes > math.MaxInt64-totalExpert {
			return fmt.Errorf("model: ExpertSpillBudget full residency overflows int64 (%d + %d)", b.DeviceBaseBytes, totalExpert)
		}
		return nil
	}
	if b.MoELayers > 0 && b.ExpertBytesPerLayer > 0 {
		if b.ExpertBytesPerLayer > math.MaxInt64/int64(b.MoELayers) {
			return fmt.Errorf("model: ExpertSpillBudget total expert bytes overflow int64 (%d * %d)", b.MoELayers, b.ExpertBytesPerLayer)
		}
		totalExpert := int64(b.MoELayers) * b.ExpertBytesPerLayer
		if b.DeviceBaseBytes > math.MaxInt64-totalExpert {
			return fmt.Errorf("model: ExpertSpillBudget full residency overflows int64 (%d + %d)", b.DeviceBaseBytes, totalExpert)
		}
	}
	return nil
}

func (b ExpertSpillBudget) fitAt(n int) ExpertSpillFit {
	if n < 0 {
		n = 0
	}
	if n > b.MoELayers {
		n = b.MoELayers
	}
	if b.ExpertBytesByLayer != nil {
		var hostSpill int64
		for i := 0; i < n; i++ {
			hostSpill += b.ExpertBytesByLayer[i]
		}
		var retainedExpert int64
		for i := n; i < b.MoELayers; i++ {
			retainedExpert += b.ExpertBytesByLayer[i]
		}
		deviceBytes := b.DeviceBaseBytes + retainedExpert
		return ExpertSpillFit{
			SpillLayers:         n,
			HostSpillBytes:      hostSpill,
			DeviceResidentBytes: deviceBytes,
			Fits:                deviceBytes <= b.BudgetBytes,
		}
	}
	residentLayers := b.MoELayers - n
	deviceBytes := b.DeviceBaseBytes + int64(residentLayers)*b.ExpertBytesPerLayer
	return ExpertSpillFit{
		SpillLayers:         n,
		HostSpillBytes:      int64(n) * b.ExpertBytesPerLayer,
		DeviceResidentBytes: deviceBytes,
		Fits:                deviceBytes <= b.BudgetBytes,
	}
}

func AutoFitExpertSpill(b ExpertSpillBudget) (ExpertSpillFit, error) {
	if err := b.validate(); err != nil {
		return ExpertSpillFit{}, err
	}
	full := b.fitAt(0)
	if full.Fits {
		return full, nil // everything already fits; spill nothing.
	}
	if b.ExpertBytesByLayer != nil {
		for n := 1; n <= b.MoELayers; n++ {
			fit := b.fitAt(n)
			if fit.Fits {
				return fit, nil
			}
		}
		return b.fitAt(b.MoELayers), nil
	}
	if b.ExpertBytesPerLayer == 0 {
		return b.fitAt(b.MoELayers), nil
	}
	need := full.DeviceResidentBytes - b.BudgetBytes
	quot := need / b.ExpertBytesPerLayer
	rem := need % b.ExpertBytesPerLayer
	n64 := quot
	if rem > 0 {
		n64++
	}
	if n64 > int64(b.MoELayers) {
		n64 = int64(b.MoELayers)
	}
	n := int(n64)
	return b.fitAt(n), nil
}

func ResolveExpertSpill(b ExpertSpillBudget, userN int) (ExpertSpillFit, error) {
	if err := b.validate(); err != nil {
		return ExpertSpillFit{}, err
	}
	if userN < 0 || userN > b.MoELayers {
		return ExpertSpillFit{}, &ExpertSpillRangeError{N: userN, Layers: b.MoELayers}
	}
	return b.fitAt(userN), nil
}

func (f ExpertSpillFit) LowerPagedKVCap(pool *PagedKVPool, maxBlocks int) bool {
	if f.SpillLayers <= 0 || pool == nil {
		return false
	}
	return pool.LowerMaxBlocks(maxBlocks)
}

func (f ExpertSpillFit) LowerKVCap(cap *kvbudget.DownwardKVCap, newCap int) bool {
	if f.SpillLayers <= 0 || cap == nil {
		return false
	}
	return cap.Lower(newCap)
}
