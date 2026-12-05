package model

import (
	"errors"
	"fmt"
	"io"
	"time"

	"github.com/anthony-chaudhary/fak/internal/compute"
	"github.com/anthony-chaudhary/fak/internal/polymodel"
)

const (
	// MoEQ8ContractEnvVar selects the q8 integer-exact contract for routed experts on any MoE model.
	MoEQ8ContractEnvVar = "FAK_MOE_Q8_CONTRACT"
	// V41Q8ContractEnvVar is the legacy DS4.1 alias for MoEQ8ContractEnvVar.
	V41Q8ContractEnvVar = "FAK_V41_Q8_CONTRACT"
)

// ErrMoEHybridRouting marks every refusal from the device pin pass and the hybrid router.
var ErrMoEHybridRouting = errors.New("model: moe hybrid routing refused")

// ErrV41HybridRouting is the legacy DS4.1 alias for ErrMoEHybridRouting.
var ErrV41HybridRouting = ErrMoEHybridRouting

func MoEQ8ContractEnabled() bool {
	return moeEnvIsOne(MoEQ8ContractEnvVar, V41Q8ContractEnvVar)
}

// V41Q8ContractEnabled reports whether the q8 contract is enabled.
func V41Q8ContractEnabled() bool {
	return MoEQ8ContractEnabled()
}

type v41PinSpec struct {
	Name  string
	Bytes int64
	Make  func() compute.Tensor
	DType compute.Dtype
}

// MoEDevicePinResult reports one pin pass.
type MoEDevicePinResult struct {
	Pinned  int
	Bytes   int64
	Seconds float64
}

// V41DevicePinResult is the legacy DS4.1 alias for MoEDevicePinResult.
type V41DevicePinResult = MoEDevicePinResult

func V41PinDeviceSet(r *pagedRing, specs []v41PinSpec, budget int64, log io.Writer) (V41DevicePinResult, error) {
	if r == nil {
		return V41DevicePinResult{}, fmt.Errorf("%w: nil device ring", ErrV41HybridRouting)
	}
	if log == nil {
		log = io.Discard
	}
	if budget <= 0 {
		return V41DevicePinResult{}, fmt.Errorf("%w: no declared device budget", ErrV41HybridRouting)
	}
	var total int64
	for _, s := range specs {
		if s.Bytes < 0 || s.Make == nil {
			return V41DevicePinResult{}, fmt.Errorf("%w: malformed pin spec %q", ErrV41HybridRouting, s.Name)
		}
		total += s.Bytes
	}
	if total > budget {
		return V41DevicePinResult{}, fmt.Errorf("%w: pinned bytes %d exceed device budget %d",
			ErrV41HybridRouting, total, budget)
	}
	res := V41DevicePinResult{}
	start := time.Now()
	var admitted []string
	for _, s := range specs {
		wasResident := r.isResident(s.Name)
		if _, ok := r.stage(s.Name, s.Make, s.DType, s.Bytes, true); !ok {
			r.v41PinRollback(admitted)
			res = V41DevicePinResult{Seconds: time.Since(start).Seconds()}
			fmt.Fprintf(log, "v41 device pin: refused tensor=%q rolled_back=%d seconds=%.3f\n",
				s.Name, len(admitted), res.Seconds)
			return res, fmt.Errorf("%w: device stage refused for %q; rolled back %d pinned tensors",
				ErrV41HybridRouting, s.Name, len(admitted))
		}
		if !wasResident {
			admitted = append(admitted, s.Name)
		}
		res.Pinned++
		res.Bytes += s.Bytes
	}
	res.Seconds = time.Since(start).Seconds()
	fmt.Fprintf(log, "v41 device pin: tensors=%d bytes=%d budget=%d seconds=%.3f\n",
		res.Pinned, res.Bytes, budget, res.Seconds)
	return res, nil
}

// v41HybridRoute names where one layer's routed experts run.
type v41HybridRoute int

const (
	// v41RouteDeviceExisting keeps the current device route (the default for device layers).
	v41RouteDeviceExisting v41HybridRoute = iota
	// v41RouteDeviceQ8 runs device layers through the L4 q8 MMID entry point.
	v41RouteDeviceQ8
	// v41RouteHostQ8 runs host-placed layers through the hybrid q8 host path.
	v41RouteHostQ8
	// v41RouteHostExisting keeps the existing host route when the static mode is off.
	v41RouteHostExisting
)

func v41HybridRouteFor(plan V41StaticPlacementOutcome, layer int, static, q8 bool) v41HybridRoute {
	if !static {
		return v41RouteHostExisting
	}
	for _, l := range plan.DeviceLayers {
		if l == layer {
			if q8 {
				return v41RouteDeviceQ8
			}
			return v41RouteDeviceExisting
		}
	}
	return v41RouteHostQ8
}

// v41HybridPick is one routed-expert selection for a host layer.
type v41HybridPick struct {
	Expert int
	Weight float32
}

type v41HostQ8ExpertKernel interface {
	ExpertForwardQ8(layer, expert int, x v41Q8Row) ([]float32, error)
}

func V41HybridHostLayerRouted(kern v41HostQ8ExpertKernel, layer int, picks []v41HybridPick, hidden []float32, dim int) ([]float32, error) {
	if kern == nil {
		return nil, fmt.Errorf("%w: nil host q8 expert kernel", ErrV41HybridRouting)
	}
	if len(hidden) != dim {
		return nil, fmt.Errorf("%w: hidden width %d, want %d", ErrV41HybridRouting, len(hidden), dim)
	}
	xq, err := v41QuantizeRowQ8(hidden)
	if err != nil {
		return nil, fmt.Errorf("%w: %v", ErrV41HybridRouting, err)
	}
	out := make([]float32, dim)
	for _, p := range picks {
		y, err := kern.ExpertForwardQ8(layer, p.Expert, xq)
		if err != nil {
			return nil, fmt.Errorf("%w: layer %d expert %d: %v", ErrV41HybridRouting, layer, p.Expert, err)
		}
		if len(y) != dim {
			return nil, fmt.Errorf("%w: expert output width %d, want %d", ErrV41HybridRouting, len(y), dim)
		}
		v41HybridAccumulate(out, p.Weight, y)
	}
	return out, nil
}

func v41HybridAccumulate(out []float32, weight float32, y []float32) {
	for i := range out {
		out[i] = out[i] + float32(weight*y[i])
	}
}

func (r *pagedRing) v41PinRollback(names []string) {
	for _, name := range names {
		id := polymodel.ModelID(name)
		if h, live := r.resident[id]; live {
			r.discardStaged(id)
			r.be.Free(h)
			delete(r.resident, id)
		}
		r.dropResidency(id)
		r.pool.Evict(id)
		delete(r.lastUse, id)
	}
}
