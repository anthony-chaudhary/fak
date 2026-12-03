package model

import (
	"fmt"
	"io"
	"sort"
	"time"

	"github.com/anthony-chaudhary/fak/internal/polymodel"
)

// v41_static_placement_preload.go: eager preload of the planned device layers
// (lane L2). The existing expert ring is lazy; this walks the checkpoint index for
// the planned layers and starts their reads up front, then joins them so the
// caller knows the bytes landed. The reads warm the HOST prefetch cache only: they
// do not upload to VRAM and do not pin against eviction. Device pinning rides on
// SetDeviceRingBudget / the pin set and is a CUDA-witness item.

// MoEStaticPreloadResult reports one preload pass.
type MoEStaticPreloadResult struct {
	Layers  int
	Names   int
	Bytes   int64
	Started int
	Seconds float64
}

// V41StaticPreloadResult is the legacy DS4.1 alias for MoEStaticPreloadResult.
type V41StaticPreloadResult = MoEStaticPreloadResult

// v41StaticNamesForLayers returns the sorted checkpoint tensor names and their
// summed strides for every indexed projection whose layer is in want.
func (t *ExpertCheckpointTier) v41StaticNamesForLayers(want map[int]bool) ([]string, int64) {
	t.mu.Lock()
	defer t.mu.Unlock()
	var names []string
	var bytes int64
	for name, e := range t.index {
		if want[e.layer] {
			names = append(names, name)
			bytes += e.stride
		}
	}
	sort.Strings(names)
	return names, bytes
}

// v41StaticResident reports whether a tensor is retained in the host tier or the
// prefetch cache after its read settled.
func (t *ExpertCheckpointTier) v41StaticResident(name string) bool {
	t.mu.Lock()
	defer t.mu.Unlock()
	id := polymodel.ModelID(name)
	if _, ok := t.host[id]; ok {
		return true
	}
	_, ok := t.ready[id]
	return ok
}

// v41StaticPreloadNames starts the named reads in chunks no larger than the
// aggregate prefetch allowance, joining each chunk before the next starts so a plan
// of any size completes. It fails closed on the first read error (after the chunk
// settles) or on any name that is not retained once its chunk has settled. It
// returns the number of reads started.
func v41StaticPreloadNames(names []string, start func([]string) []*expertCheckpointLoad, resident func(string) bool) (int, error) {
	started := 0
	for off := 0; off < len(names); off += fakExpertPrefetchJobs {
		chunk := names[off:min(off+fakExpertPrefetchJobs, len(names))]
		loads := start(chunk)
		started += len(loads)
		var firstErr error
		for _, load := range loads {
			<-load.done
			if load.err != nil && firstErr == nil {
				firstErr = load.err
			}
		}
		if firstErr != nil {
			return started, fmt.Errorf("%w: preload read failed: %w", ErrV41StaticPlacement, firstErr)
		}
		for _, name := range chunk {
			if !resident(name) {
				return started, fmt.Errorf("%w: preload did not retain tensor %q", ErrV41StaticPlacement, name)
			}
		}
	}
	return started, nil
}

// V41StaticPreload warms every planned device layer through the host prefetch
// cache and blocks until the reads settle. It fails closed when no device ring
// budget is declared, when the planned bytes exceed that budget, or when any
// planned tensor is not retained. Timing and byte counts are written to log (nil
// discards).
func V41StaticPreload(t *ExpertCheckpointTier, plan V41StaticPlacementOutcome, log io.Writer) (V41StaticPreloadResult, error) {
	if t == nil {
		return V41StaticPreloadResult{}, fmt.Errorf("%w: nil expert checkpoint tier", ErrV41StaticPlacement)
	}
	if log == nil {
		log = io.Discard
	}
	want := make(map[int]bool, len(plan.DeviceLayers))
	for _, l := range plan.DeviceLayers {
		want[l] = true
	}
	names, bytes := t.v41StaticNamesForLayers(want)
	budget := t.DeviceRingBudget()
	if budget <= 0 {
		return V41StaticPreloadResult{}, fmt.Errorf("%w: no declared device ring budget", ErrV41StaticPlacement)
	}
	if bytes > budget {
		return V41StaticPreloadResult{}, fmt.Errorf("%w: planned device bytes %d exceed ring budget %d",
			ErrV41StaticPlacement, bytes, budget)
	}
	res := V41StaticPreloadResult{Layers: len(plan.DeviceLayers), Names: len(names), Bytes: bytes}
	start := time.Now()
	started, err := v41StaticPreloadNames(names, t.startPrefetch, t.v41StaticResident)
	res.Started = started
	res.Seconds = time.Since(start).Seconds()
	fmt.Fprintf(log, "v41 static placement preload: layers=%d tensors=%d bytes=%d started=%d seconds=%.3f\n",
		res.Layers, res.Names, res.Bytes, res.Started, res.Seconds)
	if err != nil {
		return res, err
	}
	return res, nil
}
