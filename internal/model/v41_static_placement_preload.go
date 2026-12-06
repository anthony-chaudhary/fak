package model

import (
	"fmt"
	"io"
	"sort"
	"time"

	"github.com/anthony-chaudhary/fak/internal/compute"
	"github.com/anthony-chaudhary/fak/internal/polymodel"
)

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

func (t *ExpertCheckpointTier) v41StaticNamesForLayers(want map[int]bool) ([]string, int64) {
	t.mu.Lock()
	defer t.mu.Unlock()
	type orderedEntry struct {
		name   string
		shard  int
		fused  string
		expert int
	}
	var entries []orderedEntry
	var bytes int64
	for name, e := range t.index {
		if want[e.layer] {
			entries = append(entries, orderedEntry{
				name:   name,
				shard:  e.shard,
				fused:  e.fused,
				expert: e.expert,
			})
			bytes += e.stride
		}
	}
	sort.Slice(entries, func(i, j int) bool {
		if entries[i].shard != entries[j].shard {
			return entries[i].shard < entries[j].shard
		}
		if entries[i].fused != entries[j].fused {
			return entries[i].fused < entries[j].fused
		}
		if entries[i].expert != entries[j].expert {
			return entries[i].expert < entries[j].expert
		}
		return entries[i].name < entries[j].name
	})
	names := make([]string, len(entries))
	for i, e := range entries {
		names[i] = e.name
	}
	return names, bytes
}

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

func V41StaticPreloadBulkArena(m *Model, be compute.Backend, t *ExpertCheckpointTier, plan V41StaticPlacementOutcome, log io.Writer) (V41StaticPreloadResult, error) {
	res, err := V41StaticPreload(t, plan, log)
	if err != nil {
		return res, err
	}
	if m == nil || be == nil || !be.Caps().DeviceMemory {
		return res, nil
	}
	want := make(map[int]bool, len(plan.DeviceLayers))
	for _, l := range plan.DeviceLayers {
		want[l] = true
	}
	names, _ := t.v41StaticNamesForLayers(want)
	if len(names) == 0 {
		return res, nil
	}
	t.mu.Lock()
	specs := make([]BulkWeightSpec, 0, len(names))
	for _, name := range names {
		e, ok := t.index[name]
		if !ok {
			continue
		}
		entryName := name
		entry := e
		specs = append(specs, BulkWeightSpec{
			Key:     entry.halKey(entryName),
			ByteLen: entry.stride,
			Shape:   []int{entry.rows, entry.cols},
			Dtype:   entry.dtype(),
			Layout:  compute.RowMajor,
			Stage: func() compute.Tensor {
				n := entry.rows * entry.cols
				if n < 0 {
					n = 0
				}
				return be.Upload(compute.NewF32(compute.Default(), []int{entry.rows, entry.cols}, make([]float32, n)), entry.dtype())
			},
		})
	}
	t.mu.Unlock()
	if len(specs) == 0 {
		return res, nil
	}
	if _, err := m.StageBulkWeights(be, specs); err != nil {
		return res, fmt.Errorf("%w: bulk arena stage failed: %w", ErrV41StaticPlacement, err)
	}
	return res, nil
}
