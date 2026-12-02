package model

import (
	"bytes"
	"errors"
	"fmt"
	"reflect"
	"strings"
	"testing"
)

func v41StaticTestLayers(n int, each int64) []V41StaticLayerBytes {
	out := make([]V41StaticLayerBytes, n)
	for i := range out {
		out[i] = V41StaticLayerBytes{Layer: i, Bytes: each}
	}
	return out
}

func TestV41StaticPlacementPlannerBytes(t *testing.T) {
	const gib = int64(1) << 30
	// 40 layers of 2 GiB routed each; 6 GiB non-routed; 10 GiB free after reserve math.
	in := V41StaticPlacementInput{
		Layers:         v41StaticTestLayers(40, 2*gib),
		NonRoutedBytes: 6 * gib,
		FreeVRAMBytes:  22 * gib,
		ReserveBytes:   6 * gib,
	}
	plan, err := PlanV41StaticPlacement(in)
	if err != nil {
		t.Fatalf("plan: %v", err)
	}
	if want := 5; len(plan.DeviceLayers) != want {
		t.Fatalf("device layers = %d, want %d", len(plan.DeviceLayers), want)
	}
	if plan.DeviceRoutedBytes != 10*gib {
		t.Fatalf("device routed bytes = %d, want %d", plan.DeviceRoutedBytes, 10*gib)
	}
	if plan.HostRoutedBytes != 70*gib {
		t.Fatalf("host routed bytes = %d, want %d", plan.HostRoutedBytes, 70*gib)
	}
	if got := plan.DeviceRoutedBytes + plan.HostRoutedBytes; got != 80*gib {
		t.Fatalf("routed total = %d, want %d", got, 80*gib)
	}
	if plan.DeviceBudgetBytes != 10*gib {
		t.Fatalf("budget = %d, want %d", plan.DeviceBudgetBytes, 10*gib)
	}
	if !reflect.DeepEqual(plan.DeviceLayers, []int{0, 1, 2, 3, 4}) {
		t.Fatalf("device layers = %v", plan.DeviceLayers)
	}
}

func TestV41StaticPlacementPlannerFailsClosed(t *testing.T) {
	const gib = int64(1) << 30
	_, err := PlanV41StaticPlacement(V41StaticPlacementInput{
		Layers:         v41StaticTestLayers(4, gib),
		NonRoutedBytes: 6 * gib,
		FreeVRAMBytes:  8 * gib,
		ReserveBytes:   4 * gib,
	})
	if !errors.Is(err, ErrV41StaticPlacement) {
		t.Fatalf("want ErrV41StaticPlacement when non-routed+reserve exceed VRAM, got %v", err)
	}
	_, err = PlanV41StaticPlacement(V41StaticPlacementInput{
		Layers:        []V41StaticLayerBytes{{Layer: 1, Bytes: 1}, {Layer: 1, Bytes: 1}},
		FreeVRAMBytes: gib,
	})
	if !errors.Is(err, ErrV41StaticPlacement) {
		t.Fatalf("want refusal on duplicate layer, got %v", err)
	}
}

func TestV41StaticPlacementPlannerSkipsOversizedLayer(t *testing.T) {
	layers := []V41StaticLayerBytes{{Layer: 0, Bytes: 9}, {Layer: 1, Bytes: 4}, {Layer: 2, Bytes: 3}}
	plan, err := PlanV41StaticPlacement(V41StaticPlacementInput{Layers: layers, FreeVRAMBytes: 10})
	if err != nil {
		t.Fatalf("plan: %v", err)
	}
	if !reflect.DeepEqual(plan.DeviceLayers, []int{0}) {
		t.Fatalf("device = %v, want [0]", plan.DeviceLayers)
	}
	if !reflect.DeepEqual(plan.HostLayers, []int{1, 2}) {
		t.Fatalf("host = %v, want [1 2]", plan.HostLayers)
	}
}

func TestV41StaticPlacementHotExpertParse(t *testing.T) {
	src := "layer\texpert\tcount\n# comment\n\n3\t17\t900\n3 4 120\n0\t1\t5\n"
	got, err := ParseV41HotExperts(strings.NewReader(src))
	if err != nil {
		t.Fatalf("parse: %v", err)
	}
	want := []V41HotExpert{{3, 17, 900}, {3, 4, 120}, {0, 1, 5}}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("parsed = %+v, want %+v", got, want)
	}
	if _, err := ParseV41HotExperts(strings.NewReader("1\t2\n")); !errors.Is(err, ErrV41StaticPlacement) {
		t.Fatalf("want refusal on short record, got %v", err)
	}
	if _, err := ParseV41HotExperts(strings.NewReader("1\t2\t-3\n")); !errors.Is(err, ErrV41StaticPlacement) {
		t.Fatalf("want refusal on negative count, got %v", err)
	}
}

func TestV41StaticPlacementHotExpertPlanRespectsLeftover(t *testing.T) {
	hot := []V41HotExpert{
		{Layer: 5, Expert: 2, Count: 50},
		{Layer: 5, Expert: 9, Count: 90},
		{Layer: 7, Expert: 1, Count: 90}, // device layer: must be skipped
		{Layer: 6, Expert: 3, Count: 10},
		{Layer: 5, Expert: 9, Count: 999}, // duplicate key: first occurrence (count 90) wins
	}
	per := map[int]int64{5: 100, 6: 40, 7: 100}
	pinned := PlanV41HotExperts(hot, []int{5, 6}, per, 150)
	// Candidates: (5,9,90), (5,2,50), (6,3,10). Sorted: (5,9,90) 100 fits, 50 left;
	// (5,2,50) 100 no; (6,3,10) 40 fits, 10 left.
	want := []V41HotExpert{{Layer: 5, Expert: 9, Count: 90}, {Layer: 6, Expert: 3, Count: 10}}
	if !reflect.DeepEqual(pinned, want) {
		t.Fatalf("pinned = %+v, want %+v", pinned, want)
	}
	if got := PlanV41HotExperts(hot, []int{5, 6}, per, 0); got != nil {
		t.Fatalf("zero leftover must pin nothing, got %+v", got)
	}
}

func TestV41StaticPlacementEnvGate(t *testing.T) {
	t.Setenv(V41StaticPlacementEnvVar, "")
	if V41StaticPlacementEnabled() {
		t.Fatal("placement must be default-off")
	}
	t.Setenv(V41StaticPlacementEnvVar, "1")
	if !V41StaticPlacementEnabled() {
		t.Fatal("FAK_V41_STATIC_PLACEMENT=1 must enable placement")
	}
}

func TestV41StaticPlacementPreloadNilTierRefused(t *testing.T) {
	var buf bytes.Buffer
	_, err := V41StaticPreload(nil, V41StaticPlacementOutcome{DeviceLayers: []int{0}}, &buf)
	if !errors.Is(err, ErrV41StaticPlacement) {
		t.Fatalf("want refusal for nil tier, got %v", err)
	}
}

func TestV41StaticPreloadNamesChunksPastJobCap(t *testing.T) {
	const n = 3*fakExpertPrefetchJobs + 5
	names := make([]string, n)
	retained := make(map[string]bool, n)
	for i := range names {
		names[i] = fmt.Sprintf("blk.%03d", i)
	}
	maxChunk := 0
	start := func(chunk []string) []*expertCheckpointLoad {
		if len(chunk) > maxChunk {
			maxChunk = len(chunk)
		}
		loads := make([]*expertCheckpointLoad, 0, len(chunk))
		for _, name := range chunk {
			load := &expertCheckpointLoad{done: make(chan struct{})}
			close(load.done)
			retained[name] = true
			loads = append(loads, load)
		}
		return loads
	}
	started, err := v41StaticPreloadNames(names, start, func(name string) bool { return retained[name] })
	if err != nil {
		t.Fatalf("preload over job cap: %v", err)
	}
	if started != n {
		t.Fatalf("started = %d, want %d", started, n)
	}
	if maxChunk > fakExpertPrefetchJobs {
		t.Fatalf("chunk size %d exceeds job cap %d", maxChunk, fakExpertPrefetchJobs)
	}
}

func TestV41StaticPreloadNamesFailsOnReadError(t *testing.T) {
	names := []string{"a", "b"}
	start := func(chunk []string) []*expertCheckpointLoad {
		load := &expertCheckpointLoad{done: make(chan struct{}), err: errors.New("short read")}
		close(load.done)
		return []*expertCheckpointLoad{load}
	}
	_, err := v41StaticPreloadNames(names, start, func(string) bool { return true })
	if !errors.Is(err, ErrV41StaticPlacement) {
		t.Fatalf("err = %v, want ErrV41StaticPlacement", err)
	}
}

func TestV41StaticPreloadNamesFailsOnUnretainedTensor(t *testing.T) {
	names := []string{"a", "b"}
	start := func(chunk []string) []*expertCheckpointLoad {
		load := &expertCheckpointLoad{done: make(chan struct{})}
		close(load.done)
		return []*expertCheckpointLoad{load}
	}
	_, err := v41StaticPreloadNames(names, start, func(name string) bool { return name == "a" })
	if !errors.Is(err, ErrV41StaticPlacement) {
		t.Fatalf("err = %v, want ErrV41StaticPlacement", err)
	}
}

func TestV41StaticPreloadRefusesUndeclaredBudget(t *testing.T) {
	tier := NewExpertCheckpointTier(0)
	_, err := V41StaticPreload(tier, V41StaticPlacementOutcome{DeviceLayers: []int{0}}, nil)
	if !errors.Is(err, ErrV41StaticPlacement) {
		t.Fatalf("err = %v, want ErrV41StaticPlacement", err)
	}
}
