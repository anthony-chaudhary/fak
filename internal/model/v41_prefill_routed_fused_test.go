package model

// CPU witnesses for the fused routed-layer prefill driver (v41_prefill_routed_fused.go). The fake
// backend records every stage, run and release in order, so the tests pin the schedule (stage before
// run, one stage per layer, release after the last window), the grouping and window restriction (checked
// by compute.V41CheckRoutedLayer), the default-off gate, and the counted fallbacks. No device is used.

import (
	"errors"
	"fmt"
	"math"
	"os"
	"reflect"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

// v41FusedFake is a host-only V41PrefillRoutedBackend. The embedded nil compute.Backend satisfies the
// full Backend interface; the driver never calls it.
type v41FusedFake struct {
	compute.Backend
	qualified bool
	events    []string
	runErr    error
	fp16Trip  bool
	nextID    int
	blobs     map[int]int // handle -> blob length
}

func (f *v41FusedFake) V41PrefillRoutedQualified() bool { return f.qualified }

func (f *v41FusedFake) V41PrefillRoutedStage(blob []byte) (any, error) {
	f.nextID++
	if f.blobs == nil {
		f.blobs = map[int]int{}
	}
	f.blobs[f.nextID] = len(blob)
	f.events = append(f.events, fmt.Sprintf("stage:%d", len(blob)))
	return f.nextID, nil
}

func (f *v41FusedFake) V41PrefillRoutedRelease(handle any) error {
	if handle == nil {
		return nil
	}
	f.events = append(f.events, fmt.Sprintf("release:%v", handle))
	return nil
}

func (f *v41FusedFake) V41PrefillRoutedRun(handle any, dt compute.Dtype, H, I, T, E int, x []float32, groups compute.V41RoutedGroups, limit float32) ([]float32, error) {
	f.events = append(f.events, fmt.Sprintf("run:T=%d:P=%d", T, len(groups.Rows)))
	// Geometry is checked by the compute package's own host checker, so a bad window fails here.
	geo := compute.V41RoutedGeometry{T: T, H: H, I: I, E: E, XLen: len(x), RowsLen: len(groups.Rows), WeightsLen: len(groups.Weights), BlobBytes: f.blobs[handle.(int)], ExpertStride: 1}
	if err := compute.V41CheckRoutedLayer(groups, geo); err != nil {
		return nil, err
	}
	if f.runErr != nil {
		return nil, f.runErr
	}
	if f.fp16Trip {
		return nil, compute.ErrV41PrefillFP16Fallback
	}
	// Identity contraction: the output equals the input rows, so window stitching is observable.
	return append([]float32(nil), x...), nil
}

func v41FusedSetGate(t *testing.T, value string, present bool) {
	t.Helper()
	prev, had := os.LookupEnv(v41PrefillRoutedGateEnv)
	if present {
		os.Setenv(v41PrefillRoutedGateEnv, value)
	} else {
		os.Unsetenv(v41PrefillRoutedGateEnv)
	}
	t.Cleanup(func() {
		if had {
			os.Setenv(v41PrefillRoutedGateEnv, prev)
		} else {
			os.Unsetenv(v41PrefillRoutedGateEnv)
		}
	})
}

// fak-test:runtime fast est=1s lane=default
func TestV41PrefillUbatchWindowsCoverEveryTokenOnce(t *testing.T) {
	got := v41PrefillUbatchWindows(5000, 2048)
	want := [][2]int{{0, 2048}, {2048, 4096}, {4096, 5000}}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("windows=%v want %v", got, want)
	}
	if v41PrefillUbatchWindows(0, 2048) != nil || v41PrefillUbatchWindows(3, 0) != nil {
		t.Fatal("empty or unbounded windows must plan nothing")
	}
}

// fak-test:runtime fast est=1s lane=default
func TestV41PrefillUbatchEnvDefaultsAndParses(t *testing.T) {
	for _, tc := range []struct {
		val  string
		want int
	}{{"", 2048}, {"abc", 2048}, {"0", 2048}, {"-4", 2048}, {"1024", 1024}} {
		t.Setenv("FAK_V41_PREFILL_UBATCH", tc.val)
		if got := v41PrefillUbatch(); got != tc.want {
			t.Fatalf("FAK_V41_PREFILL_UBATCH=%q: got %d want %d", tc.val, got, tc.want)
		}
	}
}

// fak-test:runtime fast est=1s lane=default
func TestV41PrefillRoutedAdmitGatesAndCountsReasons(t *testing.T) {
	qual := &v41FusedFake{qualified: true}
	unqual := &v41FusedFake{qualified: false}
	cases := []struct {
		name    string
		gate    string
		present bool
		backend compute.Backend
		seq     int
		dt      compute.Dtype
		want    string
	}{
		{"unset_is_disabled", "", false, qual, 8, compute.IQ2_XS, v41PrefillReasonDisabled},
		{"zero_is_disabled", "0", true, qual, 8, compute.IQ2_XS, v41PrefillReasonDisabled},
		{"single_token", "1", true, qual, 1, compute.IQ2_XS, v41PrefillReasonSingleToken},
		{"plain_backend", "1", true, struct{ compute.Backend }{}, 8, compute.IQ2_XS, v41PrefillReasonBackendMissing},
		{"unqualified", "1", true, unqual, 8, compute.IQ2_XS, v41PrefillReasonUnqualified},
		{"off_slate_dtype", "1", true, qual, 8, compute.F32, v41PrefillReasonDtype},
		{"admitted", "1", true, qual, 8, compute.IQ1_M, ""},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			v41FusedSetGate(t, tc.gate, tc.present)
			ops, reason := v41PrefillRoutedAdmit(tc.backend, tc.seq, tc.dt)
			if reason != tc.want {
				t.Fatalf("reason=%q want %q", reason, tc.want)
			}
			if (ops != nil) != (tc.want == "") {
				t.Fatalf("ops admitted=%v for reason %q", ops != nil, reason)
			}
		})
	}
}

// fak-test:runtime fast est=1s lane=default
func TestV41PrefillRoutedGroupsWindowRestriction(t *testing.T) {
	// Eight tokens, E=4, two picks each, distinct experts per token.
	perToken := make([][]routePick, 8)
	for tok := range perToken {
		a, b := (tok)%4, (tok+1)%4
		perToken[tok] = []routePick{{expert: a, weight: float32(tok + 1)}, {expert: b, weight: float32(tok) + 0.5}}
	}
	full, err := v41PrefillRoutedGroups(perToken, 4)
	if err != nil {
		t.Fatal(err)
	}
	if len(full.Experts) != 4 || len(full.Rows) != 16 {
		t.Fatalf("full groups experts=%d pairs=%d, want 4 and 16", len(full.Experts), len(full.Rows))
	}
	// Restricting to tokens [2,5) must keep every pair of those tokens, re-indexed, with the same weight,
	// and keep the expert list whole so the blob layout is unchanged.
	win := v41PrefillWindowGroups(full, 2, 5)
	if !reflect.DeepEqual(win.Experts, full.Experts) {
		t.Fatalf("window experts %v != layer experts %v", win.Experts, full.Experts)
	}
	seen := 0
	for u := 0; u+1 < len(win.GroupOff); u++ {
		for i := int(win.GroupOff[u]); i < int(win.GroupOff[u+1]); i++ {
			local := int(win.Rows[i])
			tok := local + 2
			if tok < 2 || tok >= 5 {
				t.Fatalf("pair %d maps to token %d outside the window", i, tok)
			}
			seen++
		}
	}
	if seen != 3*2 {
		t.Fatalf("window pairs=%d, want 6", seen)
	}
	if err := compute.V41CheckRoutedGroups(win, 3, 4); err != nil {
		t.Fatalf("window groups fail the device checker: %v", err)
	}
}

// fak-test:runtime fast est=1s lane=default
func TestV41PrefillRoutedLayerStagesOnceRunsWindowsReleasesLast(t *testing.T) {
	H, I, E := 4, 2, 4
	seq := 7
	x := make([][]float32, seq)
	perToken := make([][]routePick, seq)
	for tok := 0; tok < seq; tok++ {
		x[tok] = make([]float32, H)
		for i := range x[tok] {
			x[tok][i] = float32(tok*10 + i)
		}
		perToken[tok] = []routePick{{expert: tok % E, weight: 1}}
	}
	groups, err := v41PrefillRoutedGroups(perToken, E)
	if err != nil {
		t.Fatal(err)
	}
	blob := make([]byte, len(groups.Experts))
	fake := &v41FusedFake{qualified: true}
	stats := &v41PrefillRoutedStats{}
	pipe := newV41PrefillRoutedPipeline(fake, stats, 3)
	plan := v41PrefillRoutedLayerPlan{Layer: 0, Dtype: compute.IQ2_XS, H: H, I: I, E: E, Limit: 7, Groups: groups, Blob: blob, X: x}
	out, handled, err := pipe.compute(plan)
	if err != nil || !handled {
		t.Fatalf("compute handled=%v err=%v", handled, err)
	}
	for tok := range x {
		if !reflect.DeepEqual(out[tok], x[tok]) {
			t.Fatalf("token %d: got %v want %v", tok, out[tok], x[tok])
		}
	}
	// Seven tokens at ubatch 3 are three windows: one stage, three runs, one release after the last run.
	// Blob bytes = one per used expert; all E=4 experts are used, so the stage is 4 bytes.
	want := []string{"stage:4", "run:T=3:P=3", "run:T=3:P=3", "run:T=1:P=1", "release:1"}
	if !reflect.DeepEqual(fake.events, want) {
		t.Fatalf("events=%v want %v", fake.events, want)
	}
	if stats.Stages != 1 || stats.Runs != 3 || stats.Layers != 1 {
		t.Fatalf("stats=%+v", *stats)
	}
	if len(pipe.inFlight) != 0 {
		t.Fatal("handle leaked after compute")
	}
}

// fak-test:runtime fast est=1s lane=default
func TestV41PrefillRoutedPrefetchPrecedesCompute(t *testing.T) {
	H, E := 2, 2
	x := [][]float32{{1, 2}, {3, 4}}
	perToken := [][]routePick{{{expert: 0, weight: 1}}, {{expert: 1, weight: 1}}}
	groups, err := v41PrefillRoutedGroups(perToken, E)
	if err != nil {
		t.Fatal(err)
	}
	fake := &v41FusedFake{qualified: true}
	stats := &v41PrefillRoutedStats{}
	pipe := newV41PrefillRoutedPipeline(fake, stats, 2048)
	// The caller knows layer 1's expert union in advance: its stage is issued before layer 0 computes.
	if err := pipe.prefetch(1, make([]byte, 2)); err != nil {
		t.Fatal(err)
	}
	if err := pipe.prefetch(1, make([]byte, 2)); err != nil {
		t.Fatal(err)
	}
	plan := v41PrefillRoutedLayerPlan{Layer: 0, Dtype: compute.IQ1_M, H: H, I: 1, E: E, Limit: 1, Groups: groups, Blob: make([]byte, 2), X: x}
	if _, handled, err := pipe.compute(plan); err != nil || !handled {
		t.Fatalf("compute handled=%v err=%v", handled, err)
	}
	// Prefetch of layer 1 is the first event, before any run of layer 0; a second prefetch is a no-op.
	if len(fake.events) < 2 || fake.events[0] != "stage:2" || fake.events[1] != "stage:2" {
		t.Fatalf("prefetch order: %v", fake.events)
	}
	runIdx := -1
	for i, e := range fake.events {
		if len(e) >= 4 && e[:4] == "run:" {
			runIdx = i
			break
		}
	}
	if runIdx < 2 {
		t.Fatalf("run of layer 0 must follow the prefetch of layer 1: %v", fake.events)
	}
	if stats.Stages != 2 || stats.Prefetches != 1 {
		t.Fatalf("stats=%+v", *stats)
	}
}

// fak-test:runtime fast est=1s lane=default
func TestV41PrefillRoutedFP16GuardDeclinesAndReleases(t *testing.T) {
	H, E := 2, 2
	x := [][]float32{{1, 2}, {3, 4}}
	perToken := [][]routePick{{{expert: 0, weight: 1}}, {{expert: 1, weight: 1}}}
	groups, _ := v41PrefillRoutedGroups(perToken, E)
	fake := &v41FusedFake{qualified: true, fp16Trip: true}
	stats := &v41PrefillRoutedStats{}
	pipe := newV41PrefillRoutedPipeline(fake, stats, 2048)
	plan := v41PrefillRoutedLayerPlan{Layer: 3, Dtype: compute.IQ2_XXS, H: H, I: 1, E: E, Limit: 1, Groups: groups, Blob: make([]byte, 2), X: x}
	out, handled, err := pipe.compute(plan)
	if err != nil || handled || out != nil {
		t.Fatalf("fp16 guard: handled=%v err=%v out=%v, want declined", handled, err, out)
	}
	if stats.Fallbacks[v41PrefillReasonFP16Guard] != 1 {
		t.Fatalf("fallbacks=%v", stats.Fallbacks)
	}
	if fake.events[len(fake.events)-1] != "release:1" || len(pipe.inFlight) != 0 {
		t.Fatalf("handle not released on decline: %v", fake.events)
	}
}

// fak-test:runtime fast est=1s lane=default
func TestV41PrefillRoutedSelectedErrorSurfaces(t *testing.T) {
	H, E := 2, 2
	x := [][]float32{{1, 2}, {3, 4}}
	perToken := [][]routePick{{{expert: 0, weight: 1}}, {{expert: 1, weight: 1}}}
	groups, _ := v41PrefillRoutedGroups(perToken, E)
	boom := errors.New("device fault")
	fake := &v41FusedFake{qualified: true, runErr: boom}
	pipe := newV41PrefillRoutedPipeline(fake, &v41PrefillRoutedStats{}, 2048)
	plan := v41PrefillRoutedLayerPlan{Layer: 0, Dtype: compute.IQ2_XS, H: H, I: 1, E: E, Limit: 1, Groups: groups, Blob: make([]byte, 2), X: x}
	if _, handled, err := pipe.compute(plan); handled || !errors.Is(err, boom) {
		t.Fatalf("selected device error must surface, got handled=%v err=%v", handled, err)
	}
	if len(pipe.inFlight) != 0 {
		t.Fatal("handle leaked after error")
	}
}

// fak-test:runtime fast est=1s lane=default
func TestV41PrefillRoutedDefaultOffIssuesNoDeviceWork(t *testing.T) {
	v41FusedSetGate(t, "", false)
	fake := &v41FusedFake{qualified: true}
	if _, reason := v41PrefillRoutedAdmit(fake, 4096, compute.IQ2_XS); reason != v41PrefillReasonDisabled {
		t.Fatalf("default-off reason=%q", reason)
	}
	if len(fake.events) != 0 {
		t.Fatalf("default-off issued device work: %v", fake.events)
	}
}

// fak-test:runtime fast est=1s lane=default
func TestV41PrefillRoutedOutputMatchesIdentityAcrossUbatches(t *testing.T) {
	// The window-stitched output must equal the unwindowed identity for every ubatch size.
	H, E := 3, 4
	seq := 9
	x := make([][]float32, seq)
	perToken := make([][]routePick, seq)
	for tok := range x {
		x[tok] = []float32{float32(tok), float32(-tok), float32(math.Sqrt(float64(tok + 1)))}
		perToken[tok] = []routePick{{expert: tok % E, weight: 0.5}, {expert: (tok + 1) % E, weight: 0.25}}
	}
	groups, err := v41PrefillRoutedGroups(perToken, E)
	if err != nil {
		t.Fatal(err)
	}
	for _, ub := range []int{1, 2, 4, 9, 2048} {
		fake := &v41FusedFake{qualified: true}
		pipe := newV41PrefillRoutedPipeline(fake, &v41PrefillRoutedStats{}, ub)
		plan := v41PrefillRoutedLayerPlan{Layer: 0, Dtype: compute.IQ2_XS, H: H, I: 1, E: E, Limit: 1, Groups: groups, Blob: make([]byte, len(groups.Experts)), X: x}
		out, handled, err := pipe.compute(plan)
		if err != nil || !handled {
			t.Fatalf("ubatch %d: handled=%v err=%v", ub, handled, err)
		}
		for tok := range x {
			if !reflect.DeepEqual(out[tok], x[tok]) {
				t.Fatalf("ubatch %d token %d: got %v want %v", ub, tok, out[tok], x[tok])
			}
		}
	}
}
