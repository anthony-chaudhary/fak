package model

import (
	"runtime"
	"strconv"
	"testing"
)

func TestResolveBudgetWorkers(t *testing.T) {
	cases := []struct {
		name        string
		envWorkers  string
		envBudget   string
		cores       int
		wantWorkers int
		wantSource  string
	}{
		{"workers absolute", "8", "", 32, 8, "FAK_WORKERS=8"},
		{"workers wins over budget", "4", "0.5", 32, 4, "FAK_WORKERS=4"},
		{"workers serial reference", "1", "", 32, 1, "FAK_WORKERS=1"},
		{"workers garbage falls through", "abc", "", 32, 32, "default(GOMAXPROCS)"},
		{"workers zero falls through", "0", "", 32, 32, "default(GOMAXPROCS)"},

		{"half of 32", "", "0.5", 32, 16, "FAK_BUDGET=0.5"},
		{"three-quarters of 32", "", "0.75", 32, 24, "FAK_BUDGET=0.75"},
		{"full of 32", "", "1.0", 32, 32, "FAK_BUDGET=1.0"},
		{"half of 8 — same fraction, smaller box", "", "0.5", 8, 4, "FAK_BUDGET=0.5"},
		{"quarter of 8 — the portable '<=8 of 32'", "", "0.25", 8, 2, "FAK_BUDGET=0.25"},

		{"percent 75 no sign", "", "75", 32, 24, "FAK_BUDGET=75"},
		{"percent 75 with sign", "", "75%", 32, 24, "FAK_BUDGET=75%"},
		{"percent 100", "", "100", 8, 8, "FAK_BUDGET=100"},

		{"round half up", "", "0.5", 33, 17, "FAK_BUDGET=0.5"}, // 16.5 -> 17
		{"tiny budget floors at 1", "", "0.01", 32, 1, "FAK_BUDGET=0.01"},
		{"tiny percent floors at 1", "", "1%", 32, 1, "FAK_BUDGET=1%"},

		{"bare 1.5 is 1.5 percent", "", "1.5", 32, 1, "FAK_BUDGET=1.5"},

		{"budget zero", "", "0", 32, 32, "default(GOMAXPROCS)"},
		{"budget negative", "", "-1", 32, 32, "default(GOMAXPROCS)"},
		{"budget over 100 percent", "", "150", 32, 32, "default(GOMAXPROCS)"},
		{"budget over 100pct with sign", "", "150%", 32, 32, "default(GOMAXPROCS)"},
		{"budget non-numeric", "", "lots", 32, 32, "default(GOMAXPROCS)"},

		{"empty both", "", "", 32, 32, "default(GOMAXPROCS)"},

		{"zero cores clamps", "", "0.5", 0, 1, "FAK_BUDGET=0.5"},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			gotW, gotSrc := resolveBudgetWorkers(tc.envWorkers, tc.envBudget, tc.cores, nil)
			if gotW != tc.wantWorkers {
				t.Errorf("workers = %d, want %d", gotW, tc.wantWorkers)
			}
			if gotSrc != tc.wantSource {
				t.Errorf("source = %q, want %q", gotSrc, tc.wantSource)
			}
		})
	}
}

func TestResolveBudgetNeverExceedsCores(t *testing.T) {
	for _, cores := range []int{1, 2, 8, 16, 32} {
		for _, b := range []string{"0.1", "0.5", "0.75", "1.0", "50", "100%", "999"} {
			w, _ := resolveBudgetWorkers("", b, cores, nil)
			if w < 1 || w > cores {
				t.Errorf("cores=%d budget=%s -> workers=%d (must be in [1,%d])", cores, b, w, cores)
			}
		}
	}
}

func TestResolveBudgetNotifiesOnGarbage(t *testing.T) {
	var notes []string
	notify := func(s string) { notes = append(notes, s) }

	resolveBudgetWorkers("", "0.5", 32, notify)
	if len(notes) != 0 {
		t.Errorf("valid budget should not notify, got %v", notes)
	}

	resolveBudgetWorkers("", "bogus", 32, notify)
	if len(notes) != 1 {
		t.Fatalf("garbage budget should notify exactly once, got %d notes: %v", len(notes), notes)
	}
}

func TestSetWorkerBudget(t *testing.T) {
	savedW, savedSrc := numWorkers, workerBudgetSource
	t.Cleanup(func() { numWorkers, workerBudgetSource = savedW, savedSrc })

	cores := runtime.GOMAXPROCS(0)

	if err := SetWorkerBudget(0.5); err != nil {
		t.Fatalf("SetWorkerBudget(0.5) errored: %v", err)
	}
	wantHalf, _ := budgetToWorkers(0.5, cores)
	if NumWorkers() != wantHalf {
		t.Errorf("after 0.5: NumWorkers()=%d, want %d (cores=%d)", NumWorkers(), wantHalf, cores)
	}
	if WorkerBudget() != "-budget=0.5" {
		t.Errorf("source=%q, want -budget=0.5", WorkerBudget())
	}

	if err := SetWorkerBudget(75); err != nil {
		t.Fatalf("SetWorkerBudget(75) errored: %v", err)
	}
	want75, _ := budgetToWorkers(75, cores)
	if NumWorkers() != want75 {
		t.Errorf("after 75: NumWorkers()=%d, want %d", NumWorkers(), want75)
	}

	before := NumWorkers()
	for _, bad := range []float64{0, -1, 150} {
		if err := SetWorkerBudget(bad); err == nil {
			t.Errorf("SetWorkerBudget(%v) should error", bad)
		}
		if NumWorkers() != before {
			t.Errorf("SetWorkerBudget(%v) mutated count to %d despite error", bad, NumWorkers())
		}
	}
}

func TestBudgetEnvAndFlagAgree(t *testing.T) {
	for _, cores := range []int{1, 4, 8, 32} {
		for _, frac := range []float64{0.25, 0.5, 0.75, 1.0} {
			envW, _ := resolveBudgetWorkers("", strconv.FormatFloat(frac, 'g', -1, 64), cores, nil)
			flagW, ok := budgetToWorkers(frac, cores)
			if !ok || envW != flagW {
				t.Errorf("cores=%d frac=%v: env=%d flag=%d (ok=%v)", cores, frac, envW, flagW, ok)
			}
		}
	}
}

func TestQ8DecodeWorkersDarwinArm64DefaultCap(t *testing.T) {
	cases := []struct {
		workers int
		want    int
	}{
		{6, 6},
		{8, 4},
		{10, 5},
		{12, 6},
		{16, 6},
	}
	for _, tc := range cases {
		got, source := q8DecodeWorkersFor(tc.workers, defaultWorkerBudgetSource, "darwin", "arm64")
		if got != tc.want {
			t.Errorf("workers=%d -> q8 decode workers=%d, want %d", tc.workers, got, tc.want)
		}
		if tc.workers >= 8 && source == defaultWorkerBudgetSource {
			t.Errorf("workers=%d source did not record darwin/arm64 cap", tc.workers)
		}
	}
}

func TestQ8DecodeWorkersHonorsExplicitBudget(t *testing.T) {
	for _, source := range []string{"FAK_WORKERS=12", "FAK_BUDGET=0.5", "-budget=0.5"} {
		got, gotSource := q8DecodeWorkersFor(12, source, "darwin", "arm64")
		if got != 12 {
			t.Errorf("source=%s -> q8 decode workers=%d, want explicit 12", source, got)
		}
		if gotSource != source {
			t.Errorf("source=%s -> q8 decode source=%s", source, gotSource)
		}
	}
}

func TestQ8DecodeWorkersNonAppleDefaultUnchanged(t *testing.T) {
	got, source := q8DecodeWorkersFor(12, defaultWorkerBudgetSource, "linux", "arm64")
	if got != 12 {
		t.Errorf("linux arm64 default -> q8 decode workers=%d, want 12", got)
	}
	if source != defaultWorkerBudgetSource {
		t.Errorf("linux arm64 source=%s, want %s", source, defaultWorkerBudgetSource)
	}
}

func TestQ8DecodeWorkersManyCoreAmd64Cap(t *testing.T) {
	cases := []struct {
		workers int
		want    int
		capped  bool
	}{
		{12, 12, false}, // small amd64 — unchanged
		{32, 32, false}, // below the many-core threshold — unchanged
		{63, 63, false}, // just below — unchanged
		{64, 8, true},   // 64/8 = 8
		{128, 16, true}, // 128/8 = 16
		{192, 16, true}, // 192/8 = 24 -> clamped to 16
		{256, 16, true}, // the reporter's 256-thread EPYC -> 16
	}
	for _, tc := range cases {
		got, source := q8DecodeWorkersFor(tc.workers, defaultWorkerBudgetSource, "linux", "amd64")
		if got != tc.want {
			t.Errorf("workers=%d -> q8 decode workers=%d, want %d", tc.workers, got, tc.want)
		}
		capped := source != defaultWorkerBudgetSource
		if capped != tc.capped {
			t.Errorf("workers=%d -> capped=%v (source=%q), want capped=%v", tc.workers, capped, source, tc.capped)
		}
	}
}

func TestQ8DecodeWorkersManyCoreAmd64HonorsExplicitBudget(t *testing.T) {
	for _, source := range []string{"FAK_WORKERS=256", "FAK_BUDGET=1.0", "-budget=1.0"} {
		got, gotSource := q8DecodeWorkersFor(256, source, "linux", "amd64")
		if got != 256 {
			t.Errorf("source=%s -> q8 decode workers=%d, want explicit 256", source, got)
		}
		if gotSource != source {
			t.Errorf("source=%s -> q8 decode source=%s", source, gotSource)
		}
	}
}

func TestQ4KDecodeWorkersManyCoreAmd64Cap(t *testing.T) {
	cases := []struct {
		workers int
		want    int
		capped  bool
	}{
		{12, 12, false}, // small amd64 — unchanged
		{32, 32, false}, // below the many-core threshold — unchanged
		{63, 63, false}, // just below — unchanged
		{64, 16, true},  // 64/4 = 16
		{128, 32, true}, // 128/4 = 32
		{192, 48, true}, // 192/4 = 48
		{256, 64, true}, // the 256-thread EPYC witness -> 64 (the measured knee)
		{512, 64, true}, // 512/4 = 128 -> clamped to 64
	}
	for _, tc := range cases {
		got, source := q4kDecodeWorkersFor(tc.workers, defaultWorkerBudgetSource, "linux", "amd64")
		if got != tc.want {
			t.Errorf("workers=%d -> q4k decode workers=%d, want %d", tc.workers, got, tc.want)
		}
		capped := source != defaultWorkerBudgetSource
		if capped != tc.capped {
			t.Errorf("workers=%d -> capped=%v (source=%q), want capped=%v", tc.workers, capped, source, tc.capped)
		}
	}
}

func TestQ4KDecodeWorkersHonorsExplicitBudget(t *testing.T) {
	for _, source := range []string{"FAK_WORKERS=200", "FAK_BUDGET=0.9", "-budget=0.9"} {
		got, gotSource := q4kDecodeWorkersFor(200, source, "linux", "amd64")
		if got != 200 {
			t.Errorf("source=%s -> q4k decode workers=%d, want explicit 200", source, got)
		}
		if gotSource != source {
			t.Errorf("source=%s -> q4k decode source=%s", source, gotSource)
		}
	}
}

func setWorkerBudgetStateForTest(t *testing.T, workers int, source string, now func() int) {
	t.Helper()
	workerBudgetMu.Lock()
	savedWorkers, savedSource, savedNow := numWorkers, workerBudgetSource, gomaxprocsNow
	numWorkers, workerBudgetSource, gomaxprocsNow = workers, source, now
	workerBudgetMu.Unlock()
	t.Cleanup(func() {
		workerBudgetMu.Lock()
		numWorkers, workerBudgetSource, gomaxprocsNow = savedWorkers, savedSource, savedNow
		workerBudgetMu.Unlock()
	})
}

func TestDefaultWorkersFollowRuntimeGOMAXPROCS(t *testing.T) {
	width := 4
	setWorkerBudgetStateForTest(t, width, defaultWorkerBudgetSource, func() int { return width })

	for _, want := range []int{4, 2, 6} {
		width = want
		if got := NumWorkers(); got != want {
			t.Fatalf("NumWorkers()=%d after runtime width %d, want %d", got, want, want)
		}
		if got := WorkerBudget(); got != defaultWorkerBudgetSource {
			t.Fatalf("WorkerBudget()=%q, want %q", got, defaultWorkerBudgetSource)
		}
	}
}

func TestExplicitWorkerBudgetsStayFixedAcrossRuntimeChanges(t *testing.T) {
	cases := []struct {
		name    string
		workers int
		source  string
	}{
		{name: "FAK_WORKERS", workers: 3, source: "FAK_WORKERS=3"},
		{name: "FAK_BUDGET", workers: 2, source: "FAK_BUDGET=0.5"},
		{name: "budget flag", workers: 5, source: "-budget=0.5"},
		{name: "jobs flag", workers: 7, source: "-jobs=7"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			width := 4
			setWorkerBudgetStateForTest(t, tc.workers, tc.source, func() int { return width })
			for _, runtimeWidth := range []int{2, 6} {
				width = runtimeWidth
				if got := NumWorkers(); got != tc.workers {
					t.Fatalf("NumWorkers()=%d after runtime width %d, want fixed %d", got, runtimeWidth, tc.workers)
				}
				if got := WorkerBudget(); got != tc.source {
					t.Fatalf("WorkerBudget()=%q, want %q", got, tc.source)
				}
			}
		})
	}
}
