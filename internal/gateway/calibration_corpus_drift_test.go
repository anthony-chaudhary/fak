package gateway

import (
	"math"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/gatewayusageledger"
)

const minCorpusForDrift = 100

const driftBandMarginFrac = 0.05

func resolveCorpusFrom(startDir string) (string, bool) {
	dir := startDir
	for {
		if _, err := os.Stat(filepath.Join(dir, "go.mod")); err == nil {
			p := filepath.Join(dir, filepath.FromSlash(gatewayusageledger.PublishedLedgerRel))
			if _, err := os.Stat(p); err == nil {
				return p, true
			}
			return "", false
		}
		parent := filepath.Dir(dir)
		if parent == dir {
			return "", false
		}
		dir = parent
	}
}

func findCorpus(t *testing.T) (string, bool) {
	t.Helper()
	dir, err := os.Getwd()
	if err != nil {
		return "", false
	}
	return resolveCorpusFrom(dir)
}

func percentile(xs []float64, p float64) float64 {
	if len(xs) == 0 {
		return 0
	}
	s := append([]float64(nil), xs...)
	sort.Float64s(s)
	k := float64(len(s)-1) * p / 100
	lo := int(k)
	hi := lo + 1
	if hi >= len(s) {
		return s[len(s)-1]
	}
	return s[lo] + (s[hi]-s[lo])*(k-float64(lo))
}

func withinBand(got, lo, hi, marginFrac float64) (ok bool, loTol, hiTol float64) {
	loTol = lo - math.Abs(lo)*marginFrac
	hiTol = hi + math.Abs(hi)*marginFrac
	return got >= loTol && got <= hiTol, loTol, hiTol
}

func cachedTurnLengths(rows []gatewayusageledger.Row) []float64 {
	var out []float64
	for _, r := range rows {
		if r.Kind != "exit" {
			continue
		}
		if n := r.Counters.CachedTurns; n > 0 {
			out = append(out, float64(n))
		}
	}
	return out
}

func observedTurnLengths(rows []gatewayusageledger.Row) []float64 {
	var out []float64
	for _, r := range rows {
		if r.Kind != "exit" {
			continue
		}
		if n := r.Counters.ObservedTurns; n > 0 {
			out = append(out, float64(n))
		}
	}
	return out
}

func perTurnCachedPrompt(rows []gatewayusageledger.Row) []float64 {
	var out []float64
	for _, r := range rows {
		if r.Kind != "exit" {
			continue
		}
		c := r.Counters
		if c.CachedTurns > 0 && c.CachedPromptTokens > 0 {
			out = append(out, float64(c.CachedPromptTokens)/float64(c.CachedTurns))
		}
	}
	return out
}

func TestDefaultAssumedSessionTurnsTracksCorpusP90(t *testing.T) {
	path, ok := findCorpus(t)
	if !ok {
		t.Skip("tracked gateway-usage corpus (" + gatewayusageledger.PublishedLedgerRel + ") not present — drift guard is corpus-dependent")
	}
	rows := gatewayusageledger.ReadLedgerFile(path)
	lengths := cachedTurnLengths(rows)
	if len(lengths) < minCorpusForDrift {
		t.Skipf("thin corpus: only %d sessions with cached_turns (<%d) in %s — not enough to assert a band",
			len(lengths), minCorpusForDrift, gatewayusageledger.PublishedLedgerRel)
	}
	p75, p90, p95 := percentile(lengths, 75), percentile(lengths, 90), percentile(lengths, 95)
	got := float64(DefaultAssumedSessionTurns)
	inBand, loTol, hiTol := withinBand(got, p75, p95, driftBandMarginFrac)
	t.Logf("population=%s basis=cached_turns n=%d p75=%.1f p90=%.1f p95=%.1f tolerated=[%.1f, %.1f] const=%d",
		filepath.ToSlash(path), len(lengths), p75, p90, p95, loTol, hiTol, DefaultAssumedSessionTurns)
	if obs := observedTurnLengths(rows); len(obs) > 0 {
		t.Logf("cross-check (NOT asserted) basis=observed_turns n=%d p75=%.1f p90=%.1f p95=%.1f",
			len(obs), percentile(obs, 75), percentile(obs, 90), percentile(obs, 95))
	}
	if !inBand {
		t.Fatalf("DefaultAssumedSessionTurns=%d has drifted outside the calibrated [p75=%.0f, p95=%.0f] session-length band "+
			"(tolerated [%.0f, %.0f] at a %.0f%% edge margin; corpus p90=%.0f over n=%d sessions on the cached_turns basis in %s). "+
			"Recompute the distribution over THAT corpus (not the gitignored %s) and either recalibrate the const in "+
			"internal/gateway/gateway.go or update the calibration comment to the new corpus shape.",
			DefaultAssumedSessionTurns, p75, p95, loTol, hiTol, driftBandMarginFrac*100, p90, len(lengths),
			gatewayusageledger.PublishedLedgerRel, gatewayusageledger.DefaultLedgerRel)
	}
}

func TestHeavyResidentFloorTracksCorpusCachedPromptFloor(t *testing.T) {
	path, ok := findCorpus(t)
	if !ok {
		t.Skip("tracked gateway-usage corpus (" + gatewayusageledger.PublishedLedgerRel + ") not present — drift guard is corpus-dependent")
	}
	perTurn := perTurnCachedPrompt(gatewayusageledger.ReadLedgerFile(path))
	if len(perTurn) < minCorpusForDrift {
		t.Skipf("thin corpus: only %d sessions with per-turn cached-prompt volume (<%d) in %s",
			len(perTurn), minCorpusForDrift, gatewayusageledger.PublishedLedgerRel)
	}
	p10, p50 := percentile(perTurn, 10), percentile(perTurn, 50)
	got := float64(headHorizonHeavyResidentFloor)
	inBand, loTol, hiTol := withinBand(got, p10, p50, driftBandMarginFrac)
	t.Logf("population=%s n=%d p10=%.0f p50=%.0f tolerated=[%.0f, %.0f] const=%d",
		filepath.ToSlash(path), len(perTurn), p10, p50, loTol, hiTol, headHorizonHeavyResidentFloor)
	if !inBand {
		t.Fatalf("headHorizonHeavyResidentFloor=%d has drifted outside the calibrated [p10=%.0f, p50=%.0f] per-turn "+
			"cached-prompt band (tolerated [%.0f, %.0f] at a %.0f%% edge margin; n=%d sessions in %s). Recompute the "+
			"distribution over THAT corpus (not the gitignored %s) and either recalibrate the const in "+
			"internal/gateway/gateway.go or update the calibration comment to the new corpus shape.",
			headHorizonHeavyResidentFloor, p10, p50, loTol, hiTol, driftBandMarginFrac*100, len(perTurn),
			gatewayusageledger.PublishedLedgerRel, gatewayusageledger.DefaultLedgerRel)
	}
}

func TestCalibrationDriftCorpusResolvesTheTrackedMirror(t *testing.T) {
	plant := func(root, rel string) {
		p := filepath.Join(root, filepath.FromSlash(rel))
		if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
			t.Fatalf("mkdir %s: %v", p, err)
		}
		if err := os.WriteFile(p, []byte("{\"schema\":\""+gatewayusageledger.Schema+"\",\"kind\":\"exit\"}\n"), 0o644); err != nil {
			t.Fatalf("write %s: %v", p, err)
		}
	}
	newRoot := func() string {
		root := t.TempDir()
		if err := os.WriteFile(filepath.Join(root, "go.mod"), []byte("module synthetic\n"), 0o644); err != nil {
			t.Fatalf("write go.mod: %v", err)
		}
		return root
	}

	t.Run("live ledger alone does not satisfy the guard", func(t *testing.T) {
		root := newRoot()
		plant(root, gatewayusageledger.DefaultLedgerRel)
		if got, ok := resolveCorpusFrom(root); ok {
			t.Fatalf("resolved %q from a tree carrying ONLY the gitignored live ledger — the guard would judge the "+
				"constants against per-box state that CI and a fresh clone never see (#5406)", got)
		}
	})

	t.Run("tracked mirror alone satisfies the guard", func(t *testing.T) {
		root := newRoot()
		plant(root, gatewayusageledger.PublishedLedgerRel)
		got, ok := resolveCorpusFrom(root)
		if !ok {
			t.Fatal("did not resolve the tracked corpus in a tree that carries it — the guard would skip on every " +
				"clean checkout, i.e. exactly where it is supposed to be able to red")
		}
		if !strings.HasSuffix(filepath.ToSlash(got), gatewayusageledger.PublishedLedgerRel) {
			t.Fatalf("resolved %q, want a path ending in %q", filepath.ToSlash(got), gatewayusageledger.PublishedLedgerRel)
		}
	})

	t.Run("both present resolves the tracked mirror", func(t *testing.T) {
		root := newRoot()
		plant(root, gatewayusageledger.DefaultLedgerRel)
		plant(root, gatewayusageledger.PublishedLedgerRel)
		got, ok := resolveCorpusFrom(root)
		if !ok {
			t.Fatal("did not resolve a corpus in a tree carrying both")
		}
		if !strings.HasSuffix(filepath.ToSlash(got), gatewayusageledger.PublishedLedgerRel) {
			t.Fatalf("resolved %q — a fleet box carries BOTH corpora, and preferring the live one is what made this "+
				"guard's verdict per-box and unshowable (#5406); want a path ending in %q",
				filepath.ToSlash(got), gatewayusageledger.PublishedLedgerRel)
		}
	})

	t.Run("no module root resolves nothing", func(t *testing.T) {
		t.Chdir(t.TempDir())
		if err := os.Mkdir("child", 0o755); err != nil {
			t.Fatalf("mkdir child: %v", err)
		}
		if got, ok := resolveCorpusFrom("child"); ok || got != "" {
			t.Fatal("resolved a corpus from the module-free relative ancestor chain")
		}
	})
}

func TestDriftBandMarginTolerance(t *testing.T) {
	const volLo, volHi = 51986.0, 64963.0
	const lenLo, lenHi = 39.0, 73.0
	cases := []struct {
		name     string
		got      float64
		lo, hi   float64
		wantPass bool
	}{
		{"production floor sits inside the volume band", 60000, volLo, volHi, true},
		{"the 0.6% edge crossing that reported #5406 is tolerated", 60000, 60385, 69462, true},
		{"a 0.6% crossing of the upper edge is tolerated too", 65353, volLo, volHi, true},
		{"a 20% shortfall below the volume floor still reds", 41589, volLo, volHi, false},
		{"production turn prior sits inside the length band", 50, lenLo, lenHi, true},
		{"a const of 5 still reds", 5, lenLo, lenHi, false},
		{"a const of 500 still reds", 500, lenLo, lenHi, false},
		{"a whole-quartile downward move still reds", 20, lenLo, lenHi, false},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			ok, loTol, hiTol := withinBand(tc.got, tc.lo, tc.hi, driftBandMarginFrac)
			if ok != tc.wantPass {
				t.Fatalf("withinBand(%.0f, [%.0f, %.0f], %.2f) = %v (tolerated [%.1f, %.1f]), want %v",
					tc.got, tc.lo, tc.hi, driftBandMarginFrac, ok, loTol, hiTol, tc.wantPass)
			}
		})
	}
	if ok, _, _ := withinBand(volLo*0.5, volLo, volHi, driftBandMarginFrac); ok {
		t.Fatal("the edge margin swallowed a 50% shortfall — the band has stopped guarding anything")
	}
}

func TestCalibrationDriftCorpusIsPresentAndThick(t *testing.T) {
	dir, err := os.Getwd()
	if err != nil {
		t.Skipf("cannot resolve working directory: %v", err)
	}
	root := dir
	for {
		if _, err := os.Stat(filepath.Join(root, "go.mod")); err == nil {
			break
		}
		parent := filepath.Dir(root)
		if parent == root {
			t.Skip("no module root above the test's working directory — cannot judge corpus presence")
		}
		root = parent
	}
	path := filepath.Join(root, filepath.FromSlash(gatewayusageledger.PublishedLedgerRel))
	if _, err := os.Stat(path); err != nil {
		t.Fatalf("tracked calibration corpus %s is missing from the module root %s (%v). The two drift guards in this "+
			"file SKIP without it, so removing it silently disarms them — restore the tracked snapshot, or retire the "+
			"guards deliberately rather than by deletion.", gatewayusageledger.PublishedLedgerRel, root, err)
	}
	rows := gatewayusageledger.ReadLedgerFile(path)
	lengths, perTurn := cachedTurnLengths(rows), perTurnCachedPrompt(rows)
	t.Logf("tracked corpus %s: %d rows, %d cached_turns length samples, %d per-turn volume samples",
		filepath.ToSlash(path), len(rows), len(lengths), len(perTurn))
	if len(lengths) < minCorpusForDrift || len(perTurn) < minCorpusForDrift {
		t.Fatalf("tracked calibration corpus %s has thinned below the %d-sample floor (%d cached_turns length samples, "+
			"%d per-turn volume samples): both drift guards in this file are now SKIPPING, which reads as green. Refresh "+
			"the publication snapshot or lower the floor deliberately.",
			gatewayusageledger.PublishedLedgerRel, minCorpusForDrift, len(lengths), len(perTurn))
	}
}
