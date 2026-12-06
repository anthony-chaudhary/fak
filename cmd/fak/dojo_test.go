package main

import (
	"bytes"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/dojo"
	"github.com/anthony-chaudhary/fak/internal/dojopost"
	"github.com/anthony-chaudhary/fak/internal/loopmgr"
	"github.com/anthony-chaudhary/fak/internal/metrics"
	"github.com/anthony-chaudhary/fak/internal/resume"
	"github.com/anthony-chaudhary/fak/internal/sessionaudit"
	"github.com/anthony-chaudhary/fak/internal/vcachecal"
)

func TestResumeEpisodesFromBacktest(t *testing.T) {
	rep := resume.BacktestReport{
		Scored:                      1000,
		Accuracy:                    0.977,
		FirstTurnCold:               40,
		FirstTurnColdWriteShareMean: 0.68,
		FirstTurnResumes:            60,
		FirstTurnWarmHit:            18,
	}
	ins := resumeEpisodesFromBacktest(rep)
	if len(ins) != 3 {
		t.Fatalf("a full report should yield 3 metrics, got %d", len(ins))
	}

	got := map[string]dojo.ScoredInput{}
	for _, in := range ins {
		got[in.Prediction.Metric] = in
	}

	acc := got["posture_accuracy"]
	if acc.Prediction.Claimed != 1.0 || acc.Outcome.Realized != 0.977 || acc.Outcome.Sample != 1000 {
		t.Fatalf("posture_accuracy mapping wrong: %+v", acc)
	}
	if acc.Outcome.Provenance != dojo.Observed || !acc.Outcome.Measured {
		t.Fatalf("provider numbers must be OBSERVED + measured: %+v", acc.Outcome)
	}

	cold := got["cold_write_share"]
	if cold.Prediction.Claimed != 0.85 || cold.Outcome.Realized != 0.68 || cold.Outcome.Sample != 40 {
		t.Fatalf("cold_write_share mapping wrong: %+v", cold)
	}

	warm := got["cross_session_warm_hit_rate"]
	if warm.Prediction.Claimed != 0.0 {
		t.Fatalf("warm-hit theory should claim 0.0, got %v", warm.Prediction.Claimed)
	}
	if want := 18.0 / 60.0; warm.Outcome.Realized != want {
		t.Fatalf("warm-hit realized should be 18/60=%.4f, got %.4f", want, warm.Outcome.Realized)
	}
}

func TestResumeEpisodesSkipsEmptyMetrics(t *testing.T) {
	// no scored boundaries and no resumes -> no episodes (never a misleading zero).
	ins := resumeEpisodesFromBacktest(resume.BacktestReport{})
	if len(ins) != 0 {
		t.Fatalf("an empty report should yield no episodes, got %d", len(ins))
	}
}

func TestResumeEpisodesScoreIntoExpectedVerdicts(t *testing.T) {
	rep := resume.BacktestReport{
		Scored:                      1000,
		Accuracy:                    0.977,
		FirstTurnCold:               40,
		FirstTurnColdWriteShareMean: 0.68,
		FirstTurnResumes:            60,
		FirstTurnWarmHit:            18,
	}
	var eps []dojo.Episode
	for _, in := range resumeEpisodesFromBacktest(rep) {
		eps = append(eps, dojo.Score("corpus", in.Prediction, in.Outcome, dojo.DefaultCalibBand()))
	}
	byMetric := map[string]dojo.Episode{}
	for _, e := range eps {
		byMetric[e.Metric] = e
	}
	if byMetric["posture_accuracy"].Verdict != dojo.VerdictCalibrated {
		t.Fatalf("0.977 vs 1.0 should be CALIBRATED, got %s", byMetric["posture_accuracy"].Verdict)
	}
	if byMetric["cold_write_share"].Verdict != dojo.VerdictOverClaim {
		t.Fatalf("0.68 vs 0.85 should be OVER_CLAIM, got %s", byMetric["cold_write_share"].Verdict)
	}
	if byMetric["cross_session_warm_hit_rate"].Verdict != dojo.VerdictUnderClaim {
		t.Fatalf("0.30 vs 0.0 should be UNDER_CLAIM, got %s", byMetric["cross_session_warm_hit_rate"].Verdict)
	}
}

func TestDojoCatalogMatchesEmittedMetrics(t *testing.T) {
	// the static `dojo list` catalog must not drift from the metrics the lever
	// actually emits on a full report.
	rep := resume.BacktestReport{
		Scored: 1, Accuracy: 1, FirstTurnCold: 1, FirstTurnColdWriteShareMean: 1,
		FirstTurnResumes: 1, FirstTurnWarmHit: 0,
	}
	emitted := map[string]bool{}
	for _, in := range resumeEpisodesFromBacktest(rep) {
		emitted[in.Prediction.Metric] = true
	}
	for _, lv := range dojoLeverCatalog() {
		if lv.Name != "resume-posture" {
			continue
		}
		for _, m := range lv.Metrics {
			if !emitted[m.Name] {
				t.Fatalf("catalog advertises metric %q the lever never emits", m.Name)
			}
		}
		if len(lv.Metrics) != len(emitted) {
			t.Fatalf("catalog lists %d metrics but the lever emits %d", len(lv.Metrics), len(emitted))
		}
	}
}

func TestRunDojoDispatch(t *testing.T) {
	var out, errb bytes.Buffer
	if code := runDojo(&out, &errb, nil); code != 2 {
		t.Fatalf("no subcommand should exit 2, got %d", code)
	}
	out.Reset()
	errb.Reset()
	if code := runDojo(&out, &errb, []string{"bogus"}); code != 2 {
		t.Fatalf("unknown subcommand should exit 2, got %d", code)
	}
	if !strings.Contains(errb.String(), "unknown subcommand") {
		t.Fatalf("expected unknown-subcommand message, got %q", errb.String())
	}
	out.Reset()
	errb.Reset()
	if code := runDojo(&out, &errb, []string{"run"}); code != 2 {
		t.Fatalf("run without --corpus should exit 2, got %d", code)
	}
}

func TestRunDojoPostTrendDryRun(t *testing.T) {
	// A trend post folds the committed ledger with NO corpus scan; --dry-run renders the
	// card without touching Slack, so the test needs no token or network.
	t.Setenv("FAK_DOJO_TOKEN", "")
	t.Setenv("FAK_SCOREBOARD_TOKEN", "")
	t.Setenv("FAK_DOJO_CHANNEL", "")
	t.Chdir(t.TempDir())

	dir := t.TempDir()
	ledger := filepath.Join(dir, "history.jsonl")
	body := `{"schema":"fak-dojo-ledger/1","date":"2026-06-26","commit":"c1","generated_at":"2026-06-26T01:00:00Z","verdict":"OK","mean_calib_err":0.50,"grade":"D","calibrated":2,"measured":3}
{"schema":"fak-dojo-ledger/1","date":"2026-06-27","commit":"c2","generated_at":"2026-06-27T01:00:00Z","verdict":"OK","mean_calib_err":0.34,"grade":"C","calibrated":2,"measured":3}
`
	if err := os.WriteFile(ledger, []byte(body), 0o600); err != nil {
		t.Fatal(err)
	}
	var out, errb bytes.Buffer
	code := runDojoPost(&out, &errb, []string{"--rollup", "trend", "--ledger", ledger, "--dry-run"})
	if code != 0 {
		t.Fatalf("trend --dry-run should exit 0, got %d (%s)", code, errb.String())
	}
	got := out.String()
	if !strings.Contains(got, "dojo trend") || !strings.Contains(got, "improved") {
		t.Fatalf("trend card missing trend/direction:\n%s", got)
	}
	if !strings.Contains(got, "2026-06-27") {
		t.Fatalf("trend card missing the latest tick:\n%s", got)
	}
}

func TestRunDojoPostDryRunReportsResolutionAndFallback(t *testing.T) {
	t.Setenv("FAK_DOJO_TOKEN", "")
	t.Setenv("FAK_SCOREBOARD_TOKEN", "xoxb-scoreboard-token")
	t.Setenv("FAK_DOJO_CHANNEL", "")
	t.Chdir(t.TempDir()) // no .env.slack.local fallback

	ledger := filepath.Join(t.TempDir(), "history.jsonl")
	body := `{"schema":"fak-dojo-ledger/1","date":"2026-06-27","commit":"c2","generated_at":"2026-06-27T01:00:00Z","verdict":"OK","mean_calib_err":0.34,"grade":"C","calibrated":2,"measured":3}
`
	if err := os.WriteFile(ledger, []byte(body), 0o600); err != nil {
		t.Fatal(err)
	}

	var out, errb bytes.Buffer
	code := runDojoPost(&out, &errb, []string{"--rollup", "trend", "--ledger", ledger, "--dry-run"})
	if code != 0 {
		t.Fatalf("trend --dry-run should exit 0, got %d (%s)", code, errb.String())
	}
	got := out.String()
	for _, want := range []string{
		"fak dojo post resolution:",
		"channel : " + dojopost.ChannelDefault + "  [built-in default]",
		"token   : ****oken  [scoreboard-fallback (env:FAK_SCOREBOARD_TOKEN)]",
	} {
		if !strings.Contains(got, want) {
			t.Fatalf("dry-run output missing %q:\n%s", want, got)
		}
	}
	if strings.Contains(got, "xoxb-scoreboard-token") {
		t.Fatalf("dry-run output leaked raw token:\n%s", got)
	}
	if !strings.Contains(errb.String(), "warning: using scoreboard token fallback") {
		t.Fatalf("scoreboard fallback must warn loudly, stderr=%q", errb.String())
	}
}

func TestRunDojoPostRejectsBadRollup(t *testing.T) {
	var out, errb bytes.Buffer
	if code := runDojoPost(&out, &errb, []string{"--rollup", "bogus", "--dry-run"}); code != 2 {
		t.Fatalf("unknown --rollup should exit 2, got %d", code)
	}
	if !strings.Contains(errb.String(), "unknown --rollup") {
		t.Fatalf("expected unknown-rollup message, got %q", errb.String())
	}
}

func TestRunDojoPostLatestNeedsCorpus(t *testing.T) {
	var out, errb bytes.Buffer
	if code := runDojoPost(&out, &errb, []string{"--rollup", "latest", "--dry-run"}); code != 2 {
		t.Fatalf("latest without --corpus should exit 2, got %d", code)
	}
}

func writeLiveMarker(t *testing.T, dir, name, command string) {
	t.Helper()
	body := `{"mode":"live","command":"` + command + `","started":"2026-06-27T12:00:00Z","cwd":"/x","workspace":"/x"}` + "\n"
	if err := os.WriteFile(filepath.Join(dir, name), []byte(body), 0o600); err != nil {
		t.Fatal(err)
	}
}

// TestRunDojoLiveDiscoversAndDegrades pins the forward-wire (#1093): `fak dojo
// run --live` discovers the .dojo/live-episodes corpus `--dojo` writes, surfaces
// the start-markers it found, and reports — without crashing or inventing a
// score — that they are not yet scorable.
func TestRunDojoLiveDiscoversAndDegrades(t *testing.T) {
	root := t.TempDir()
	// Isolate the provider-turns session-corpus fold (#4505) from the host's real
	// ~/.claude corpus so the run stays deterministically unmeasured.
	t.Setenv("CLAUDE_CONFIG_DIR", t.TempDir())
	liveDir := filepath.Join(root, ".dojo", "live-episodes")
	if err := os.MkdirAll(liveDir, 0o755); err != nil {
		t.Fatal(err)
	}
	writeLiveMarker(t, liveDir, "episode_20260627_120000.jsonl", "guard")
	writeLiveMarker(t, liveDir, "episode_20260627_130000.jsonl", "serve")

	var out, errb bytes.Buffer
	code := runDojoRun(&out, &errb, []string{"--live", "--workspace", root})
	got := out.String()
	// The run is honestly UNMEASURED (start-only markers), so it exits 1, but it
	// must have DISCOVERED and SURFACED the two episodes it found.
	if code != 1 {
		t.Fatalf("a start-only live run is unmeasured -> exit 1, got %d (%s)", code, errb.String())
	}
	if !strings.Contains(got, "found 2 start-marker(s)") {
		t.Fatalf("live run must surface the 2 discovered markers, got:\n%s", got)
	}
	if !strings.Contains(got, "episode_20260627_120000.jsonl") || !strings.Contains(got, "guard") {
		t.Fatalf("live run must name the discovered marker files, got:\n%s", got)
	}
	if !strings.Contains(got, "missing to score") {
		t.Fatalf("live run must explain what is missing to score, got:\n%s", got)
	}
}

// TestRunDojoLiveFailsOpen pins fail-open: --live on a workspace with no
// live-episode corpus must not error the command (it reports the empty state).
func TestRunDojoLiveFailsOpen(t *testing.T) {
	root := t.TempDir()
	t.Setenv("CLAUDE_CONFIG_DIR", t.TempDir())
	var out, errb bytes.Buffer
	code := runDojoRun(&out, &errb, []string{"--live", "--workspace", root})
	if code == 2 {
		t.Fatalf("--live must not be a usage error even with no corpus, got %d (%s)", code, errb.String())
	}
	if !strings.Contains(out.String(), "none recorded yet") {
		t.Fatalf("an absent live corpus must report the empty state, got:\n%s", out.String())
	}
}

// TestRunDojoLiveJSON pins the --live --json envelope: it carries BOTH the folded
// report and the raw live-corpus discovery so a consumer sees the score and the
// disk state in one object.
func TestRunDojoLiveJSON(t *testing.T) {
	root := t.TempDir()
	t.Setenv("CLAUDE_CONFIG_DIR", t.TempDir())
	liveDir := filepath.Join(root, ".dojo", "live-episodes")
	if err := os.MkdirAll(liveDir, 0o755); err != nil {
		t.Fatal(err)
	}
	writeLiveMarker(t, liveDir, "episode_20260627_120000.jsonl", "guard")
	var out, errb bytes.Buffer
	_ = runDojoRun(&out, &errb, []string{"--live", "--workspace", root, "--json"})
	got := out.String()
	if !strings.Contains(got, `"live_corpus"`) || !strings.Contains(got, `"report"`) {
		t.Fatalf("--live --json must carry both report and live_corpus, got:\n%s", got)
	}
	if !strings.Contains(got, `"found": 1`) {
		t.Fatalf("--live --json must report the discovered count, got:\n%s", got)
	}
}

func TestRunDojoList(t *testing.T) {
	var out, errb bytes.Buffer
	if code := runDojoList(&out, &errb, []string{"--json"}); code != 0 {
		t.Fatalf("list --json should exit 0, got %d (%s)", code, errb.String())
	}
	if !strings.Contains(out.String(), "resume-posture") || !strings.Contains(out.String(), "posture_accuracy") {
		t.Fatalf("list --json should describe the resume-posture lever, got %q", out.String())
	}
	if !strings.Contains(out.String(), "compaction") || !strings.Contains(out.String(), "cache_prefix_preserved") {
		t.Fatalf("list --json should describe the compaction lever, got %q", out.String())
	}
	if !strings.Contains(out.String(), "blocked on #953") || !strings.Contains(out.String(), "--lever compaction") {
		t.Fatalf("list --json should show compaction is discoverable but blocked by default, got %q", out.String())
	}
}

func TestDefaultDojoLeversExcludeCompactionUntilCorpusExists(t *testing.T) {
	defaultNames := dojoLeverNames(defaultDojoLevers(".", resume.TTL5m, 0))
	if dojoHasString(defaultNames, "compaction") {
		t.Fatalf("default dojo levers must exclude the unmeasured compaction phantom: %v", defaultNames)
	}
	for _, want := range []string{"resume-posture", "vcache-warmth", "dispatch-yield", "provider-turns", "provider-cache", "cache-read-share", "provider-cost", "provider-tokens"} {
		if !dojoHasString(defaultNames, want) {
			t.Fatalf("default dojo levers missing %q: %v", want, defaultNames)
		}
	}

	allNames := dojoLeverNames(allDojoLevers(".", resume.TTL5m, 0))
	if !dojoHasString(allNames, "compaction") {
		t.Fatalf("all dojo levers must keep compaction discoverable/selectable: %v", allNames)
	}
	explicit := filterDojoLevers(allDojoLevers(".", resume.TTL5m, 0), []string{"compaction"})
	if len(explicit) != 1 || explicit[0].Name() != "compaction" {
		t.Fatalf("explicit --lever compaction should select only compaction, got %v", dojoLeverNames(explicit))
	}
}

func dojoLeverNames(levers []dojo.Lever) []string {
	names := make([]string, 0, len(levers))
	for _, lv := range levers {
		names = append(names, lv.Name())
	}
	return names
}

func dojoHasString(values []string, want string) bool {
	for _, v := range values {
		if v == want {
			return true
		}
	}
	return false
}

func TestCompactionEpisodesFromBacktest(t *testing.T) {
	// Perfect compaction: 100 fired, 0 prefix_mismatch, shed matches billed delta
	rep := CompactionBacktestReport{
		FiredAttempts:       100,
		PrefixMismatchBails: 0,
		ShedTokensSum:       10000,
		InputTokensOffSum:   50000,
		InputTokensOnSum:    40000,
	}
	ins := compactionEpisodesFromBacktest(rep)
	if len(ins) != 2 {
		t.Fatalf("a full report should yield 2 metrics, got %d", len(ins))
	}

	got := map[string]dojo.ScoredInput{}
	for _, in := range ins {
		got[in.Prediction.Metric] = in
	}

	prefix := got["cache_prefix_preserved"]
	if prefix.Prediction.Claimed != 1.0 || prefix.Outcome.Realized != 1.0 || prefix.Outcome.Sample != 100 {
		t.Fatalf("cache_prefix_preserved mapping wrong: %+v", prefix)
	}
	if prefix.Outcome.Provenance != dojo.Witnessed || !prefix.Outcome.Measured {
		t.Fatalf("compaction metrics must be WITNESSED + measured: %+v", prefix.Outcome)
	}

	shed := got["token_shed_ratio"]
	if shed.Prediction.Claimed != 1.0 || shed.Outcome.Realized != 1.0 {
		t.Fatalf("token_shed_ratio mapping wrong for perfect case: %+v", shed)
	}
}

func TestCompactionEpisodesPrefixMismatch(t *testing.T) {
	// Single prefix_mismatch drives cache_prefix_preserved to 0.99 (OVER_CLAIM vs 1.0)
	rep := CompactionBacktestReport{
		FiredAttempts:       100,
		PrefixMismatchBails: 1,
	}
	ins := compactionEpisodesFromBacktest(rep)
	if len(ins) != 1 {
		t.Fatalf("only cache_prefix_preserved should be emitted when no token data, got %d", len(ins))
	}
	prefix := ins[0]
	if prefix.Outcome.Realized != 0.99 {
		t.Fatalf("single prefix_mismatch should yield 0.99 preserved, got %.2f", prefix.Outcome.Realized)
	}
}

func TestCompactionEpisodesOverClaimShed(t *testing.T) {
	// Projected shed 10k, billed delta 5k -> 0.5 ratio (OVER_CLAIM vs 1.0)
	// CalibErr = |0.5 - 1.0| / 1.0 = 0.5 > 0.10, Residual = -0.5 < 0 -> OVER_CLAIM
	// No prefix data, but FiredAttempts > 0 triggers cache_prefix_preserved emission too
	rep := CompactionBacktestReport{
		FiredAttempts:     10,
		ShedTokensSum:     10000,
		InputTokensOffSum: 50000,
		InputTokensOnSum:  45000, // delta = 5k < 10k projected
	}
	ins := compactionEpisodesFromBacktest(rep)
	if len(ins) != 2 {
		t.Fatalf("both metrics should be emitted when FiredAttempts > 0, got %d", len(ins))
	}
	shed := map[string]dojo.ScoredInput{}
	for _, in := range ins {
		shed[in.Prediction.Metric] = in
	}
	if shed["token_shed_ratio"].Outcome.Realized != 0.5 {
		t.Fatalf("projected 10k, billed 5k should yield 0.5 ratio, got %.2f", shed["token_shed_ratio"].Outcome.Realized)
	}
	// cache_prefix_preserved is 1.0 when PrefixMismatchBails = 0
	if shed["cache_prefix_preserved"].Outcome.Realized != 1.0 {
		t.Fatalf("zero prefix_mismatch should yield 1.0 preserved, got %.2f", shed["cache_prefix_preserved"].Outcome.Realized)
	}
}

func TestCompactionEpisodesSkipsEmptyMetrics(t *testing.T) {
	// Empty report -> no episodes
	ins := compactionEpisodesFromBacktest(CompactionBacktestReport{})
	if len(ins) != 0 {
		t.Fatalf("an empty report should yield no episodes, got %d", len(ins))
	}
}

// TestCompactionLeverReportsUnmeasuredNotError pins the honest empty state: the
// compaction lever has no paired ON/OFF ground truth in a standard transcript
// corpus, but when selected explicitly it must report that as ONE UNMEASURED
// episode (Measured:false, no Realized) rather than a hard error. A returned
// error makes dojo.Run drop the lever silently (a run indistinguishable from
// "never registered"); an UNMEASURED outcome counts the selected lever toward
// lever_count, renders UNMEASURED / grade n/a, and invents no number.
func TestCompactionLeverReportsUnmeasuredNotError(t *testing.T) {
	ins, err := compactionLever{}.Episodes(dojo.Scenario{Name: "corpus", Mode: "offline"})
	if err != nil {
		t.Fatalf("compaction lever must report UNMEASURED honestly, not error: %v", err)
	}
	if len(ins) != 1 {
		t.Fatalf("compaction lever should emit exactly one honest-empty-state episode, got %d", len(ins))
	}
	o := ins[0].Outcome
	if o.Measured {
		t.Fatalf("the honest empty state must be UNMEASURED (Measured:false), got %+v", o)
	}
	if o.Realized != 0 {
		t.Fatalf("an UNMEASURED outcome must invent no Realized number, got %v", o.Realized)
	}
	// It scores UNMEASURED (never a fabricated calibrated zero) and, run through Run +
	// Fold as the only lever, the lever IS counted but the run is honestly unmeasured.
	e := dojo.Score("corpus", ins[0].Prediction, o, dojo.DefaultCalibBand())
	if e.Verdict != dojo.VerdictUnmeasured {
		t.Fatalf("an UNMEASURED outcome must score VerdictUnmeasured, got %q", e.Verdict)
	}
	r := dojo.Fold([]dojo.Episode{e}, dojo.FoldOpts{Workspace: ".", Date: "2026-06-27"})
	if r.LeverCount != 1 {
		t.Fatalf("the unmeasured compaction lever must still count toward lever_count, got %d", r.LeverCount)
	}
	if r.Measured != 0 || r.Unmeasured != 1 {
		t.Fatalf("the run must be honestly unmeasured (measured=0 unmeasured=1), got measured=%d unmeasured=%d", r.Measured, r.Unmeasured)
	}
	if r.Grade != "n/a" {
		t.Fatalf("an all-unmeasured run grades n/a, not a vacuous letter, got %q", r.Grade)
	}
}

func TestCompactionEpisodesUnderClaimShedSurfaces(t *testing.T) {
	// Bug #6: when the billed delta EXCEEDS the projected shed (the projection
	// under-estimated the saving), the ratio is > 1.0 and must surface as a real
	// UNDER_CLAIM, not be clamped to 1.0 and hidden as perfect calibration.
	// Projected shed 10k, billed delta 15k -> raw ratio 1.5.
	rep := CompactionBacktestReport{
		FiredAttempts:     10,
		ShedTokensSum:     10000,
		InputTokensOffSum: 50000,
		InputTokensOnSum:  35000, // delta = 15k > 10k projected
	}
	got := map[string]dojo.ScoredInput{}
	for _, in := range compactionEpisodesFromBacktest(rep) {
		got[in.Prediction.Metric] = in
	}
	shed := got["token_shed_ratio"]
	if shed.Outcome.Realized < 1.49 || shed.Outcome.Realized > 1.51 {
		t.Fatalf("billed 15k vs projected 10k should yield ~1.5 (unclamped), got %.3f", shed.Outcome.Realized)
	}
	// Scored against the 1.0 claim, realized 1.5 is a free saving the model under-projected.
	e := dojo.Score("corpus", shed.Prediction, shed.Outcome, dojo.DefaultCalibBand())
	if e.Verdict != dojo.VerdictUnderClaim {
		t.Fatalf("realized 1.5 vs claim 1.0 should be UNDER_CLAIM (provider shed more than projected), got %s", e.Verdict)
	}
}

func TestCompactionEpisodesScoreIntoExpectedVerdicts(t *testing.T) {
	// Mix of calibrated (0.99 vs 1.0, CalibErr=0.01 <= 0.10), over-claim (0.5 vs 1.0, CalibErr=0.5 > 0.10, Residual<0)
	rep := CompactionBacktestReport{
		FiredAttempts:       100,
		PrefixMismatchBails: 1,
		ShedTokensSum:       10000,
		InputTokensOffSum:   50000,
		InputTokensOnSum:    45000, // delta = 5k, ratio = 0.5 -> OVER_CLAIM
	}
	var eps []dojo.Episode
	for _, in := range compactionEpisodesFromBacktest(rep) {
		eps = append(eps, dojo.Score("corpus", in.Prediction, in.Outcome, dojo.DefaultCalibBand()))
	}
	byMetric := map[string]dojo.Episode{}
	for _, e := range eps {
		byMetric[e.Metric] = e
	}
	// 0.99 vs 1.0 is CALIBRATED (CalibErr=0.01 <= 0.10)
	if byMetric["cache_prefix_preserved"].Verdict != dojo.VerdictCalibrated {
		t.Fatalf("0.99 vs 1.0 should be CALIBRATED, got %s", byMetric["cache_prefix_preserved"].Verdict)
	}
	// 0.5 vs 1.0 is OVER_CLAIM (CalibErr=0.5 > 0.10, Residual=-0.5 < 0)
	if byMetric["token_shed_ratio"].Verdict != dojo.VerdictOverClaim {
		t.Fatalf("0.5 vs 1.0 should be OVER_CLAIM, got %s", byMetric["token_shed_ratio"].Verdict)
	}
}

func TestDojoCatalogMatchesCompactionEmittedMetrics(t *testing.T) {
	// the static catalog must match the metrics the compaction lever emits on a full report
	rep := CompactionBacktestReport{
		FiredAttempts:       1,
		PrefixMismatchBails: 0,
		ShedTokensSum:       1000,
		InputTokensOffSum:   10000,
		InputTokensOnSum:    8000,
	}
	emitted := map[string]bool{}
	for _, in := range compactionEpisodesFromBacktest(rep) {
		emitted[in.Prediction.Metric] = true
	}
	for _, lv := range dojoLeverCatalog() {
		if lv.Name != "compaction" {
			continue
		}
		for _, m := range lv.Metrics {
			if !emitted[m.Name] {
				t.Fatalf("catalog advertises metric %q the lever never emits", m.Name)
			}
		}
		if len(lv.Metrics) != len(emitted) {
			t.Fatalf("catalog lists %d metrics but the lever emits %d", len(lv.Metrics), len(emitted))
		}
	}
}

func TestVcacheEpisodesFromObserve(t *testing.T) {
	// 10 believed-warm calls, 1 of which billed cache_read=0 (false-warm); 8
	// provider-warm reads, 6 of which the belief called warm (recall 6/8=0.75).
	pe := vcachecal.PredictionError{TrueWarm: 6, FalseWarm: 1, TrueCold: 3, FalseCold: 2}
	ins := vcacheEpisodesFromObserve(pe)
	if len(ins) != 2 {
		t.Fatalf("a full prediction-error should yield 2 metrics, got %d", len(ins))
	}
	got := map[string]dojo.ScoredInput{}
	for _, in := range ins {
		got[in.Prediction.Metric] = in
	}

	fw := got["false_warm_rate"]
	// false-warm rate = FalseWarm/(TrueWarm+FalseWarm) = 1/7.
	if fw.Prediction.Claimed != 0.0 || fw.Outcome.Realized != 1.0/7.0 || fw.Outcome.Sample != 7 {
		t.Fatalf("false_warm_rate mapping wrong: %+v", fw)
	}
	if fw.Outcome.Provenance != dojo.Observed || !fw.Outcome.Measured {
		t.Fatalf("vcache metrics must be OBSERVED + measured: %+v", fw.Outcome)
	}

	wr := got["warm_recall"]
	// recall = TrueWarm/(TrueWarm+FalseCold) = 6/8 = 0.75.
	if wr.Prediction.Claimed != 1.0 || wr.Outcome.Realized != 0.75 || wr.Outcome.Sample != 8 {
		t.Fatalf("warm_recall mapping wrong: %+v", wr)
	}
}

func TestVcacheEpisodesSkipsEmptyMetrics(t *testing.T) {
	if ins := vcacheEpisodesFromObserve(vcachecal.PredictionError{}); len(ins) != 0 {
		t.Fatalf("an empty prediction-error should yield no episodes, got %d", len(ins))
	}
}

func TestAblateEpisodesFromArms(t *testing.T) {
	// OFF sent 100 engine calls; ON sent 30 (70 elided) -> realized elision 0.70.
	on := metrics.Arm{Label: "vdso-on", EngineCalls: 30}
	off := metrics.Arm{Label: "vdso-off", EngineCalls: 100}
	ins := ablateEpisodesFromArms(on, off)
	if len(ins) != 1 {
		t.Fatalf("want 1 ablation episode, got %d", len(ins))
	}
	e := ins[0]
	if e.Prediction.Metric != "engine_call_elision" || e.Prediction.Claimed != 1.0 {
		t.Fatalf("prediction wrong: %+v", e.Prediction)
	}
	if e.Outcome.Realized != 0.70 || e.Outcome.Sample != 100 {
		t.Fatalf("outcome wrong: realized=%v sample=%d, want 0.70/100", e.Outcome.Realized, e.Outcome.Sample)
	}
	if e.Outcome.Provenance != dojo.Witnessed || !e.Outcome.Measured {
		t.Fatalf("ablation outcome must be WITNESSED + measured: %+v", e.Outcome)
	}
}

func TestAblateEpisodesNoEngineCalls(t *testing.T) {
	// An OFF arm that sent zero engine calls has no elision to score.
	if ins := ablateEpisodesFromArms(metrics.Arm{}, metrics.Arm{}); len(ins) != 0 {
		t.Fatalf("zero off engine-calls should yield no episode, got %d", len(ins))
	}
}

func TestDojoDispatchYieldEpisodesFromLoopLedger(t *testing.T) {
	// 4 spawned workers; the closure auditor reconciles 1+2 diff-witnessed closes
	// across two of its end rows -> yield 0.75. The dispatcher's own SPAWNED
	// end/admit rows carry no closed_now metric and must not count as closes, and
	// admit rows must not count as dispatched.
	events := []loopmgr.Event{
		{Kind: loopmgr.EventStart, Reason: "SPAWNED"},
		{Kind: loopmgr.EventStart, Reason: "SPAWNED"},
		{Kind: loopmgr.EventStart, Reason: "SPAWNED"},
		{Kind: loopmgr.EventStart, Reason: "SPAWNED"},
		{Kind: loopmgr.EventAdmit, Reason: "SPAWNED"},
		{Kind: loopmgr.EventEnd, Reason: "SPAWNED"},
		{Kind: loopmgr.EventStart, Reason: "REPAIR_SPAWNED"}, // grooming, not a dispatch
		{Kind: loopmgr.EventEnd, Reason: "OK", Metrics: map[string]int64{"closed_now": 1, "open_now": 900}},
		{Kind: loopmgr.EventEnd, Reason: "OK", Metrics: map[string]int64{"closed_now": 2}},
	}
	ins := dispatchYieldEpisodesFromLoopLedger(events)
	if len(ins) != 1 {
		t.Fatalf("expected exactly one dispatch-yield episode, got %d", len(ins))
	}
	in := ins[0]
	if in.Prediction.Lever != "dispatch-yield" || in.Prediction.Metric != "verified_ship_rate" {
		t.Fatalf("episode cell wrong: %s/%s", in.Prediction.Lever, in.Prediction.Metric)
	}
	// The pinned claim literal (#4497): a seeded genuine estimate, not a floor.
	if in.Prediction.Claimed != 0.5 || in.Prediction.IntentionalFloor || in.Prediction.LowerIsBetter {
		t.Fatalf("pinned dispatch-yield claim drifted: %+v", in.Prediction)
	}
	if !in.Outcome.Measured || in.Outcome.Provenance != dojo.Witnessed {
		t.Fatalf("a ledger with dispatches must measure (WITNESSED): %+v", in.Outcome)
	}
	if in.Outcome.Realized != 0.75 || in.Outcome.Sample != 4 {
		t.Fatalf("yield fold wrong: realized %g sample %d, want 0.75 over 4", in.Outcome.Realized, in.Outcome.Sample)
	}

	// An empty (or missing) ledger still surfaces the cell — honestly UNMEASURED,
	// never a fabricated zero rate.
	empty := dispatchYieldEpisodesFromLoopLedger(nil)
	if len(empty) != 1 || empty[0].Outcome.Measured {
		t.Fatalf("an empty ledger must yield one UNMEASURED episode, got %+v", empty)
	}
}

func TestDojoCatalogMatchesDispatchYieldEmittedMetrics(t *testing.T) {
	// the static catalog must match the metrics the dispatch-yield lever emits.
	emitted := map[string]bool{}
	for _, in := range dispatchYieldEpisodesFromLoopLedger([]loopmgr.Event{{Kind: loopmgr.EventStart, Reason: "SPAWNED"}}) {
		emitted[in.Prediction.Metric] = true
	}
	for _, lv := range dojoLeverCatalog() {
		if lv.Name != "dispatch-yield" {
			continue
		}
		for _, m := range lv.Metrics {
			if !emitted[m.Name] {
				t.Fatalf("catalog advertises metric %q the lever never emits", m.Name)
			}
		}
		if len(lv.Metrics) != len(emitted) {
			t.Fatalf("catalog lists %d metrics but the lever emits %d", len(lv.Metrics), len(emitted))
		}
	}
}

func TestDojoProviderTurnsEpisodesFromSessions(t *testing.T) {
	mc := func(model string, turns int64) map[string]sessionaudit.ModelCounts {
		return map[string]sessionaudit.ModelCounts{model: {Turns: turns}}
	}
	sessions := []sessionaudit.Session{
		// Three claude tasks: the fold must report the middle value (7), not the
		// mean the 100-turn tail would drag to 36.7.
		{AssistantTurns: 3, PerModel: mc("claude-opus-4-8", 3)},
		{AssistantTurns: 7, PerModel: mc("claude-sonnet-5", 7)},
		{AssistantTurns: 100, PerModel: mc("claude-fable-5", 100)},
		// Two gpt tasks: an even sample takes the midpoint median (15).
		{AssistantTurns: 10, PerModel: mc("gpt-5.2-codex", 10)},
		{AssistantTurns: 20, PerModel: mc("o3-pro", 20)},
		// One glm task routed through fak: the DOMINANT billed model keys the
		// session, but the task's realized turns count every assistant turn.
		{AssistantTurns: 12, PerModel: map[string]sessionaudit.ModelCounts{
			"glm-5.2": {Turns: 11}, "<synthetic>": {Turns: 1},
		}},
		// Not completed tasks: unreadable, turn-less, and synthetic-only sessions
		// must not fold.
		{Error: "unreadable", AssistantTurns: 9, PerModel: mc("claude-opus-4-8", 9)},
		{AssistantTurns: 0},
		{AssistantTurns: 2, PerModel: mc("<synthetic>", 2)},
	}
	ins := providerTurnsEpisodesFromSessions(sessions)
	if len(ins) != 3 {
		t.Fatalf("expected one episode per provider (claude, glm, gpt), got %d: %+v", len(ins), ins)
	}
	// Providers render in stable sorted order so ticks stay comparable.
	claude, glm, gpt := ins[0], ins[1], ins[2]
	if claude.Prediction.Lever != "provider-turns" || claude.Prediction.Metric != "turns_per_task" {
		t.Fatalf("episode cell wrong: %s/%s", claude.Prediction.Lever, claude.Prediction.Metric)
	}
	// The pinned claim literal (#4505): a seeded genuine estimate, not a floor.
	if claude.Prediction.Claimed != 20.0 || claude.Prediction.IntentionalFloor || claude.Prediction.LowerIsBetter {
		t.Fatalf("pinned provider-turns claim drifted: %+v", claude.Prediction)
	}
	if !claude.Outcome.Measured || claude.Outcome.Provenance != dojo.Observed {
		t.Fatalf("a corpus with completed sessions must measure (OBSERVED): %+v", claude.Outcome)
	}
	if claude.Outcome.Realized != 7 || claude.Outcome.Sample != 3 || !strings.Contains(claude.Outcome.Source, "claude") {
		t.Fatalf("claude fold wrong: %+v, want median 7 over 3", claude.Outcome)
	}
	if glm.Outcome.Realized != 12 || glm.Outcome.Sample != 1 || !strings.Contains(glm.Outcome.Source, "glm") {
		t.Fatalf("glm fold wrong: %+v, want median 12 over 1", glm.Outcome)
	}
	if gpt.Outcome.Realized != 15 || gpt.Outcome.Sample != 2 || !strings.Contains(gpt.Outcome.Source, "gpt") {
		t.Fatalf("gpt fold wrong: %+v, want median 15 over 2", gpt.Outcome)
	}

	// An empty corpus still surfaces the cell — honestly UNMEASURED, never a
	// fabricated median.
	empty := providerTurnsEpisodesFromSessions(nil)
	if len(empty) != 1 || empty[0].Outcome.Measured {
		t.Fatalf("an empty corpus must yield one UNMEASURED episode, got %+v", empty)
	}
}

func TestDojoCatalogMatchesProviderTurnsEmittedMetrics(t *testing.T) {
	// the static catalog must match the metrics the provider-turns lever emits.
	emitted := map[string]bool{}
	for _, in := range providerTurnsEpisodesFromSessions([]sessionaudit.Session{
		{AssistantTurns: 5, PerModel: map[string]sessionaudit.ModelCounts{"claude-opus-4-8": {Turns: 5}}},
	}) {
		emitted[in.Prediction.Metric] = true
	}
	for _, lv := range dojoLeverCatalog() {
		if lv.Name != "provider-turns" {
			continue
		}
		for _, m := range lv.Metrics {
			if !emitted[m.Name] {
				t.Fatalf("catalog advertises metric %q the lever never emits", m.Name)
			}
		}
		if len(lv.Metrics) != len(emitted) {
			t.Fatalf("catalog lists %d metrics but the lever emits %d", len(lv.Metrics), len(emitted))
		}
	}
}

func TestDojoCatalogMatchesVcacheEmittedMetrics(t *testing.T) {
	// the static catalog must match the metrics the vcache-warmth lever emits.
	pe := vcachecal.PredictionError{TrueWarm: 1, FalseWarm: 1, TrueCold: 1, FalseCold: 1}
	emitted := map[string]bool{}
	for _, in := range vcacheEpisodesFromObserve(pe) {
		emitted[in.Prediction.Metric] = true
	}
	for _, lv := range dojoLeverCatalog() {
		if lv.Name != "vcache-warmth" {
			continue
		}
		for _, m := range lv.Metrics {
			if !emitted[m.Name] {
				t.Fatalf("catalog advertises metric %q the lever never emits", m.Name)
			}
		}
		if len(lv.Metrics) != len(emitted) {
			t.Fatalf("catalog lists %d metrics but the lever emits %d", len(lv.Metrics), len(emitted))
		}
	}
}

func TestDojoVerifyLedgerCLI(t *testing.T) {
	dir := t.TempDir()
	ledgerPath := filepath.Join(dir, "history.jsonl")

	r0, l0, err := dojo.AppendLedgerRow(nil, dojo.LedgerRow{
		Schema: dojo.LedgerSchema, Date: "2026-12-01", Commit: "c0",
		GeneratedAt: "2026-12-01T00:00:00Z", Verdict: "OK",
		LeverCount: 1, EpisodeCount: 1, Measured: 1, Calibrated: 1,
		MeanCalibErr: 0.02, Grade: "A",
	})
	if err != nil {
		t.Fatalf("append r0: %v", err)
	}
	_, l1, err := dojo.AppendLedgerRow([]dojo.LedgerRow{r0}, dojo.LedgerRow{
		Schema: dojo.LedgerSchema, Date: "2026-12-02", Commit: "c1",
		GeneratedAt: "2026-12-02T00:00:00Z", Verdict: "OK",
		LeverCount: 1, EpisodeCount: 1, Measured: 1, Calibrated: 1,
		MeanCalibErr: 0.01, Grade: "A",
	})
	if err != nil {
		t.Fatalf("append r1: %v", err)
	}
	if err := os.WriteFile(ledgerPath, []byte(l0+"\n"+l1+"\n"), 0o644); err != nil {
		t.Fatal(err)
	}

	var out, errb bytes.Buffer
	code := runDojo(&out, &errb, []string{"verify-ledger", "--ledger", ledgerPath, "--json"})
	if code != 0 {
		t.Fatalf("verify-ledger valid exit = %d, want 0 (stderr=%s out=%s)", code, errb.String(), out.String())
	}
	if !strings.Contains(out.String(), `"valid": true`) || !strings.Contains(out.String(), `"merkle_root": "sha256:`) {
		t.Fatalf("unexpected verify-ledger json output: %s", out.String())
	}

	tampered := strings.Replace(l0+"\n"+l1+"\n", "0.02", "0.95", 1)
	if err := os.WriteFile(ledgerPath, []byte(tampered), 0o644); err != nil {
		t.Fatal(err)
	}
	out.Reset()
	errb.Reset()
	code = runDojo(&out, &errb, []string{"verify-ledger", "--ledger", ledgerPath})
	if code == 0 {
		t.Fatalf("verify-ledger tampered unexpectedly succeeded: %s", out.String())
	}
}
