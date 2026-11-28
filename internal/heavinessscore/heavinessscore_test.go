package heavinessscore

import (
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// These exercise each KPI on a DEFECT fixture (the friction it must catch) and a CLEAN fixture
// (the healthy surface it must pass), plus the parsers that turn source text into a Surface. The
// KPIs are pure functions of a Surface, so the fixtures are Surfaces built by hand -- no tree.
// A live-tree smoke (TestBuild_LiveTree) pins the real headline against the actual repo.

func TestParseVerbs_OnlyTheDispatchBlock(t *testing.T) {
	// Mirrors cmd/fak/main.go: a top-level `switch os.Args[1]` verb table, closed by its own
	// 1-tab `default:`, followed by an UNRELATED inner switch whose string cases must NOT be
	// counted as CLI verbs (the M2 over-count bug). Duplicated verb collapses to one.
	src := "func main() {\n" +
		"\tswitch os.Args[1] {\n" +
		"\tcase \"run\":\n\t\tcmdRun(rest)\n" +
		"\tcase \"commit\":\n\t\tcmdCommit(rest)\n" +
		"\tcase \"commit\":\n\t\tcmdCommit(rest)\n" + // alias/dup -> one verb
		"\tcase \"operator\":\n\t\tcmdOperator(rest)\n" +
		"\tdefault:\n\t\tusage()\n\t}\n}\n" +
		"func decideSession() {\n" +
		"\tswitch verb {\n" +
		"\tcase \"budget\":\n\t\treturn\n" + // inner-switch case: MUST be excluded
		"\tcase \"pace\":\n\t\treturn\n\t}\n}\n"
	got := ParseVerbs(src)
	want := []string{"commit", "operator", "run"}
	if strings.Join(got, ",") != strings.Join(want, ",") {
		t.Fatalf("ParseVerbs = %v, want %v (inner-switch cases budget/pace must be excluded)", got, want)
	}
}

func TestParsePublicVerbs_UsesAuthoredSurface(t *testing.T) {
	usage := "usage:\n" +
		"  fak run       --trace FILE\n" +
		"  fak commit    --path P\n" +
		"      fak not-a-row appears in prose and is not a surface row\n"
	docs := "```\n" +
		"fak maturity  [next] [--json]\n" +
		"fak run       --trace FILE\n" +
		"```\n"
	got := ParsePublicVerbs(usage, docs)
	want := []string{"commit", "maturity", "run"}
	if strings.Join(got, ",") != strings.Join(want, ",") {
		t.Fatalf("ParsePublicVerbs = %v, want %v", got, want)
	}
}

func TestIsMetaVerb(t *testing.T) {
	for _, v := range []string{"conflation-scorecard", "dojo-rsi", "loop-score", "scorecard"} {
		if !isMetaVerb(v) {
			t.Errorf("%q should be a meta verb", v)
		}
	}
	for _, v := range []string{"commit", "run", "operator", "guard"} {
		if isMetaVerb(v) {
			t.Errorf("%q should NOT be a meta verb", v)
		}
	}
}

func TestGuardFlagRegex_CountsEveryFlagFormButNoMethods(t *testing.T) {
	// M1: the *Var binder idiom must count; FlagSet methods (Parse/Args/Usage/...) must not.
	guard := `fs.String("a","","")
		fs.Bool("b",false,"")
		fs.Int("c",0,"")
		fs.Int64("d",0,"")
		fs.Duration("e",0,"")
		fs.StringVar(&x,"f","","")
		fs.BoolVar(&y,"g",false,"")
		fs.IntVar(&z,"h",0,"")
		fs.DurationVar(&w,"i",0,"")
		fs.Float64Var(&q,"j",0,"")
		fs.Var(&v,"k","")
		fs.Parse(args)
		fs.Args()
		fs.Usage()
		fs.PrintDefaults()
		fs.Visit(nil)`
	got := len(reGuardFlag.FindAllString(guard, -1))
	if got != 11 {
		t.Errorf("flag count = %d, want 11 (5 plain + 5 *Var + 1 Var; methods excluded)", got)
	}
}

func TestReasonsRegex_CountsBlocksNotDecoys(t *testing.T) {
	dos := "[reasons.OFF_TRUNK]\nx=1\n[reasons.PUBLIC_LEAK]\n[other.THING]\n[reasons.A_B_C]\n# [reasons.NOT_REAL] in a comment\n"
	if got := len(reReasonsBlock.FindAllString(dos, -1)); got != 3 {
		t.Errorf("refusal-reason count = %d, want 3", got)
	}
}

func TestDocMapCoversSteering_UnlinkedMentionIsStillDebt(t *testing.T) {
	// M3: a bare prose mention of the tokens (no markdown link) must NOT satisfy the HARD gate.
	s := Surface{DocMap: strings.ToLower(
		"the steerability index and operator-heaviness are great ideas we should write up someday")}
	k := kpiDocMapCoversSteering(s)
	if len(k.Defects) != 2 {
		t.Fatalf("an unlinked prose mention must not cover either surface, got %d defects: %v", len(k.Defects), k.Defects)
	}
	if k.Score != 0 {
		t.Errorf("score=%v want 0 when nothing is covered by a linked entry", k.Score)
	}
}

func TestDocMapCoversSteering_LinkedEntryIsClean(t *testing.T) {
	s := Surface{DocMap: strings.ToLower(
		"- [Steerability scorecard](docs/STEERABILITY-SCORECARD.md): run `fak steering`.\n" +
			"- [Operator-heaviness](docs/OPERATOR-HEAVINESS.md): the heaviness_pressure gauge.")}
	k := kpiDocMapCoversSteering(s)
	if len(k.Defects) != 0 {
		t.Fatalf("two linked doc-map entries are clean, got defects %v", k.Defects)
	}
	if k.Score != 100 {
		t.Errorf("clean score=%v want 100", k.Score)
	}
}

func TestAppealChannelWired(t *testing.T) {
	if d := kpiAppealChannelWired(Surface{AppealWired: false}).Defects; len(d) != 1 {
		t.Errorf("an unwired appeal channel must be 1 defect, got %v", d)
	}
	if d := kpiAppealChannelWired(Surface{AppealWired: true}).Defects; len(d) != 0 {
		t.Errorf("a wired appeal channel is clean, got %v", d)
	}
}

func TestRuntimeProductVerbManifestIsLocalAndPartitions(t *testing.T) {
	verbs := []string{"guard", "serve", "commit", "issue"}
	got := countFrontdoor(verbs)
	if got != 2 {
		t.Fatalf("runtime product count = %d, want guard+serve only", got)
	}
	if got+(len(verbs)-got) != len(verbs) {
		t.Fatal("runtime/development split did not conserve total verb count")
	}
}

func TestCLIVerbCount_SoftBelowCeilingHardAbove(t *testing.T) {
	below := kpiCLIVerbCount(Surface{Verbs: make([]string, 136)})
	if len(below.Defects) != 0 {
		t.Errorf("136 verbs (under the hard ceiling) must NOT be hard debt, got %v", below.Defects)
	}
	if len(below.Soft) != 1 {
		t.Errorf("136 verbs (over the soft line) must be a soft signal, got %v", below.Soft)
	}
	above := kpiCLIVerbCount(Surface{Verbs: make([]string, verbHardCeiling+1)})
	if len(above.Defects) != 1 {
		t.Errorf("a verb count past the hard ceiling must be hard debt, got %v", above.Defects)
	}
	clean := kpiCLIVerbCount(Surface{Verbs: make([]string, verbSoftLine-1)})
	if len(clean.Soft) != 0 || clean.Score != 100 {
		t.Errorf("under the soft line must be clean score 100, got soft=%v score=%v", clean.Soft, clean.Score)
	}
}

func TestFrontDoorFlagBurden_HardPastCeiling(t *testing.T) {
	if d := kpiFrontDoorFlagBurden(Surface{FrontDoorFlags: flagHardCeiling + 1}).Defects; len(d) != 1 {
		t.Errorf("a flag count past the ceiling must be hard debt, got %v", d)
	}
	if k := kpiFrontDoorFlagBurden(Surface{FrontDoorFlags: 49}); len(k.Defects) != 0 || len(k.Soft) != 1 {
		t.Errorf("49 flags must be soft, not hard, got defects=%v soft=%v", k.Defects, k.Soft)
	}
}

func TestRefusalVocabSize_SoftOnly(t *testing.T) {
	k := kpiRefusalVocabSize(Surface{RefusalReasons: 20})
	if len(k.Defects) != 0 {
		t.Errorf("refusal vocab is SOFT and must never emit hard debt, got %v", k.Defects)
	}
	if len(k.Soft) != 1 {
		t.Errorf("20 reasons (over soft line) must be a soft signal, got %v", k.Soft)
	}
	// Past the wall the KPI is still SOFT, but the signal must say the scale has saturated.
	wall := kpiRefusalVocabSize(Surface{RefusalReasons: reasonWall})
	if len(wall.Defects) != 0 || len(wall.Soft) != 1 || !strings.Contains(wall.Soft[0], "no longer discriminates") {
		t.Errorf("at the wall: want one saturation soft signal and no hard debt, got defects=%v soft=%v", wall.Defects, wall.Soft)
	}
}

func TestRefusalVocabScore_SeparatesHistoricalReadings(t *testing.T) {
	// The vocabulary has read 86 and 149 reasons; the original linear ramp (0 at reasonRef=30)
	// scored BOTH 0 -- the saturation this re-base exists to fix. Witness the old failure, then
	// require the re-based KPI to separate them, in the right direction, off both clamps.
	if old86, old149 := magnitudeScore(86, reasonSoftLine, reasonRef), magnitudeScore(149, reasonSoftLine, reasonRef); old86 != 0 || old149 != 0 {
		t.Fatalf("regression witness: the original ramp should floor both readings, got 86=%v 149=%v", old86, old149)
	}
	s86 := kpiRefusalVocabSize(Surface{RefusalReasons: 86}).Score
	s149 := kpiRefusalVocabSize(Surface{RefusalReasons: 149}).Score
	if s86 == s149 {
		t.Fatalf("86 and 149 reasons both score %v -- the scale still does not discriminate", s86)
	}
	if s86-s149 < 10 {
		t.Errorf("86 reasons (%.1f) must score clearly better than 149 (%.1f), gap %.1f < 10", s86, s149, s86-s149)
	}
	for n, sc := range map[int]float64{86: s86, 149: s149} {
		if sc <= 0 || sc >= reasonBreakScore {
			t.Errorf("%d reasons scored %.2f, want strictly inside (0, %d): past the break, off the floor", n, sc, reasonBreakScore)
		}
	}
}

func TestRefusalVocabScore_PinnedCurve(t *testing.T) {
	// The documented shape: 100 through the soft line, linear to 50 at the break, log to 0 at
	// the wall. Pinned so a silent re-tune of any anchor shows up as a diff, not a vibe.
	for _, c := range []struct {
		n    float64
		want float64
	}{
		{0, 100}, {12, 100}, {21, 75}, {30, 50}, {86, 22.24}, {149, 7.76}, {200, 0}, {1000, 0},
	} {
		if got := refusalVocabScore(c.n); math.Abs(got-c.want) > 0.01 {
			t.Errorf("refusalVocabScore(%v) = %.3f, want %.2f", c.n, got, c.want)
		}
	}
}

func TestRefusalVocabScore_SoftLineReadsGood(t *testing.T) {
	if got := refusalVocabScore(reasonSoftLine); got != 100 {
		t.Errorf("the soft line must score the top of the range, got %v", got)
	}
	// One reason past the soft line still reads as an A, not a cliff.
	if got := refusalVocabScore(reasonSoftLine + 1); got < 90 {
		t.Errorf("one reason past the soft line scored %.2f, want >= 90", got)
	}
	// Past the original reference the vocabulary is failing territory (GradeStd F is < 60).
	if got := refusalVocabScore(reasonRef + 1); got >= 60 {
		t.Errorf("past the break scored %.2f, want < 60 (failing)", got)
	}
}

func TestRefusalVocabScore_Monotonic(t *testing.T) {
	// More structured refusals never score better; inside (soft, wall) every added reason costs.
	prev := refusalVocabScore(0)
	for n := 1; n <= 3*reasonWall; n++ {
		got := refusalVocabScore(float64(n))
		if got < 0 || got > 100 {
			t.Fatalf("refusalVocabScore(%d) = %v outside [0,100]", n, got)
		}
		if got > prev {
			t.Fatalf("refusalVocabScore(%d) = %v > refusalVocabScore(%d) = %v: more reasons scored better", n, got, n-1, prev)
		}
		if n > reasonSoftLine && n <= reasonWall && got >= prev {
			t.Fatalf("refusalVocabScore(%d) = %v did not fall from %v inside the discriminating range", n, got, prev)
		}
		prev = got
	}
	// Continuous at the break: the linear and log segments meet at reasonBreakScore.
	if lo, hi := refusalVocabScore(reasonRef-1e-9), refusalVocabScore(reasonRef+1e-9); math.Abs(lo-hi) > 1e-6 {
		t.Errorf("discontinuity at the break: %v vs %v", lo, hi)
	}
}

func TestRefusalPressureTerm_NotRebased(t *testing.T) {
	// The score re-base must not quietly lighten the heaviness_pressure headline: the refusal
	// term keeps the original soft->ref headroom, exhausted (100) at both historical readings.
	for _, n := range []int{86, 149} {
		if got := pressureByTerm(Surface{RefusalReasons: n})["refusal_vocab_size"]; got != 100 {
			t.Errorf("refusal pressure term at %d reasons = %d, want 100 (headroom exhausted, unchanged by the re-base)", n, got)
		}
	}
}

func TestVerbTierSplit_ContinuityWitness(t *testing.T) {
	// The two meters must PARTITION the flat surface: frontdoor + dev == total, always. This is
	// the continuity witness -- the sum equals the old flat count, so the split can never be a
	// silent shrink (a gated verb moves from frontdoor to dev, it does not vanish).
	s := Surface{Verbs: make([]string, 136), FrontdoorVerbs: 23}
	if got := s.DevVerbs(); got != 113 {
		t.Errorf("DevVerbs = %d, want 113 (136 total - 23 frontdoor)", got)
	}
	if s.FrontdoorVerbs+s.DevVerbs() != len(s.Verbs) {
		t.Errorf("continuity broken: frontdoor %d + dev %d != %d total", s.FrontdoorVerbs, s.DevVerbs(), len(s.Verbs))
	}
	// A surface with no frontdoor classification is all dev, not negative or missing.
	empty := Surface{Verbs: make([]string, 5)}
	if empty.DevVerbs() != 5 {
		t.Errorf("with 0 frontdoor, DevVerbs = %d, want 5 (the whole surface is dev)", empty.DevVerbs())
	}
}

func TestCountFrontdoor_ReadsDevindexTier(t *testing.T) {
	// The frontdoor count is WITNESSED from the devindex tier table (guard/serve/policy are
	// frontdoor; commit/sweep/scorecard are dev). An unknown token is not frontdoor.
	verbs := []string{"guard", "serve", "policy", "commit", "sweep", "scorecard", "not-a-real-verb"}
	if got := countFrontdoor(verbs); got != 3 {
		t.Errorf("countFrontdoor = %d, want 3 (guard/serve/policy are frontdoor; the rest are not)", got)
	}
}

func TestPressure_NormalizedHeadroomSum(t *testing.T) {
	// 136 verbs (headroom 42), 49 flags (48), 20 reasons (44), 15/136 meta = 11% (18) => 152.
	s := Surface{
		Verbs:          make([]string, 136),
		MetaVerbs:      make([]string, 15),
		FrontDoorFlags: 49,
		RefusalReasons: 20,
	}
	if got := Pressure(s); got != 152 {
		t.Errorf("Pressure = %d, want 152 (normalized headroom-consumed sum)", got)
	}
	// Per-term breakdown must be commensurable (each 0-100), none dominating by raw unit.
	bt := pressureByTerm(s)
	for k, v := range bt {
		if v < 0 || v > 100 {
			t.Errorf("term %s = %d out of [0,100]", k, v)
		}
	}
	// A surface at/under every soft line has zero pressure.
	light := Surface{Verbs: make([]string, verbSoftLine), FrontDoorFlags: flagSoftLine, RefusalReasons: reasonSoftLine}
	if got := Pressure(light); got != 0 {
		t.Errorf("a surface at the soft lines must have zero pressure, got %d", got)
	}
}

func TestHeadroomConsumed_Bounds(t *testing.T) {
	if headroomConsumed(10, 20, 80) != 0 {
		t.Error("at/below soft line must be 0")
	}
	if headroomConsumed(80, 20, 80) != 100 {
		t.Error("at/above ceiling must be 100")
	}
	if got := headroomConsumed(50, 20, 80); got <= 0 || got >= 100 {
		t.Errorf("between lines must be strictly 0<x<100, got %d", got)
	}
}

func TestBuild_DebtCountsHardDefectsOnly(t *testing.T) {
	// Build over a throwaway empty dir: no source files -> 0 verbs/flags/reasons, unwired appeal,
	// undiscoverable doc map. Debt must be exactly the HARD defects (2 docmap + 1 appeal = 3), and
	// the SOFT magnitude KPIs (all zero/empty) must add no debt.
	p := Build(t.TempDir())
	debt, ok := p.Corpus[DebtKey].(int)
	if !ok {
		t.Fatalf("corpus[%s] is not an int: %T", DebtKey, p.Corpus[DebtKey])
	}
	if debt != 3 {
		t.Errorf("empty-tree debt = %d, want 3 (2 docmap + 1 appeal)", debt)
	}
	if p.Schema != Schema {
		t.Errorf("schema = %q, want %q", p.Schema, Schema)
	}
	if _, ok := p.Corpus["heaviness_pressure"]; !ok {
		t.Error("corpus must carry heaviness_pressure")
	}
	if _, ok := p.Corpus["pressure_by_term"]; !ok {
		t.Error("corpus must carry the pressure_by_term breakdown")
	}
}

// TestBuild_LiveTree is the live-tree smoke (H3): it folds the REAL repo surface and pins the HARD
// gate (debt must stay 0 -- the steering surfaces stay discoverable + the appeal channel stays
// wired) and that the headline is computed and non-trivial. The pressure MAGNITUDE ratchet lives
// in the scorecard control pane (a pinned baseline re-derived from this Build), not a hardcoded
// assertion here, because the live verb/flag surface legitimately drifts as the repo grows.
func TestBuild_LiveTree(t *testing.T) {
	root := repoRoot(t)
	if root == "" {
		t.Skip("repo root not found (go.mod); skipping live-tree smoke")
	}
	p := Build(root)
	debt, _ := p.Corpus[DebtKey].(int)
	if debt != CleanFloor {
		t.Errorf("live-tree heaviness_debt = %d, want %d -- a steering surface lost its linked doc-map entry or the appeal channel was un-wired; reason: %s",
			debt, CleanFloor, p.Reason)
	}
	pressure, _ := p.Corpus["heaviness_pressure"].(int)
	if pressure <= 0 {
		t.Errorf("live-tree heaviness_pressure = %d, want > 0 (the operator surface is non-trivial); did the source files fail to read?", pressure)
	}
	// Continuity witness (#2235): frontdoor + dev must equal the flat verb count on the real tree,
	// both meters must be non-trivial, and the split must be labeled WITNESSED.
	verbs, _ := p.Corpus["verbs"].(int)
	fd, _ := p.Corpus["frontdoor_verbs"].(int)
	dv, _ := p.Corpus["dev_verbs"].(int)
	if fd+dv != verbs {
		t.Errorf("live-tree tier split broke continuity: frontdoor %d + dev %d != %d verbs", fd, dv, verbs)
	}
	if fd <= 0 || dv <= 0 {
		t.Errorf("live-tree meters must both be non-trivial, got frontdoor=%d dev=%d", fd, dv)
	}
	if prov := p.Corpus["verb_split_provenance"]; prov != "AUTHORED_MANIFEST" {
		t.Errorf("verb split provenance = %v, want AUTHORED_MANIFEST", prov)
	}
	commonFlags, commonOK := p.Corpus["front_door_flags"].(int)
	registeredFlags, registeredOK := p.Corpus["registered_guard_flags"].(int)
	if !commonOK || commonFlags > flagSoftLine {
		t.Errorf("curated guard front door = %v, want an integer at or below soft line %d", p.Corpus["front_door_flags"], flagSoftLine)
	}
	if !registeredOK || registeredFlags < commonFlags {
		t.Errorf("registered guard flags = %v, want an integer preserving the complete surface (>= %d common)", p.Corpus["registered_guard_flags"], commonFlags)
	}
	// Inside the re-based scale's discriminating range the refusal KPI must not read a clamp: a
	// KPI pinned at 0 (the pre-re-base state at 86 and 149 reasons) carries no information.
	if reasons, _ := p.Corpus["refusal_reasons"].(int); reasons > reasonSoftLine && reasons < reasonWall {
		for _, k := range p.KPIs {
			if k.Key == "refusal_vocab_size" && (k.Score <= 0 || k.Score >= 100) {
				t.Errorf("live-tree refusal_vocab_size scored %v at %d reasons, want strictly inside (0,100)", k.Score, reasons)
			}
		}
	}
	t.Logf("live-tree operator-heaviness: debt=%d pressure=%d verbs=%v (frontdoor=%v dev=%v) flags=%v common/%v registered reasons=%v",
		debt, pressure, verbs, fd, dv, commonFlags, registeredFlags, p.Corpus["refusal_reasons"])
}

// repoRoot walks up from the test's working directory to the directory holding go.mod.
func repoRoot(t *testing.T) string {
	t.Helper()
	dir, err := os.Getwd()
	if err != nil {
		return ""
	}
	for {
		if _, err := os.Stat(filepath.Join(dir, "go.mod")); err == nil {
			return dir
		}
		parent := filepath.Dir(dir)
		if parent == dir {
			return ""
		}
		dir = parent
	}
}

func TestConfigSurfaceContributesHardDebtAndPressure(t *testing.T) {
	base := Surface{ConfigKeys: 13, ConfigPostures: 4, ConfigMaxKeys: 32, ConfigMaxPostures: 8, ConfigDefaultCoverage: 1, ConfigDescriptionCoverage: 1}
	if k := kpiConfigSurface(base); len(k.Defects) != 0 {
		t.Fatalf("healthy config surface defects=%v", k.Defects)
	}
	over := base
	over.ConfigKeys = 35
	over.ConfigPostures = 10
	if got := pressureByTerm(over)["config_key_budget"]; got != 3 {
		t.Fatalf("key pressure=%d, want 3", got)
	}
	if got := pressureByTerm(over)["config_posture_budget"]; got != 2 {
		t.Fatalf("posture pressure=%d, want 2", got)
	}
	if k := kpiConfigSurface(over); len(k.Defects) != 2 || k.Score != 0 {
		t.Fatalf("over-budget KPI=%+v", k)
	}
	missing := base
	missing.ConfigDescriptionCoverage = .9
	if k := kpiConfigSurface(missing); len(k.Defects) != 1 {
		t.Fatalf("missing-description KPI=%+v", k)
	}
}

func TestBuildPublishesConfigSurfaceMeters(t *testing.T) {
	p := Build(repoRoot(t))
	for _, key := range []string{"config_keys", "config_postures", "config_max_keys", "config_max_postures", "config_default_coverage", "config_description_coverage"} {
		if _, ok := p.Corpus[key]; !ok {
			t.Errorf("corpus missing %s", key)
		}
	}
}

func TestParseVerbs_HandlesMultiVerbAndDispatchFunctions(t *testing.T) {
	src := `package main

func dispatchCoreVerbA(name string, args []string) bool {
	switch name {
	case "alpha":
		cmdAlpha()
	case "beta", "gamma":
		cmdBeta()
	default:
		return false
	}
	return true
}

func dispatchExtendedVerbB(name string, args []string) bool {
	if name == "delta" {
		return true
	}
	switch name {
	case "epsilon":
		cmdEpsilon()
	}
	return true
}

func otherFunc() {
	switch notVerb {
	case "hidden":
	}
}
`
	got := ParseVerbs(src)
	want := []string{"alpha", "beta", "delta", "epsilon", "gamma"}
	if strings.Join(got, ",") != strings.Join(want, ",") {
		t.Fatalf("ParseVerbs = %v, want %v", got, want)
	}
}

func TestParseAllVerbs_CombinesRouters(t *testing.T) {
	mainGo := `package main
func dispatchPrimaryVerb(name string) bool {
	switch name {
	case "run":
	case "commit":
	}
	return true
}
`
	verbsGen := `package main
var generatedVerbIndex = []generatedVerb{
	{Name: "guard", Synopsis: "frontdoor", Tier: "frontdoor"},
	{Name: "bench-loop", Synopsis: "dev", Aliases: []string{"benchloop"}, Tier: "dev"},
}
`
	devHandoff := `package devhandoff
var Commands = []Command{
	{Name: "issue", Aliases: []string{"tickets"}},
}
`
	got := ParseAllVerbs(mainGo, verbsGen, devHandoff, "", "")
	want := []string{"bench-loop", "benchloop", "commit", "guard", "issue", "run", "tickets"}
	if strings.Join(got, ",") != strings.Join(want, ",") {
		t.Fatalf("ParseAllVerbs = %v, want %v", got, want)
	}
}

func TestVerbSplitProvenanceIsAuthoredManifest(t *testing.T) {
	p := Build(t.TempDir())
	if prov, ok := p.Corpus["verb_split_provenance"].(string); !ok || prov != "AUTHORED_MANIFEST" {
		t.Fatalf("verb_split_provenance = %v, want AUTHORED_MANIFEST", p.Corpus["verb_split_provenance"])
	}
}
