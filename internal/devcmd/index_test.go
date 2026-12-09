package devcmd

import (
	"bytes"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/devindex"
	"github.com/anthony-chaudhary/fak/internal/hooks"
)

// writeIndexRepo lays down a minimal dos.toml + CLAIMS.md so the index CLI is
// tested against known bytes via --root, not the live tree.
func writeIndexRepo(t *testing.T) string {
	t.Helper()
	root := t.TempDir()
	dosToml := "[lanes.trees]\n" +
		"gateway = [\"internal/gateway/**\"]\n" +
		"session = [\"internal/session/**\"]\n"
	claimsMd := "# CLAIMS.md\n" +
		"## Gateway\n" +
		"- [SHIPPED] internal/gateway speaks OpenAI at the front door.\n" +
		"- [STUB] internal/gateway streaming backpressure is deferred.\n" +
		"## Session\n" +
		"- [SIMULATED] internal/session cost ring uses stand-in data.\n"
	for name, body := range map[string]string{
		"dos.toml":  dosToml,
		"CLAIMS.md": claimsMd,
		"INDEX.md":  "# Index\n\n- [Gateway](docs/gateway.md) — Gateway authority.\n",
	} {
		if err := os.WriteFile(filepath.Join(root, name), []byte(body), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	if err := os.MkdirAll(filepath.Join(root, "docs"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(root, "docs", "gateway.md"), []byte("# Gateway\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	generationMd := "# Generation Contract\n\n" +
		"| Stream | Label | Milestone | Meaning |\n" +
		"|---|---|---|---|\n" +
		"| now | `gen/now` | `Generation G0 - Now / Immediate` | Current product work. |\n" +
		"| next | `gen/next` | `Generation G1 - Next Gen` | Near-term foundation that needs a gate or dogfood proof. |\n" +
		"| second-next | `gen/second-next` | `Generation G2 - Second Next Gen` | Architectural option needing simulation. |\n" +
		"| future | `gen/future` | `Generation G3 - Future` | Long-horizon research. |\n"
	if err := os.WriteFile(filepath.Join(root, "docs", "generation.md"), []byte(generationMd), 0o644); err != nil {
		t.Fatal(err)
	}
	return root
}

func TestIndexLeafShowsStatusBadge(t *testing.T) {
	root := writeIndexRepo(t)
	var out, errb bytes.Buffer
	if rc := RunIndex(&out, &errb, []string{"leaf", "--root", root, "gateway"}); rc != 0 {
		t.Fatalf("runIndex leaf rc=%d, stderr=%s", rc, errb.String())
	}
	got := out.String()
	if !strings.Contains(got, "1 shipped") || !strings.Contains(got, "1 stub") {
		t.Errorf("leaf row missing status rollup, got:\n%s", got)
	}
}

func TestIndexClaimsSearch(t *testing.T) {
	root := writeIndexRepo(t)
	var out, errb bytes.Buffer
	if rc := RunIndex(&out, &errb, []string{"claims", "--root", root, "gateway"}); rc != 0 {
		t.Fatalf("runIndex claims rc=%d, stderr=%s", rc, errb.String())
	}
	got := out.String()
	if !strings.Contains(got, "SHIPPED") || !strings.Contains(got, "gateway") {
		t.Errorf("claims search missing the gateway SHIPPED claim, got:\n%s", got)
	}
}

func TestIndexDefaultsToDocsSearch(t *testing.T) {
	root := writeIndexRepo(t)
	var shorthand, explicit, errb bytes.Buffer
	if rc := RunIndex(&shorthand, &errb, []string{"gateway", "--root", root, "--json"}); rc != 0 {
		t.Fatalf("default docs search rc=%d, stderr=%s", rc, errb.String())
	}
	errb.Reset()
	if rc := RunIndex(&explicit, &errb, []string{"docs", "gateway", "--root", root, "--json"}); rc != 0 {
		t.Fatalf("explicit docs search rc=%d, stderr=%s", rc, errb.String())
	}
	if shorthand.String() != explicit.String() {
		t.Fatalf("default docs search diverged from explicit subcommand:\nshort=%s\nexplicit=%s", shorthand.String(), explicit.String())
	}
	if !strings.Contains(shorthand.String(), `"path": "docs/gateway.md"`) {
		t.Fatalf("default docs search missed gateway authority: %s", shorthand.String())
	}
}

// requireIndexUsageError runs `fak-dev index <sub>` with no positional query and asserts
// the mandatory-query contract the claims and docs subcommands share: exit code 2 and
// the exact one-line usage message on stderr.
func requireIndexUsageError(t *testing.T, sub, wantStderr string) {
	t.Helper()
	root := writeIndexRepo(t)
	var out, errb bytes.Buffer
	if rc := RunIndex(&out, &errb, []string{sub, "--root", root}); rc != 2 {
		t.Fatalf("%s with no query rc=%d, want 2 (usage error)", sub, rc)
	}
	if got := errb.String(); got != wantStderr {
		t.Errorf("%s empty-query stderr = %q, want %q", sub, got, wantStderr)
	}
}

func TestIndexCtxPlansDispatch(t *testing.T) {
	root := writeIndexRepo(t)
	write := func(rel, body string) {
		path := filepath.Join(root, rel)
		if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(path, []byte(body), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	write("INDEX.md", "# index\n")
	write("docs/index.md", "# docs\n")
	write("docs/fak/index.md", "# fak docs\n")
	write("docs/fak/concept-glossary.md", "# glossary\n")
	write("cmd/fak/main.go", "package main\nfunc dispatch() {\n\tswitch os.Args[1] {\n\tcase \"cache-demo\":\n\t}\n}\n")
	write("cmd/fak/demo.go", "package main\n//fak:ctxplan verb=cache-demo enters=\"prompt\" pages=\"none\" warms=\"none\"\nfunc cmdDemo() {}\n")

	var out, errb bytes.Buffer
	if rc := RunIndex(&out, &errb, []string{"ctxplans", "--json", "--root", root}); rc != 0 {
		t.Fatalf("runIndex ctxplans rc=%d stderr=%s", rc, errb.String())
	}
	if !strings.Contains(out.String(), `"name": "cache-demo"`) || !strings.Contains(out.String(), `"declared": true`) {
		t.Fatalf("ctxplans output missing declared cache-demo surface: %s", out.String())
	}
}

func TestIndexClaimsNeedsQuery(t *testing.T) {
	requireIndexUsageError(t, "claims", "fak-dev index claims: needs a search query (a lane, a token, or a capability)\n")
}

func TestIndexDocsNeedsQuery(t *testing.T) {
	requireIndexUsageError(t, "docs", "fak-dev index docs: needs a search query\n")
}

func TestIndexClaimsJSON(t *testing.T) {
	root := writeIndexRepo(t)
	var out, errb bytes.Buffer
	if rc := RunIndex(&out, &errb, []string{"claims", "--json", "--root", root, "session"}); rc != 0 {
		t.Fatalf("runIndex claims --json rc=%d, stderr=%s", rc, errb.String())
	}
	var claims []struct {
		Tag   string   `json:"tag"`
		Lanes []string `json:"lanes"`
		Text  string   `json:"text"`
	}
	if err := json.Unmarshal(out.Bytes(), &claims); err != nil {
		t.Fatalf("claims --json is not valid JSON: %v\n%s", err, out.String())
	}
	if len(claims) != 1 || claims[0].Tag != "SIMULATED" {
		t.Errorf("session claims = %+v, want exactly one SIMULATED", claims)
	}
}

func TestIndexGenerationJSON(t *testing.T) {
	root := writeIndexRepo(t)
	var out, errb bytes.Buffer
	if rc := RunIndex(&out, &errb, []string{"generation", "--json", "--root", root, "next"}); rc != 0 {
		t.Fatalf("runIndex generation --json rc=%d, stderr=%s", rc, errb.String())
	}
	var generations []struct {
		Stream                 string   `json:"stream"`
		Label                  string   `json:"label"`
		Milestone              string   `json:"milestone"`
		IssueBodySignals       []string `json:"issue_body_signals"`
		PromotionEvidence      string   `json:"promotion_evidence"`
		DemotionEvidence       string   `json:"demotion_evidence"`
		InvalidatingAssumption string   `json:"invalidating_assumption"`
	}
	if err := json.Unmarshal(out.Bytes(), &generations); err != nil {
		t.Fatalf("generation --json is not valid JSON: %v\n%s", err, out.String())
	}
	if len(generations) != 1 || generations[0].Stream != "next" || generations[0].Label != "gen/next" {
		t.Fatalf("generation query = %+v, want only gen/next", generations)
	}
	if !strings.Contains(generations[0].PromotionEvidence, "dogfood") ||
		!strings.Contains(strings.Join(generations[0].IssueBodySignals, " "), "milestone") ||
		!strings.Contains(generations[0].InvalidatingAssumption, "stream label") {
		t.Fatalf("generation row missing evidence/body contract: %+v", generations[0])
	}
}

func TestIndexRefsBlastRadiusCLI(t *testing.T) {
	root := t.TempDir()
	writeFile := func(rel, body string) {
		t.Helper()
		fp := filepath.Join(root, filepath.FromSlash(rel))
		if err := os.MkdirAll(filepath.Dir(fp), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(fp, []byte(body), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	writeFile("go.mod", "module example.com/fak\n\ngo 1.26\n")
	writeFile("dos.toml", "[lanes.trees]\ndevindex = [\"internal/devindex/**\", \"cmd/fak/**\"]\n")
	writeFile("internal/core/core.go", "package core\n\ntype Widget struct{}\n")
	writeFile("internal/direct/direct.go", "package direct\n\nimport \"example.com/fak/internal/core\"\n\nvar _ = core.Widget{}\n")
	writeFile("internal/testonly/doc.go", "package testonly\n")
	writeFile("internal/testonly/testonly_test.go", "package testonly\n\nimport \"testing\"\nimport \"example.com/fak/internal/core\"\n\nfunc TestWidget(t *testing.T) { _ = core.Widget{} }\n")
	writeFile("internal/far/far.go", "package far\n\nimport _ \"example.com/fak/internal/direct\"\n")
	writeFile("cmd/app/main.go", "package main\n\nfunc main() {}\n")
	writeFile("cmd/app/main_test.go", "package main_test\n\nimport _ \"example.com/fak/internal/far\"\n")
	writeFile("internal/unrelated/unrelated.go", "package unrelated\n")

	var out, errb bytes.Buffer
	if rc := RunIndex(&out, &errb, []string{"refs", "--json", "--root", root, "example.com/fak/internal/core.Widget"}); rc != 0 {
		t.Fatalf("runIndex refs rc=%d, stderr=%s", rc, errb.String())
	}
	var got devindex.BlastRadiusResult
	if err := json.Unmarshal(out.Bytes(), &got); err != nil {
		t.Fatalf("refs --json is not valid JSON: %v\n%s", err, out.String())
	}
	want := []devindex.BlastRadiusPackage{
		{ImportPath: "example.com/fak/internal/direct", Distance: 1, Direct: true},
		{ImportPath: "example.com/fak/internal/testonly", Distance: 1, Direct: true},
		{ImportPath: "example.com/fak/internal/far", Distance: 2},
		{ImportPath: "example.com/fak/cmd/app", Distance: 3},
	}
	if strings.Join(blastRows(got.Packages), "\n") != strings.Join(blastRows(want), "\n") {
		t.Fatalf("refs packages = %+v, want %+v", got.Packages, want)
	}
}

// writeFreshnessCLIRepo lays down a tree with a known dead INDEX.md link and a
// known orphaned dated note so `fak-dev index freshness` is tested against fixed bytes.
func writeFreshnessCLIRepo(t *testing.T) string {
	t.Helper()
	root := t.TempDir()
	writeFile := func(rel, body string) {
		fp := filepath.Join(root, filepath.FromSlash(rel))
		if err := os.MkdirAll(filepath.Dir(fp), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(fp, []byte(body), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	writeFile("dos.toml", "[lanes.trees]\ngateway = [\"internal/gateway/**\"]\n")
	writeFile("INDEX.md", "# INDEX\n- [Gone](docs/gone.md) — dead local link.\n")
	writeFile("docs/notes/2026-05-05-lonely.md", "# lonely note, unlisted\n")
	return root
}

func blastRows(rows []devindex.BlastRadiusPackage) []string {
	out := make([]string, len(rows))
	for i, row := range rows {
		out[i] = fmt.Sprintf("%s|%d|%t", row.ImportPath, row.Distance, row.Direct)
	}
	return out
}

func TestIndexFreshness(t *testing.T) {
	root := writeFreshnessCLIRepo(t)

	// Table mode names both the dead-doc-link and the orphan-note drift.
	var out, errb bytes.Buffer
	if rc := RunIndex(&out, &errb, []string{"freshness", "--root", root}); rc != 0 {
		t.Fatalf("runIndex freshness rc=%d, stderr=%s", rc, errb.String())
	}
	got := out.String()
	if !strings.Contains(got, "dead-doc-link") || !strings.Contains(got, "docs/gone.md") {
		t.Errorf("freshness table missing dead-doc-link finding, got:\n%s", got)
	}
	if !strings.Contains(got, "orphan-note") || !strings.Contains(got, "2026-05-05-lonely.md") {
		t.Errorf("freshness table missing orphan-note finding, got:\n%s", got)
	}

	// JSON mode round-trips the typed findings.
	out.Reset()
	errb.Reset()
	if rc := RunIndex(&out, &errb, []string{"freshness", "--json", "--root", root}); rc != 0 {
		t.Fatalf("runIndex freshness --json rc=%d, stderr=%s", rc, errb.String())
	}
	var drift []struct {
		Kind    string `json:"kind"`
		Subject string `json:"subject"`
		Reason  string `json:"reason"`
	}
	if err := json.Unmarshal(out.Bytes(), &drift); err != nil {
		t.Fatalf("freshness --json is not valid JSON: %v\n%s", err, out.String())
	}
	kinds := map[string]bool{}
	for _, d := range drift {
		kinds[d.Kind] = true
	}
	if !kinds["dead-doc-link"] || !kinds["orphan-note"] {
		t.Errorf("freshness --json kinds = %v, want dead-doc-link + orphan-note", kinds)
	}
}

// TestIndexFreshnessClean: a tree whose index agrees with the sources prints the
// reassuring no-drift line and still exits 0 (a query, not a gate).
func TestIndexFreshnessClean(t *testing.T) {
	root := t.TempDir()
	if err := os.WriteFile(filepath.Join(root, "dos.toml"), []byte("[lanes.trees]\ngateway = [\"internal/gateway/**\"]\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(root, "README.md"), []byte("# r\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(root, "INDEX.md"), []byte("# INDEX\n- [R](README.md) — resolves.\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	var out, errb bytes.Buffer
	if rc := RunIndex(&out, &errb, []string{"freshness", "--root", root}); rc != 0 {
		t.Fatalf("runIndex freshness rc=%d, stderr=%s", rc, errb.String())
	}
	if !strings.Contains(out.String(), "no drift") {
		t.Errorf("clean tree freshness should report no drift, got: %q", out.String())
	}
}

// TestIndexFreshnessUndeclaredLeafParity dogfoods the freshness detector against the
// AUTHORITATIVE lane-audit gate on the LIVE tree: internal/devindex.UndeclaredLeaves
// (the tier-1 reimplementation behind `fak-dev index freshness`) must return the SAME leaf
// set as internal/hooks.UndeclaredLeaves. They diverged once — devindex counted only
// [lanes.trees] keys as declared and ignored the flat [lanes] name list, so a lane
// declared in [lanes] with no explicit tree glob was falsely flagged — and this pins
// the two together against future drift.
func TestIndexFreshnessUndeclaredLeafParity(t *testing.T) {
	root := devindex.FindRoot(".")
	if _, err := os.Stat(filepath.Join(root, "dos.toml")); err != nil {
		t.Skipf("no repo root (%v); skipping live parity dogfood", err)
	}
	cat, err := devindex.Load(root)
	if err != nil {
		t.Fatalf("devindex.Load: %v", err)
	}
	gaps, err := hooks.UndeclaredLeaves(root)
	if err != nil {
		t.Fatalf("hooks.UndeclaredLeaves: %v", err)
	}
	want := make([]string, 0, len(gaps))
	for _, g := range gaps {
		want = append(want, strings.ToLower(g.Leaf))
	}
	sort.Strings(want)
	got := cat.UndeclaredLeaves()
	if strings.Join(got, ",") != strings.Join(want, ",") {
		t.Errorf("undeclared-leaf parity broken:\n devindex=%v\n hooks   =%v\n(did devindex's declared-set fall behind dos.toml's [lanes]?)", got, want)
	}
}

func TestIndexDiscoveryBenchmarkJSON(t *testing.T) {
	root := filepath.Clean(filepath.Join("..", ".."))
	var stdout, stderr bytes.Buffer
	if got := RunIndex(&stdout, &stderr, []string{"benchmark", "--json", "--root", root}); got != 0 {
		t.Fatalf("exit=%d stderr=%s", got, stderr.String())
	}
	var report devindex.DiscoveryBenchmarkReport
	if err := json.Unmarshal(stdout.Bytes(), &report); err != nil {
		t.Fatal(err)
	}
	if report.Schema != devindex.DiscoveryBenchmarkSchema || report.Questions < 20 {
		t.Fatalf("report=%+v", report)
	}
	if report.Coverage != "curated_docs_only" || report.Successes >= report.Questions {
		t.Fatalf("benchmark must expose bounded coverage and current misses: %+v", report)
	}
}

// writeReconcileRepo extends writeIndexRepo with an INNOVATIONS-INDEX.md so the
// reconcile verb has both an agreeing leaf (gateway) and a disagreeing one
// (session: SHIPPED in the index but only SIMULATED in CLAIMS.md).
func writeReconcileRepo(t *testing.T, agreeOnly bool) string {
	root := writeIndexRepo(t)
	innovations := "# INNOVATIONS INDEX\n\n" +
		"| Innovation | Concept it embodies | Home | Status |\n" +
		"|---|---|---|---|\n" +
		"| Front door | one binary serves the API | `gateway` | SHIPPED |\n"
	if !agreeOnly {
		innovations += "| Cost ring | per-session accounting | `session` | SHIPPED |\n"
	}
	if err := os.WriteFile(filepath.Join(root, "docs", "INNOVATIONS-INDEX.md"), []byte(innovations), 0o644); err != nil {
		t.Fatal(err)
	}
	return root
}

func TestIndexReconcileReportsMismatch(t *testing.T) {
	// The fixture's session leaf is SIMULATED in CLAIMS.md but SHIPPED in the
	// index, so the verb must EMIT the disagreement rather than pick a winner.
	root := writeReconcileRepo(t, false)
	var out, errb bytes.Buffer
	if rc := RunIndex(&out, &errb, []string{"reconcile", "--root", root}); rc != 0 {
		t.Fatalf("runIndex reconcile rc=%d, stderr=%s", rc, errb.String())
	}
	got := out.String()
	if !strings.Contains(got, "session") || !strings.Contains(got, "innovations-index") {
		t.Errorf("reconcile output missing the session disagreement, got:\n%s", got)
	}
	// The agreeing gateway leaf must NOT be reported.
	if strings.Contains(got, "gateway") {
		t.Errorf("reconcile reported the agreeing gateway leaf, got:\n%s", got)
	}
}

func TestIndexReconcileClean(t *testing.T) {
	root := writeReconcileRepo(t, true)
	var out, errb bytes.Buffer
	if rc := RunIndex(&out, &errb, []string{"reconcile", "--root", root}); rc != 0 {
		t.Fatalf("runIndex reconcile rc=%d, stderr=%s", rc, errb.String())
	}
	if !strings.Contains(out.String(), "no INNOVATIONS-INDEX/CLAIMS.md disagreements") {
		t.Errorf("clean reconcile should print the reassuring line, got:\n%s", out.String())
	}
}

func TestIndexReconcileJSON(t *testing.T) {
	root := writeReconcileRepo(t, false)
	var out, errb bytes.Buffer
	if rc := RunIndex(&out, &errb, []string{"reconcile", "--json", "--root", root}); rc != 0 {
		t.Fatalf("runIndex reconcile --json rc=%d, stderr=%s", rc, errb.String())
	}
	var findings []struct {
		Leaf   string `json:"leaf"`
		Source string `json:"source"`
		Detail string `json:"detail"`
	}
	if err := json.Unmarshal(out.Bytes(), &findings); err != nil {
		t.Fatalf("reconcile --json is not valid JSON: %v\n%s", err, out.String())
	}
	if len(findings) != 1 || findings[0].Leaf != "session" || findings[0].Source != "innovations-index" {
		t.Errorf("reconcile --json = %+v, want one session/innovations-index finding", findings)
	}
}

func TestIndexReconcileRejectsQuery(t *testing.T) {
	root := writeReconcileRepo(t, true)
	var out, errb bytes.Buffer
	if rc := RunIndex(&out, &errb, []string{"reconcile", "--root", root, "gateway"}); rc != 2 {
		t.Fatalf("reconcile with a query rc=%d, want 2 (usage error)", rc)
	}
	if !strings.Contains(errb.String(), "accepts no query") {
		t.Errorf("reconcile query rejection stderr = %q", errb.String())
	}
}

func TestIndexHumanModeDefaultLimit50(t *testing.T) {
	root := t.TempDir()
	var indexBuf strings.Builder
	indexBuf.WriteString("# Index\n\n")
	for i := 0; i < 60; i++ {
		fmt.Fprintf(&indexBuf, "- [Doc%02d](docs/doc-%02d.md) — Entry %02d.\n", i, i, i)
	}
	for name, body := range map[string]string{
		"dos.toml":  "[lanes.trees]\n\"internal/gateway\" = \"gateway\"\n",
		"CLAIMS.md": "# Claims\n",
		"INDEX.md":  indexBuf.String(),
	} {
		if err := os.WriteFile(filepath.Join(root, name), []byte(body), 0o644); err != nil {
			t.Fatalf("write %s: %v", name, err)
		}
	}

	var out, errb bytes.Buffer
	if rc := RunIndex(&out, &errb, []string{"docs", "--root", root, "Entry"}); rc != 0 {
		t.Fatalf("human default rc=%d, stderr=%s", rc, errb.String())
	}
	if got := strings.Count(out.String(), "docs/doc-"); got != 50 {
		t.Fatalf("human default docs count = %d, want 50", got)
	}

	out.Reset()
	errb.Reset()
	if rc := RunIndex(&out, &errb, []string{"docs", "--root", root, "--limit", "0", "Entry"}); rc != 0 {
		t.Fatalf("human --limit 0 rc=%d, stderr=%s", rc, errb.String())
	}
	if got := strings.Count(out.String(), "docs/doc-"); got != 60 {
		t.Fatalf("human --limit 0 docs count = %d, want 60", got)
	}

	out.Reset()
	errb.Reset()
	if rc := RunIndex(&out, &errb, []string{"docs", "--root", root, "--json", "Entry"}); rc != 0 {
		t.Fatalf("json default rc=%d, stderr=%s", rc, errb.String())
	}
	if got := strings.Count(out.String(), "docs/doc-"); got != 60 {
		t.Fatalf("json default docs count = %d, want 60", got)
	}
}
