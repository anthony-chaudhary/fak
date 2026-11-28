package hooks

import (
	"reflect"
	"strings"
	"testing"
)

// diffOf builds a StagedDiff in-package for a gate unit test: each (file, line) becomes an added
// line numbered from 1. Paths populate all three name lists so any gate sees the file.
func diffOf(root string, lines map[string][]string) *StagedDiff {
	d := &StagedDiff{Root: root, AddedByFile: map[string][]AddedLine{}, fileCache: map[string]fileEntry{}}
	for f, ls := range lines {
		for i, t := range ls {
			d.AddedByFile[f] = append(d.AddedByFile[f], AddedLine{File: f, New: i + 1, Text: t})
		}
		d.StagedPaths = append(d.StagedPaths, f)
		d.AddedPaths = append(d.AddedPaths, f)
		d.AddedRenamedPaths = append(d.AddedRenamedPaths, f)
	}
	return d
}

func hasFindingFor(fs []Finding, gate, substr string) bool {
	for _, f := range fs {
		if f.Gate == gate && strings.Contains(f.Detail, substr) {
			return true
		}
	}
	return false
}

func leakIPFixture() string          { return "100" + ".64.0.10" }
func gcpSAFixture() string           { return "svc@proj." + "iam." + "gserviceaccount.com" }
func mslHostFixture() string         { return "msl" + "-build-01" }
func labHostFixture() string         { return "secret" + ".lab" }
func operatorNameFixture() string    { return "anth" + "ony" }
func privateLabAliasFixture() string { return "lab-" + "dgx2" }
func privateGPUAliasFixture() string { return "dgx" + "2" }
func privateRepoFixture() string     { return "ca" + "ma" }
func privateIdentityFixture() string { return "sar" + "onic" }
func codenameFixture() string        { return "rt" + "p" + "-test-h200" }
func userPathFixture(suffix string) string {
	return `C:\Users\` + operatorNameFixture() + suffix
}

func operatorHomePathFixture(root, user, suffix string) string {
	if root == "windows" {
		return `C:` + `\` + `Users` + `\` + user + `\` + suffix
	}
	return `/` + root + `/` + user + `/` + suffix
}

func TestPublicLeak_needleAndRegex(t *testing.T) {
	d := diffOf("/r", map[string][]string{
		"docs/a.md": {
			"the node is at " + leakIPFixture() + " today",
			`path ` + userPathFixture(`\go`) + ` is mine`,
			"contact " + gcpSAFixture(),
			"a perfectly clean line",
		},
	})
	f, err := gatePublicLeak(d)
	if err != nil {
		t.Fatal(err)
	}
	if !hasFindingFor(f, "PUBLIC_LEAK", leakIPFixture()) {
		t.Errorf("missed the IP needle; got %+v", f)
	}
	if !hasFindingFor(f, "PUBLIC_LEAK", "GCP service-account email") {
		t.Errorf("missed the GCP regex; got %+v", f)
	}
}

func TestPublicLeak_backslashUsersNeedle(t *testing.T) {
	// The Windows-user needle (case-insensitive substring) must match a Windows path.
	d := diffOf("/r", map[string][]string{"x.txt": {userPathFixture(`\dev`)}})
	f, _ := gatePublicLeak(d)
	if len(f) == 0 {
		t.Fatalf("expected a leak for a Windows user path; got none")
	}
}

func TestPublicLeak_operatorIdentifyingUserHomePaths(t *testing.T) {
	const reason = "operator-identifying absolute user-home path"
	cases := []struct {
		name string
		line string
		leak bool
	}{
		{
			name: "exact Source checkout regression",
			line: "- Source checkout: " + operatorHomePathFixture("windows", "antho", `OneDrive\Desktop\work\AI-Ops`) + ".",
			leak: true,
		},
		{name: "unseen Windows operator", line: "source: " + operatorHomePathFixture("windows", "alice", `src\fak`), leak: true},
		{name: "macOS operator", line: "source: " + operatorHomePathFixture("Users", "alice", "src/fak"), leak: true},
		{name: "Linux operator", line: "source: " + operatorHomePathFixture("home", "alice", "src/fak"), leak: true},
		{name: "public URL", line: "source: https://github.com/example/fak"},
		{name: "URL path shaped like a home", line: "source: https://example.com/Users/alice/fak"},
		{name: "generic local prose", line: "source: an operator-local checkout"},
		{name: "repository relative", line: "source: docs/research/study.md"},
		{name: "parent relative", line: "source: ../Users/alice/fak"},
		{name: "Windows placeholder", line: "source: " + operatorHomePathFixture("windows", "USER", `src\fak`)},
		{name: "POSIX placeholder", line: "source: " + operatorHomePathFixture("home", "USER", "src/fak")},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			d := diffOf("/r", map[string][]string{"docs/study.md": {tc.line}})
			findings, err := gatePublicLeak(d)
			if err != nil {
				t.Fatal(err)
			}
			got := hasFindingFor(findings, "PUBLIC_LEAK", reason)
			if got != tc.leak {
				t.Fatalf("operator-home finding = %v, want %v; findings: %+v", got, tc.leak, findings)
			}
			if !tc.leak && len(findings) != 0 {
				t.Fatalf("safe near-miss produced findings: %+v", findings)
			}
		})
	}
}

func TestPublicLeak_homePathPlaceholdersCorporaAndScrubberSelfTests(t *testing.T) {
	cases := []struct {
		name, file, line, reason string
		leak                     bool
	}{
		{name: "generic POSIX placeholder", file: "docs/a.md", line: "cd " + operatorHomePathFixture("home", "u", "a"), reason: operatorHomePathLabel},
		{name: "default cloud account", file: "docs/a.md", line: "cd " + operatorHomePathFixture("home", "ubuntu", "a"), reason: operatorHomePathLabel},
		{name: "Windows placeholder", file: "docs/a.md", line: "cd " + operatorHomePathFixture("windows", "devuser", "a"), reason: operatorHomePathLabel},
		{name: "appliance service account", file: "docs/benchmarks/a.md", line: "| `" + operatorHomePathFixture("home", "fak", "repo/fak") + "` |", reason: operatorHomePathLabel},
		{name: "unknown user outside a corpus", file: "docs/a.md", line: "cd " + operatorHomePathFixture("home", "alice", "a"), reason: operatorHomePathLabel, leak: true},
		{name: "real path beside a placeholder", file: "docs/a.md", line: operatorHomePathFixture("home", "u", "a") + " " + operatorHomePathFixture("home", "alice", "a"), reason: operatorHomePathLabel, leak: true},
		{name: "upstream contributor in research corpus", file: "docs/research/inventory/x-corpus.jsonl", line: `{"t":"` + operatorHomePathFixture("home", "alice", "a") + `"}`, reason: operatorHomePathLabel},
		{name: "operator in research corpus", file: "docs/research/inventory/x-corpus.jsonl", line: `{"t":"` + operatorHomePathFixture("home", "antho", "a") + `"}`, reason: operatorHomePathLabel, leak: true},
		{name: "operator Windows family is never a placeholder", file: "docs/a.md", line: operatorHomePathFixture("windows", operatorNameFixture(), "a"), reason: operatorHomePathLabel, leak: true},
		{name: "corpus prefix outside inventory", file: "docs/research/x-corpus.jsonl", line: operatorHomePathFixture("home", "alice", "a"), reason: operatorHomePathLabel, leak: true},
		{name: "dgx alias in scrubber self-test", file: "tools/scrub_hardware_names_test.py", line: "ran on " + privateGPUAliasFixture(), reason: privateGPUAliasLabel},
		{name: "dgx alias elsewhere", file: "cmd/fak/x_test.go", line: "ran on " + privateGPUAliasFixture(), reason: privateGPUAliasLabel, leak: true},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			staged, err := gatePublicLeak(diffOf("/r", map[string][]string{tc.file: {tc.line}}))
			if err != nil {
				t.Fatal(err)
			}
			tree := publicLeakLineFindings(tc.line, 1, tc.file, nil)
			if got := hasFindingFor(staged, "PUBLIC_LEAK", tc.reason); got != tc.leak {
				t.Fatalf("staged finding = %v, want %v; findings: %+v", got, tc.leak, staged)
			}
			if got := hasFindingFor(tree, "PUBLIC_LEAK", tc.reason); got != tc.leak {
				t.Fatalf("tree finding = %v, want %v; findings: %+v", got, tc.leak, tree)
			}
		})
	}
}

func TestPublicLeak_privateDefaultsAreCaseInsensitiveAcrossPathAndContent(t *testing.T) {
	repoNeedle := strings.ToUpper(privateRepoFixture())
	identityNeedle := strings.ToUpper(privateIdentityFixture())
	d := diffOf("/r", map[string][]string{
		"docs/" + repoNeedle + ".md": {"clean body"},
		"docs/source.md":             {"private identity " + identityNeedle},
	})
	f, err := gatePublicLeak(d)
	if err != nil {
		t.Fatal(err)
	}
	if !hasFindingFor(f, "PUBLIC_LEAK", privateRepoFixture()) {
		t.Fatalf("case-insensitive private repository path must be caught; got %+v", f)
	}
	if !hasFindingFor(f, "PUBLIC_LEAK", privateIdentityFixture()) {
		t.Fatalf("case-insensitive private identity content must be caught; got %+v", f)
	}
}

func TestPublicLeak_privateLabAliasAcrossTextSurfaces(t *testing.T) {
	alias := privateLabAliasFixture()
	d := diffOf("/r", map[string][]string{
		"docs/run.md":           {"ran on `" + alias + "`"},
		"run.json":              {`{"host":"` + alias + `"}`},
		"docs/" + alias + ".md": {"clean body"},
	})
	f, _ := gatePublicLeak(d)
	if !hasFindingFor(f, "PUBLIC_LEAK", "private GPU host alias") {
		t.Fatalf("derived lab alias must be caught outside the Markdown hardware lint; got %+v", f)
	}
	if len(f) != 3 {
		t.Fatalf("Markdown, JSON, and path aliases must all be caught, got %d findings: %+v", len(f), f)
	}
}

func TestPublicLeak_bareGPUAliasAcrossTextSurfaces(t *testing.T) {
	alias := privateGPUAliasFixture()
	d := diffOf("/r", map[string][]string{
		"docs/run.md":           {"ran on `" + alias + "`"},
		"run.json":              {`{"host":"` + alias + `"}`},
		"docs/" + alias + ".md": {"clean body"},
	})
	f, _ := gatePublicLeak(d)
	if !hasFindingFor(f, "PUBLIC_LEAK", "private GPU host alias") {
		t.Fatalf("bare digit-suffixed GPU alias must be caught; got %+v", f)
	}
	if len(f) != 3 {
		t.Fatalf("Markdown, JSON, and path aliases must all be caught, got %d findings: %+v", len(f), f)
	}
}

func TestPublicLeakTree_privateLabAliasInPathAndContent(t *testing.T) {
	root := t.TempDir()
	alias := privateLabAliasFixture()
	pathAlias := "docs/" + alias + ".md"
	writeFile(t, root, pathAlias, "clean body\n")
	writeFile(t, root, "run.json", `{"host":"`+alias+`"}`+"\n")
	tree := &TrackedTree{
		Root:      root,
		Paths:     []string{pathAlias, "run.json"},
		fileCache: map[string]fileEntry{},
	}
	f, mode := scanPublicLeakTree(tree)
	if mode != "shape-only" {
		t.Fatalf("mode = %q, want shape-only without sidecar", mode)
	}
	if len(f) != 2 {
		t.Fatalf("tree scan must catch alias in path and content, got %d findings: %+v", len(f), f)
	}
}

func TestPublicLeak_selfReferentialFileExempt(t *testing.T) {
	d := diffOf("/r", map[string][]string{"tools/scrub_public_copy.py": {leakIPFixture() + " in the policy doc"}})
	f, _ := gatePublicLeak(d)
	if len(f) != 0 {
		t.Fatalf("self-referential file must be exempt; got %+v", f)
	}
}

func TestSecretShape_operatorPathButNotPlaceholder(t *testing.T) {
	d := diffOf("/r", map[string][]string{
		"a.md": {
			`see ` + userPathFixture(`\go`), // real username -> hit
			`see C:\Users\runner\go`,        // placeholder -> no hit
			"host " + mslHostFixture() + " is internal",
			"box at gpu.example.lab", // example.lab carve-out -> no hit
			"box at gpu." + labHostFixture(),
		},
	})
	f, _ := gateSecretShape(d)
	if !hasFindingFor(f, "SECRET_SHAPE", operatorNameFixture()) {
		t.Errorf("missed real operator path; got %+v", f)
	}
	if hasFindingFor(f, "SECRET_SHAPE", "runner") {
		t.Errorf("placeholder user must not be flagged; got %+v", f)
	}
	if !hasFindingFor(f, "SECRET_SHAPE", mslHostFixture()) {
		t.Errorf("missed msl host; got %+v", f)
	}
	if hasFindingFor(f, "SECRET_SHAPE", "example.lab") {
		t.Errorf("example.lab must be carved out; got %+v", f)
	}
	if !hasFindingFor(f, "SECRET_SHAPE", labHostFixture()) {
		t.Errorf("missed .lab host; got %+v", f)
	}
}

func TestSecretShape_macPathAnyCaseAndBoundary(t *testing.T) {
	// A lowercase `/users/<operator>` literal is the same home path as `/Users/...`;
	// the motivating miss was one such literal inside a _test.go fixture, which the
	// whole-tree export sweep exempts, so it was published while the tree read clean.
	lower := "/" + "users/" + operatorNameFixture()
	d := diffOf("/r", map[string][]string{"a.md": {"cache at " + lower + "/Library"}})
	f, _ := gateSecretShape(d)
	if !hasFindingFor(f, "SECRET_SHAPE", lower) {
		t.Errorf("missed lowercase mac home path; got %+v", f)
	}

	// The path-segment boundary: a URL path and a relative path are NOT home paths.
	// Without it, widening the case would newly flag third-party URLs and prose.
	for _, line := range []string{
		"source: https://example.com/Users/" + operatorNameFixture() + "/fak",
		"source: ../Users/" + operatorNameFixture() + "/fak",
		"source: docs/Users/" + operatorNameFixture() + "/fak",
	} {
		d := diffOf("/r", map[string][]string{"a.md": {line}})
		f, _ := gateSecretShape(d)
		if len(f) != 0 {
			t.Errorf("non-home path flagged: %q -> %+v", line, f)
		}
	}
}

func TestSecretShape_siteCodename(t *testing.T) {
	// The site/cluster codename family: a novel `<codename>-<suffix>` lab label the
	// literal needle list misses, the way mslHostRE catches a new `msl-<host>`.
	d := diffOf("/r", map[string][]string{"a.md": {"measured on " + codenameFixture() + " yesterday"}})
	f, _ := gateSecretShape(d)
	if !hasFindingFor(f, "SECRET_SHAPE", codenameFixture()) {
		t.Errorf("missed site codename; got %+v", f)
	}

	// The public-repo guard is load-bearing: a PUBLIC third-party repo of the same
	// prefix is cited in docs/research, so a bare prefix rule would cry wolf on it.
	// It is a post-match predicate, not a lookahead (RE2 has none), so it must behave
	// like `(?!llm\b)` at every edge: case, end-of-text, and a following word char.
	for _, ok := range []string{"llm", "LLM", "llm-x"} {
		d = diffOf("/r", map[string][]string{
			"a.md": {"see https://github.com/alibaba/" + "rt" + "p" + "-" + ok + "/blob/main/x.patch"},
		})
		f, _ = gateSecretShape(d)
		if len(f) != 0 {
			t.Errorf("public same-prefix repo %q flagged; got %+v", ok, f)
		}
	}

	// ...but `llm` followed by a word character is NOT the public repo -> still a leak.
	// `_` and a non-ASCII byte both stop the regex body, so the MATCH is the bare
	// `rtp-llm`; the guard then sees the following word char and flags it. A non-ASCII
	// byte counts as a word character, so the guard FAILS SAFE rather than exempting.
	for _, bad := range []string{"llmx", "llm_1", "llmé"} {
		d = diffOf("/r", map[string][]string{"a.md": {"see " + "rt" + "p" + "-" + bad}})
		f, _ = gateSecretShape(d)
		if !hasFindingFor(f, "SECRET_SHAPE", "rt"+"p"+"-llm") {
			t.Errorf("near-miss %q must still be flagged; got %+v", bad, f)
		}
	}
}

func TestSecretShape_shortFirstLabelIsNotALabHost(t *testing.T) {
	// A 1-2 character DNS label is not a hostname convention, and it is exactly the shape a
	// Go field selector takes: the tree carries `tt.lab` (a struct field in
	// internal/devindex), which a 1+ label rule reports as an internal host on every audit.
	d := diffOf("/r", map[string][]string{
		"a.go": {"problems := validate(tt.portable, tt.maintainer, tt.lab)"},
	})
	f, _ := gateSecretShape(d)
	if len(f) != 0 {
		t.Errorf("short first label flagged as a lab host; got %+v", f)
	}

	// ...but every real lab host in the tree has a 3+ character first label. The names
	// here are the GENERIC machine classes only; a site-specific alias would itself be
	// the leak this gate exists to catch, so it must not be spelled in a fixture.
	for _, name := range []string{"gpu", "gpu1", "gpu-server", "node7", "worker-12"} {
		host := name + ".lab"
		d := diffOf("/r", map[string][]string{"a.md": {"host " + host + " down"}})
		f, _ := gateSecretShape(d)
		if !hasFindingFor(f, "SECRET_SHAPE", host) {
			t.Errorf("missed lab host %q; got %+v", host, f)
		}
	}
}

func TestSecretShape_generatedCorpusIsExempt(t *testing.T) {
	// docs/research/inventory/*.jsonl are verbatim scrapes of UPSTREAM projects, so a home
	// path inside one is a THIRD-PARTY developer's, not the operator's. The literal-needle
	// leak gate still scans them; only the shape heuristic stands down.
	line := `File "/` + "users/" + "asdwb/.local/lib/python3.10/site-packages/fla"
	d := diffOf("/r", map[string][]string{
		"docs/research/inventory/llm-d-llm-d-corpus.jsonl": {line},
	})
	f, _ := gateSecretShape(d)
	if len(f) != 0 {
		t.Errorf("generated corpus must be exempt; got %+v", f)
	}

	// a sibling directory must NOT match (the glob is spelled out, not a leading `*`).
	d = diffOf("/r", map[string][]string{
		"docs/research/inventory-notes/x.jsonl": {line},
	})
	f, _ = gateSecretShape(d)
	if !hasFindingFor(f, "SECRET_SHAPE", "/"+"users/"+"asdwb") {
		t.Errorf("sibling dir must still be scanned; got %+v", f)
	}
}

func TestSecretShape_onlyTextExtensions(t *testing.T) {
	// A binary-ish extension is not scanned.
	d := diffOf("/r", map[string][]string{"img.png": {userPathFixture(`\x`)}})
	f, _ := gateSecretShape(d)
	if len(f) != 0 {
		t.Fatalf(".png must not be scanned; got %+v", f)
	}
}

func TestFileAdmission_precedenceAndJunk(t *testing.T) {
	d := &StagedDiff{Root: "/r", AddedByFile: map[string][]AddedLine{}, fileCache: map[string]fileEntry{}}
	d.AddedRenamedPaths = []string{
		"secrets/db.txt",          // SECRET_FILES
		"cmd/dgxbox/main.go",      // PRIVATE_ONLY
		"build/__pycache__/x.pyc", // HARD_JUNK
		"coverage",                // HARD_JUNK
		"foo.log",                 // SOFT_JUNK (not exempt)
		"internal/x.log",          // SOFT_JUNK but EXEMPT_DATA_DIRS -> clean
		"src/main.go",             // clean
	}
	f, _ := gateFileAdmission(d)
	if !hasFindingFor(f, "FILE_ADMISSION", "secrets dir") {
		t.Errorf("missed secrets/; got %+v", f)
	}
	if !hasFindingFor(f, "FILE_ADMISSION", "private lab GPU-server") {
		t.Errorf("missed dgx; got %+v", f)
	}
	if !hasFindingFor(f, "FILE_ADMISSION", "build artifact") {
		t.Errorf("missed __pycache__; got %+v", f)
	}
	if !hasFileAdmissionFindingForPath(f, "coverage") {
		t.Errorf("missed root coverage; got %+v", f)
	}
	if !hasFindingFor(f, "FILE_ADMISSION", "log / temp") {
		t.Errorf("missed foo.log; got %+v", f)
	}
	for _, bad := range f {
		if bad.File == "internal/x.log" {
			t.Errorf("internal/ .log is exempt; should be clean")
		}
		if bad.File == "src/main.go" {
			t.Errorf("a normal .go file must be clean")
		}
	}
}

func hasFileAdmissionFindingForPath(fs []Finding, path string) bool {
	for _, f := range fs {
		if f.Gate == "FILE_ADMISSION" && f.File == path {
			return true
		}
	}
	return false
}

func TestDocPlacement_rootMD(t *testing.T) {
	d := diffOf("/r", map[string][]string{})
	d.StagedPaths = []string{"RANDOM-NOTE-2026-06-25.md", "README.md", "AGENT.md", "GEMINI.md", "GOAL-my-feature.md", "docs/x.md"}
	f, _ := gateDocPlacement(d)
	if !hasFindingFor(f, "DOC_PLACEMENT", "RANDOM-NOTE-2026-06-25.md") {
		t.Errorf("a non-allowlisted root .md must be flagged; got %+v", f)
	}
	if !hasFindingFor(f, "DOC_PLACEMENT", "GOAL-my-feature.md") {
		t.Errorf("root GOAL-*.md is not allowlisted and must be flagged; got %+v", f)
	}
	for _, bad := range f {
		if strings.Contains(bad.Detail, "README.md") {
			t.Errorf("README.md is allowlisted")
		}
		if strings.Contains(bad.Detail, "AGENT.md") || strings.Contains(bad.Detail, "GEMINI.md") {
			t.Errorf("agent harness root docs are allowlisted")
		}
		if strings.Contains(bad.Detail, "docs/x.md") {
			t.Errorf("a non-root .md is fine")
		}
	}
}

func TestProvenance_measuredModeledBlockedButCarveoutsPass(t *testing.T) {
	d := diffOf("/r", map[string][]string{
		"README.md": {
			"WebVoyager 643-task measured 9.7x speedup",     // ctx+num+measured -> VIOLATION
			"WebVoyager 643-task modeled 9.7x speedup",      // 'modeled' carve-out -> ok
			"a measured 4.1x end-to-end real run",           // 'measured 4.1' carve-out -> ok
			"just a measured number with no modeled family", // measured but no ctx/num -> ok
		},
	})
	f, _ := gateProvenanceLabel(d)
	if len(f) != 1 {
		t.Fatalf("exactly one provenance violation expected, got %d: %+v", len(f), f)
	}
	if !strings.Contains(f[0].Detail, "modeled") { // the fix text mentions modeled
		t.Errorf("violation should carry the fix; got %+v", f[0])
	}
}

func TestCommitMsgVerdict(t *testing.T) {
	cases := []struct {
		msg string
		ok  bool
	}{
		{"feat(safecommit): add the hooks verb", true},
		{"fix: correct the parser", true},
		{"docs: clean up the readme", false},     // 'clean' is not a verb
		{"feat(x): thing without a verb", false}, // 'thing' not a verb
		{"random subject no type", false},
		{"Merge branch 'main'", true}, // exempt prefix
		{"chore: bump deps", true},
		{"unknowntype: add a thing", false}, // not a known type
	}
	for _, c := range cases {
		ok, why := CommitMsgVerdict(c.msg)
		if ok != c.ok {
			t.Errorf("CommitMsgVerdict(%q) = %v (%q), want %v", c.msg, ok, why, c.ok)
		}
	}
}

func TestScanMessageNeedles_skipsTrailersCommentsScissors(t *testing.T) {
	needle := privateAddressNeedle() // a hardcoded AUDIT_NEEDLE
	// A needle inside a DCO/identity trailer is metadata, not a leak -> exempt (this is
	// the fix that lets `git commit -s` with an org-domain sign-off survive the gate).
	if f := ScanMessageNeedles("fix: x\n\nSigned-off-by: A B <a@"+needle+">\n", ""); len(f) != 0 {
		t.Errorf("identity trailer must be exempt; got %+v", f)
	}
	// A needle in a comment line git strips from the final message -> exempt.
	if f := ScanMessageNeedles("fix: x\n\n# note "+needle+"\n", ""); len(f) != 0 {
		t.Errorf("comment line must be exempt; got %+v", f)
	}
	// A needle below git's scissors line -> exempt (the content gate owns that preview).
	scissors := "# ------------------------ >8 ------------------------"
	if f := ScanMessageNeedles("fix: x\n"+scissors+"\n"+needle+"\n", ""); len(f) != 0 {
		t.Errorf("scissors block must be exempt; got %+v", f)
	}
	// A needle in the real prose body IS a leak -> still flagged (no weakening).
	if f := ScanMessageNeedles("fix: x\n\nbody has "+needle+" leak\n", ""); len(f) == 0 {
		t.Error("a needle in the prose body must be flagged")
	}
}

func TestScrubHardwareNamesAndGitHubArgs(t *testing.T) {
	cpu, gpu := "da"+"33", "dgx"+"1"
	got := ScrubHardwareNames("move " + cpu + " to " + gpu + "; keep " + gpu + "-archive")
	want := "move CPU server to GPU server; keep " + gpu + "-archive"
	if got != want {
		t.Fatalf("ScrubHardwareNames() = %q, want %q", got, want)
	}
	in := []string{"issue", "create", "--title", cpu + " run", "--body", "on " + gpu, "--label", cpu}
	args := ScrubGitHubTextArgs(in)
	wantArgs := []string{"issue", "create", "--title", "CPU server run", "--body", "on GPU server", "--label", cpu}
	if !reflect.DeepEqual(args, wantArgs) {
		t.Fatalf("ScrubGitHubTextArgs() = %#v, want %#v", args, wantArgs)
	}
	if in[3] != cpu+" run" {
		t.Fatalf("input mutated: %#v", in)
	}
}

func TestScanMessageHardwareTells_rawCommitMessage(t *testing.T) {
	if f := ScanMessageHardwareTells("docs(nightrun): add the dgx3 decode (fak nightrun)\n"); len(f) != 1 {
		t.Fatalf("bare dgxN subject must be flagged, got %+v", f)
	}
	if f := ScanMessageHardwareTells("docs(cpu): add the da33 baseline (fak nightrun)\n"); len(f) != 1 {
		t.Fatalf("bare da33 subject must be flagged, got %+v", f)
	}
	if f := ScanMessageHardwareTells("fix(x): clean\n\nbody mentions DGX and SXM4\n"); len(f) != 1 {
		t.Fatalf("uppercase hard tells in the body must be flagged once per line, got %+v", f)
	}
	if f := ScanMessageHardwareTells("fix(x): clean\n# note: ran on dgx3\n"); len(f) != 0 {
		t.Fatalf("git-stripped comment lines must be ignored, got %+v", f)
	}
	scissors := "# ------------------------ >8 ------------------------"
	if f := ScanMessageHardwareTells("fix(x): clean\n" + scissors + "\ndiff touched dgx3\n"); len(f) != 0 {
		t.Fatalf("scissors block must be ignored, got %+v", f)
	}
	for _, msg := range []string{
		"fix(x): keep cmd/dgxbridge as an identifier\n",
		"fix(x): keep dgx3-control as a channel name\n",
		"fix(x): keep dgx3-node-state schema names\n",
		"fix(x): keep host dgx1.example.lab\n",
		"fix(x): keep da33-control as a channel name\n",
		"fix(x): keep host da33.example.lab\n",
	} {
		if f := ScanMessageHardwareTells(msg); len(f) != 0 {
			t.Fatalf("%q should not be flagged, got %+v", msg, f)
		}
	}
}

func TestHardwareTell_addedMarkdownTellBlocks(t *testing.T) {
	repo := t.TempDir()
	gitRun(t, repo, "init", "-q", "-b", "main")
	gitRun(t, repo, "config", "user.email", "t@t")
	gitRun(t, repo, "config", "user.name", "t")
	writeFile(t, repo, "docs/note.md", "intro line\n")
	gitRun(t, repo, "add", "docs/note.md")
	gitRun(t, repo, "commit", "-qm", "seed")

	writeFile(t, repo, "docs/note.md", "intro line\nwe ran the eval on the DGX box\n")
	gitRun(t, repo, "add", "docs/note.md")
	d, err := ReadStagedDiff(repo)
	if err != nil {
		t.Fatal(err)
	}
	f, err := gateHardwareTell(d)
	if err != nil {
		t.Fatal(err)
	}
	if !hasFindingFor(f, "HARDWARE_TELL", "DGX box") {
		t.Fatalf("expected staged prose tell finding, got %+v", f)
	}
}

func TestHardwareTell_da33Blocks(t *testing.T) {
	repo := t.TempDir()
	gitRun(t, repo, "init", "-q", "-b", "main")
	gitRun(t, repo, "config", "user.email", "t@t")
	gitRun(t, repo, "config", "user.name", "t")
	writeFile(t, repo, "docs/cpu.md", "the CPU baseline ran on da33 at 0.063 GB/s\n")
	gitRun(t, repo, "add", "docs/cpu.md")

	d, err := ReadStagedDiff(repo)
	if err != nil {
		t.Fatal(err)
	}
	f, err := gateHardwareTell(d)
	if err != nil {
		t.Fatal(err)
	}
	if !hasFindingFor(f, "HARDWARE_TELL", "da33") {
		t.Fatalf("expected da33 prose tell finding, got %+v", f)
	}
}

func TestHardwareTell_filenameLinkTextAndIdentifiersPass(t *testing.T) {
	repo := t.TempDir()
	gitRun(t, repo, "init", "-q", "-b", "main")
	gitRun(t, repo, "config", "user.email", "t@t")
	gitRun(t, repo, "config", "user.name", "t")
	writeFile(t, repo, "docs/plan.md", ""+
		"see ([DGX-OVERNIGHT-PLAN](../nightrun/DGX-OVERNIGHT-PLAN-2026-06-28.md)). done\n"+
		"use `cmd/dgxbridge`; the dgx3-control channel; host dgx1.example.lab\n"+
		"```\nDGX\n```\n")
	gitRun(t, repo, "add", "docs/plan.md")

	d, err := ReadStagedDiff(repo)
	if err != nil {
		t.Fatal(err)
	}
	f, err := gateHardwareTell(d)
	if err != nil {
		t.Fatal(err)
	}
	if len(f) != 0 {
		t.Fatalf("identifier/link/fence forms must pass, got %+v", f)
	}
}

func TestHardwareTell_preexistingTellUntouchedLinePasses(t *testing.T) {
	repo := t.TempDir()
	gitRun(t, repo, "init", "-q", "-b", "main")
	gitRun(t, repo, "config", "user.email", "t@t")
	gitRun(t, repo, "config", "user.name", "t")
	writeFile(t, repo, "docs/legacy.md", "old line ran on dgx3 here\nsecond line\n")
	gitRun(t, repo, "add", "docs/legacy.md")
	gitRun(t, repo, "commit", "-qm", "seed")

	writeFile(t, repo, "docs/legacy.md", "old line ran on dgx3 here\nsecond line\nnew clean line\n")
	gitRun(t, repo, "add", "docs/legacy.md")
	d, err := ReadStagedDiff(repo)
	if err != nil {
		t.Fatal(err)
	}
	f, err := gateHardwareTell(d)
	if err != nil {
		t.Fatal(err)
	}
	if len(f) != 0 {
		t.Fatalf("untouched legacy tell must not block this staged change, got %+v", f)
	}
}

func TestParseUnifiedAddedLines_lineNumbers(t *testing.T) {
	diff := "" +
		"diff --git a/x.md b/x.md\n" +
		"--- a/x.md\n" +
		"+++ b/x.md\n" +
		"@@ -0,0 +1,2 @@\n" +
		"+first line\n" +
		"+second line\n"
	got := parseUnifiedAddedLines(diff)
	lines := got["x.md"]
	if len(lines) != 2 || lines[0].New != 1 || lines[1].New != 2 {
		t.Fatalf("hunk line numbers wrong: %+v", lines)
	}
	if lines[0].Text != "first line" {
		t.Errorf("text wrong: %q", lines[0].Text)
	}
}

// fak-test:runtime fast est=1ms lane=default
func TestDocPlacementThirdPartyNoticesExact(t *testing.T) {
	d := diffOf("/r", map[string][]string{})
	d.StagedPaths = []string{"THIRD_PARTY_NOTICES.md", "THIRD_PARTY_NOTICES-extra.md", "third_party_notices.md", "THIRD_PARTY_NOTICE.md", "RANDOM.md"}
	findings, err := gateDocPlacement(d)
	if err != nil {
		t.Fatal(err)
	}
	if len(findings) != 4 {
		t.Fatalf("got %d findings, want four rejected near names: %+v", len(findings), findings)
	}
	if hasFindingFor(findings, "DOC_PLACEMENT", "THIRD_PARTY_NOTICES.md") {
		t.Fatal("canonical license notice rejected")
	}
	for _, path := range d.StagedPaths[1:] {
		if !hasFindingFor(findings, "DOC_PLACEMENT", path) {
			t.Errorf("unapproved root doc %q accepted", path)
		}
	}
}

// TestPlaceholderTiersStaySeparateForWholeTreeOnlyNames pins the one-map-two-gates defect:
// commit cdcb160cf3 added "alice" to placeholderUsers so the SECRET_SHAPE whole-tree audit
// would tolerate the fixture literal "/Users/alice" in a test source, but PUBLIC_LEAK
// consulted that same map, so every operator home path under the alice fixture account
// stopped being reported. A name may be a whole-tree fixture (placeholderUsers) and must
// still never be an exemption for the leak detector, so the two tiers are asserted
// disjoint here.
func TestPlaceholderTiersStaySeparateForWholeTreeOnlyNames(t *testing.T) {
	if len(secretShapeOnlyPlaceholders) == 0 {
		t.Fatal("the whole-tree-only placeholder tier is empty; delete it rather than keep a dead carve-out")
	}
	for user := range secretShapeOnlyPlaceholders {
		if !placeholderUsers[user] {
			t.Errorf("%q is carved out of the public-leak gate but is not a SECRET_SHAPE placeholder; the entry is stale", user)
		}
		if placeholderHomeUsers[user] {
			t.Errorf("%q is exempted by both gates: a staged /home/<user>/ or C:\\Users\\<user>\\ path would no longer be reported", user)
		}
	}
}
