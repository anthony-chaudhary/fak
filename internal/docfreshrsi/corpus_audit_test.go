package docfreshrsi

import (
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestAuditCorpusDanglingLinksAndDefects(t *testing.T) {
	tmp := t.TempDir()

	doc1 := `# Guide One

Some intro text without an orientation signpost.
See [Guide Two](guide2.md#details).
`
	doc2 := `# Guide Two

> Orientation: Guide two orientation.

## Details

This is details.
Pinned to v0.10.0 release.

The latest version is available.

## Read next

- [guide1.md](guide1.md)
- [Broken Link](nonexistent.md#missing-anchor)
`
	subDir := filepath.Join(tmp, "docs")
	if err := os.MkdirAll(subDir, 0755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(subDir, "guide1.md"), []byte(doc1), 0644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(subDir, "guide2.md"), []byte(doc2), 0644); err != nil {
		t.Fatal(err)
	}
	// Code file on disk to test disk resolution
	codeFile := filepath.Join(tmp, "main.go")
	if err := os.WriteFile(codeFile, []byte("package main\n"), 0644); err != nil {
		t.Fatal(err)
	}
	doc3 := `# Guide Three

> Orientation: Guide three orientation.

Check the [code](../main.go) for details.

## Read next

- [guide1.md](guide1.md)
`
	if err := os.WriteFile(filepath.Join(subDir, "guide3.md"), []byte(doc3), 0644); err != nil {
		t.Fatal(err)
	}

	if err := os.WriteFile(filepath.Join(tmp, "VERSION"), []byte("0.54.0\n"), 0644); err != nil {
		t.Fatal(err)
	}

	c, err := ScanCorpus(tmp, nil)
	if err != nil {
		t.Fatalf("scan error: %v", err)
	}
	if len(c) != 3 {
		t.Fatalf("expected 3 docs, got %d", len(c))
	}

	targetVer := DefaultTargetVersion(tmp)
	if targetVer != "v0.54.0" {
		t.Errorf("target version = %q, want v0.54.0", targetVer)
	}

	opts := CorpusAuditOptions{
		Root:          tmp,
		TargetVersion: targetVer,
		CheckLinks:    true,
		CheckClaims:   true,
	}
	report := AuditCorpus(tmp, c, Target{Version: targetVer}, opts)

	if report.Fresh {
		t.Error("expected Fresh=false for corpus with defects and broken links")
	}
	if len(report.OrientationMissing) != 1 || report.OrientationMissing[0] != "docs/guide1.md" {
		t.Errorf("orientation missing = %v, want [docs/guide1.md]", report.OrientationMissing)
	}
	if len(report.ReadNextMissing) != 1 || report.ReadNextMissing[0] != "docs/guide1.md" {
		t.Errorf("read next missing = %v, want [docs/guide1.md]", report.ReadNextMissing)
	}
	if len(report.StalePins) != 1 || report.StalePins[0].Found != "v0.10.0" {
		t.Errorf("stale pins = %+v, want found v0.10.0", report.StalePins)
	}

	// Broken link must be identified
	foundDangling := false
	for _, dl := range report.DanglingLinks {
		if strings.Contains(dl, "nonexistent.md") {
			foundDangling = true
		}
	}
	if !foundDangling {
		t.Errorf("dangling links %v missing nonexistent.md", report.DanglingLinks)
	}

	// Link to main.go must not be dangling
	for _, dl := range report.DanglingLinks {
		if strings.Contains(dl, "main.go") {
			t.Errorf("main.go exists on disk but was reported as dangling: %s", dl)
		}
	}

	// Version claim detected
	if len(report.VersionClaims) == 0 {
		t.Errorf("expected version claims, got none")
	}
}

func TestRefreshCorpusAppliesKeptFixesToDisk(t *testing.T) {
	tmp := t.TempDir()

	doc1 := `# Guide One

> Orientation: Guide one orientation.

See [Guide Two](guide2.md#details).

## Read next

- [guide2.md](guide2.md)
`
	doc2 := `# Guide Two

> Orientation: Guide two orientation.

## Details

This is details.
Pinned to v0.10.0 release.

## Read next

- [guide1.md](guide1.md)
`
	subDir := filepath.Join(tmp, "docs")
	if err := os.MkdirAll(subDir, 0755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(subDir, "guide1.md"), []byte(doc1), 0644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(subDir, "guide2.md"), []byte(doc2), 0644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(tmp, "VERSION"), []byte("0.54.0\n"), 0644); err != nil {
		t.Fatal(err)
	}

	c, err := ScanCorpus(tmp, nil)
	if err != nil {
		t.Fatal(err)
	}

	tgt := Target{Version: "v0.54.0"}

	// 1. Dry run
	dryReport, err := RefreshCorpus(tmp, c, tgt, true)
	if err != nil {
		t.Fatalf("dry run error: %v", err)
	}
	if len(dryReport.UpdatedDocs) == 0 {
		t.Fatal("expected updated docs in dry run, got 0")
	}

	bBefore, _ := os.ReadFile(filepath.Join(subDir, "guide2.md"))
	if !strings.Contains(string(bBefore), "v0.10.0") {
		t.Fatal("guide2.md was mutated during dry run")
	}

	// 2. Real refresh
	liveReport, err := RefreshCorpus(tmp, c, tgt, false)
	if err != nil {
		t.Fatalf("live refresh error: %v", err)
	}
	if liveReport.DebtAfter >= liveReport.DebtBefore {
		t.Errorf("debt did not decrease: before=%d after=%d", liveReport.DebtBefore, liveReport.DebtAfter)
	}

	bAfter, _ := os.ReadFile(filepath.Join(subDir, "guide2.md"))
	if !strings.Contains(string(bAfter), "v0.54.0") {
		t.Errorf("guide2.md after refresh does not contain v0.54.0:\n%s", string(bAfter))
	}
	if strings.Contains(string(bAfter), "v0.10.0") {
		t.Errorf("guide2.md still contains v0.10.0:\n%s", string(bAfter))
	}
}

func TestResolvesWithDiskRejectsEmptyTarget(t *testing.T) {
	c := Corpus{"docs/a.md": "# A\n"}
	if resolvesWithDisk(c, t.TempDir(), "docs/a.md", "") {
		t.Fatal("resolvesWithDisk must return false for empty link target")
	}
}

func TestScanCorpusSkipsWorktreesAndPreservesDotDocs(t *testing.T) {
	tmp := t.TempDir()
	files := map[string]string{
		"docs/guide.md":                      "# Guide\n",
		".claude/skills/example/SKILL.md":    "# Skill\n",
		".github/PULL_REQUEST_TEMPLATE.md":   "# PR\n",
		".worktrees/wt-1/docs/duplicated.md": "# Dup\n",
		".fak/state/internal.md":             "# State\n",
		".dos/cache.md":                      "# Dos\n",
		".gotmp-main/tmp.md":                 "# Gotmp\n",
		"_wip-preservation/scratch.md":       "# Wip\n",
	}
	for rel, body := range files {
		full := filepath.Join(tmp, filepath.FromSlash(rel))
		if err := os.MkdirAll(filepath.Dir(full), 0755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(full, []byte(body), 0644); err != nil {
			t.Fatal(err)
		}
	}

	c, err := ScanCorpus(tmp, nil)
	if err != nil {
		t.Fatalf("ScanCorpus failed: %v", err)
	}

	wantPresent := []string{
		"docs/guide.md",
		".claude/skills/example/SKILL.md",
		".github/PULL_REQUEST_TEMPLATE.md",
	}
	for _, k := range wantPresent {
		if _, ok := c[k]; !ok {
			t.Errorf("expected %q in corpus, missing", k)
		}
	}

	wantAbsent := []string{
		".worktrees/wt-1/docs/duplicated.md",
		".fak/state/internal.md",
		".dos/cache.md",
		".gotmp-main/tmp.md",
		"_wip-preservation/scratch.md",
	}
	for _, k := range wantAbsent {
		if _, ok := c[k]; ok {
			t.Errorf("expected %q to be skipped, but found in corpus", k)
		}
	}
}

func TestScanCorpusEnforcesCaps(t *testing.T) {
	t.Run("max_docs", func(t *testing.T) {
		origDocs := maxCorpusDocs
		maxCorpusDocs = 2
		t.Cleanup(func() { maxCorpusDocs = origDocs })

		tmp := t.TempDir()
		for i := 0; i < 3; i++ {
			p := filepath.Join(tmp, fmt.Sprintf("doc%d.md", i))
			if err := os.WriteFile(p, []byte("# Doc\n"), 0644); err != nil {
				t.Fatal(err)
			}
		}
		if _, err := ScanCorpus(tmp, nil); err == nil || !strings.Contains(err.Error(), "doc limit exceeded") {
			t.Fatalf("expected doc limit exceeded error, got %v", err)
		}
	})

	t.Run("max_bytes", func(t *testing.T) {
		origBytes := maxCorpusBytes
		maxCorpusBytes = 32
		t.Cleanup(func() { maxCorpusBytes = origBytes })

		tmp := t.TempDir()
		p := filepath.Join(tmp, "large.md")
		if err := os.WriteFile(p, []byte(strings.Repeat("a", 64)), 0644); err != nil {
			t.Fatal(err)
		}
		if _, err := ScanCorpus(tmp, nil); err == nil || !strings.Contains(err.Error(), "byte limit exceeded") {
			t.Fatalf("expected byte limit exceeded error, got %v", err)
		}
	})
}

func TestAuditCorpusLinksLinearAndDeterministic(t *testing.T) {
	c := make(Corpus, 1002)
	c["a/README.md"] = "# Alpha\n\n## Alpha Anchor\n"
	c["z/README.md"] = "# Zeta\n\n## Zeta Anchor\n"
	for i := 0; i < 1000; i++ {
		key := fmt.Sprintf("docs/doc-%04d.md", i)
		next := fmt.Sprintf("doc-%04d.md#section", (i+1)%1000)
		c[key] = fmt.Sprintf("# Doc %d\n\n## Section\n\nSee [next](../%s) and [readme](../README.md#alpha-anchor).\n", i, next)
	}

	ok, dangling := AuditCorpusLinks("", c)
	if !ok || len(dangling) != 0 {
		t.Fatalf("expected all links to resolve deterministically to a/README.md, got ok=%v dangling=%v", ok, dangling)
	}

	idx := newCorpusIndex(c)
	if got := idx.baseToKey["README.md"]; got != "a/README.md" {
		t.Fatalf("baseToKey[README.md] = %q, want a/README.md", got)
	}
	for i := 0; i < 1000; i++ {
		if !idx.resolves(fmt.Sprintf("docs/doc-%04d.md", i), "../README.md#alpha-anchor") {
			t.Fatalf("expected indexed link resolution for doc-%04d", i)
		}
	}
	if len(idx.slugs) != 1 {
		t.Fatalf("expected slug cache size 1 after resolving 1000 links to a/README.md, got %d", len(idx.slugs))
	}

	c["docs/tiebreak.md"] = "# Tie\n\nSee [zeta](../README.md#zeta-anchor).\n"
	ok2, dangling2 := AuditCorpusLinks("", c)
	if ok2 || len(dangling2) != 1 || !strings.Contains(dangling2[0], "README.md#zeta-anchor") {
		t.Fatalf("expected README.md to resolve deterministically to first sorted key a/README.md (missing #zeta-anchor), got ok=%v dangling=%v", ok2, dangling2)
	}
}

func TestAuditCorpusFastPathParity(t *testing.T) {
	body := "# Parity\r\n\r\nTarget v0.63.0 and stale v0.10.0 plus v0.11.0\r\nLine 4 v0.12.0\nCURRENT release\r\nRequires Go 1.26\r\nCUDA 12.4+\r\nShipped in v0.50.0\r\nlate\u017ft build\r\n"
	gotPins := findStalePins("doc.md", body, "v0.63.0")
	var wantPins []StalePinFinding
	for lineIdx, ln := range strings.Split(body, "\n") {
		for _, m := range versionRe.FindAllString(ln, -1) {
			if m != "v0.63.0" {
				wantPins = append(wantPins, StalePinFinding{
					DocPath: "doc.md",
					Found:   m,
					Target:  "v0.63.0",
					Line:    lineIdx + 1,
				})
			}
		}
	}
	if len(gotPins) != len(wantPins) {
		t.Fatalf("stale pins len=%d want %d: got=%+v want=%+v", len(gotPins), len(wantPins), gotPins, wantPins)
	}
	for i := range wantPins {
		if gotPins[i] != wantPins[i] {
			t.Fatalf("stale pin[%d] = %+v, want %+v", i, gotPins[i], wantPins[i])
		}
	}

	claims := ScanVersionClaims("doc.md", body)
	if len(claims) != 5 { //boundarylint:ignore CHANGE_DETECTOR_TEST the corpus body fixture carries 5 version claims
		t.Fatalf("claims len=%d want 5: %+v", len(claims), claims)
	}

	c := Corpus{
		"b.md": body,
		"a.md": "# A\n\n> Orientation: ok\n\n## Read next\n\n- [b](b.md)\n",
		"c.md": "# C\n\nStale v0.1.0\n",
	}
	tgt := Target{Version: "v0.63.0"}
	rep := AuditCorpus("", c, tgt, CorpusAuditOptions{TargetVersion: tgt.Version, CheckLinks: true, CheckClaims: true})
	if rep.TotalDefects != Debt(c, tgt) {
		t.Fatalf("TotalDefects=%d != Debt=%d", rep.TotalDefects, Debt(c, tgt))
	}
	if len(rep.OrientationMissing) != 2 || rep.OrientationMissing[0] != "b.md" || rep.OrientationMissing[1] != "c.md" {
		t.Fatalf("OrientationMissing = %v, want [b.md c.md]", rep.OrientationMissing)
	}
}
