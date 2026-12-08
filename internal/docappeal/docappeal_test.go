package docappeal

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestParseAndSentenceSplit(t *testing.T) {
	t.Run("skips_frontmatter_comments_script_code_and_badges", func(t *testing.T) {
		md := strings.Join([]string{
			"---",
			"title: Ignore this long description that has many commas, a, b, c, d, e.",
			"---",
			"<!-- hidden comment -->",
			"<script>{\"a\":1}</script>",
			"[![badge](https://example.com/b.svg)](https://example.com)",
			"# Title",
			"",
			"> fak is a fast tool.",
			"",
			"```bash",
			"fak up",
			"```",
			"",
			"Speedup is 9.7× on Mac. fak runs locally → [Guide](docs/guide.md) · [CLI](docs/cli.md)",
		}, "\n")
		doc := Parse(md)
		if len(doc.Headings) != 1 || doc.Headings[0].Text != "Title" {
			t.Fatalf("headings = %+v, want 1 heading 'Title'", doc.Headings)
		}
		if len(doc.Sentences) != 5 { //boundarylint:ignore CHANGE_DETECTOR_TEST the fixture paragraph is exactly 5 sentences
			t.Fatalf("sentences (%d) = %q, want 5", len(doc.Sentences), doc.Sentences)
		}
		if doc.Sentences[1] != "Speedup is 9.7× on Mac." {
			t.Fatalf("decimal split broken: %q", doc.Sentences[1])
		}
		if doc.Sentences[2] != "fak runs locally" {
			t.Fatalf("fak opener split broken: %q", doc.Sentences[2])
		}
	})
}

func TestAxisClarity(t *testing.T) {
	t.Run("detects_overlong_and_runon", func(t *testing.T) {
		overlong := strings.Repeat("word ", 33) + "end."
		runon := "One, two, three, four, five."
		doc := Parse("# H\n\n" + overlong + " " + runon)
		res := axisClarity(doc)
		if len(res.Defects) != 2 {
			t.Fatalf("clarity defects = %v, want 2", res.Defects)
		}
	})
}

func TestAxisPriority(t *testing.T) {
	t.Run("clean_lead_passes", func(t *testing.T) {
		md := strings.Join([]string{
			"# Tool",
			"",
			"> Tool is a local proxy for agents.",
			"",
			"```bash",
			"fak up",
			"```",
			"",
			"## Next",
		}, "\n")
		res := axisPriority(Parse(md))
		if len(res.Defects) != 0 {
			t.Fatalf("unexpected priority defects: %v", res.Defects)
		}
		if res.Score != 100 {
			t.Fatalf("priority score = %d, want 100", res.Score)
		}
	})

	t.Run("buried_lead_and_missing_tldr", func(t *testing.T) {
		md := "# Tool\n\nJust some random words without definition.\n"
		res := axisPriority(Parse(md))
		if len(res.Defects) < 2 {
			t.Fatalf("expected >= 2 priority defects, got %v", res.Defects)
		}
	})
}

func TestAxisVoice(t *testing.T) {
	t.Run("detects_cliche_scaffold_jargon_and_contrast", func(t *testing.T) {
		md := "# Tool\n\nHere's the thing: we leverage seamless synergy. It is not magic, it's math. It is the lock, not the key. Honest fence."
		res := axisVoice(Parse(md), "", "")
		if len(res.Defects) < 5 {
			t.Fatalf("expected >= 5 voice defects, got %v", res.Defects)
		}
	})

	t.Run("scans_linked_svg_and_image_alt", func(t *testing.T) {
		tmp := t.TempDir()
		svg := `<svg xmlns="http://www.w3.org/2000/svg"><text>honest fence</text></svg>`
		if err := os.WriteFile(filepath.Join(tmp, "chart.svg"), []byte(svg), 0o644); err != nil {
			t.Fatal(err)
		}
		md := "# Tool\n\n![seamless chart](chart.png)\n"
		if err := os.WriteFile(filepath.Join(tmp, "README.md"), []byte(md), 0o644); err != nil {
			t.Fatal(err)
		}
		p := Collect(tmp, "README.md")
		if p.Doc == nil {
			t.Fatalf("expected Doc in payload, got %+v", p)
		}
		var sawAlt, sawSVG bool
		for _, d := range p.Doc.Defects {
			if strings.Contains(d, "image alt: cliché “seamless”") {
				sawAlt = true
			}
			if strings.Contains(d, "graphic (chart.svg): internal/AI-slop “honest fence”") {
				sawSVG = true
			}
		}
		if !sawAlt || !sawSVG {
			t.Fatalf("missing expected alt/svg defects in %v", p.Doc.Defects)
		}
	})

	t.Run("bold_count_ignores_triple_underscore", func(t *testing.T) {
		if got := countBoldSpans("__one__ ___notbold___ **two**"); got != 2 {
			t.Fatalf("countBoldSpans = %d, want 2", got)
		}
	})
}

func TestAxisScannabilityAndOrganization(t *testing.T) {
	t.Run("exempts_multi_item_list_from_wall_check", func(t *testing.T) {
		var bullets []string
		for i := 0; i < 10; i++ {
			bullets = append(bullets, "- item with ten words one two three four five six seven eight nine")
		}
		md := "# Title\n\n## Section\n\n" + strings.Join(bullets, "\n")
		res := axisScannability(Parse(md))
		if len(res.Defects) != 0 {
			t.Fatalf("multi-item list flagged as wall: %v", res.Defects)
		}
	})

	t.Run("flags_wall_of_text_paragraph", func(t *testing.T) {
		md := "# Title\n\n## Section\n\n" + strings.Repeat("word ", 85) + "end."
		res := axisScannability(Parse(md))
		if len(res.Defects) != 1 {
			t.Fatalf("scannability defects = %v, want 1", res.Defects)
		}
	})

	t.Run("flags_missing_h1_and_level_skip", func(t *testing.T) {
		md := "## First\n\n#### Skipped\n"
		res := axisOrganization(Parse(md))
		if len(res.Defects) != 2 {
			t.Fatalf("organization defects = %v, want 2", res.Defects)
		}
	})
}

func TestCollectRenderAndReadmeParity(t *testing.T) {
	t.Run("missing_target_returns_audit_error", func(t *testing.T) {
		p := Collect(t.TempDir(), "MISSING.md")
		if p.Verdict != "AUDIT_ERROR" || p.OK {
			t.Fatalf("payload = %+v, want AUDIT_ERROR", p)
		}
		if !strings.Contains(Render(p), "AUDIT_ERROR") {
			t.Fatalf("Render missing AUDIT_ERROR: %s", Render(p))
		}
	})

	t.Run("readme_parity_with_python_baseline", func(t *testing.T) {
		root, err := filepath.Abs(filepath.Join("..", ".."))
		if err != nil {
			t.Fatal(err)
		}
		if _, err := os.Stat(filepath.Join(root, "README.md")); err != nil {
			t.Skip("README.md not present")
		}
		p := Collect(root, "README.md")
		if !p.OK || p.Verdict != "OK" || p.Doc == nil {
			t.Fatalf("unexpected README payload: %+v", p)
		}
		if p.Doc.AppealDebt != 0 {
			t.Fatalf("README appeal_debt = %d, want 0 (defects: %v)", p.Doc.AppealDebt, p.Doc.Defects)
		}
		// Pins follow the 2026-12-07 README clarity rewrite (appeal-debt 16 -> 0):
		// overlong and run-on sentences split, lead condensed under a "What you get"
		// section break, bold lead-ins cut to budget. The stats are a snapshot of the
		// committed front page and move with any README rewrite.
		if p.Doc.AppealScore != 99.2 || p.Doc.Grade != "A" {
			t.Fatalf("README score = %.1f (%s), want 99.2 (A)", p.Doc.AppealScore, p.Doc.Grade)
		}
		if p.Doc.Stats.Sentences != 108 || p.Doc.Stats.ProseWords != 1366 {
			t.Fatalf("README stats = %+v, want sentences=108 prose_words=1366", p.Doc.Stats)
		}
		if !strings.Contains(Render(p), "APPEAL 99.2/100 (A)") {
			t.Fatalf("unexpected Render output:\n%s", Render(p))
		}
		md := RenderMarkdown(p, "2026-12-04")
		if !strings.Contains(md, "doc-appeal-scorecard: 2026-12-04") || !strings.Contains(md, "**99.2/100 (A)**") {
			t.Fatalf("unexpected RenderMarkdown output:\n%s", md)
		}
	})
}
