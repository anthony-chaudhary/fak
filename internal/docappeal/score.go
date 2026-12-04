package docappeal

import (
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strings"
)

const (
	Schema           = "fleet-doc-appeal-scorecard/1"
	DefaultTargetRel = "README.md"
)

type Stats struct {
	Sentences   int `json:"sentences"`
	ProseWords  int `json:"prose_words"`
	Headings    int `json:"headings"`
	ProseBlocks int `json:"prose_blocks"`
}

type DocScore struct {
	Path        string            `json:"path"`
	AppealScore float64           `json:"appeal_score"`
	Grade       string            `json:"grade"`
	AppealDebt  int               `json:"appeal_debt"`
	Axes        map[string]int    `json:"axes"`
	AxisDetail  map[string]string `json:"axis_detail"`
	AxisDebt    map[string]int    `json:"axis_debt"`
	Defects     []string          `json:"defects"`
	Soft        []string          `json:"soft"`
	Stats       Stats             `json:"stats"`
}

type Payload struct {
	Schema     string    `json:"schema"`
	OK         bool      `json:"ok"`
	Verdict    string    `json:"verdict"`
	Finding    string    `json:"finding"`
	Reason     string    `json:"reason"`
	NextAction string    `json:"next_action"`
	Workspace  string    `json:"workspace"`
	Target     string    `json:"target"`
	Doc        *DocScore `json:"doc"`
}

func GradeLetter(score float64) string {
	switch {
	case score >= 90:
		return "A"
	case score >= 80:
		return "B"
	case score >= 70:
		return "C"
	case score >= 60:
		return "D"
	default:
		return "F"
	}
}

func ScoreDoc(text, targetRel, workspace string) *DocScore {
	doc := Parse(text)
	axes := []AxisResult{
		axisClarity(doc),
		axisPriority(doc),
		axisVoice(doc, workspace, targetRel),
		axisScannability(doc),
		axisOrganization(doc),
	}
	axesMap := make(map[string]int, len(axes))
	detailMap := make(map[string]string, len(axes))
	debtMap := make(map[string]int, len(axes))
	defects := []string{}
	soft := []string{}
	composite := 0.0

	for _, a := range axes {
		axesMap[a.Axis] = a.Score
		detailMap[a.Axis] = a.Detail
		debtMap[a.Axis] = len(a.Defects)
		composite += AxisWeights[a.Axis] * float64(a.Score)
		for _, d := range a.Defects {
			defects = append(defects, a.Axis+": "+d)
		}
		for _, s := range a.Soft {
			soft = append(soft, a.Axis+": "+s)
		}
	}

	return &DocScore{
		Path:        targetRel,
		AppealScore: math.RoundToEven(composite*10) / 10,
		Grade:       GradeLetter(composite),
		AppealDebt:  len(defects),
		Axes:        axesMap,
		AxisDetail:  detailMap,
		AxisDebt:    debtMap,
		Defects:     defects,
		Soft:        soft,
		Stats: Stats{
			Sentences:   len(doc.Sentences),
			ProseWords:  doc.ProseWords,
			Headings:    len(doc.Headings),
			ProseBlocks: len(doc.ProseBlocks),
		},
	}
}

func BuildPayload(workspace, targetRel string, doc *DocScore, errMsg string) Payload {
	if errMsg != "" || doc == nil {
		reason := errMsg
		if reason == "" {
			reason = "no document scored"
		}
		return Payload{
			Schema:     Schema,
			OK:         false,
			Verdict:    "AUDIT_ERROR",
			Finding:    "tooling_error",
			Reason:     reason,
			NextAction: "fix the target read (run from repo ROOT), then re-run",
			Workspace:  workspace,
			Target:     targetRel,
			Doc:        doc,
		}
	}
	if doc.AppealDebt == 0 {
		return Payload{
			Schema:     Schema,
			OK:         true,
			Verdict:    "OK",
			Finding:    "appeal_clean",
			Reason:     fmt.Sprintf("%s: %.1f/100 (%s), zero appeal-debt — prose lands", targetRel, doc.AppealScore, doc.Grade),
			NextAction: "no required edit; re-run after the next front-page change",
			Workspace:  workspace,
			Target:     targetRel,
			Doc:        doc,
		}
	}
	worstAxis := AxisOrder[0]
	worstScore := doc.Axes[worstAxis]
	for _, ax := range AxisOrder[1:] {
		if doc.Axes[ax] < worstScore {
			worstAxis = ax
			worstScore = doc.Axes[ax]
		}
	}
	return Payload{
		Schema:  Schema,
		OK:      false,
		Verdict: "ACTION",
		Finding: "appeal_debt",
		Reason: fmt.Sprintf("%s: %.1f/100 (%s), %d unit(s) of appeal-debt; weakest axis: %s (%d/100)",
			targetRel, doc.AppealScore, doc.Grade, doc.AppealDebt, worstAxis, worstScore),
		NextAction: "retire appeal-debt worst-axis-first (see doc.defects): split overlong sentences, cut clichés/em-dashes, add a crisp one-liner + TL;DR, break walls of text; re-run to prove the drop",
		Workspace:  workspace,
		Target:     targetRel,
		Doc:        doc,
	}
}

func Collect(workspace, targetRel string) Payload {
	if targetRel == "" {
		targetRel = DefaultTargetRel
	}
	root, err := filepath.Abs(workspace)
	if err != nil {
		root = workspace
	}
	target := filepath.Join(root, filepath.FromSlash(targetRel))
	raw, err := os.ReadFile(target)
	if err != nil {
		return BuildPayload(root, targetRel, nil, fmt.Sprintf("cannot read %s: %v", targetRel, err))
	}
	return BuildPayload(root, targetRel, ScoreDoc(string(raw), targetRel, root), "")
}

func Render(p Payload) string {
	if p.Doc == nil {
		return fmt.Sprintf("doc-appeal: %s — %s", p.Verdict, p.Reason)
	}
	d := p.Doc
	lines := []string{
		fmt.Sprintf("doc-appeal scorecard: %s (%s)", p.Verdict, p.Finding),
		fmt.Sprintf("  %s", p.Reason),
		"",
		fmt.Sprintf("target: %s · APPEAL %.1f/100 (%s) · APPEAL-DEBT %d", d.Path, d.AppealScore, d.Grade, d.AppealDebt),
		"",
		"per-axis:",
		fmt.Sprintf("  %5s %4s  axis           detail", "score", "debt"),
	}
	for _, axis := range AxisOrder {
		lines = append(lines, fmt.Sprintf("  %5d %4d  %-14s %s", d.Axes[axis], d.AxisDebt[axis], axis, d.AxisDetail[axis]))
	}
	lines = append(lines, "", fmt.Sprintf("next: %s", p.NextAction))
	if len(d.Defects) > 0 {
		lines = append(lines, "", "appeal-debt work-list:")
		for _, def := range d.Defects {
			lines = append(lines, "  - "+def)
		}
	}
	if len(d.Soft) > 0 {
		lines = append(lines, "", "soft signals (score only, not debt):")
		for _, s := range d.Soft {
			lines = append(lines, "  · "+s)
		}
	}
	return strings.Join(lines, "\n")
}

func RenderMarkdown(p Payload, stamp string) string {
	d := p.Doc
	if d == nil {
		d = &DocScore{}
	}
	out := []string{"# Doc-appeal scorecard", ""}
	if stamp != "" {
		out = append(out,
			fmt.Sprintf("<!-- doc-appeal-scorecard: %s · target=%s · process: fak score doc-appeal -->", stamp, d.Path),
			"",
		)
	}
	out = append(out,
		"> The measuring stick for *prose that lands* — does an early adopter **get** it, **trust** it, and can they **try** it, fast? Five deterministic prose axes (clarity · priority · voice · scannability · organization), folded into an **appeal score** (0–100) and an **appeal-debt** integer (the count of concrete, re-derivable prose defects). Every number below is re-derived from disk by `fak score doc-appeal` — no hand-entry. Drive appeal-debt toward zero to make \"more appealing\" provable.",
		"",
		"## Headline",
		"",
		"| Metric | Value |",
		"|---|---|",
		fmt.Sprintf("| Target | `%s` |", d.Path),
		fmt.Sprintf("| **Appeal score** | **%.1f/100 (%s)** |", d.AppealScore, d.Grade),
		fmt.Sprintf("| **Appeal-debt (defects)** | **%d** |", d.AppealDebt),
		fmt.Sprintf("| Prose | %d sentences · %d words · %d headings |", d.Stats.Sentences, d.Stats.ProseWords, d.Stats.Headings),
		"",
		"## Per-axis",
		"",
		"| Axis | Score | Debt | Detail |",
		"|---|---:|---:|---|",
	)
	for _, axis := range AxisOrder {
		out = append(out, fmt.Sprintf("| %s | %d | %d | %s |", axis, d.Axes[axis], d.AxisDebt[axis], d.AxisDetail[axis]))
	}
	out = append(out, "", "## Appeal-debt work-list", "")
	if len(d.Defects) > 0 {
		for _, def := range d.Defects {
			out = append(out, "- "+def)
		}
	} else {
		out = append(out, "No appeal-debt: the prose lands. 🎉")
	}
	out = append(out, "")
	if len(d.Soft) > 0 {
		out = append(out, "## Soft signals (score only, not debt)", "")
		for _, s := range d.Soft {
			out = append(out, "- "+s)
		}
		out = append(out, "")
	}
	return strings.Join(out, "\n")
}
