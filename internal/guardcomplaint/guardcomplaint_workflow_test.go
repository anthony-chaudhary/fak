package guardcomplaint

import (
	"strings"
	"testing"
	"unicode/utf8"
)

// TestNormalizeDomainClosedSet pins the domain axis (#5191): guard is the default, workflow
// is admitted, and anything else is a named error over the closed set.
func TestNormalizeDomainClosedSet(t *testing.T) {
	if d, err := NormalizeDomain(""); err != nil || d != DefaultDomain {
		t.Fatalf("empty domain => (%q,%v), want default %q", d, err, DefaultDomain)
	}
	if d, err := NormalizeDomain("  Workflow "); err != nil || d != "workflow" {
		t.Fatalf("workflow normalize => (%q,%v)", d, err)
	}
	if _, err := NormalizeDomain("nonsense"); err == nil {
		t.Fatal("unknown domain must error")
	}
}

// TestNormalizeKindForIsDomainScoped pins that each domain validates against its OWN closed
// kind set: a guard kind is rejected in the workflow domain and vice-versa, and an empty kind
// resolves to the domain's default.
func TestNormalizeKindForIsDomainScoped(t *testing.T) {
	if k, err := NormalizeKindFor("workflow", ""); err != nil || k != DefaultWorkflowKind {
		t.Fatalf("empty workflow kind => (%q,%v), want %q", k, err, DefaultWorkflowKind)
	}
	if k, err := NormalizeKindFor("workflow", " Lane-Collision "); err != nil || k != "lane-collision" {
		t.Fatalf("lane-collision normalize => (%q,%v)", k, err)
	}
	// A guard kind is NOT valid in the workflow domain (and the error must name the workflow set).
	if _, err := NormalizeKindFor("workflow", "false-positive"); err == nil {
		t.Fatal("a guard kind must be rejected in the workflow domain")
	} else if !strings.Contains(err.Error(), "lane-collision") {
		t.Fatalf("workflow kind error must name the workflow vocabulary, got %v", err)
	}
	// A workflow kind is NOT valid in the guard domain.
	if _, err := NormalizeKindFor("guard", "lane-collision"); err == nil {
		t.Fatal("a workflow kind must be rejected in the guard domain")
	}
	// Guard-domain default is unchanged (backward compatibility).
	if k, err := NormalizeKindFor("guard", ""); err != nil || k != DefaultKind {
		t.Fatalf("empty guard kind => (%q,%v), want %q", k, err, DefaultKind)
	}
}

// TestWorkflowComplaintKeyLabelTitleDistinct pins that a workflow complaint routes through a
// distinct dedup key prefix, label, and title — while a guard complaint with the SAME summary
// stays on the byte-identical historical key, so the two domains never fold onto one issue.
func TestWorkflowComplaintKeyLabelTitleDistinct(t *testing.T) {
	wf := Complaint{
		Domain:    "workflow",
		Kind:      "lane-collision",
		Tool:      "fak commit",
		Summary:   "two workers raced the commit lock",
		Rationale: "compute lease and cmd lane both landed on cmd/fak within the same minute.",
	}
	if got, want := wf.Key(), "workflow-complaint/lane-collision/none/fak-commit/two-workers-raced-the-commit-lock"; got != want {
		t.Fatalf("workflow key = %q, want %q", got, want)
	}
	if !strings.HasPrefix(wf.Title(), "workflow friction [lane-collision]") {
		t.Fatalf("workflow title = %q, want 'workflow friction [lane-collision]' prefix", wf.Title())
	}
	if LabelFor("workflow") != WorkflowLabel {
		t.Fatalf("LabelFor(workflow) = %q, want %q", LabelFor("workflow"), WorkflowLabel)
	}
	if LabelFor("guard") != Label || LabelFor("") != Label {
		t.Fatalf("LabelFor(guard/empty) must be the guard Label %q", Label)
	}

	// A guard complaint with the same summary keeps the historical key prefix and stays distinct.
	guard := Complaint{Kind: "other", Summary: "two workers raced the commit lock"}
	if !strings.HasPrefix(guard.Key(), "guard-complaint/") {
		t.Fatalf("guard key lost its historical prefix: %q", guard.Key())
	}
	if guard.Key() == wf.Key() {
		t.Fatal("guard and workflow complaints with the same summary must not share a dedup key")
	}
}

// TestWorkflowBodyFramingAndMarker pins the workflow body: it carries the workflow framing and
// the kind's description, but REUSES the shared dedup marker tag so MarkerKey/occurrence folding
// keep working across both domains.
func TestWorkflowBodyFramingAndMarker(t *testing.T) {
	wf := Complaint{
		Domain:    "workflow",
		Kind:      "shared-tree-clobber",
		Summary:   "peer restaged my file",
		Rationale: "a peer's git add swept my unstaged hunk on the shared trunk.",
	}
	body := wf.Body(3)
	// Dedup marker tag is shared (guard-complaint-key) so MarkerKey extracts the workflow key.
	if MarkerKey(body) != wf.Key() {
		t.Fatalf("MarkerKey(workflow body) = %q, want %q", MarkerKey(body), wf.Key())
	}
	if OccurrencesOf(body) != 3 {
		t.Fatalf("OccurrencesOf(workflow body) = %d, want 3", OccurrencesOf(body))
	}
	for _, want := range []string{
		"# Workflow friction (agent report)",
		"domain: `workflow`",
		WorkflowKinds["shared-tree-clobber"],
		"fak complain --domain workflow",
	} {
		if !strings.Contains(body, want) {
			t.Fatalf("workflow body missing %q:\n%s", want, body)
		}
	}
	// It must NOT carry the guard-appeal framing.
	if strings.Contains(body, "Guard complaint (agent appeal)") {
		t.Fatalf("workflow body leaked the guard-appeal framing:\n%s", body)
	}
}

// TestBuildPlanCarriesDomain pins that the plan row records the resolved domain (so the JSON
// result and Render surface which channel a complaint filed on), defaulting to guard.
func TestBuildPlanCarriesDomain(t *testing.T) {
	wf := BuildPlan(Complaint{Domain: "workflow", Kind: "tool-timeout", Summary: "go test hung"}, nil)
	if wf.Domain != "workflow" {
		t.Fatalf("workflow plan domain = %q, want workflow", wf.Domain)
	}
	guard := BuildPlan(Complaint{Kind: "other", Summary: "some guard thing"}, nil)
	if guard.Domain != "guard" {
		t.Fatalf("default plan domain = %q, want guard", guard.Domain)
	}
}

// TestWorkflowBlockerKindsHaveDistinctStableRoutes pins the two blocker complaint
// classes independently of the CLI. They must remain separate dedup streams, render
// their own workflow framing and preserve the historical guard-domain default.
func TestWorkflowBlockerKindsHaveDistinctStableRoutes(t *testing.T) {
	const (
		summary   = "required recovery was itself refused"
		rationale = "The prescribed recovery could not run.\nThe refusal therefore had no reachable exit."
	)
	wants := map[string]string{
		"catch-22":           "workflow-complaint/catch-22/policy-block/fak-flow/required-recovery-was-itself-refused",
		"completion-blocker": "workflow-complaint/completion-blocker/policy-block/fak-flow/required-recovery-was-itself-refused",
	}
	seen := map[string]bool{}
	for kind, wantKey := range wants {
		t.Run(kind, func(t *testing.T) {
			normalized, err := NormalizeKindFor("workflow", kind)
			if err != nil || normalized != kind {
				t.Fatalf("NormalizeKindFor(workflow, %q) = (%q, %v)", kind, normalized, err)
			}
			if strings.TrimSpace(WorkflowKinds[kind]) == "" {
				t.Fatalf("workflow kind %q has no actionable description", kind)
			}
			complaint := Complaint{
				Domain: "workflow", Kind: kind, Reason: "POLICY_BLOCK", Tool: "fak-flow",
				Summary: summary, Rationale: rationale,
			}
			if got := complaint.Key(); got != wantKey {
				t.Fatalf("%s key = %q, want %q", kind, got, wantKey)
			}
			if seen[complaint.Key()] {
				t.Fatalf("workflow blocker kinds collided on key %q", complaint.Key())
			}
			seen[complaint.Key()] = true
			body := complaint.Body(2)
			for _, want := range []string{
				"# Workflow friction (agent report)",
				"- kind: `" + kind + "` — " + WorkflowKinds[kind],
				rationale,
				"- occurrences: `2`",
			} {
				if !strings.Contains(body, want) {
					t.Fatalf("%s body missing %q:\n%s", kind, want, body)
				}
			}
		})
	}

	guardKind, err := NormalizeKindFor("", "")
	if err != nil || guardKind != DefaultKind {
		t.Fatalf("empty guard kind = (%q, %v), want %q", guardKind, err, DefaultKind)
	}
	guard := Complaint{Kind: guardKind, Summary: summary}
	if got, want := guard.Key(), "guard-complaint/false-positive/none/any/required-recovery-was-itself-refused"; got != want {
		t.Fatalf("guard default key = %q, want historical %q", got, want)
	}
}

func TestWorkflowTitleTruncationAndFullSummaryInBody(t *testing.T) {
	prefix := "workflow friction [lane-collision] tool=fak commit — "
	prefixLen := utf8.RuneCountInString(prefix)

	wf := Complaint{
		Domain:    "workflow",
		Kind:      "lane-collision",
		Tool:      "fak commit",
		Summary:   "two workers collided while committing\n  across shared files in internal/devcmd and internal/guardcomplaint during a parallel release wave",
		Rationale: "both workers claimed overlapping commits",
	}
	title := wf.Title()
	if n := utf8.RuneCountInString(title); n > maxComplaintTitleRunes {
		t.Fatalf("workflow title rune count = %d, want <= %d: %q", n, maxComplaintTitleRunes, title)
	}
	if !strings.HasPrefix(title, prefix) {
		t.Fatalf("workflow title lost prefix %q: %q", prefix, title)
	}
	if !strings.HasSuffix(title, "…") {
		t.Fatalf("workflow title missing trailing ellipsis: %q", title)
	}
	trimmed := strings.TrimSuffix(strings.TrimPrefix(title, prefix), "…")
	if !strings.HasPrefix(oneLine(wf.Summary), trimmed+" ") {
		t.Fatalf("workflow title split a word: summary=%q truncated=%q", oneLine(wf.Summary), trimmed)
	}

	body := wf.Body(2)
	if !strings.Contains(body, "- summary: "+oneLine(wf.Summary)+"\n") {
		t.Fatalf("workflow body missing full oneLine summary:\n%s", body)
	}
	if MarkerKey(body) != wf.Key() || OccurrencesOf(body) != 2 {
		t.Fatalf("workflow body broke marker/occurrences round-trip:\n%s", body)
	}

	single := wf
	single.Summary = strings.Repeat("z", 180)
	gotSingle := single.Title()
	wantSingle := prefix + strings.Repeat("z", maxComplaintTitleRunes-1-prefixLen) + "…"
	if gotSingle != wantSingle || utf8.RuneCountInString(gotSingle) != maxComplaintTitleRunes {
		t.Fatalf("workflow single-token title = %q (len=%d), want %q", gotSingle, utf8.RuneCountInString(gotSingle), wantSingle)
	}
	if !strings.Contains(single.Body(1), "- summary: "+single.Summary+"\n") {
		t.Fatalf("workflow single-token body missing full summary")
	}
}
