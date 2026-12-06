package issuepolicy

import "testing"

func TestFixDraftCheckboxAndWitnessDispatchable(t *testing.T) {
	cases := []struct {
		name string
		body string
	}{
		{
			name: "definition_of_done_checklist_with_witness",
			body: `## Parent context

Parent: #13214

## Why this is next

Fix-star drafts with a checkbox checklist and a witness heading must be dispatchable.

## Working spine

Fix-star draft with checkbox checklist and witness -> contract review -> dispatchable.

## Core through-line

Ensure markdownSections and ReviewIssueDraft admit a fix-star draft carrying both a 1-4 item checkbox checklist and a witness heading.

## Current state

A draft with both a checkbox list and a witness heading is audited before filing.

## Scope

- In scope: internal/issuepolicy/contract.go
- Out of scope: unrelated callers.

## Gold-plating boundary

No policy changes outside the audit path.

## Done condition / witness

Done condition: regression test passes and draft is dispatchable.
Witness: go test ./internal/issuepolicy/... -count=1

## Witness

go test ./internal/issuepolicy/... -count=1

## Acceptance gate

go test ./internal/issuepolicy/... -count=1 exits 0.

## Definition of done

- [ ] markdownSections preserves headings alongside task-list items
- [ ] checkbox plus witness draft is dispatchable
- [ ] regression test passes

## Closure binding

Resolving commit cites #13214 and carries (fak devcmd).

## Likely files

- internal/issuepolicy/contract.go
- internal/flowmetrics/dod.go

## Process cause

Process cause: none
`,
		},
		{
			name: "acceptance_criteria_checklist_with_witness",
			body: `## Parent context

Parent: #13214

## Why this is next

Fix-star drafts with an Acceptance criteria checkbox checklist and a witness must be dispatchable.

## Working spine

Fix-star draft with Acceptance criteria checklist and witness -> contract review -> dispatchable.

## Core through-line

Ensure Acceptance criteria task-list items and Witness coexist cleanly in ReviewIssueDraft.

## Current state

A draft with an Acceptance criteria checklist and a witness heading is audited before filing.

## Scope

- In scope: internal/issuepolicy/contract.go
- Out of scope: unrelated callers.

## Gold-plating boundary

No policy changes outside the audit path.

## Done condition / witness

Done condition: regression test passes and draft is dispatchable.
Witness: go test ./internal/issuepolicy/... -count=1

## Witness

- Witness: go test ./internal/issuepolicy/... -count=1

## Acceptance gate

go test ./internal/issuepolicy/... -count=1 exits 0.

## Acceptance criteria

- [ ] markdownSections preserves headings alongside task-list items
- [ ] checkbox plus witness draft is dispatchable
- [ ] regression test passes

## Closure binding

Resolving commit cites #13214 and carries (fak devcmd).

## Likely files

- internal/issuepolicy/contract.go
- internal/flowmetrics/dod.go

## Process cause

Process cause: none
`,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			d := IssueDraft{
				Number: 0,
				Title:  "fix(devcmd): checkbox checklist and witness draft audit",
				Body:   tc.body,
			}
			rev := ReviewIssueDraft(d, Options{})
			if len(rev.MissingSections) != 0 {
				t.Fatalf("unexpected MissingSections=%v (reasons=%v)", rev.MissingSections, rev.Reasons)
			}
			if rev.Dispatchability != Dispatchable || !rev.OK {
				t.Fatalf("expected DISPATCHABLE and OK=true, got dispatchability=%q ok=%v verdict=%q reasons=%v missing_fields=%v",
					rev.Dispatchability, rev.OK, rev.Verdict, rev.Reasons, rev.MissingFields)
			}
		})
	}
}
