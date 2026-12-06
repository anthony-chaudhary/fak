package main

import (
	"bytes"
	"encoding/json"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/treedoctor"
)

func TestWriteRunsJSONKeepsStableMaintenanceSchema(t *testing.T) {
	report := treedoctor.RunsReport{
		Schema:           treedoctor.RunsSchema,
		Root:             "/repo/.fak/runs",
		DryRun:           true,
		MinAgeSec:        86400,
		ProcessSnapshots: 1,
		TotalBytes:       1024,
		ReapedBytes:      900,
		ReapedFiles:      3,
		Reaped:           []string{"/repo/.fak/runs/stale-run/scratch"},
		Entries: []treedoctor.RunsEntry{
			{Name: "stale-run", Kind: "run-scratch", Bytes: 900, Files: 3, Verdict: treedoctor.RunsVerdictReap, Reason: treedoctor.RunsReasonEligibleScratch},
			{Name: "active-run", Kind: "run-scratch", Bytes: 124, Files: 1, Verdict: treedoctor.RunsVerdictKeepLive, Reason: treedoctor.RunsReasonProcessReferenced, ReferencedBy: []int{42}},
		},
	}
	var out bytes.Buffer
	if err := writeRunsJSON(&out, report); err != nil {
		t.Fatal(err)
	}
	var decoded treedoctor.RunsReport
	if err := json.Unmarshal(out.Bytes(), &decoded); err != nil {
		t.Fatalf("decode JSON: %v\n%s", err, out.String())
	}
	if decoded.Schema != treedoctor.RunsSchema || !decoded.DryRun || decoded.ReapedBytes != 900 || len(decoded.Entries) != 2 {
		t.Fatalf("unexpected decoded report: %+v", decoded)
	}
}

func TestWriteRunsTextRendersSummaryAndReasons(t *testing.T) {
	report := treedoctor.RunsReport{
		Schema:      treedoctor.RunsSchema,
		Root:        "/repo/.fak/runs",
		DryRun:      true,
		TotalBytes:  1024,
		ReapedBytes: 900,
		ReapedFiles: 3,
		Reaped:      []string{"/repo/.fak/runs/stale-run/scratch"},
		Entries: []treedoctor.RunsEntry{
			{Name: "stale-run", Kind: "run-scratch", Bytes: 900, Files: 3, Verdict: treedoctor.RunsVerdictReap, Reason: treedoctor.RunsReasonEligibleScratch},
			{Name: "active-run", Kind: "run-scratch", Bytes: 124, Files: 1, Verdict: treedoctor.RunsVerdictKeepLive, Reason: treedoctor.RunsReasonProcessReferenced, ReferencedBy: []int{42}},
		},
	}
	var out bytes.Buffer
	writeRunsText(&out, report)
	got := out.String()
	for _, want := range []string{"would reap 1 entry(s)", "stale-run [run-scratch]: reap (eligible-scratch)", "active-run [run-scratch]: live (process-referenced)", "PID(s) [42]"} {
		if !strings.Contains(got, want) {
			t.Fatalf("text missing %q:\n%s", want, got)
		}
	}
}
