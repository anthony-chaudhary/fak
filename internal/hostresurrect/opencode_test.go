package hostresurrect

import (
	"path/filepath"
	"reflect"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/guardsessions"
	"github.com/anthony-chaudhary/fak/internal/hostfault"
)

func TestOpencodeHostResurrectExactSessionBinding(t *testing.T) {
	cwd := t.TempDir()
	sessionID := "ses_1234567890abcdef"
	signal := hostfault.HostCrashSignal{
		Schema:  hostfault.HostCrashSignalSchema,
		EventID: "ev-opencode-1",
		Class:   "wt-render-av",
	}
	row := guardsessions.Row{
		Schema:       guardsessions.Schema,
		Handle:       "guard-opencode-1",
		Interactive:  true,
		PID:          4242,
		StartedAt:    "2026-12-05T10:00:00Z",
		CWD:          cwd,
		Command:      []string{"opencode", "run", "--session", sessionID},
		ResumeHandle: "guard-handle-not-opencode",
		HostRecovery: true,
	}
	cohort := Cohort{
		Sessions: []CohortEntry{{Handle: row.Handle, PID: row.PID, StartedAt: row.StartedAt}},
	}

	reqs, sel := Plan(signal, []guardsessions.Row{row}, cohort, map[string]bool{}, 4)
	if sel.Selected != 1 || len(reqs) != 1 {
		t.Fatalf("Plan selected=%d len=%d sel=%+v", sel.Selected, len(reqs), sel)
	}
	wantCmd := []string{"opencode", "run", "--session", sessionID}
	if !reflect.DeepEqual(reqs[0].Command, wantCmd) {
		t.Fatalf("got command %v, want %v", reqs[0].Command, wantCmd)
	}
	if reqs[0].ResumeHandle != sessionID {
		t.Fatalf("got resume handle %q, want %q", reqs[0].ResumeHandle, sessionID)
	}
	encoded, err := EncodeRequest(reqs[0])
	if err != nil {
		t.Fatalf("EncodeRequest: %v", err)
	}
	decoded, err := DecodeRequest(encoded)
	if err != nil {
		t.Fatalf("DecodeRequest: %v", err)
	}
	if !reflect.DeepEqual(decoded.Command, wantCmd) || decoded.ResumeHandle != sessionID {
		t.Fatalf("roundtrip mismatch: %+v", decoded)
	}

	badRow := row
	badRow.Command = []string{"opencode", "run"}
	badRow.ResumeHandle = "not-a-session-id"
	badReqs, badSel := Plan(signal, []guardsessions.Row{badRow}, cohort, map[string]bool{}, 4)
	if len(badReqs) != 0 || badSel.ExcludedInvalidResume != 1 {
		t.Fatalf("expected non-session opencode row excluded: reqs=%+v sel=%+v", badReqs, badSel)
	}

	if _, err := EncodeRequest(Request{
		Schema:       Schema,
		EventID:      "ev-bad",
		Session:      "s1",
		CWD:          filepath.Clean(cwd),
		Command:      []string{"opencode", "run", "--resume", sessionID},
		ResumeHandle: sessionID,
	}); err == nil {
		t.Fatal("expected EncodeRequest to reject opencode with --resume instead of --session")
	}
}
